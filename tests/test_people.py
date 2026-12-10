"""People, phase 1 (ADR 0017): the scan of every photo's faces, and the tree of similar faces with the pair of faces
behind each merge."""

import collections
import io
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import face_detail, face_kinds, faces as fx, rotations
from memento.engines import people
from memento.engines.faces import FaceIndex
from memento.engines.restorations import Restorations

from conftest import blake, snapshot
from test_faces import FaceRunner
from test_restore import TOKEN


# ---- the tree, on synthetic faces ----

def _db(tmp_path):
    con = mdb._open_main(str(tmp_path / "t.db"))
    return con


def _add(con, h, vec, day="2010-05-01", px=120, roll=0.0):
    v = np.asarray(vec, np.float32)
    v = v / np.linalg.norm(v)
    if con.execute("SELECT 1 FROM cat_assets WHERE hash = ?", (h,)).fetchone() is None:
        con.execute("INSERT INTO cat_assets(hash, kind, date, day) VALUES (?, 'image', ?, ?)",
                    (h, day + " 12:00:00" if day else None, day))
    return con.execute("INSERT INTO faces(hash, job, x, y, w, h, points, px, sharpness, yaw, roll, embedding) "
                       "VALUES (?, 0, 0, 0, .1, .1, '[]', ?, 300, 0, ?, ?)", (h, px, roll, v.tobytes())).lastrowid


def _people(con, n_people, per, noise, seed=0, start=0):
    """per faces of each of n_people (unit vectors along their own axis), one photo each; {face id: person}."""
    rng = np.random.default_rng(seed)
    truth = {}
    for p in range(n_people):
        for k in range(per):
            v = np.eye(128)[start + p] + noise * rng.standard_normal(128) / np.sqrt(128)
            truth[_add(con, "p%d-%d-%d" % (start + p, k, seed), v, "2010-%02d-01" % (1 + k % 12))] = start + p
    return truth


def _groups(con):
    out = collections.defaultdict(set)
    for f, g in con.execute("SELECT face, grp FROM ppl_faces"):
        out[g].add(f)
    return out


def test_dates_of_a_scan():
    assert people.date_range("2004", "2006") == ("2004-01-01", "2006-12-31")
    assert people.date_range("2004-03", None) == ("2004-03-01", None)
    assert people.date_range(None, "2004-02-10") == (None, "2004-02-10")
    for bad in (("04", None), ("2006", "2004"), ("2004/03", None)):
        with pytest.raises(ValueError):
            people.date_range(*bad)


def test_the_tree_groups_each_person_and_keeps_why(tmp_path):
    con = _db(tmp_path)
    truth = _people(con, 4, 12, 0.8)
    alone = _add(con, "stranger", np.eye(128)[100])
    info = people.build(con)
    assert info["faces"] == 49 and info["groups"] == 4 and info["grouped"] == 48
    groups = _groups(con)
    assert groups[None] == {alone}
    for g, members in groups.items():
        if g is not None:
            assert len({truth[f] for f in members}) == 1 and len(members) == 12      # one person, all of them
    # each group's merges join its faces with n - 1 pairs, each pair one face from each side
    for g in con.execute("SELECT id, size, root, weakest, cohesion FROM ppl_groups"):
        nodes = con.execute("SELECT id, parent, a, b, sim, size FROM ppl_nodes WHERE grp = ?", (g[0],)).fetchall()
        assert len(nodes) == g[1] - 1 and [n[0] for n in nodes if n[1] is None] == [g[2]]
        assert min(n[4] for n in nodes) == pytest.approx(g[3]) and g[4] > 0.4
        assert all(n[4] >= people.LINK for n in nodes)
    # the path of a face: a chain of merged pairs to the group's most representative face
    g = people.group(con, 1)
    some = g["faces"][-1]["id"]
    path = people.path(con, some)
    steps = path["steps"]
    assert path["group"] == 1 and steps[0]["id"] == some and steps[-1]["id"] == g["representatives"][0]
    pairs = {frozenset((n["a"], n["b"])): n["sim"] for n in g["nodes"]}
    for x, y in zip(steps, steps[1:]):
        assert pairs[frozenset((x["id"], y["id"]))] == x["sim"]
    assert steps[-1]["sim"] is None
    assert people.path(con, alone) == {"group": None, "steps": []}
    assert people.ungrouped(con)["items"][0]["id"] == alone


def test_branches_of_different_people_do_not_chain(tmp_path):
    """A face halfway between two people matches each of them well, but the two people, as a whole, are not
    alike: the second join is refused for cohesion and the halfway face goes with one of them."""
    con = _db(tmp_path)
    truth = _people(con, 2, 8, 0.5)
    middle = _add(con, "middle", np.eye(128)[0] + np.eye(128)[1])
    info = people.build(con)
    assert info["groups"] == 2 and info["refused"].get("cohesion", 0) >= 1
    groups = [m for g, m in _groups(con).items() if g is not None]
    assert sorted(len({truth.get(f, -1) for f in m if f != middle}) for m in groups) == [1, 1]
    # with no cohesion rule, the halfway face chains them into one group
    assert people.build(con, cohesion=-1)["groups"] == 1


def test_two_faces_of_one_photo_are_never_one_person(tmp_path):
    con = _db(tmp_path)
    twin = np.eye(128)[0]
    a = _add(con, "photo", twin)
    b = _add(con, "photo", twin + 0.01)               # the same face twice in one photo: a reflection, a poster
    c = _add(con, "other", twin)
    people.build(con)
    grp = dict(con.execute("SELECT face, grp FROM ppl_faces").fetchall())
    assert grp[c] is not None and grp[a] != grp[b]
    assert people.tree_info(con)["refused"] == {"same photo": 1}


def test_poor_faces_are_left_out(tmp_path):
    """Sideways, lying, unsure, small, blurred or dark faces and profiles look alike to each other whoever they
    are (or whatever: a wheel, an animal): they stay out of the tree, counted by reason."""
    con = _db(tmp_path)
    _people(con, 1, 3, 0.3)
    v = np.eye(128)[0]
    _add(con, "turned", v, roll=88)
    _add(con, "upside", v, roll=178)
    _add(con, "small", v, px=15)
    poor = [("unsure", "score", 0.5), ("dark", "sharpness", 5.0), ("profile", "yaw", 0.6)]
    for h, col, val in poor:
        f = _add(con, h, v)
        con.execute("UPDATE faces SET %s = ? WHERE id = ?" % col, (val, f))
    big = _add(con, "big", v, px=40)
    con.execute("UPDATE cat_assets SET width = 6000, height = 4000 WHERE hash = 'big'")   # 40 px is 11 analysed
    info = people.build(con)
    assert info["faces"] == 3 and info["left_out"] == {"sideways": 1, "tilted": 1, "small": 2, "unsure": 1,
                                                        "blurred or dark": 1, "profile": 1}
    assert con.execute("SELECT 1 FROM ppl_faces WHERE face = ?", (big,)).fetchone() is None
    # each reason can be looked at, nearest to coming in first, with what left the face out
    small = people.left_out_faces(con, "small")
    assert small["total"] == 2 and small["threshold"] == 20 and [round(f["value"]) for f in small["items"]] == [15, 11]
    assert [round(f["value"]) for f in people.left_out_faces(con, "small", worst=True)["items"]] == [11, 15]
    assert people.left_out_faces(con, "unsure")["items"][0]["value"] == 0.5
    with pytest.raises(ValueError):
        people.left_out_faces(con, "ugly")
    # a looser threshold lets them in, and stays for the next build (a scan builds with it)
    info = people.build(con, **dict(people.settings(con), gate={"min_px": 12, "min_score": 0.4}))
    assert info["left_out"]["small"] == 1 and "unsure" not in info["left_out"] and info["faces"] == 5
    assert people.settings(con)["gate"] == dict(people.GATE, min_px=12, min_score=0.4)
    with pytest.raises(ValueError):
        people.build(con, gate={"min_size": 3})
    # faces found after the build: the tree says it is behind
    _add(con, "later", v)
    con.commit()
    assert people.tree_info(con)["new_faces"] == 1


def test_poor_faces_only_join_firm_groups(tmp_path):
    """The tree grows from the good faces; a poorer face (small, soft, unsure, dark) only joins a group of two good
    faces or more, clearly like one of them, as a leaf: two poor faces never join each other or bridge groups."""
    con = _db(tmp_path)
    e = np.eye(128)

    def poor(h, v):
        f = _add(con, h, v, px=40)
        con.execute("UPDATE faces SET sharpness = 20 WHERE id = ?", (f,))
        return f
    good = [_add(con, "p%d" % k, e[0] + 0.3 * e[10 + k]) for k in range(4)]
    leaf = poor("leaf", e[0] + 0.5 * e[20])                       # clearly P: joins as a leaf
    dark = poor("dark", 0.4 * e[0] + 0.9 * e[1])                 # 0.4 like P: too little for a poor face
    shades = poor("shades", 0.35 * e[0] + 0.9 * e[1] + 0.2 * e[2])   # like 'dark', both poor: never together
    lucky = poor("lucky", 0.3 * e[0] + 0.74 * e[10] + 0.6 * e[3])     # 0.50 like one good face, 0.29 the others
    single = _add(con, "q", e[5])
    lone = poor("q-poor", e[5] + 0.2 * e[6])                     # Q has one good face only: no group
    info = people.build(con)
    assert info["core"] == 5 and info["attached"] == 1 and info["groups"] == 1
    g = _groups(con)
    assert set(good) | {leaf} in g.values()
    assert all(con.execute("SELECT grp FROM ppl_faces WHERE face = ?", (f,)).fetchone()[0] is None
               for f in (dark, shades, single, lone, lucky))
    info = people.build(con, gate={"core_quality": 0})            # all in the core: the old behaviour
    assert info["core"] == 10 and info["groups"] >= 2


class ClipRunner:
    """CLIP in 8 dimensions: each kind of the prompts on its own axis."""
    where = "test"

    def __init__(self, vecs=None):
        self.vecs, self.seen = vecs or {}, 0

    def axis(self, prompt):
        for k, (g, n) in enumerate([(g, n) for g, cs in face_kinds.GROUPS.items() for n in cs]):
            if prompt in face_kinds.GROUPS[g][n]:
                return np.eye(8)[min(k, 5) if g == "kind" else 6 + list(face_kinds.GROUPS[g]).index(n)]

    def embed_text(self, prompts):
        return np.stack([self.axis(p) for p in prompts]).astype(np.float32)

    def embed(self, blobs):
        self.seen += len(blobs)
        return np.stack([np.eye(8)[0] + np.eye(8)[6]] * len(blobs)).astype(np.float32), [None] * len(blobs)


def _clip(con, face, vec):
    v = np.asarray(vec, np.float32)
    con.execute("INSERT OR REPLACE INTO face_clip(face, model, vec, at) VALUES (?, ?, ?, 0)",
                (face, face_kinds.MODEL, (v / np.linalg.norm(v)).astype(np.float16).tobytes()))


def test_statues_and_covered_faces(tmp_path):
    """What CLIP sees as a statue, a painting, an animal or an object stays out; a covered face (sunglasses) is
    never in the core, so it can only join a firm group, clearly like one of its faces."""
    con = _db(tmp_path)
    e, c = np.eye(128), np.eye(8)
    good = [_add(con, "p%d" % k, e[0] + 0.3 * e[10 + k]) for k in range(3)]
    statues = [_add(con, "s%d" % k, e[1] + 0.2 * e[20 + k]) for k in range(3)]   # one statue, three photos
    shades = _add(con, "shades", 0.4 * e[0] + 0.9 * e[2])                       # 0.4 like P, in sunglasses
    face_kinds._text(con, ClipRunner())
    for f in good:
        _clip(con, f, c[0] + 0.3 * c[6])
    for f in statues:
        _clip(con, f, c[1] + 0.3 * c[6])
    _clip(con, shades, c[0] + 0.4 * c[7])
    con.commit()
    k = face_kinds.scores(con)
    assert k[statues[0]]["kind"] == "statue" and k[statues[0]]["person"] < 0.5 and k[shades]["covered"] > 0.5
    info = people.build(con)
    assert info["left_out"] == {"not a person": 3} and info["core"] == 3 and info["groups"] == 1
    assert con.execute("SELECT grp FROM ppl_faces WHERE face = ?", (shades,)).fetchone()[0] is None
    seen = people.left_out_faces(con, "not a person")
    assert seen["total"] == 3 and seen["items"][0]["kind"] == "statue" and seen["threshold"] == 0.5
    assert face_kinds.counts(con)["not_person"] == {"statue": 3} and face_kinds.counts(con)["covered"] == 1
    info = people.build(con, gate={"min_person": 0, "max_covered": 1})        # CLIP ignored: the statue groups
    assert info["groups"] == 2 and info["core"] == 7


def test_clip_looks_at_each_face_once(inventory, demo):
    con = mdb.connect(demo)
    index = FaceIndex(demo, FaceRunner())
    people.scan(con, index, people.candidates(con), log=lambda m: None)
    clip = ClipRunner()
    stats = face_kinds.classify(con, clip, index)
    assert stats["done"] == 5 and clip.seen == 5 and face_kinds.pending(con) == []
    assert face_kinds.classify(con, clip, index)["done"] == 0 and clip.seen == 5      # kept: not again
    assert all(v["kind"] == "person" for v in face_kinds.scores(con).values())


def _texture(src, gain=1.0, noise=0.0, seed=0):
    """A 112 px WebP thumbnail with detail down to 'src' pixels (1/f noise, like a natural picture)."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(224)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    k[0, 0] = 1
    x = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((224, 224))) / k))
    x = np.clip((x - x.mean()) / x.std() * 40 + 120, 0, 255).astype(np.uint8)
    side = round(src * 112 / 60)
    im = Image.fromarray(x).resize((side, side), Image.LANCZOS).resize((112, 112), Image.BICUBIC)
    a = np.asarray(im, np.float32) * gain + rng.normal(0, noise, (112, 112)) if noise else np.asarray(im) * gain
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(buf, "WEBP", quality=90)
    return buf.getvalue()


def test_real_detail_of_a_face():
    """Effective width: an enlarged small face reads small, noise is not detail, a dark noisy face reads less."""
    sharp = face_detail.measure_picture(_texture(60))[0]
    small = face_detail.measure_picture(_texture(16))[0]
    tiny = face_detail.measure_picture(_texture(10))[0]
    dark = face_detail.measure_picture(_texture(60, gain=0.25, noise=6))[0]
    noisy_small = face_detail.measure_picture(_texture(16, noise=8))[0]
    assert sharp >= 32 and 12 <= small <= 24 and tiny <= 16 and dark < sharp and noisy_small <= 24
    light = face_detail.measure_picture(_texture(60, gain=0.25))[1]
    assert light < 60


def test_faces_with_little_detail(tmp_path):
    """Too little real detail: out; some, but not enough for the core: only a leaf of a firm group."""
    con = _db(tmp_path)
    e = np.eye(128)
    good = [_add(con, "p%d" % k, e[0] + 0.3 * e[10 + k]) for k in range(3)]
    blur = _add(con, "blur", e[0] + 0.3 * e[30])
    soft = _add(con, "soft", e[0] + 0.3 * e[31])
    dim = [_add(con, "d%d" % k, e[5] + 0.2 * e[40 + k]) for k in range(2)]    # another person, only soft faces
    rows = [(f, 40) for f in good] + [(blur, 10), (soft, 20)] + [(f, 20) for f in dim]
    con.executemany("INSERT INTO face_detail(face, detail, light, contrast) VALUES (?, ?, 100, 30)", rows)
    con.commit()
    info = people.build(con)
    assert info["left_out"] == {"low detail": 1} and info["core"] == 3 and info["attached"] == 1
    assert set(good) | {soft} in _groups(con).values() and info["groups"] == 1
    seen = people.left_out_faces(con, "low detail")
    assert seen["total"] == 1 and seen["items"][0]["value"] == 10 and seen["measure"] == "detail"


def test_one_pair_does_not_carry_a_face_into_a_group(tmp_path):
    """A good face like one face of a group only (one lucky pair, sunglasses) does not join it, nor what is like
    that face: two branches need two pairs across them from fx.SAME."""
    con = _db(tmp_path)
    e = np.eye(128)
    group = [_add(con, "g%d" % k, e[0] + 0.3 * e[10 + k]) for k in range(4)]
    shades = 0.3 * e[0] + 0.74 * e[10] + 0.6 * e[3]                    # 0.50 like g0, 0.29 like the others
    s = _add(con, "shades", shades)
    x = _add(con, "x", 0.41 * shades / np.linalg.norm(shades) + np.sqrt(1 - 0.41 ** 2) * e[50])   # 0.41 like it
    info = people.build(con)
    assert info["refused"]["few votes"] >= 1
    assert set(group) in _groups(con).values()
    assert con.execute("SELECT grp FROM ppl_faces WHERE face = ?", (s,)).fetchone()[0] != \
        con.execute("SELECT grp FROM ppl_faces WHERE face = ?", (group[0],)).fetchone()[0]
    assert not any(x in g and group[0] in g for g in _groups(con).values())
    assert people.build(con, gate={"core_votes": 1})["groups"] == 1                # one pair was enough before


def test_a_face_like_everyone_is_left_out(tmp_path):
    """An object or a statue near the middle of every face looks a little like many people: it would glue them
    together, so it stays out. A person's most typical face, surely like its own, is not counted."""
    con = _db(tmp_path)
    truth = _people(con, 40, 6, 0.4)
    hub = _add(con, "globe", np.eye(128)[:8].sum(0))          # 0.35 like the faces of 8 people
    info = people.build(con)
    assert info["left_out"] == {"like many faces": 1} and info["most_lookalikes"][0] > people.MAX_LOOKALIKES
    assert info["most_lookalikes"][1] <= people.MAX_LOOKALIKES
    assert con.execute("SELECT 1 FROM ppl_faces WHERE face = ?", (hub,)).fetchone() is None
    assert info["faces"] == len(truth)
    seen = people.left_out_faces(con, "like many faces")
    assert seen["total"] == 1 and seen["items"][0]["id"] == hub and seen["threshold"] == people.MAX_LOOKALIKES
    info = people.build(con, gate={"max_lookalikes": 1000})
    assert "like many faces" not in info["left_out"]


def test_a_person_seen_at_one_party_still_joins_other_years(tmp_path, monkeypatch):
    """Many faces of one day fill a face's nearest neighbours; neighbours from other days are looked for too."""
    monkeypatch.setattr(people, "K_NEAR", 3)
    monkeypatch.setattr(people, "K_OTHER", 3)
    con = _db(tmp_path)
    rng = np.random.default_rng(3)
    older = np.eye(128)[0] + 0.6 * np.eye(128)[5]                      # the same person, years later
    party = [_add(con, "party%d" % k, np.eye(128)[0] + 0.2 * rng.standard_normal(128) / 11, "2008-06-01")
             for k in range(10)]
    later = [_add(con, "later%d" % k, older + 0.2 * rng.standard_normal(128) / 11, "2012-01-01") for k in range(4)]
    people.build(con)
    grp = dict(con.execute("SELECT face, grp FROM ppl_faces").fetchall())
    assert grp[later[0]] is not None and grp[later[0]] == grp[party[0]]
    monkeypatch.setattr(people, "K_OTHER", 0)
    people.build(con)
    grp = dict(con.execute("SELECT face, grp FROM ppl_faces").fetchall())
    assert grp[later[0]] != grp[party[0]]


# ---- the scan, on the demo library ----

@pytest.fixture()
def demo(inventory, tmp_path, monkeypatch):
    monkeypatch.setattr(fx, "RETRY_SECONDS", 0.05)
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    return db


def test_scan_order_from_the_middle_of_the_range(inventory, demo):
    _, _, files = inventory
    con = mdb.connect(demo)
    dates = dict(con.execute("SELECT hash, date FROM cat_assets").fetchall())
    order = people.candidates(con)
    assert blake(files["icon"]) not in order                                   # non-personal: left out
    assert blake(files["icon"]) in people.candidates(con, everything=True)
    n_dated = sum(1 for h in order if dates[h])
    assert all(dates[h] for h in order[:n_dated]) and not any(dates[h] for h in order[n_dated:])   # undated last
    # dated photos from the middle of the range outwards: 2007-06-14 and -15 around 2007-07-02
    assert people.candidates(con, "2007", "2007") == [blake(files["zipped"]), blake(files["old"])]
    assert people.candidates(con, "2019-08-12", "2019-08-12") == [blake(files["beach"]), blake(files["dinner"])]
    assert people.candidates(con, "2020") == []


def test_scan_finds_every_face_without_filling_the_preview_cache(inventory, demo, monkeypatch):
    tree, _, files = inventory
    before = snapshot(str(tree))
    runner = FaceRunner()
    index = FaceIndex(demo, runner)
    con = mdb.connect(demo)
    todo = people.candidates(con)
    stats = people.scan(con, index, todo, log=lambda m: None)
    assert stats["done"] == len(todo) and stats["faces"] == 5 and runner.seen == len(todo)
    assert people.candidates(con) == []                                         # can stop and go on
    assert not os.path.isdir(os.path.join(mdb.cache_dir(demo), "preview"))     # previews were not kept
    ids = [r[0] for r in con.execute("SELECT id FROM faces WHERE job = 0")]
    assert all(os.path.isfile(index.thumb_path(i)) for i in ids)
    assert snapshot(str(tree)) == before                                        # the backups are only read
    info = people.build(con)
    # C twice; A only once well (its small, blurred face does not start a group with it); B alone
    assert info["faces"] == 5 and info["groups"] == 1 and info["core"] == 3
    c = people.counts(con)
    assert c["faces"] == 5 and c["scanned"] == c["photos"] - c["failed"]
    turned = todo[0]                                                            # a photo turned after the scan
    rotations.put(con, turned, 1)
    assert people.candidates(con) == [turned]                                   # is looked at again, as shown now
    people.scan(con, index, [turned], log=lambda m: None)
    assert people.candidates(con) == []
    assert con.execute("SELECT rotation FROM face_scans WHERE hash = ? AND job = 0", (turned,)).fetchone()[0] == 1


def test_scan_waits_for_restorations(inventory, demo, monkeypatch):
    monkeypatch.setattr(people, "BUSY_SECONDS", 0.01)
    runner = FaceRunner()
    con = mdb.connect(demo)
    con.execute("INSERT INTO res_jobs(hash, scale, faces, status, created) VALUES ('x', 2, 0, 'queued', 0)")
    con.commit()
    told = []

    def wait(why):
        told.append(why)
        if len(told) == 3:
            con.execute("UPDATE res_jobs SET status = 'done'")
            con.commit()
    stats = people.scan(con, FaceIndex(demo, runner), people.candidates(con)[:1], wait=wait, log=lambda m: None)
    assert told[:3] == ["a restoration goes first"] * 3 and told[3] is None and stats["done"] == 1


@pytest.fixture()
def client(demo):
    runner = FaceRunner()
    app = create_app(demo, token=TOKEN, hosts=["testserver"], restorations=Restorations(demo, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner


def _idle(c):
    for _ in range(500):
        st = c.get("/api/people").json()
        if not st["scan"]["running"] and not st["scan"]["building"]:
            return st
        time.sleep(0.02)
    raise AssertionError("the scan did not end")


def test_people_view_from_scan_to_path(inventory, client):
    _, _, files = inventory
    c, runner = client
    st = c.get("/api/people").json()
    assert st["tree"] is None and st["counts"]["faces"] == 0 and st["scan"]["available"]
    assert c.post("/api/people/scan", json={"start": "2019/08"}).status_code == 400
    r = c.post("/api/people/scan", json={"start": "2019", "end": "2019"})
    assert r.status_code == 200, r.text
    st = _idle(c)
    assert st["last_scan"] == {"start": "2019", "end": "2019", "everything": False}
    # A large and A small and blurred: a poor face never starts a group
    assert st["scan"]["last"]["done"] == 2 and st["counts"]["faces"] == 3 and st["tree"]["groups"] == 0
    c.post("/api/people/scan", json={})
    st = _idle(c)
    # the test photos are flat colours: their faces hold almost no real detail
    assert st["counts"]["faces"] == 5 and st["tree"]["new_faces"] == 0 and st["tree"]["left_out"]["low detail"] >= 4
    c.post("/api/people/tree", json={"gate": {"min_detail": 0}})
    st = _idle(c)
    assert st["groups"] == 0                                                      # and none is in the core
    c.post("/api/people/tree", json={"gate": {"core_quality": 0, "core_score": 0, "core_detail": 0}})
    st = _idle(c)
    assert st["groups"] == 2 and st["tree"]["gate"]["core_quality"] == 0

    groups = c.get("/api/people/groups", params={"min_size": 2}).json()
    assert groups["total"] == 2 and [g["size"] for g in groups["items"]] == [2, 2]
    assert c.get("/api/people/groups").json() == {"total": 0, "smaller": 2, "items": []}
    g = c.get("/api/people/groups/%d" % groups["items"][0]["id"]).json()
    assert len(g["nodes"]) == 1 and len(g["faces"]) == 2 and g["nodes"][0]["strength"] in ("sure", "probable",
                                                                                           "doubtful")
    a, b = g["nodes"][0]["a"], g["nodes"][0]["b"]
    path = c.get("/api/faces/%d/path" % a, params={"to": b}).json()
    assert [s["id"] for s in path["steps"]] == [a, b] and path["steps"][0]["sim"] == g["nodes"][0]["sim"]
    assert c.get("/api/people/groups/99").status_code == 404
    alone = c.get("/api/people/ungrouped").json()
    assert alone["total"] == 1

    thumb = c.get("/api/faces/%d/thumb" % a, params={"r": 0})
    assert thumb.status_code == 200 and Image.open(io.BytesIO(thumb.content)).size == (fx.THUMB_PX, fx.THUMB_PX)
    assert "max-age" in thumb.headers["cache-control"]

    r = c.post("/api/people/tree", json={"cohesion": 0.99})
    assert r.status_code == 200
    st = _idle(c)
    assert st["groups"] in (0, 2) and st["tree"]["cohesion"] == 0.99
    r = c.post("/api/people/tree", json={"gate": {"min_px": 8}})
    assert r.status_code == 200
    st = _idle(c)
    assert st["tree"]["gate"]["min_px"] == 8 and st["tree"]["cohesion"] == 0.99       # the rest as it was
    assert c.post("/api/people/tree", json={"gate": {"size": 8}}).status_code == 422
    assert c.get("/api/people/left-out", params={"reason": "small"}).json()["total"] == 0
    assert c.get("/api/people/left-out", params={"reason": "ugly"}).status_code == 422


def test_people_command_prints_numbers(inventory, demo, capsys):
    main(["people", "--db", demo, "--build"])
    out = capsys.readouterr().out
    assert "Tree of 0 faces" in out and "Faces: 0." in out
    main(["people", "--db", demo, "--build", "--min-score", "0.7"])
    assert "detector score >= 0.70" in capsys.readouterr().out
    main(["people", "--db", demo, "--build"])
    assert "detector score >= 0.70" in capsys.readouterr().out                     # kept until changed
    with pytest.raises(SystemExit):
        main(["people", "--db", demo, "--scan", "--from", "2019/01"])


def test_scan_stops_when_no_copy_is_reachable(inventory, demo, monkeypatch):
    monkeypatch.setattr(people, "MAX_UNREACHABLE", 2)
    index = FaceIndex(demo, FaceRunner())
    monkeypatch.setattr(index, "picture", lambda con, h, keep=True: (None, 0))
    con = mdb.connect(demo)
    with pytest.raises(OSError, match="mounted"):
        people.scan(con, index, people.candidates(con), log=lambda m: None)
    assert people.counts(con)["failed"] == 1                   # the first one is recorded; the scan stops at the second

    broken = FaceIndex(demo, FaceRunner())
    monkeypatch.setattr(broken.runner, "faces", lambda data: 1 / 0)
    stats = people.scan(con, broken, people.candidates(con)[:2], log=lambda m: None)
    assert stats["failed"] == 2 and people.counts(con)["failed"] == 1   # a runner error is not the photo's: not kept
