"""Near duplicates (ADR 0011): candidate search, confirmation, groups, best version, decisions and the API."""

import io
import os
import random

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from archivero import config
from archivero.db import open_db
from archivero.media_index import build_media_index
from archivero.scanner import scan

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import duplicates as dup

from conftest import blake, put, snapshot

TOKEN = "test-token"
CANON = ("Canon", "Canon EOS 5D")


# ---------------------------------------------------------------- pure functions

def test_near_pairs_matches_brute_force():
    rnd = random.Random(5)
    base = [rnd.getrandbits(64) for _ in range(40)]
    hashes = list(base)
    for h in base[:20]:  # near variants: flip a few bits
        v = h
        for _ in range(rnd.randint(0, 6)):
            v ^= 1 << rnd.randrange(64)
        hashes.append(v)
    for radius in (0, 2, 4, 6, 7, 8, 11):
        got = dup.near_pairs(hashes, radius)
        want = {(i, j): (hashes[i] ^ hashes[j]).bit_count() for i in range(len(hashes))
                for j in range(i + 1, len(hashes)) if (hashes[i] ^ hashes[j]).bit_count() <= radius}
        assert got == want


def cand(h, date=None, low=False, aspect=1.5, **kw):
    c = {"hash": h, "date": date, "low": low, "aspect": aspect, "pixels": 100, "original": False,
         "metadata": 0, "size": 10, "oldest": 0.0, "names": frozenset()}
    c.update(kw)
    return c


def test_confirmation_rules():
    assert dup.why_not(cand("a", "2006-05-01 10:00:00"), cand("b", "2006-05-01 10:00:00")) is None
    assert dup.why_not(cand("a", "2006-05-01 10:00:00"), cand("b")) is None           # stripped copy
    assert dup.why_not(cand("a", "2006-05-01 10:00:00"), cand("b", "2006-05-01 10:00:01")) == "date"  # burst
    assert dup.why_not(cand("a"), cand("b", aspect=1.0)) == "aspect"                     # a crop
    assert dup.why_not(cand("a", low=True), cand("b")) == "low_detail"                  # flat pictures
    assert dup.why_not(cand("a", "2006-05-01 10:00:00", low=True), cand("b", "2006-05-01 10:00:00")) is None
    assert dup.low_detail(0) and dup.low_detail((1 << 64) - 1) and not dup.low_detail(0x5A5A5A5A5A5A5A5A)


def test_an_undated_copy_does_not_chain_a_burst():
    cands = {"a": cand("a", "2006-05-01 10:00:00"), "b": cand("b", "2006-05-01 10:00:01"), "w": cand("w")}
    groups = dup.group(cands, [("a", "w", 1), ("b", "w", 2), ("a", "b", 1)])
    assert groups == [["a", "w"]]
    assert dup.group(cands, [("a", "w", 1)], separated={"w"}) == []


def test_best_version_order_and_reason():
    full = cand("full", pixels=8_000_000, original=True, metadata=2, size=3_000_000, oldest=100.0)
    small = cand("small", pixels=300_000, original=True, metadata=2, size=90_000, oldest=50.0)
    edited = cand("edited", pixels=8_000_000, original=False, metadata=2, size=4_000_000, oldest=200.0)
    cands = {c["hash"]: c for c in (full, small, edited)}
    assert dup.choose(cands, ["small", "full"]) == (["full", "small"], "highest resolution")
    assert dup.choose(cands, ["edited", "full", "small"]) == (
        ["full", "edited", "small"], "camera original, not re-encoded")
    assert dup.choose(cands, ["small", "full"], kept={"small"}) == (["small", "full"], dup.CHOSEN)
    twin = dict(full, hash="twin", oldest=10.0)
    assert dup.choose({"full": full, "twin": twin}, ["full", "twin"]) == (["twin", "full"], "oldest copy")
    assert dup.camera_original("Canon", "EOS", "Adobe Photoshop CS2 Windows") is False
    assert dup.camera_original("Canon", "EOS", "Firmware 1.0.3") is True
    assert dup.camera_original(None, None, None) is False


# ---------------------------------------------------------------- a real inventory

def scene(seed, w=1600, h=1200):
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    top, bottom = [rnd.randint(0, 255) for _ in range(3)], [rnd.randint(0, 255) for _ in range(3)]
    for y in range(h):
        t = y / h
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    for _ in range(14):
        x, y, r = rnd.randint(0, w), rnd.randint(0, h), rnd.randint(w // 20, w // 5)
        box = (x - r, y - r, x + r, y + r)
        fill = tuple(rnd.randint(0, 255) for _ in range(3))
        (d.ellipse if rnd.random() < 0.5 else d.rectangle)(box, fill=fill)
    return im.filter(ImageFilter.SMOOTH)


def jpeg(im, date=None, camera=None, software=None, gps=False, quality=85):
    ex = Image.Exif()
    if camera:
        ex[0x010F], ex[0x0110] = camera
    if software:
        ex[0x0131] = software
    if date:
        ex.get_ifd(0x8769)[0x9003] = date
    if gps:
        ex.get_ifd(0x8825).update({1: "N", 2: (36.0, 43.0, 12.0), 3: "W", 4: (4.0, 25.0, 12.0)})
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, exif=ex)
    return buf.getvalue()


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    base = tmp_path_factory.mktemp("dups")
    tree = base / "nas"
    shot = scene(1)
    taken = "2006:05:01 10:00:00"
    files = {
        "original": jpeg(shot, taken, CANON),
        # Reduced for the web: keeps the EXIF, and was geotagged on the way
        "reduced": jpeg(shot.resize((400, 300), Image.LANCZOS), taken, CANON, gps=True),
        # Re-saved in an editor at full size, larger file
        "edited": jpeg(shot, taken, CANON, software="Adobe Photoshop CS2 Windows", quality=97),
        # Sent by WhatsApp: smaller, recompressed, no metadata at all
        "whatsapp": jpeg(shot.resize((800, 600), Image.LANCZOS), quality=60),
        # The next frame of a burst: the same picture one second later
        "burst": jpeg(shot, "2006:05:01 10:00:01", CANON),
        # Unrelated pictures
        "other": jpeg(scene(2), "2006:05:01 12:00:00", CANON),
        "other_web": jpeg(scene(3, 640, 480)),
        # The RAW saved with the original: one shot with it (ADR 0005), never a near duplicate
        "raw": b"\x00\x00\x00\x18ftypcrx " + bytes(500) + jpeg(shot, taken, CANON) + bytes(300),
    }
    put(tree, "Fotos/2006/IMG_0001.JPG", files["original"])
    put(tree, "Fotos/2006 backup/IMG_0001.JPG", files["original"])           # an exact copy
    put(tree, "Web/fotos/IMG_0001.JPG", files["reduced"])
    put(tree, "Editadas/IMG_0001.JPG", files["edited"])
    put(tree, "Movil/WhatsApp Images/IMG-20120601-WA0001.jpg", files["whatsapp"])
    put(tree, "Fotos/2006/IMG_0002.JPG", files["burst"])
    put(tree, "Fotos/2006/IMG_0003.JPG", files["other"])
    put(tree, "Web/otra.jpg", files["other_web"])
    put(tree, "Fotos/2006/IMG_0001.CR3", files["raw"])
    inv = str(base / "inventory.db")
    cfg = config.load()
    con = open_db(inv)
    scan(con, str(tree), cfg)
    build_media_index(con, cfg)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    db = str(base / "memento.db")
    before = snapshot(tree)
    main(["init", "--from", inv, "--db", db])
    assert snapshot(tree) == before
    return tree, inv, db, {k: blake(v) for k, v in files.items()}


@pytest.fixture(scope="module")
def client(library):
    _, _, db, _ = library
    with TestClient(create_app(db, token=TOKEN, hosts=["testserver"])) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c


def test_groups_and_best_version(client, library):
    _, _, _, h = library
    s = client.get("/api/duplicates/summary").json()
    assert s["groups"] == 1 and s["assets"] == 4 and s["extra"] == 3
    assert s["exact"]["assets"] == 1 and s["exact"]["copies"] == 1
    g = client.get("/api/duplicates").json()["items"][0]
    order = [m["hash"] for m in g["members"]]
    assert order[0] == h["original"]
    assert h["raw"] not in order
    assert set(order) == {h["original"], h["edited"], h["whatsapp"], h["reduced"]}   # not the burst
    assert order.index(h["edited"]) == 1                     # same size as the original, but re-encoded
    best = g["members"][0]
    assert best["best"] and best["reason"] == "camera original, not re-encoded"
    assert best["copies"] == 2 and best["width"] == 1600
    assert g["saved"] == sum(m["size"] for m in g["members"][1:])
    # Merged metadata: GPS from the reduced copy, the rest from the kept version
    assert g["merged"]["gps"]["from"] == h["reduced"]
    assert g["merged"]["date"]["from"] is None and g["merged"]["date"]["value"].startswith("2006-05-01 10:00:00")
    assert client.get("/api/duplicates/of/" + h["burst"]).status_code == 404
    assert client.get("/api/duplicates/of/" + h["whatsapp"]).json()["id"] == g["id"]


def test_timeline_marks_and_hides_other_versions(client, library):
    _, _, _, h = library
    s = client.get("/api/summary").json()
    assert s["inbox"]["near_duplicates"] == 4 and s["other_versions"] == 3 and s["dup_groups"] == 1
    items = client.get("/api/assets", params={"from": "2006-05-01", "to": "2006-05-01"}).json()["items"]
    state = {i["hash"]: i["dup"] for i in items}
    assert state[h["original"]] == "kept" and state[h["reduced"]] == "version" and state[h["burst"]] is None
    all_days = client.get("/api/days").json()
    hidden = client.get("/api/days", params={"hide_versions": True}).json()
    total = lambda d: sum(n for _, n, _ in d["days"]) + d["undated"]  # noqa: E731
    assert total(all_days) - total(hidden) == 3
    a = client.get("/api/assets/" + h["reduced"]).json()
    assert a["duplicates"]["group"] and a["duplicates"]["best"] is False and a["duplicates"]["versions"] == 4


def test_decisions_are_kept_and_undoable(client, library):
    _, _, db, h = library
    r = client.post("/api/duplicates/%s/keep" % h["reduced"]).json()
    assert r["group"]["best"] == h["reduced"] and r["group"]["members"][0]["reason"] == dup.CHOSEN
    r = client.post("/api/duplicates/%s/separate" % h["whatsapp"]).json()
    assert r["group"] is None and r["duplicates"]["decision"] == "separate"
    assert client.get("/api/duplicates/summary").json()["assets"] == 3
    assert [x["hash"] for x in client.get("/api/duplicates/separated").json()["items"]] == [h["whatsapp"]]
    # A catalog rebuild keeps the decisions
    main(["init", "--from", library[1], "--db", db])
    g = client.get("/api/duplicates").json()["items"][0]
    assert g["best"] == h["reduced"] and h["whatsapp"] not in [m["hash"] for m in g["members"]]
    for k in ("reduced", "whatsapp"):
        assert client.delete("/api/duplicates/%s/decision" % h[k]).status_code == 200
    g = client.get("/api/duplicates").json()["items"][0]
    assert g["best"] == h["original"] and g["count"] == 4
    assert client.post("/api/duplicates/%s/keep" % h["other"]).status_code == 404   # not a candidate
    assert client.get("/api/duplicates", params={"sort": "nope"}).status_code == 400
    assert client.get("/api/duplicates", params={"sort": "distance"}).status_code == 200


def test_file_names(client, library):
    _, _, _, h = library
    assert dup.stem("/a/Fotos/IMG_0001.JPG") == "img_0001" and dup.stem("x.zip/Pictures/DSC0500.jpg") == "dsc0500"
    # The WhatsApp copy has another name, so the group does not share one
    assert client.get("/api/duplicates/summary").json()["same_name"] == 0
    assert client.get("/api/duplicates", params={"names": "same"}).json()["items"] == []
    assert len(client.get("/api/duplicates", params={"names": "different"}).json()["items"]) == 1
    client.post("/api/duplicates/%s/separate" % h["whatsapp"])
    g = client.get("/api/duplicates", params={"names": "same"}).json()["items"]
    assert len(g) == 1 and g[0]["same_name"] and g[0]["count"] == 3
    client.delete("/api/duplicates/%s/decision" % h["whatsapp"])
    assert client.get("/api/duplicates", params={"names": "nope"}).status_code == 400


def test_stale_cache_tables_are_rebuilt(tmp_path):
    import sqlite3
    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE dup_groups (id INTEGER PRIMARY KEY, best TEXT)")  # an older layout
    con.execute("CREATE TABLE dup_candidates (hash TEXT PRIMARY KEY, date TEXT, raw INTEGER, pixels INTEGER, "
                "original INTEGER, metadata INTEGER, size INTEGER, oldest REAL, names TEXT)")  # one column more
    con.commit()
    con.close()
    con = mdb._open_main(db)
    assert "same_name" in [r[1] for r in con.execute("PRAGMA table_info(dup_groups)")]
    assert "raw" not in [r[1] for r in con.execute("PRAGMA table_info(dup_candidates)")]
    con.close()


def test_stats_command(library, capsys):
    _, _, db, _ = library
    main(["duplicates", "--db", db, "--radius", "8"])
    out = capsys.readouterr().out
    assert "groups" in out and "dHash distance" in out


def test_old_memento_db_is_upgraded(tmp_path, library):
    _, inv, _, _ = library
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    mdb.set_meta(con, "schema_version", 1)
    con.commit()
    con.close()
    con = mdb.connect(db)
    assert mdb.get_meta(con, "schema_version") == str(mdb.SCHEMA_VERSION)
    con.close()
    assert os.path.isfile(db)
