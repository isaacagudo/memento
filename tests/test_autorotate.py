"""Automatic rotation from faces (ADR 0021): which photos are looked at, what is turned, undo photo by photo and
run by run, the user's own turns, the queues, the API, the worker and the CLI. The originals are never changed."""

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from archivero import config
from archivero.db import open_db
from archivero.media_index import build_media_index
from archivero.scanner import scan
from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import autorotate
from memento.engines.restorations import Restorations
from memento.restore.worker import create_worker_app
from memento.vision import wire

from conftest import blake, photo, put, snapshot

TOKEN = "test-token"
WORKER_TOKEN = "worker-token-0123456789"

CLEAR = [[0.0, 0], [0.30, 2], [0.0, 0], [0.02, 1]]       # one quarter turn clockwise, clearly
UPRIGHT = [[0.25, 1], [0.0, 0], [0.0, 0], [0.0, 0]]
UNSURE = [[0.0, 0], [0.20, 1], [0.0, 0], [0.15, 1]]      # right or left: the faces disagree
NOTHING = [[0.0, 0]] * 4
UPSIDE = [[0.0, 0], [0.0, 0], [0.4, 3], [0.0, 0]]


def oriented(color, orientation=None, camera=None):
    """A photo whose colour tells the fake detector what to answer, with an EXIF orientation if given."""
    data = photo(color=color, camera=camera)
    if orientation is None:
        return data
    im = Image.open(io.BytesIO(data))
    ex = im.getexif()
    ex[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=ex)
    return buf.getvalue()


OLD_CAM = ("OLDCAM", "Digicam 1")      # never wrote an orientation: no sensor
PHONE = ("PHONECO", "Phone 9")         # wrote orientation 6 once: it has a sensor

COLORS = {                             # colour -> the fake detector's votes
    (200, 30, 30): CLEAR,
    (30, 200, 30): UPRIGHT,
    (30, 30, 200): UNSURE,
    (120, 120, 120): NOTHING,
    (200, 200, 30): UPSIDE,
    (200, 30, 200): CLEAR,
    (30, 200, 200): CLEAR,
}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    base = tmp_path_factory.mktemp("rot")
    tree = base / "photos"
    files = {
        "sideways": oriented((200, 30, 30), camera=OLD_CAM),
        "upright": oriented((30, 200, 30), camera=OLD_CAM),
        "unsure": oriented((30, 30, 200), camera=OLD_CAM),
        "landscape": oriented((120, 120, 120)),                         # no camera at all (a scan)
        "upside": oriented((200, 200, 30)),
        "phone_tagged": oriented((200, 30, 200), 6, camera=PHONE),       # its own orientation: never looked at
        "phone_plain": oriented((30, 200, 200), 1, camera=PHONE),        # a sensor camera: only with all_cameras
    }
    for name, data in files.items():
        put(tree, "%s.jpg" % name, data)
    inv = str(base / "inventory.db")
    cfg = config.load()
    con = open_db(inv)
    scan(con, str(tree), cfg)
    build_media_index(con, cfg, archives=False)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    return tree, inv, files


class FakeOrienter:
    where = "fake"

    def __init__(self):
        self.pictures = 0

    def orient(self, blobs):
        votes, errors = [], []
        for data in blobs:
            self.pictures += 1
            try:
                px = Image.open(io.BytesIO(data)).convert("RGB").resize((1, 1), Image.BILINEAR).getpixel((0, 0))
            except Exception as err:  # noqa: BLE001
                votes.append(None)
                errors.append(str(err))
                continue
            near = min(COLORS, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, px)))
            votes.append(COLORS[near])
            errors.append(None)
        return votes, errors

    def describe(self):
        return {"where": self.where}


@pytest.fixture()
def db(library, tmp_path):
    _, inv, _ = library
    path = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", path])
    return path


def _states(con):
    return dict(con.execute("SELECT hash, state FROM main.rot_auto"))


def test_decide():
    assert autorotate.decide(CLEAR) == ("turn", 1)
    assert autorotate.decide(UPRIGHT) == ("upright", 0)
    assert autorotate.decide(UNSURE) == ("check", 1)
    assert autorotate.decide(NOTHING) == ("none", 0)
    assert autorotate.decide(UPSIDE) == ("turn", 2)
    assert autorotate.decide([[0.2, 1], [0.0, 0], [0.15, 1], [0, 0]]) == ("check", 0)


def test_which_photos_are_looked_at(library, db):
    _, _, files = library
    con = mdb.connect(db)
    assert autorotate.sensor_cameras(con) == {PHONE}
    h = {k: blake(v) for k, v in files.items()}
    default = {x for x, _ in autorotate.candidates(con)}
    assert default == {h["sideways"], h["upright"], h["unsure"], h["landscape"], h["upside"]}
    every = {x for x, _ in autorotate.candidates(con, all_cameras=True)}
    assert every == default | {h["phone_plain"]}                 # a photo with its own orientation: never


def test_run_turns_clear_photos_and_keeps_files(library, db):
    tree, _, files = library
    before = snapshot(str(tree))
    con = mdb.connect(db)
    runner = FakeOrienter()
    stats = autorotate.run(con, runner, log=lambda *a: None)
    h = {k: blake(v) for k, v in files.items()}
    assert (stats["looked"], stats["turned"], stats["to_check"], stats["upright"], stats["none"]) == (5, 2, 1, 1, 1)
    turns = dict(con.execute("SELECT hash, turns FROM main.rotations"))
    assert turns == {h["sideways"]: 1, h["upside"]: 2}
    st = _states(con)
    assert st[h["sideways"]] == "applied" and st[h["unsure"]] == "check" and st[h["upright"]] == "upright"
    assert st[h["landscape"]] == "none"
    # a second run looks at nothing new; again=True looks at those with nothing decided
    assert autorotate.run(con, runner, log=lambda *a: None)["looked"] == 0
    assert autorotate.run(con, runner, again=True, log=lambda *a: None)["looked"] == 3
    assert snapshot(str(tree)) == before


def test_suggest_only_turns_nothing(library, db):
    _, _, files = library
    con = mdb.connect(db)
    stats = autorotate.run(con, FakeOrienter(), suggest_only=True, log=lambda *a: None)
    assert stats["turned"] == 0 and stats["to_check"] == 3 and stats["clear_suggested"] == 2
    assert stats["by_turns"] == {1: 1, 2: 1, 3: 0}
    assert con.execute("SELECT COUNT(*) FROM main.rotations").fetchone()[0] == 0
    h = {k: blake(v) for k, v in files.items()}
    assert autorotate.info(con, h["sideways"])["clear"] and not autorotate.info(con, h["unsure"])["clear"]


@pytest.fixture()
def client(db):
    runner = FakeOrienter()
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner


def _wait(c):
    import time
    for _ in range(200):
        s = c.get("/api/autorotate").json()
        if not s["running"]:
            return s
        time.sleep(0.02)
    raise AssertionError("the run did not end")


def test_api_run_undo_accept_and_user_turns(library, client):
    _, _, files = library
    c, _ = client
    h = {k: blake(v) for k, v in files.items()}
    r = c.post("/api/autorotate", json={})
    assert r.status_code == 200 and "runs" in r.json()
    s = _wait(c)
    assert s["last"]["turned"] == 2 and s["states"]["applied"] == 2 and s["runs"][0]["still_turned"] == 2
    inbox = c.get("/api/summary").json()["inbox"]
    assert inbox["turned_by_faces"] == 2 and inbox["check_rotation"] == 1
    a = c.get("/api/assets/%s" % h["sideways"]).json()
    assert a["rotation"] == 1 and a["autorotate"]["state"] == "applied" and a["autorotate"]["prev"] == 0

    # undo one photo: back as it was, and a later run leaves it alone
    r = c.put("/api/assets/%s/autorotate" % h["sideways"], json={"action": "undo"}).json()
    assert r["rotation"] == 0 and r["autorotate"]["state"] == "rejected"
    assert c.put("/api/assets/%s/autorotate" % h["sideways"], json={"action": "undo"}).status_code == 409
    # accept a suggestion
    r = c.put("/api/assets/%s/autorotate" % h["unsure"], json={"action": "accept"}).json()
    assert r["rotation"] == 1 and r["autorotate"]["state"] == "accepted"
    # the user's own turn wins over an automatic one
    c.put("/api/assets/%s/rotation" % h["upside"], json={"turns": 3})
    a = c.get("/api/assets/%s" % h["upside"]).json()
    assert a["rotation"] == 3 and a["autorotate"]["state"] == "user"
    inbox = c.get("/api/summary").json()["inbox"]
    assert inbox["turned_by_faces"] == 0 and inbox["check_rotation"] == 0

    c.post("/api/autorotate", json={"again": True})
    s = _wait(c)
    assert s["last"]["looked"] == 2              # upright + no face; the decided ones are left alone
    assert c.get("/api/assets/%s" % h["sideways"]).json()["rotation"] == 0
    assert c.put("/api/assets/%s/autorotate" % h["phone_plain"], json={"action": "undo"}).status_code == 404


def test_undo_a_whole_run(library, client):
    _, _, files = library
    c, _ = client
    h = {k: blake(v) for k, v in files.items()}
    c.post("/api/autorotate", json={"all_cameras": True})
    s = _wait(c)
    run = s["last"]["run"]
    assert s["last"]["turned"] == 3
    c.put("/api/assets/%s/rotation" % h["upside"], json={"turns": 1})      # changed since: kept
    assert c.post("/api/autorotate/runs/%d/undo" % run).json() == {"undone": 2}
    assert c.get("/api/assets/%s" % h["sideways"]).json()["rotation"] == 0
    assert c.get("/api/assets/%s" % h["upside"]).json()["rotation"] == 1
    assert c.get("/api/autorotate").json()["runs"][0]["undone"]
    assert c.post("/api/autorotate/runs/999/undo").status_code == 404
    # an undone run can be looked at again
    c.post("/api/autorotate", json={"again": True, "all_cameras": True})
    assert _wait(c)["last"]["turned"] == 2


def test_api_without_runner(db):
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        s = c.get("/api/autorotate").json()
        assert s["available"] is False and s["reason"]
        assert c.post("/api/autorotate", json={}).status_code == 409


def test_worker_orients(library):
    _, _, files = library
    c = TestClient(create_worker_app(FakeOrienter(), WORKER_TOKEN))
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    r = c.post("/orient", content=wire.pack_pictures([files["sideways"], b"garbage"]), headers=auth)
    assert r.status_code == 200
    out = r.json()
    assert out["votes"][0] == CLEAR and out["votes"][1] is None and out["errors"][1]
    assert c.post("/orient", content=b"x", headers=auth).status_code == 400
    assert c.post("/orient", content=wire.pack_pictures([b"x"])).status_code == 401


def test_cli_list_and_undo(library, db, capsys, monkeypatch):
    con = mdb.connect(db)
    stats = autorotate.run(con, FakeOrienter(), log=lambda *a: None)
    main(["autorotate", "--db", db, "--list"])
    out = capsys.readouterr().out
    assert "Run %d: looked at 5, turned 2 (2 still turned), to check 1" % stats["run"] in out
    main(["autorotate", "--db", db, "--undo-run", str(stats["run"])])
    assert "2 photos back" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["autorotate", "--db", db, "--undo-run", "99"])


def test_real_detector_finds_which_way_up():
    """YuNet, when its file is in MEMENTO_TEST_MODELS (not in CI): a public-domain face turned any way."""
    folder = os.environ.get("MEMENTO_TEST_MODELS")
    skimage = pytest.importorskip("skimage.data")
    pytest.importorskip("cv2")
    if not folder:
        pytest.skip("set MEMENTO_TEST_MODELS to a folder with the YuNet file")
    from memento.restore.engine import Backend, LocalRunner, Restorer
    from memento.restore.models import ModelDir

    runner = LocalRunner(Restorer(ModelDir(folder), Backend()))
    face = Image.fromarray(skimage.astronaut()).resize((320, 320))
    blobs = []
    for turned in range(4):        # the picture as stored: the face turned clockwise `turned` times
        im = face.rotate(-90 * turned, expand=True)
        buf = io.BytesIO()
        im.save(buf, "JPEG")
        blobs.append(buf.getvalue())
    votes, errors = runner.orient(blobs + [b"garbage"])
    assert errors[:4] == [None] * 4 and errors[4]
    for turned, v in enumerate(votes[:4]):
        assert autorotate.decide(v) == (("upright", 0) if turned == 0 else ("turn", (4 - turned) % 4))
