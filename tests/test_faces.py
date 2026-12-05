"""Faces and their references (ADR 0015): found on request, kept in memento.db, suggested by person and time."""

import base64
import io
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.api.app import create_app
from memento.cli import main
from memento.engines import faces as fx
from memento.engines.restorations import Restorations
from memento.restore.worker import create_worker_app

from conftest import blake, snapshot
from test_restore import TOKEN, WORKER_TOKEN, FakeRunner, _wait

# Three people: unit vectors, and noisy copies of them (a small or blurred face matches less well).
PEOPLE = np.eye(128, dtype=np.float32)[:3]


def _vec(person, noise=0.0, seed=0):
    v = PEOPLE[person] + noise * np.random.default_rng(seed).standard_normal(128).astype(np.float32) / np.sqrt(128)
    return base64.b64encode((v / np.linalg.norm(v)).astype(np.float32).tobytes()).decode()


def _face(box, person, noise, sharp=300.0, yaw=0.0, seed=0):
    x, y, w, h = box
    pts = [x + .3 * w, y + .4 * h, x + .7 * w, y + .4 * h, x + .5 * w, y + .6 * h, x + .35 * w, y + .8 * h,
           x + .65 * w, y + .8 * h]
    return {"box": list(box), "points": pts, "score": 0.9, "sharpness": sharp, "yaw": yaw, "roll": 0.0,
            "embedding": _vec(person, noise, seed)}


# Faces of each test photo, by its colour, in the photo's own frame (landscape 800 x 600).
FACES = {
    (30, 120, 200): [_face((0.10, 0.10, 0.30, 0.40), 0, 0.2, seed=1),            # beach: A, large
                     _face((0.70, 0.50, 0.05, 0.07), 1, 0.3, sharp=20, seed=2)],  # and B, small
    (150, 40, 40): [_face((0.40, 0.30, 0.04, 0.05), 0, 0.9, sharp=15, seed=3)],   # dinner: A, small and blurred
    (40, 150, 40): [_face((0.30, 0.30, 0.20, 0.25), 2, 0.2, seed=4)],             # old: C
    (200, 0, 120): [_face((0.30, 0.30, 0.25, 0.30), 2, 0.1, seed=5)],             # zipped: C
}


class FaceRunner(FakeRunner):
    """Recognizes the test photos by colour; a portrait picture is a landscape photo turned right once."""

    def __init__(self):
        super().__init__()
        self.seen = 0

    def faces(self, data):
        self.seen += 1
        im = Image.open(io.BytesIO(data)).convert("RGB")
        px = im.resize((1, 1), Image.BOX).getpixel((0, 0))
        key = min(FACES, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, px)))
        if sum((a - b) ** 2 for a, b in zip(key, px)) > 3000:
            return {"width": im.width, "height": im.height, "faces": []}
        turns = 1 if im.height > im.width else 0
        out = []
        for f in FACES[key]:
            out.append(dict(f, box=list(fx.turn_box(*f["box"], turns)), points=fx.turn_points(f["points"], turns)))
        return {"width": im.width, "height": im.height, "faces": out}


@pytest.fixture()
def client(inventory, tmp_path, monkeypatch):
    monkeypatch.setattr(fx, "RETRY_SECONDS", 0.05)
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    runner = FaceRunner()
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner


def _scan(c, h, **params):
    r = c.post("/api/assets/%s/faces/scan" % h, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _idle(c):
    for _ in range(300):
        if c.get("/api/faces/status").json()["queued"] == 0:
            return
        time.sleep(0.02)
    raise AssertionError("faces still being analysed")


# ---- geometry and scores ----

def test_turns_and_boxes():
    for t in range(4):
        assert np.allclose(fx.turn(*fx.turn(0.2, 0.7, t), (4 - t) % 4), (0.2, 0.7))
    assert fx.turn(0, 0, 1) == (1, 0) and fx.turn(1, 0, 1) == (1, 1)          # clockwise
    assert np.allclose(fx.turn_box(0.1, 0.2, 0.3, 0.4, 1), (0.4, 0.1, 0.4, 0.3))
    assert fx.iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1 and fx.iou((0, 0, .1, .1), (.5, .5, .1, .1)) == 0
    assert fx.quality(200, 500, 0) > fx.quality(60, 500, 0) > fx.quality(60, 20, 0) > fx.quality(60, 20, 0.5)
    assert 0 <= fx.quality(0, 0, 3) <= fx.quality(1000, 1e6, 0) <= 1


# ---- the photo's faces ----

def test_faces_of_a_photo_follow_its_rotation(inventory, client):
    tree, _, files = inventory
    c, runner = client
    before = snapshot(str(tree))
    h = blake(files["beach"])
    got = c.get("/api/assets/%s/faces" % h).json()
    assert got["scanned"] is False and got["faces"] == [] and got["status"]["available"]
    got = _scan(c, h)
    assert got["scanned"] and len(got["faces"]) == 2 and runner.seen == 1
    a, b = got["faces"]                                                       # left to right
    assert np.allclose(a["box"], (0.1, 0.1, 0.3, 0.4)) and a["px"] == 240 and a["quality"] > b["quality"]
    assert not a["important"] and a["refs"] == [] and not a["sideways"]
    _scan(c, h)
    assert runner.seen == 1                                                   # already known
    assert c.put("/api/faces/%d" % a["id"], json={"important": True}).json() == {"important": True}

    c.put("/api/assets/%s/rotation" % h, json={"turns": 1})
    assert c.get("/api/assets/%s/faces" % h).json()["stale"] is True
    got = _scan(c, h)
    assert runner.seen == 2 and not got["stale"]
    turned = next(f for f in got["faces"] if f["id"] == a["id"])              # the same face, decision kept
    assert turned["important"] and np.allclose(turned["box"], fx.turn_box(0.1, 0.1, 0.3, 0.4, 1))
    assert turned["px"] == 240                                                # its width as shown, in full pixels
    crop = Image.open(io.BytesIO(c.get("/api/faces/%d/crop" % a["id"]).content))
    assert crop.size == (fx.CROP_PX, fx.CROP_PX)
    assert c.get("/api/faces/%d/crop?r=1&v=1" % a["id"]).headers["cache-control"].endswith("max-age=86400")
    assert c.put("/api/faces/%d" % a["id"], json={"important": False}).json() == {"important": False}
    assert c.get("/api/faces/999999/crop").status_code == 404
    assert c.post("/api/assets/%s/faces/scan" % ("0" * 40)).status_code == 404
    assert snapshot(str(tree)) == before


# ---- references ----

def test_suggestions_by_person_and_time(inventory, client):
    tree, _, files = inventory
    c, runner = client
    before = snapshot(str(tree))
    dinner, beach, old = blake(files["dinner"]), blake(files["beach"]), blake(files["old"])
    small = _scan(c, dinner)["faces"][0]
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    assert s["suggestions"] == [] and s["window"]["photos"] >= 2 and s["window"]["unscanned"] >= 1

    assert c.post("/api/faces/%d/scan-nearby" % small["id"]).json()["queued"] >= 1
    _idle(c)
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    assert s["window"]["unscanned"] == 0
    best = s["suggestions"][0]
    assert best["hash"] == beach and best["match"] in ("likely", "possible") and best["better"]
    assert abs(best["days"]) < 1 and not best["restored"]
    assert all(i["hash"] != old for i in s["suggestions"])                    # another year: outside +-30 days
    beach_faces = _scan(c, beach)["faces"]
    other = next(f for f in beach_faces if f["id"] != best["id"])            # B: another person
    assert other["id"] not in [i["id"] for i in s["suggestions"]]

    # choose references; the face becomes important
    r = c.put("/api/faces/%d/refs" % small["id"], json={"refs": [best["id"]]})
    assert r.json() == {"refs": [best["id"]]}
    got = c.get("/api/assets/%s/faces" % dinner).json()["faces"][0]
    assert got["important"] and got["refs"] == [best["id"]]
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    assert [i["id"] for i in s["chosen"]] == [best["id"]] and s["suggestions"][0]["chosen"]

    # wrong choices
    assert c.put("/api/faces/%d/refs" % small["id"], json={"refs": [small["id"]]}).status_code == 400
    assert c.put("/api/faces/%d/refs" % beach_faces[0]["id"],
                 json={"refs": [beach_faces[1]["id"]]}).status_code == 400   # same photo: another person
    assert c.put("/api/faces/%d/refs" % small["id"], json={"refs": [999999]}).status_code == 404
    assert c.put("/api/faces/%d/refs" % small["id"], json={"refs": list(range(1, 10))}).status_code == 400

    # a reference from far away (chosen by hand in another photo) is listed even outside the window
    c_face = _scan(c, old)["faces"][0]
    c.put("/api/faces/%d/refs" % small["id"], json={"refs": [best["id"], c_face["id"]]})
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    far = next(i for i in s["chosen"] if i["id"] == c_face["id"])
    assert far["outside"] and far["match"] == "weak"
    # the same person a year apart, with a wide window
    s = c.get("/api/faces/%d/suggestions" % c_face["id"], params={"days": 3}).json()
    assert s["window"]["photos"] >= 2
    assert snapshot(str(tree)) == before


def test_restored_pictures_as_references(inventory, client):
    tree, _, files = inventory
    c, runner = client
    before = snapshot(str(tree))
    dinner, beach = blake(files["dinner"]), blake(files["beach"])
    c.post("/api/assets/%s/restorations" % beach, json={"model": "general-x4v3", "scale": 2})
    job = _wait(c, beach)[0]
    small = _scan(c, dinner)["faces"][0]
    c.post("/api/faces/%d/scan-nearby" % small["id"])
    _idle(c)
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    restored = [i for i in s["suggestions"] if i["restored"]]
    assert restored and restored[0]["job"] == job["id"] and restored[0]["hash"] == beach
    assert restored[0]["px"] == 480                                          # 0.3 of a 1600 px wide picture
    original = next(i for i in s["suggestions"] if i["hash"] == beach and not i["restored"])
    assert original["score"] > restored[0]["score"]                          # originals first, all else equal
    assert Image.open(io.BytesIO(c.get("/api/faces/%d/crop" % restored[0]["id"]).content)).size == (192, 192)
    c.put("/api/faces/%d/refs" % small["id"], json={"refs": [restored[0]["id"], original["id"]]})
    # deleting the restoration takes its faces, and their use as references, with it
    c.delete("/api/restorations/%d" % job["id"])
    assert c.get("/api/assets/%s/faces" % dinner).json()["faces"][0]["refs"] == [original["id"]]
    assert c.get("/api/faces/%d/crop" % restored[0]["id"]).status_code == 404
    assert snapshot(str(tree)) == before


def test_faces_need_a_runner(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        h = blake(files["beach"])
        assert c.get("/api/faces/status").json()["available"] is False
        assert c.get("/api/assets/%s/faces" % h).json()["scanned"] is False
        r = c.post("/api/assets/%s/faces/scan" % h)
        assert r.status_code == 503 and "not set up" in r.json()["detail"]


def test_worker_finds_faces():
    c = TestClient(create_worker_app(FaceRunner(), WORKER_TOKEN))
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), (40, 150, 40)).save(buf, "JPEG")
    assert c.post("/faces", content=buf.getvalue()).status_code == 401
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    got = c.post("/faces", content=buf.getvalue(), headers=auth).json()
    assert got["width"] == 80 and len(got["faces"]) == 1
    assert c.post("/faces", content=b"", headers=auth).status_code == 400
    assert c.post("/faces", content=b"not a picture", headers=auth).status_code == 500


def test_real_models_on_a_public_domain_face():
    """YuNet + SFace, when their files are in MEMENTO_TEST_MODELS (not in CI): the same face reduced, blurred or
    mirrored still matches; another person does not."""
    folder = os.environ.get("MEMENTO_TEST_MODELS")
    skimage = pytest.importorskip("skimage.data")
    pytest.importorskip("cv2")
    if not folder:
        pytest.skip("set MEMENTO_TEST_MODELS to a folder with the YuNet and SFace files")
    from PIL import ImageFilter

    from memento.restore.engine import Backend, Restorer
    from memento.restore.faces import unpack
    from memento.restore.models import ModelDir

    analyze = Restorer(ModelDir(folder), Backend()).analyzer()

    def enc(im):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()
    face = Image.fromarray(skimage.astronaut())
    ref = analyze(enc(face))["faces"]
    assert len(ref) == 1 and ref[0]["score"] > 0.8
    v = unpack(ref[0]["embedding"])
    for im in (face.resize((128, 128)).resize((512, 512)), face.filter(ImageFilter.GaussianBlur(3)),
               face.transpose(Image.FLIP_LEFT_RIGHT)):
        f = analyze(enc(im))["faces"]
        assert len(f) == 1 and float(unpack(f[0]["embedding"]) @ v) > fx.SAME
    other = analyze(enc(Image.fromarray(skimage.camera()).convert("RGB")))["faces"]
    assert all(float(unpack(f["embedding"]) @ v) < fx.POSSIBLE for f in other)


def test_people_are_grouped_and_a_poor_face_gets_a_best_guess(inventory, client, monkeypatch):
    """A small, blurred face matches its person only weakly: its suggestions still put that person first,
    as a 'best guess', when the person is clearly ahead of everyone else around."""
    _, _, files = inventory
    c, _ = client
    noisy = [_face((0.40, 0.30, 0.04, 0.05), 0, 6.0, sharp=5, seed=7)]
    monkeypatch.setitem(FACES, (150, 40, 40), noisy)
    dinner, beach = blake(files["dinner"]), blake(files["beach"])
    small = _scan(c, dinner)["faces"][0]
    c.post("/api/faces/%d/scan-nearby" % small["id"])
    _idle(c)
    s = c.get("/api/faces/%d/suggestions" % small["id"]).json()
    assert s["suggestions"], s
    top = s["suggestions"][0]
    assert top["hash"] == beach and top["person"] == 1 and top["match"] == "best guess"
    assert top["similarity"] < fx.POSSIBLE
    everyone = c.get("/api/faces/%d/suggestions" % small["id"], params={"weak": True}).json()["suggestions"]
    assert {i["person"] for i in everyone} == {1, 2} and everyone[-1]["match"] == "weak"


def test_grouping():
    sim = np.array([[1, .9, .1, .0], [.9, 1, .2, .1], [.1, .2, 1, .5], [.0, .1, .5, 1]])
    assert sorted(sorted(g) for g in fx._group(sim)) == [[0, 1], [2, 3]]
    assert len(fx._group(np.eye(3))) == 3
