"""Restoring faces with their references (ADR 0016): what memento sends the worker, how the worker uses it, and
the face-by-face comparison."""

import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.restore import engine
from memento.restore.engine import Options, OptionsError, References
from memento.restore.worker import create_worker_app

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import faces as fx
from memento.engines.restorations import Restorations

from conftest import blake
from test_faces import FaceRunner, _scan
from test_restore import TOKEN, WORKER_TOKEN, _wait


class RefRunner(FaceRunner):
    """Records the references each run receives."""

    def __init__(self):
        super().__init__()
        self.references = []

    def run(self, png, opts, references=None):
        self.references.append(references)
        data, info = super().run(png, opts)
        return data, dict(info, faces_with_references=len(references.faces) if references else 0)


def test_options():
    with pytest.raises(OptionsError):
        Options("general-x4v3", 2, False, True).validate()            # references restore faces
    o = Options("general-x4v3", 2, True, True)
    assert Options.from_params(**o.to_params()) == o
    assert Options.from_params(**Options("general-x4v3", 2, True).to_params()).references is False
    assert engine.describe_options(o) == "general-x4v3 x2 + faces with references"


def test_references_travel_in_one_zip():
    refs = References([{"points": [[1, 2]] * 5, "refs": ["7", "9"]}],
                      {"7": {"data": b"jpeg 7", "points": [[3, 4]] * 5},
                       "9": {"data": b"jpeg 9", "points": [[5, 6]] * 5}})
    png, back = References.unpack(refs.pack(b"the picture"))
    assert png == b"the picture" and back == refs
    for bad in (b"not a zip", References([{"points": [[1, 2]] * 5, "refs": ["8"]}], {}).pack(b"x")):
        with pytest.raises(OptionsError):
            References.unpack(bad)


def test_faces_sent_with_references_find_their_face():
    p = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], np.float32)
    found = [(p + 3, 60.0), (p + [300, 0], 60.0)]                     # the same face, a few pixels off; another
    pairs, others = engine.FaceRestorer.match([{"points": p, "entries": []}], found)
    assert np.allclose(pairs[0][0], p + 3) and others == [found[1]]
    pairs, others = engine.FaceRestorer.match([{"points": p + [0, 200], "entries": []}], found)
    assert np.allclose(pairs[0][0], p + [0, 200]) and len(others) == 2   # not found: its own points


@pytest.fixture()
def refs_client(inventory, tmp_path, monkeypatch):
    monkeypatch.setattr(fx, "RETRY_SECONDS", 0.05)
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    runner = RefRunner()
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner, db


def test_a_run_sends_the_chosen_references(inventory, refs_client):
    tree, _, files = inventory
    c, runner, db = refs_client
    dinner, beach = blake(files["dinner"]), blake(files["beach"])
    small = _scan(c, dinner)["faces"][0]
    ref = _scan(c, beach)["faces"][0]

    r = c.post("/api/assets/%s/restorations" % dinner, json={"model": "general-x4v3", "scale": 2, "faces": True,
                                                              "references": True})
    assert r.status_code == 400 and "references" in r.json()["detail"]      # none chosen yet
    assert c.post("/api/assets/%s/restorations" % dinner,
                  json={"model": "general-x4v3", "scale": 2, "references": True}).status_code == 400

    c.put("/api/faces/%d/refs" % small["id"], json={"refs": [ref["id"]]})
    r = c.post("/api/assets/%s/restorations" % dinner, json={"model": "general-x4v3", "scale": 2, "faces": True,
                                                              "references": True})
    assert r.status_code == 201 and r.json()["refs"] == {str(small["id"]): [ref["id"]]}
    job = _wait(c, dinner)[0]
    assert job["status"] == "done" and job["references"], job
    sent = runner.references[-1]
    assert runner.calls[-1] == Options("general-x4v3", 2, True, True)
    # the face's five points in the 800 x 600 picture sent; the reference cut out of the full-size beach photo
    assert len(sent.faces) == 1 and sent.faces[0]["refs"] == [str(ref["id"])]
    assert sent.faces[0]["points"][0] == pytest.approx([0.4 * 800 + 0.3 * 0.04 * 800, 0.3 * 600 + 0.4 * 0.05 * 600])
    pic = Image.open(io.BytesIO(sent.pictures[str(ref["id"])]["data"]))
    eye = sent.pictures[str(ref["id"])]["points"][0]
    assert pic.size == (600, 600) and 0 < eye[0] < pic.width and 0 < eye[1] < pic.height   # 2.5 x 240 px

    # the comparison face by face: the original (full size) and the restored picture, at the face's place
    for url in ("/api/restorations/0/faces/%d" % small["id"], "/api/restorations/%d/faces/%d" % (job["id"],
                                                                                                small["id"])):
        got = c.get(url)
        assert got.status_code == 200 and Image.open(io.BytesIO(got.content)).size == (256, 256)
    assert c.get("/api/restorations/%d/faces/%d" % (job["id"], ref["id"])).status_code == 404   # another photo

    # a reference that can no longer be read is left out; with none left the run fails and says why
    c.put("/api/faces/%d/refs" % small["id"], json={"refs": [ref["id"]]})
    con = mdb.connect(db)
    con.execute("UPDATE main.faces SET job = 999 WHERE id = ?", (ref["id"],))   # its picture is gone
    con.commit()
    con.close()
    c.post("/api/assets/%s/restorations" % dinner, json={"model": "general-x4v3", "scale": 2, "faces": True,
                                                         "references": True})
    failed = _wait(c, dinner, 2)[-1]
    assert failed["status"] == "failed" and "references" in failed["error"]


def test_worker_takes_a_picture_with_references():
    runner = RefRunner()
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    refs = References([{"points": [[1, 2]] * 5, "refs": ["1"]}], {"1": {"data": b"jpeg", "points": [[3, 4]] * 5}})
    png = engine.encode_png(Image.new("RGB", (10, 8)))
    params = {"model": "general-x4v3", "scale": 2, "faces": "1", "references": "1"}
    with TestClient(create_worker_app(runner, WORKER_TOKEN)) as c:
        r = c.post("/restore", params=params, content=refs.pack(png),
                   headers=dict(auth, **{"Content-Type": "application/zip"}))
        assert r.status_code == 200 and runner.references[-1] == refs
        assert c.post("/restore", params=params, content=png, headers=auth).status_code == 400   # PNG alone
        zipped = dict(auth, **{"Content-Type": "application/zip"})
        assert c.post("/restore", params=params, content=b"broken", headers=zipped).status_code == 400


def test_real_models_restore_a_face_with_its_references():
    """DMDNet, CodeFormer and YuNet, when their files are in MEMENTO_TEST_MODELS (not in CI): a small, blurred
    public-domain face is restored with sharp pictures of the same face as references."""
    folder = os.environ.get("MEMENTO_TEST_MODELS")
    skimage = pytest.importorskip("skimage.data")
    cv2 = pytest.importorskip("cv2")
    if not folder or not os.path.isfile(os.path.join(folder, "DMDNet_restore_512.onnx")):
        pytest.skip("set MEMENTO_TEST_MODELS to a folder with the DMDNet, CodeFormer and YuNet files")
    from PIL import ImageFilter

    from memento.restore.models import ModelDir

    face = Image.fromarray(skimage.astronaut())
    det = cv2.FaceDetectorYN.create(os.path.join(folder, "face_detection_yunet_2023mar.onnx"), "", (512, 512))

    def points(im):
        det.setInputSize(im.size)
        _, f = det.detect(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        return max(f, key=lambda r: r[2]).reshape(-1)[4:14].reshape(5, 2).tolist()

    def jpeg(im):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        return buf.getvalue()
    photo = face.filter(ImageFilter.GaussianBlur(2)).resize((128, 128))
    refs = References([{"points": (np.array(points(face)) / 4).tolist(), "refs": ["a", "b"]}],
                      {"a": {"data": jpeg(face), "points": points(face)},
                       "b": {"data": jpeg(face.transpose(Image.FLIP_LEFT_RIGHT)),
                             "points": points(face.transpose(Image.FLIP_LEFT_RIGHT))}})
    restorer = engine.Restorer(ModelDir(folder), engine.Backend("cpu"))
    out, counts = restorer(photo, Options("general-x4v3", 4, True, True), references=refs)
    assert out.size == (512, 512) and counts == {"faces": 1, "faces_with_references": 1}
