"""Photo analysis (ADR 0012, ADR 0019): embeddings, scores, weak-photo queues, marks, the worker and the CLI."""

import hashlib
import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import vision
from memento.restore import engine, models
from memento.restore.worker import create_worker_app
from memento.vision import labels, wire

from conftest import blake, snapshot

np = pytest.importorskip("numpy")
TOKEN = "test-token"
WORKER_TOKEN = "worker-token-0123456789"
DIM = 8


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class FakeClip:
    """Stands in for CLIP: a picture points along its colour (red, green, blue minus their mean); the "blurry"
    prompts point to red and the "sharp" ones to blue, every other prompt elsewhere."""

    where = "fake"

    def __init__(self):
        self.text_calls = 0
        self.pictures = 0

    def embed(self, blobs):
        out, errors = np.zeros((len(blobs), DIM), np.float32), []
        for i, data in enumerate(blobs):
            try:
                rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.float32).reshape(-1, 3).mean(0)
            except Exception as err:  # noqa: BLE001
                errors.append(str(err))
                continue
            out[i, :3] = _unit(rgb - rgb.mean())
            errors.append(None)
        self.pictures += len(blobs)
        return out, errors

    def embed_text(self, prompts):
        self.text_calls += 1
        blurry, sharp = set(labels.GROUPS["sharpness"]["blurry"]), set(labels.GROUPS["sharpness"]["sharp"])
        out = []
        for p in prompts:
            if p in blurry:
                out.append(_unit([2, -1, -1, 0, 0, 0, 0, 0]))
            elif p in sharp:
                out.append(_unit([-1, 0, 1, 0, 0, 0, 0, 0]))
            else:
                seed = int(hashlib.sha256(p.encode()).hexdigest()[:8], 16)
                v = np.zeros(DIM, np.float32)
                v[3:] = np.random.default_rng(seed).standard_normal(DIM - 3)
                out.append(_unit(v))
        return np.stack(out)

    def describe(self):
        return {"where": self.where, "provider": "cpu", "models": {}}


@pytest.fixture()
def analysed(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    runner = FakeClip()
    stats = vision.analyze(con, runner, batch=3)
    return con, db, runner, stats, files


def test_labels_are_the_studied_ones():
    """The 0.80 threshold was judged on these prompts: they must not drift without a new study."""
    assert labels.GROUPS["sharpness"]["blurry"] == ["a blurry photo", "an out-of-focus photo",
                                                    "a photo with motion blur", "a shaky, blurred snapshot"]
    assert labels.THRESHOLD == 0.80 and set(labels.FLAGS) == {"blurry", "bad_quality", "dim_indoors"}
    assert len(labels.prompts()) == len(set(labels.prompts()))
    v = labels.version()
    labels.GROUPS["sharpness"]["sharp"].append("x")
    try:
        assert labels.version() != v
    finally:
        labels.GROUPS["sharpness"]["sharp"].pop()


def test_scores_compete_within_each_group():
    rng = np.random.default_rng(0)
    text = {p: _unit(rng.standard_normal(DIM)) for p in labels.prompts()}
    img = np.stack([_unit(rng.standard_normal(DIM)) for _ in range(5)])
    s = labels.score(np, img, text)
    for g, cs in labels.GROUPS.items():
        total = sum(s["%s.%s" % (g, c)] for c in cs)
        assert np.allclose(total, 1.0, atol=1e-5)


def test_analyze_embeds_photos_once_and_scores_them(analysed, inventory):
    con, _, runner, stats, files = analysed
    photos = len(files) - 1                         # the icon is non-personal: left out by default
    assert stats["done"] == photos and stats["failed"] == 0 and stats["scored"] == photos
    rows = con.execute("SELECT COUNT(*), MIN(LENGTH(vec)) FROM main.vis_embeddings").fetchone()
    assert tuple(rows) == (photos, DIM * 2)         # float16
    assert runner.text_calls == 1
    blurry = dict(con.execute("SELECT hash, score FROM main.vis_scores WHERE label = 'sharpness.blurry'"))
    assert blurry[blake(files["dinner"])] > 0.99    # red: the fake "blurry"
    assert blurry.get(blake(files["beach"]), 0) < 0.01

    # nothing new, labels unchanged: no picture is sent again, and the scores stay
    again = vision.analyze(con, runner)
    assert again["done"] == 0 and again["scored"] is None and runner.text_calls == 1
    # the icon with --all; the prompts' vectors are kept in memento.db
    more = vision.analyze(con, runner, everything=True)
    assert more["done"] == 1 and more["scored"] == photos + 1 and runner.text_calls == 1


def test_unreadable_thumbnails_are_recorded_not_retried(analysed):
    con, _, runner, _, files = analysed
    h = blake(files["old"])
    con.execute("UPDATE main.vis_embeddings SET vec = NULL, error = 'broken' WHERE hash = ?", (h,))
    con.commit()
    assert vision.embed(con, runner)["done"] == 0
    assert vision.summary(con)["failed"] == 1
    assert vision.embed(con, runner, retry=True)["done"] == 1


def test_weak_photo_queue_and_marks(analysed):
    con, db, _, _, files = analysed
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        s = c.get("/api/summary").json()
        assert s["vision"]["analyzed"] == len(files) - 1 and s["vision"]["model"] == labels.MODEL
        n = con.execute("SELECT COUNT(*) FROM main.vis_scores WHERE label = 'sharpness.blurry' AND score >= 0.8 "
                        "AND hash <> ?", (blake(files["icon"]),)).fetchone()[0]
        assert s["inbox"]["blurry"] == n > 0
        days = c.get("/api/days", params={"only": "blurry"}).json()
        assert sum(d[1] for d in days["days"]) + days["undated"] == n

        dinner, beach = blake(files["dinner"]), blake(files["beach"])
        v = c.get("/api/assets/" + dinner).json()["vision"]
        assert v["flags"][:1] == ["blurry"] and v["suggest_deblur"] and v["scores"]["blurry"] > 0.99
        assert c.get("/api/assets/" + beach).json()["vision"]["suggest_deblur"] is False

        # the user's answer wins over the score, both ways, and can be taken back
        r = c.put("/api/assets/%s/vision/blurry" % dinner, json={"value": False}).json()["vision"]
        assert r["flags"] == [f for f in r["flags"] if f != "blurry"] and not r["suggest_deblur"]
        r = c.put("/api/assets/%s/vision/blurry" % beach, json={"value": True}).json()["vision"]
        assert "blurry" in r["flags"] and r["suggest_deblur"] and r["marks"] == {"blurry": True}
        assert c.get("/api/summary").json()["inbox"]["blurry"] == n
        c.put("/api/assets/%s/vision/blurry" % dinner, json={"value": None})
        assert c.get("/api/summary").json()["inbox"]["blurry"] == n + 1
        assert c.put("/api/assets/%s/vision/sharp" % beach, json={"value": True}).status_code == 400
        assert c.put("/api/assets/%s/vision/blurry" % ("0" * 40), json={"value": True}).status_code == 404
        c2 = vision.counts(con)
        assert c2["blurry"]["marked_yes"] == 1 and c2["blurry"]["queue"] == n + 1


def test_not_analysed_photo_has_no_vision(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    assert vision.asset_info(con, blake(files["dinner"])) is None
    assert vision.summary(con)["analyzed"] == 0


def test_wire_round_trip():
    blobs = [b"one", b"", b"three"]
    assert wire.unpack_pictures(wire.pack_pictures(blobs)) == blobs
    v = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.array_equal(wire.unpack_vectors(json.loads(json.dumps(wire.pack_vectors(v)))), v)
    with pytest.raises(ValueError):
        wire.unpack_pictures(b"not a zip")


def test_worker_embeds(inventory):
    _, _, files = inventory
    c = TestClient(create_worker_app(FakeClip(), WORKER_TOKEN))
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    r = c.post("/embed", content=wire.pack_pictures([files["dinner"], b"garbage"]), headers=auth)
    assert r.status_code == 200
    out = r.json()
    v = wire.unpack_vectors(out)
    assert v.shape == (2, DIM) and out["errors"][0] is None and out["errors"][1]
    r = c.post("/embed-text", json={"prompts": ["a blurry photo", "a sharp photo"]}, headers=auth)
    assert wire.unpack_vectors(r.json()).shape == (2, DIM)
    assert c.post("/embed-text", json={"prompts": []}, headers=auth).status_code == 400
    assert c.post("/embed", content=b"x", headers=auth).status_code == 400
    assert c.post("/embed", content=wire.pack_pictures([b"x"])).status_code == 401


# ---- the real code path: tiny ONNX models with CLIP's inputs and outputs, through the worker and the CLI ----

def _tiny_clip(folder):
    """A CLIP-shaped models folder: an image model (mean colour -> 8 numbers), a text model and a tokenizer."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    root = folder / "ViT-B-32__openai"
    (root / "visual").mkdir(parents=True)
    (root / "textual").mkdir()
    rng = np.random.default_rng(3)
    w = numpy_helper.from_array(rng.standard_normal((3, DIM)).astype(np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["image"], ["m"], axes=[2, 3], keepdims=0),
         helper.make_node("MatMul", ["m", "w"], ["embedding"])], "visual",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["N", 3, 224, 224])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", DIM])], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8                                   # readable by the older ONNX Runtime of Python 3.10
    onnx.save(m, str(root / "visual/model.onnx"))
    wt = numpy_helper.from_array(rng.standard_normal((77, DIM)).astype(np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("Cast", ["text"], ["f"], to=TensorProto.FLOAT),
         helper.make_node("MatMul", ["f", "w"], ["embedding"])], "textual",
        [helper.make_tensor_value_info("text", TensorProto.INT32, ["N", 77])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", DIM])], [wt])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(root / "textual/model.onnx"))
    words = sorted({w for p in labels.prompts() for w in p.replace(",", " ").split()})
    vocab = {"<|endoftext|>": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate(words)}}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(root / "textual/tokenizer.json"))
    checks = {}
    for i in ("clip-b32", "clip-b32-text", "clip-b32-tokenizer"):
        checks[models.MODELS[i].file] = models.sha256_file(str(folder / models.MODELS[i].file))
    (folder / "local-checksums.json").write_text(json.dumps(checks))
    return folder


def test_clip_on_onnx_runtime(tmp_path):
    folder = _tiny_clip(tmp_path / "models")
    restorer = engine.Restorer(models.ModelDir(str(folder)), engine.Backend("cpu"))
    runner = engine.LocalRunner(restorer)
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (200, 30, 30)).save(buf, "WEBP")
    vecs, errors = runner.embed([buf.getvalue(), b"broken"])
    assert vecs.shape == (2, DIM) and errors[0] is None and errors[1]
    assert abs(float(np.linalg.norm(vecs[0])) - 1) < 1e-5 and not vecs[1].any()
    t = runner.embed_text(["a blurry photo", "a sharp photo", "a blurry photo"])
    assert t.shape == (3, DIM) and np.allclose(t[0], t[2]) and not np.allclose(t[0], t[1])


def test_analyze_command_through_a_worker(inventory, tmp_path, capsys):
    import socket

    import uvicorn

    folder = _tiny_clip(tmp_path / "models")
    tree, inv, files = inventory
    before = snapshot(str(tree))
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    runner = engine.LocalRunner(engine.Restorer(models.ModelDir(str(folder)), engine.Backend("cpu")))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_worker_app(runner, WORKER_TOKEN), host="127.0.0.1", port=port,
                                           log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    token_file = tmp_path / "token"
    token_file.write_text(WORKER_TOKEN)
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        capsys.readouterr()
        main(["analyze", "--db", db, "--worker", "http://127.0.0.1:%d" % port, "--worker-token-file",
              str(token_file), "--batch", "4"])
        out = capsys.readouterr().out
    finally:
        server.should_exit = True
        t.join(5)
    assert "Analysed now: %d (0 thumbnails unreadable)" % (len(files) - 1) in out
    assert "blurry" in out and "camera shake" in out
    con = mdb.connect(db)
    per_group = con.execute("SELECT hash, SUM(score) FROM main.vis_scores WHERE label LIKE 'sharpness.%' "
                            "GROUP BY hash").fetchall()
    assert len(per_group) == len(files) - 1 and all(abs(s - 1) < 0.02 for _, s in per_group)
    assert snapshot(str(tree)) == before          # the backups are only read

    # and here, without a worker
    main(["analyze", "--db", db, "--models", str(folder), "--rescore"])
    assert "computed again for %d photos" % (len(files) - 1) in capsys.readouterr().out


def test_analyze_command_without_models(inventory, tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    with pytest.raises(SystemExit, match="memento models get clip-b32"):
        main(["analyze", "--db", db, "--models", str(tmp_path / "empty")])
