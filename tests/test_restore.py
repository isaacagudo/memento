"""Restoration (ADR 0013): tiling, options, model files, the worker, and runs requested through the API."""

import io
import json
import socket
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.api.app import create_app
from memento.cli import main
from memento.engines.restorations import Restorations
from memento.restore import engine, models
from memento.restore.engine import Options, OptionsError
from memento.restore.worker import create_worker_app, read_or_create_token

from conftest import blake, snapshot

np = pytest.importorskip("numpy")
TOKEN = "test-token"
WORKER_TOKEN = "worker-token-0123456789"


class FakeRunner:
    """Enlarges with a plain resize: stands in for the models in API and worker tests."""

    where = "fake"

    def __init__(self):
        self.calls = []

    def describe(self):
        return {"where": self.where, "provider": "cpu", "models": {m: True for m in models.MODELS}}

    def run(self, png, opts):
        self.calls.append(opts)
        im = engine.decode(png)
        out = im.resize((im.width * opts.scale, im.height * opts.scale))
        buf = io.BytesIO()
        out.save(buf, "JPEG")
        return buf.getvalue(), {"seconds": 0.01, "faces": 0, "width": out.width, "height": out.height}


# ---- tiling ----

def test_tiled_upscale_matches_the_whole_picture():
    from memento.restore.tiling import upscale_tiled

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (70, 101, 3), dtype=np.uint8)
    nearest = lambda x: x.repeat(4, axis=2).repeat(4, axis=3)  # noqa: E731
    out = upscale_tiled(img, nearest, scale=4, tile=32, overlap=8)
    assert out.shape == (280, 404, 3)
    assert np.array_equal(out, img.repeat(4, axis=0).repeat(4, axis=1))


def test_tiles_where_the_model_blows_up_keep_the_picture():
    from memento.restore.tiling import GUARD_FADE, GUARD_MARGIN, _dilate, upscale_tiled

    rng = np.random.default_rng(2)
    img = rng.integers(60, 200, (64, 80, 3), dtype=np.uint8)

    def broken(x):                       # same size, but wild values in a small spot of the picture
        y = x.copy()
        if x.shape[2] > 40:
            y[:, :, 20:23, 30:34] = 9.0
            y[:, 1, 25, 36] = np.nan
        return y
    report = {}
    out = upscale_tiled(img, broken, scale=1, tile=48, overlap=8, report=report)
    assert report["guarded"] > 0 and out.dtype == np.uint8
    # nothing saturated: the input is kept where the model went wild, and everywhere else
    assert np.array_equal(out, img)
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    assert _dilate(m, 2).sum() == 25 and GUARD_MARGIN > 0 and GUARD_FADE > 0


def test_guard_fades_into_the_model_output():
    from memento.restore.tiling import GUARD_FADE, GUARD_MARGIN, guard

    size, c = 100, 50
    patch = np.full((size, size, 3), 0.5, np.float32)
    res = np.full((size, size, 3), 0.8, np.float32)
    res[c, c] = 5.0
    out, n = guard(res, patch, 1)
    assert n == 1 and np.isclose(out[c, c, 0], 0.5) and np.isclose(out[c, c + GUARD_MARGIN, 0], 0.5)
    assert 0.5 < out[c, c + GUARD_MARGIN + GUARD_FADE // 2, 0] < 0.8      # in the fade
    assert np.isclose(out[0, 0, 0], 0.8)
    same, n = guard(np.full((8, 8, 3), 0.3, np.float32), patch[:8, :8], 1)
    assert n == 0 and np.allclose(same, 0.3)


# ---- options ----

@pytest.mark.parametrize("kw, ok", [
    ({"model": "general-x4v3", "scale": 2}, True),
    ({"model": "swinir-l", "scale": 4, "faces": True}, True),
    ({"model": None, "scale": 1, "faces": True}, True),
    ({"model": None, "scale": 1}, False),            # nothing to do
    ({"model": None, "scale": 2, "faces": True}, False),
    ({"model": "general-x4v3", "scale": 3}, False),
    ({"model": "codeformer", "scale": 1}, False),    # not a super-resolution model
    ({"model": "nope", "scale": 2}, False),
    ({"model": None, "scale": 1, "deblur": "nafnet-reds"}, True),               # motion deblur alone (ADR 0018)
    ({"model": "general-x4v3", "scale": 2, "faces": True, "deblur": "nafnet-gopro"}, True),
    ({"model": None, "scale": 2, "deblur": "nafnet-reds"}, False),
    ({"model": "general-x4v3", "scale": 2, "deblur": "general-x4v3"}, False),  # not a deblur model
    ({"model": "nafnet-reds", "scale": 1}, False),                              # not a super-resolution model
    ({"model": None, "scale": 1, "deblur": "nafnet-reds", "deblur_passes": 3}, True),
    ({"model": None, "scale": 1, "deblur": "nafnet-reds", "deblur_passes": 4}, False),
    ({"model": "general-x4v3", "scale": 2, "deblur_passes": 2}, False),         # passes without deblur
])
def test_options(kw, ok):
    if ok:
        Options(**kw).validate()
    else:
        with pytest.raises(OptionsError):
            Options(**kw).validate()


def test_options_round_trip():
    for o in (Options("swinir-l", 4, True), Options(None, 1, False, deblur="nafnet-reds"),
              Options("general-x4v3", 2, True, deblur="nafnet-gopro"),
              Options(None, 1, deblur="nafnet-reds", deblur_passes=2)):
        assert Options.from_params(**o.to_params()) == o
    assert engine.describe_options(Options(None, 1, deblur="nafnet-reds")) == "nafnet-reds only"
    assert engine.describe_options(Options("general-x4v3", 2, True, deblur="nafnet-reds")) == \
        "nafnet-reds + general-x4v3 x2 + faces"
    assert engine.describe_options(Options(None, 1, deblur="nafnet-reds", deblur_passes=2)) == \
        "nafnet-reds x2 passes only"


def test_size_limits():
    engine.check_size(1600, 1200, Options("general-x4v3", 4))
    with pytest.raises(OptionsError):
        engine.check_size(4000, 3000, Options("general-x4v3", 4))
    engine.check_size(4000, 3000, Options(None, 1, True))    # faces only: large pictures are fine
    engine.check_size(4000, 3000, Options(None, 1, deblur="nafnet-reds"))
    with pytest.raises(OptionsError, match="motion deblur"):
        engine.check_size(6000, 4000, Options(None, 1, deblur="nafnet-reds"))


# ---- model files ----

def test_model_files_are_checked(tmp_path, monkeypatch):
    md = models.ModelDir(tmp_path)
    with pytest.raises(models.ModelError, match="missing"):
        md.path("general-x4v3")
    (tmp_path / models.MODELS["general-x4v3"].file).write_bytes(b"not the model")
    with pytest.raises(models.ModelError, match="SHA-256"):
        md.path("general-x4v3")
    assert md.available()["general-x4v3"] is True
    with pytest.raises(models.ModelError, match="unknown"):
        md.path("nope")
    # a file rebuilt by scripts/export_restore_models.py with other bytes is accepted through its record
    f = tmp_path / models.MODELS["general-x4v3"].file
    f.write_bytes(b"rebuilt model")
    (tmp_path / "local-checksums.json").write_text(json.dumps({f.name: models.sha256_file(str(f))}))
    assert models.ModelDir(tmp_path).path("general-x4v3") == str(f)


def _tiny_sr_model(path, tile=32, scale=4):
    """A real ONNX super-resolution model: nearest-neighbour x4 on a fixed tile (scale 1: the same picture, a
    stand-in for a motion-deblur model)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1, 1, scale, scale])
    node = helper.make_node("Resize", ["input", "", "scales"], ["output"], mode="nearest")
    graph = helper.make_graph([node], "tiny", [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                                                           [1, 3, tile, tile])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                                             [1, 3, tile * scale, tile * scale])], [scales])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_local_runner_with_a_real_onnx_model(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    info = models.MODELS["general-x4v3"]
    path = tmp_path / info.file
    _tiny_sr_model(path)
    monkeypatch.setitem(models.MODELS, info.id, models.ModelInfo(**dict(info.__dict__, sha256=models.sha256_file(path))))
    runner = engine.LocalRunner(engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", threads=1)))
    im = Image.new("RGB", (90, 50), (200, 30, 30))
    im.paste((20, 40, 220), (30, 10, 60, 40))
    for scale in (4, 2, 1):
        data, out = runner.run(engine.encode_png(im), Options("general-x4v3", scale))
        res = Image.open(io.BytesIO(data))
        assert res.format == "JPEG" and res.size == (90 * scale, 50 * scale)
        assert (out["width"], out["height"]) == res.size
        assert abs(res.getpixel((45 * scale, 25 * scale))[2] - 220) < 12     # the blue square is still there
    tiny = Image.new("RGB", (20, 12), (0, 200, 0))                          # smaller than one tile
    data, _ = runner.run(engine.encode_png(tiny), Options("general-x4v3", 4))
    assert Image.open(io.BytesIO(data)).size == (80, 48)


def _install(monkeypatch, folder, model_id, **kw):
    """Write a tiny model in place of model_id and record its checksum."""
    info = models.MODELS[model_id]
    path = folder / info.file
    _tiny_sr_model(path, **kw)
    monkeypatch.setitem(models.MODELS, model_id, models.ModelInfo(**dict(info.__dict__,
                                                                         sha256=models.sha256_file(path))))


def test_local_runner_deblurs_first_and_reuses_it(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    _install(monkeypatch, tmp_path, "nafnet-reds", tile=48, scale=1)
    _install(monkeypatch, tmp_path, "general-x4v3")
    restorer = engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", threads=1))
    runner = engine.LocalRunner(restorer)
    im = Image.new("RGB", (130, 70), (200, 30, 30))
    im.paste((20, 40, 220), (40, 10, 90, 60))
    png = engine.encode_png(im)
    data, out = runner.run(png, Options(None, 1, deblur="nafnet-reds"))
    res = Image.open(io.BytesIO(data))
    assert res.size == (130, 70) and out["options"]["deblur"] == "nafnet-reds"
    assert abs(res.getpixel((65, 35))[2] - 220) < 12

    calls = []
    real = engine.Upscaler.__call__
    monkeypatch.setattr(engine.Upscaler, "__call__", lambda self, rgb, progress=None: calls.append(self.stage) or
                        real(self, rgb, progress))
    data, _ = runner.run(png, Options("general-x4v3", 2, deblur="nafnet-reds"))
    assert Image.open(io.BytesIO(data)).size == (260, 140)
    assert calls == ["enlarging"]                          # the deblurred picture of the first run was reused
    other = im.copy()
    other.paste((0, 200, 0), (0, 0, 10, 10))
    runner.run(engine.encode_png(other), Options("general-x4v3", 2, deblur="nafnet-reds"))
    assert calls[1:] == ["removing motion blur", "enlarging"]
    # passes: each one is kept, so asking for more runs only the missing ones
    del calls[:]
    data, out = runner.run(png, Options(None, 1, deblur="nafnet-reds", deblur_passes=3))
    assert calls == ["removing motion blur (pass 2 of 3)", "removing motion blur (pass 3 of 3)"]
    assert out["options"]["deblur_passes"] == 3 and Image.open(io.BytesIO(data)).size == (130, 70)
    del calls[:]
    runner.run(png, Options(None, 1, deblur="nafnet-reds", deblur_passes=2))
    assert calls == []


def test_older_worker_without_deblur_is_refused(monkeypatch):
    class Old(FakeRunner):
        def run(self, png, opts):      # answers without the options, as workers before ADR 0018 did
            return super().run(png, opts)

    class New(FakeRunner):
        def run(self, png, opts):
            data, info = super().run(png, opts)
            return data, dict(info, options={"deblur": opts.deblur})

    for runner, ok in ((Old(), False), (New(), True)):
        app = create_worker_app(runner, WORKER_TOKEN)
        client = engine.WorkerClient("http://worker", WORKER_TOKEN)

        def request(path, data=None, params=None, timeout=None, content_type=None, app=app):
            with TestClient(app) as tc:
                r = tc.post(path, params=params, content=data, headers={
                    "Authorization": "Bearer " + WORKER_TOKEN, "Content-Type": content_type or "image/png"})
            assert r.status_code == 200, r.text
            return r.content, r.headers
        monkeypatch.setattr(client, "_request", request)
        png = engine.encode_png(Image.new("RGB", (10, 8)))
        if ok:
            client.run(png, Options(None, 1, deblur="nafnet-reds"))
            assert runner.calls[-1].deblur == "nafnet-reds"
        else:
            with pytest.raises(engine.WorkerError, match="motion deblur"):
                client.run(png, Options(None, 1, deblur="nafnet-reds"))
            client.run(png, Options("general-x4v3", 2))     # without deblur it still works


# ---- the worker ----

def test_worker_token_file(tmp_path):
    p = tmp_path / "conf" / "token"
    token, created = read_or_create_token(str(p))
    assert created and len(token) >= 16 and oct(p.stat().st_mode)[-3:] == "600"
    assert read_or_create_token(str(p)) == (token, False)


def test_worker_app():
    runner = FakeRunner()
    c = TestClient(create_worker_app(runner, WORKER_TOKEN))
    assert c.get("/health").status_code == 401
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    assert c.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/health", headers=auth).json()["where"] == "fake"
    png = engine.encode_png(Image.new("RGB", (40, 30), (1, 2, 3)))
    r = c.post("/restore", params={"model": "general-x4v3", "scale": 2, "faces": "0"}, content=png, headers=auth)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert json.loads(r.headers["x-memento-info"])["width"] == 80
    assert c.post("/restore", params={"model": "general-x4v3", "scale": 3}, content=png, headers=auth).status_code == 400
    assert c.post("/restore", params={"model": "general-x4v3"}, content=b"", headers=auth).status_code == 400


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_worker_client_over_http():
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_worker_app(FakeRunner(), WORKER_TOKEN), host="127.0.0.1",
                                           port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        url = "http://127.0.0.1:%d" % port
        client = engine.WorkerClient(url, WORKER_TOKEN)
        assert client.describe()["provider"] == "cpu"
        data, info = client.run(engine.encode_png(Image.new("RGB", (10, 8))), Options("swinir-l", 4))
        assert Image.open(io.BytesIO(data)).size == (40, 32) and info["faces"] == 0
        with pytest.raises(engine.WorkerError, match="token"):
            engine.WorkerClient(url, "wrong-token-xxxxxxxx").run(b"x", Options())
        assert "error" in engine.WorkerClient("http://127.0.0.1:%d" % _free_port(), "t").describe()
    finally:
        server.should_exit = True
        t.join(5)


# ---- runs through memento's API ----

@pytest.fixture()
def restore_client(inventory, tmp_path):
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    runner = FakeRunner()
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner, db


def _wait(c, h, n=1):
    for _ in range(200):
        items = c.get("/api/assets/%s/restorations" % h).json()["items"]
        if len(items) >= n and all(i["status"] in ("done", "failed") for i in items):
            return items
        time.sleep(0.02)
    raise AssertionError("restoration did not finish: %s" % items)


def test_restore_runs_from_the_viewer(inventory, restore_client):
    tree, _, files = inventory
    c, runner, db = restore_client
    before = snapshot(tree)
    status = c.get("/api/restore").json()
    assert status["available"] and {m["id"] for m in status["models"]} >= {"general-x4v3", "swinir-l", "codeformer"}

    h = blake(files["dinner"])
    r = c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2, "faces": True})
    assert r.status_code == 201 and r.json()["status"] == "queued"
    job = _wait(c, h)[0]
    assert job["status"] == "done", job
    assert (job["width"], job["height"]) == (1600, 1200) and job["faces"] and job["runner"] == "fake"
    img = c.get("/api/restorations/%d/image" % job["id"])
    assert img.status_code == 200 and Image.open(io.BytesIO(img.content)).size == (1600, 1200)
    dl = c.get("/api/restorations/%d/image?download=true" % job["id"])
    assert "attachment" in dl.headers["content-disposition"]
    assert runner.calls[-1] == Options("general-x4v3", 2, True)
    assert c.get("/api/restore").json()["seconds_per_megapixel"] == {}         # runs with faces are left out
    c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2})
    _wait(c, h, 2)
    assert c.get("/api/restore").json()["seconds_per_megapixel"]["general-x4v3"] == pytest.approx(0.01 / 0.48)

    # motion deblur first (ADR 0018): kept on the run, sent to the runner, timed on its own
    r = c.post("/api/assets/%s/restorations" % h, json={"model": None, "scale": 1, "deblur": "nafnet-reds"})
    assert r.status_code == 201 and r.json()["deblur"] == "nafnet-reds"
    assert _wait(c, h, 3)[-1]["status"] == "done"
    assert runner.calls[-1] == Options(None, 1, deblur="nafnet-reds")
    speeds = c.get("/api/restore").json()["seconds_per_megapixel"]
    assert speeds["nafnet-reds"] == pytest.approx(0.01 / 0.48) and "general-x4v3" in speeds
    c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2, "deblur": "nafnet-reds",
                                                     "deblur_passes": 2})
    last = _wait(c, h, 4)[-1]
    assert (last["deblur"], last["deblur_passes"]) == ("nafnet-reds", 2)
    assert runner.calls[-1] == Options("general-x4v3", 2, deblur="nafnet-reds", deblur_passes=2)
    assert c.get("/api/restore").json()["seconds_per_megapixel"]["nafnet-reds"] == pytest.approx(0.01 / 0.48)
    assert c.post("/api/assets/%s/restorations" % h, json={"model": None, "scale": 1, "deblur": "nope"}).status_code == 400

    # a picture found only inside a zip is streamed out of it
    hz = blake(files["zipped"])
    c.post("/api/assets/%s/restorations" % hz, json={"model": "swinir-l", "scale": 4})
    assert _wait(c, hz)[0]["status"] == "done"

    assert c.delete("/api/restorations/%d" % job["id"]).json() == {"deleted": job["id"]}
    assert c.get("/api/restorations/%d/image" % job["id"]).status_code == 404
    left = [i["id"] for i in c.get("/api/assets/%s/restorations" % h).json()["items"]]
    assert len(left) == 3 and job["id"] not in left
    assert snapshot(tree) == before                         # the backups were only read


def test_restore_refuses_bad_requests(inventory, restore_client):
    _, _, files = inventory
    c, _, _ = restore_client
    h = blake(files["dinner"])
    assert c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 3}).status_code == 400
    assert c.post("/api/assets/%s/restorations" % ("0" * 40), json={"model": "general-x4v3"}).status_code == 404
    assert c.post("/api/assets/not-a-hash/restorations", json={}).status_code == 400
    assert c.delete("/api/restorations/9999").status_code == 404


def test_restore_failure_is_recorded(inventory, restore_client):
    _, _, files = inventory
    c, runner, _ = restore_client

    def boom(png, opts):
        raise engine.WorkerError("cannot reach the worker")
    runner.run = boom
    h = blake(files["old"])
    c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2})
    job = _wait(c, h)[0]
    assert job["status"] == "failed" and "cannot reach" in job["error"]
    assert c.delete("/api/restorations/%d" % job["id"]).status_code == 200


def test_restore_off_without_runner(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        s = c.get("/api/restore").json()
        assert s["available"] is False and s["reason"]
        r = c.post("/api/assets/%s/restorations" % blake(files["dinner"]), json={"model": "general-x4v3"})
        assert r.status_code == 400


def test_queued_run_can_be_cancelled(inventory, restore_client):
    _, _, files = inventory
    c, runner, _ = restore_client
    release, started = threading.Event(), threading.Event()
    run = runner.run

    def slow(png, opts):
        started.set()
        release.wait(5)
        return run(png, opts)
    runner.run = slow
    h = blake(files["old"])
    first = c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2}).json()
    second = c.post("/api/assets/%s/restorations" % h, json={"model": "swinir-l", "scale": 2}).json()
    assert started.wait(5)
    assert c.delete("/api/restorations/%d" % first["id"]).status_code == 409     # running: cannot be stopped
    assert c.delete("/api/restorations/%d" % second["id"]).json() == {"deleted": second["id"]}
    release.set()
    items = _wait(c, h)
    assert [(i["id"], i["status"]) for i in items] == [(first["id"], "done")]
    assert len(runner.calls) == 1
