"""Stopping a restoration in progress, and its progress, through memento, the worker and the engine."""

import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.api.app import create_app
from memento.cli import main
from memento.engines.restorations import Restorations
from memento.restore import engine, models, tiling
from memento.restore.engine import Options
from memento.restore.worker import create_worker_app

from conftest import blake, snapshot
from test_restore import TOKEN, WORKER_TOKEN, FakeRunner, _free_port, _tiny_sr_model

pytest.importorskip("numpy")


@pytest.fixture()
def tiny_runner(tmp_path, monkeypatch):
    """A LocalRunner with a real (tiny) ONNX model, slowed down to a few ms per tile so a run can be stopped."""
    pytest.importorskip("onnxruntime")
    info = models.MODELS["general-x4v3"]
    path = tmp_path / info.file
    _tiny_sr_model(path)
    monkeypatch.setitem(models.MODELS, info.id, models.ModelInfo(**dict(info.__dict__, sha256=models.sha256_file(path))))
    real = tiling.upscale_tiled

    def slow(img, infer, scale=4, tile=128, overlap=16, on_tile=None, report=None, **kw):
        def step(done, total):
            time.sleep(0.004)
            on_tile(done, total)
        return real(img, infer, scale, tile, overlap, on_tile=step if on_tile else None, report=report, **kw)
    monkeypatch.setattr(tiling, "upscale_tiled", slow)
    return engine.LocalRunner(engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", threads=1)))


def test_progress_and_stop_in_the_engine(tiny_runner):
    png = engine.encode_png(Image.new("RGB", (300, 200), (9, 9, 9)))
    assert tiny_runner.progress() is None and tiny_runner.cancel() is False
    seen = []

    def watch():
        for _ in range(500):
            p = tiny_runner.progress()
            if p and p["stage"] == "enlarging" and p["done"] >= 5:
                seen.append(p)
                assert tiny_runner.cancel()
                return
            time.sleep(0.005)
    t = threading.Thread(target=watch)
    t.start()
    with pytest.raises(engine.Cancelled):
        tiny_runner.run(png, Options("general-x4v3", 2))
    t.join(5)
    p = seen[0]
    assert p["total"] > p["done"] >= 5 and 0 < p["percent"] < 100 and p["elapsed"] >= 0
    assert tiny_runner.progress() is None
    # the runner is usable again afterwards
    data, info = tiny_runner.run(engine.encode_png(Image.new("RGB", (40, 30))), Options("general-x4v3", 2))
    assert (info["width"], info["height"]) == (80, 60)


def test_worker_progress_cancel_and_stopped_answer():
    class Stoppable(FakeRunner):
        def progress(self):
            return {"stage": "enlarging", "done": 3, "total": 10}

        def cancel(self):
            return True

        def run(self, png, opts):
            raise engine.Cancelled("stopped")
    c = TestClient(create_worker_app(Stoppable(), WORKER_TOKEN))
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    assert c.get("/progress").status_code == 401
    assert c.get("/progress", headers=auth).json() == {"progress": {"stage": "enlarging", "done": 3, "total": 10}}
    assert c.post("/cancel", headers=auth).json() == {"stopping": True}
    png = engine.encode_png(Image.new("RGB", (10, 10)))
    assert c.post("/restore", params={"model": "general-x4v3"}, content=png, headers=auth).status_code == 409


def test_stop_a_run_on_the_worker_from_the_viewer(inventory, tiny_runner, tmp_path):
    """memento -> HTTP -> worker with a real model: the viewer sees the progress and stops the run."""
    import uvicorn

    tree, inv, files = inventory
    before = snapshot(str(tree))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_worker_app(tiny_runner, WORKER_TOKEN), host="127.0.0.1",
                                           port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        client = engine.WorkerClient("http://127.0.0.1:%d" % port, WORKER_TOKEN)
        app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, client))
        with TestClient(app) as c:
            c.cookies.set("memento_token", TOKEN)
            h = blake(files["beach"])                                          # 800 x 600: hundreds of tiles
            job = c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2}).json()
            running = None
            for _ in range(500):
                items = c.get("/api/assets/%s/restorations" % h).json()["items"]
                p = items[0].get("progress") or {}
                if items[0]["status"] == "running" and p.get("stage") == "enlarging" and p.get("done", 0) > 3:
                    running = items[0]
                    break
                time.sleep(0.01)
            assert running, items
            assert running["progress"]["total"] > running["progress"]["done"]
            r = c.post("/api/restorations/%d/stop" % job["id"])
            assert r.status_code == 200 and r.json()["progress"]["stopping"]
            for _ in range(500):
                item = c.get("/api/assets/%s/restorations" % h).json()["items"][0]
                if item["status"] != "running":
                    break
                time.sleep(0.01)
            assert item["status"] == "stopped" and item["error"] is None and item["file"] is None
            assert c.post("/api/restorations/%d/stop" % job["id"]).status_code == 409
            assert c.delete("/api/restorations/%d" % job["id"]).status_code == 200
    finally:
        server.should_exit = True
        t.join(5)
    assert snapshot(str(tree)) == before


def test_runs_wait_while_the_worker_does_not_answer(inventory, tmp_path, monkeypatch):
    """A worker that is down keeps the runs queued (with a note) instead of failing them; they start when it is back."""
    import memento.engines.restorations as res

    monkeypatch.setattr(res, "RETRY_SECONDS", 0.05)
    _, inv, files = inventory

    class Flaky(FakeRunner):
        up = False

        def ready(self):
            return None if self.up else "cannot reach the worker at http://x (refused)"
    runner = Flaky()
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        h = blake(files["old"])
        c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2})
        time.sleep(0.3)
        item = c.get("/api/assets/%s/restorations" % h).json()["items"][0]
        assert item["status"] == "queued" and "cannot reach" in item["note"] and not runner.calls
        runner.up = True
        for _ in range(200):
            item = c.get("/api/assets/%s/restorations" % h).json()["items"][0]
            if item["status"] == "done":
                break
            time.sleep(0.02)
        assert item["status"] == "done" and "note" not in item


def test_every_photos_runs_in_one_list(inventory, tmp_path, monkeypatch):
    """GET /api/restorations: the pending runs of all photos in the order they will run, then the finished ones."""
    import memento.engines.restorations as res

    monkeypatch.setattr(res, "RETRY_SECONDS", 0.05)
    _, inv, files = inventory

    class Held(FakeRunner):
        up = False

        def ready(self):
            return None if self.up else "the worker is busy elsewhere"
    runner = Held()
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        assert c.get("/api/restorations").json() == {"active": [], "recent": []}
        old, beach = blake(files["old"]), blake(files["beach"])
        first = c.post("/api/assets/%s/restorations" % old, json={"model": "general-x4v3", "scale": 2}).json()
        second = c.post("/api/assets/%s/restorations" % beach, json={"model": "general-x4v3", "scale": 2}).json()
        third = c.post("/api/assets/%s/restorations" % old, json={"model": "general-x4v3", "scale": 4}).json()
        time.sleep(0.2)
        q = c.get("/api/restorations").json()
        assert [j["id"] for j in q["active"]] == [first["id"], second["id"], third["id"]] and q["recent"] == []
        assert {j["status"] for j in q["active"]} == {"queued"} and "busy" in q["active"][0]["note"]
        assert q["active"][1]["hash"] == beach and q["active"][1]["name"] == "IMG_0001.jpg" and q["active"][1]["date"]
        assert c.delete("/api/restorations/%d" % second["id"]).status_code == 200
        runner.up = True
        for _ in range(200):
            q = c.get("/api/restorations").json()
            if not q["active"]:
                break
            time.sleep(0.02)
        assert [j["id"] for j in q["recent"]] == [third["id"], first["id"]]
        assert {j["status"] for j in q["recent"]} == {"done"}
        assert len(c.get("/api/restorations", params={"recent": 1}).json()["recent"]) == 1
