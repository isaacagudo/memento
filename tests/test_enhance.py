"""Enhancement modules (ADR 0025): a run as ordered steps, the same runs as before, and room for new modules."""

import io
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.restore import engine, enhance, models
from memento.restore.engine import Options, OptionsError
from memento.restore.enhance import Module, Param, Step, parse_steps
from memento.restore.worker import create_worker_app

from conftest import blake
from test_restore import WORKER_TOKEN, FakeRunner, _install, _wait, restore_client  # noqa: F401  (a fixture)

np = pytest.importorskip("numpy")

SAME_RUNS = [
    Options("general-x4v3", 2),
    Options("swinir-l", 4, True),
    Options("general-x4v3", 1),
    Options(None, 1, True),
    Options(None, 1, True, True),
    Options(None, 1, deblur="nafnet-reds"),
    Options(None, 1, deblur="nafnet-gopro", deblur_passes=3),
    Options("general-x4v3", 2, True, True, "nafnet-reds", 2, "coreml"),
]


class Invert(Module):
    """A stand-in for a new module (the sky, colour): a fix at the original size."""
    id, label, stage, order = "invert", "Invert", "fix", 20
    params = (Param("strength", "int", 255, "Strength", min=0, max=255),)

    def apply(self, run, rgb, step):
        run.progress.set("inverting")
        return (step.get("strength") - rgb.astype(np.int16)).clip(0, 255).astype(np.uint8)


@pytest.fixture()
def invert(monkeypatch):
    monkeypatch.setitem(enhance.MODULES, "invert", Invert())


def test_the_built_in_options_are_steps_in_chain_order():
    assert [s.id for s in Options("general-x4v3", 2, True, deblur="nafnet-reds").steps()] == \
        ["deblur", "enlarge", "faces"]
    assert Options(None, 1, True, True).steps() == [Step.of("faces", references=True)]
    assert Options(None, 1, deblur="nafnet-reds", deblur_passes=2).steps() == \
        [Step.of("deblur", model="nafnet-reds", passes=2)]
    for opts in SAME_RUNS:
        steps = parse_steps(enhance.dump_steps(opts.steps()))
        assert Options.from_steps(steps, opts.provider) == opts                     # nothing lost on the way
        assert Options.from_steps(list(reversed(steps)), opts.provider) == opts     # the order comes from stages
        assert Options.from_params(**opts.to_params()) == opts                      # the worker reads the same run
    # the parameters left out take their defaults
    assert Options.from_steps([Step.of("deblur"), Step.of("enlarge")]) == \
        Options("general-x4v3", 2, deblur="nafnet-reds")


@pytest.mark.parametrize("steps, error", [
    ([], "choose"),
    ([{"id": "sky"}], "unknown enhancement"),
    ([{"id": "deblur"}, {"id": "deblur"}], "twice"),
    ([{"id": "deblur", "params": {"model": "general-x4v3"}}], "motion-deblur"),
    ([{"id": "deblur", "params": {"passes": 4}}], "1 to 3"),
    ([{"id": "enlarge", "params": {"model": "swinir-l", "scale": 3}}], "scale"),
    ([{"id": "enlarge", "params": {"colour": True}}], "takes no colour"),
    ([{"id": "faces", "params": "yes"}], "object"),
    ("not json", "JSON"),
])
def test_wrong_steps_are_refused(steps, error):
    with pytest.raises(OptionsError, match=error):
        Options.from_steps(parse_steps(steps))


def test_the_modules_are_described_for_the_panel():
    out = enhance.describe()
    assert [m["id"] for m in out] == ["deblur", "enlarge", "faces"]
    deblur = out[0]
    assert deblur["stage"] == "fix" and deblur["version"] == 1
    assert {p["name"]: p["default"] for p in deblur["params"]} == {"model": "nafnet-reds", "passes": 1}
    assert enhance.MODULES["deblur"].suggest({"flagged": True, "why": ["blurred"]})
    assert not enhance.MODULES["deblur"].suggest({"flagged": True, "why": ["dark", "blurred"]})
    assert enhance.MODULES["enlarge"].suggest({"flagged": True}) is None


def test_a_new_module_runs_where_its_stage_says(tmp_path, monkeypatch, invert):
    pytest.importorskip("onnxruntime")
    _install(monkeypatch, tmp_path, "nafnet-reds", tile=48, scale=1)
    _install(monkeypatch, tmp_path, "general-x4v3")
    runner = engine.LocalRunner(engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", threads=1)))
    stages = []
    real = engine.Progress.set
    monkeypatch.setattr(engine.Progress, "set", lambda self, stage, done=0, total=0: (
        stages.append(stage) if not stages or stages[-1] != stage else None, real(self, stage, done, total))[1])
    im = Image.new("RGB", (60, 40), (200, 30, 30))
    opts = Options.from_steps(parse_steps([{"id": "enlarge"}, {"id": "invert"}, {"id": "deblur"}]))
    assert [s.id for s in opts.steps()] == ["deblur", "invert", "enlarge"]
    assert engine.describe_options(opts) == "nafnet-reds + invert + general-x4v3 x2"
    data, info = runner.run(engine.encode_png(im), opts)
    out = Image.open(io.BytesIO(data))
    assert out.size == (120, 80) and max(abs(a - b) for a, b in zip(out.getpixel((60, 40)), (55, 225, 225))) < 12
    order = [s for s in stages if s in ("removing motion blur", "inverting", "enlarging")]
    assert order == ["removing motion blur", "inverting", "enlarging"]
    assert [s["id"] for s in info["steps"]] == ["deblur", "invert", "enlarge"]
    # alone it needs no model and keeps the size
    data, _ = runner.run(engine.encode_png(im), Options.from_steps([Step.of("invert", strength=200)]))
    assert Image.open(io.BytesIO(data)).getpixel((5, 5))[1] == pytest.approx(170, abs=6)


def test_faces_see_the_scale_and_the_picture_before_enlarging(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    _install(monkeypatch, tmp_path, "general-x4v3")
    restorer = engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", threads=1))
    seen = {}

    class FakeFaces:
        def __init__(self, session, detector_path, min_face=24):
            seen["min_face"] = min_face

        def __call__(self, rgb, enlarged=1.0, progress=None, targets=(), reference_model=None, source=None):
            seen.update(enlarged=enlarged, source=source.shape, picture=rgb.shape)
            return rgb, 2, 0
    real_session = restorer._session
    monkeypatch.setattr(engine, "FaceRestorer", FakeFaces)
    monkeypatch.setattr(restorer, "_session", lambda m, *a: None if m == models.FACE_MODEL else real_session(m, *a))
    real_path = restorer.models.path
    monkeypatch.setattr(restorer.models, "path", lambda m, *a: "detector.onnx" if m == models.DETECTOR
                        else real_path(m, *a))
    out, counts = restorer(Image.new("RGB", (30, 20)), Options("general-x4v3", 2, True))
    assert out.size == (60, 40) and counts["faces"] == 2 and counts["faces_with_references"] == 0
    assert seen == {"min_face": 24, "enlarged": 2, "source": (20, 30, 3), "picture": (40, 60, 3)}
    out, counts = restorer(Image.new("RGB", (30, 20)), Options(None, 1, True))
    assert seen["enlarged"] == 1 and seen["source"] == (20, 30, 3)


def test_a_worker_that_does_not_know_a_module_is_refused(monkeypatch, invert):
    class Old(FakeRunner):           # a worker before ADR 0025: reads the built-in fields, reports no steps
        def run(self, png, opts):
            return super().run(png, Options(opts.model, opts.scale))

    class New(FakeRunner):
        def run(self, png, opts):
            data, info = super().run(png, opts)
            return data, dict(info, steps=[s.as_dict() for s in opts.steps()])

    png = engine.encode_png(Image.new("RGB", (10, 8)))
    opts = Options.from_steps(parse_steps([{"id": "invert"}, {"id": "enlarge", "params": {"scale": 2}}]))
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
        if ok:
            client.run(png, opts)
            assert runner.calls[-1] == opts                     # the worker rebuilt the run from its steps
        else:
            with pytest.raises(engine.WorkerError, match="does not know invert"):
                client.run(png, opts)
            client.run(png, Options("general-x4v3", 2))         # the built-in modules still work there


def test_runs_keep_their_steps(inventory, restore_client):  # noqa: F811  (the fixture imported above)
    _, _, files = inventory
    c, runner, db = restore_client
    status = c.get("/api/restore").json()
    assert [m["id"] for m in status["enhancements"]] == ["deblur", "enlarge", "faces"]
    h = blake(files["dinner"])
    r = c.post("/api/assets/%s/restorations" % h, json={"steps": [
        {"id": "enlarge", "params": {"model": "general-x4v3", "scale": 2}}, {"id": "deblur"}]})
    assert r.status_code == 201, r.text
    job = r.json()
    assert (job["model"], job["scale"], job["deblur"]) == ("general-x4v3", 2, "nafnet-reds")
    assert [s["id"] for s in job["steps"]] == ["deblur", "enlarge"] and job["steps"][0]["v"] == 1
    assert _wait(c, h)[0]["status"] == "done"
    assert runner.calls[-1] == Options("general-x4v3", 2, deblur="nafnet-reds")
    # the same run spelled with the fields is the same run, with the same steps
    r = c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2, "deblur": "nafnet-reds"})
    assert r.json()["steps"] == job["steps"]
    _wait(c, h, 2)
    assert runner.calls[-1] == runner.calls[-2]
    bad = c.post("/api/assets/%s/restorations" % h, json={"steps": [{"id": "sky"}]})
    assert bad.status_code == 400 and "unknown enhancement" in bad.json()["detail"]
    # a run made before the steps existed shows them from its columns
    con = sqlite3.connect(db)
    con.execute("UPDATE res_jobs SET steps = NULL WHERE id = ?", (job["id"],))
    con.commit()
    con.close()
    items = c.get("/api/assets/%s/restorations" % h).json()["items"]
    assert items[0]["steps"] == job["steps"]
    assert json.loads(json.dumps(items[0]["steps"]))[1]["params"] == {"model": "general-x4v3", "scale": 2}
