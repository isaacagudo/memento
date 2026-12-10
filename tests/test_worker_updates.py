"""The worker updates itself and changes while it runs (ADR 0023): live settings, models fetched on first use, the
provider chosen per run, updates from a branch, restarts when idle, and the supervisor that puts the previous
commit back when new code does not start."""

import hashlib
import io
import json
import signal
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.api.app import create_app
from memento.cli import main
from memento.engines.restorations import Restorations
from memento.restore import download, engine, models, update
from memento.restore.engine import Options, OptionsError
from memento.restore.tuning import SETTINGS, Tuning, clean
from memento.restore.worker import Control, create_worker_app

from conftest import blake

np = pytest.importorskip("numpy")
WORKER_TOKEN = "worker-token-0123456789"
AUTH = {"Authorization": "Bearer " + WORKER_TOKEN}
A, B, C = "a" * 40, "b" * 40, "c" * 40


# ---- live settings ----

def test_settings_file(tmp_path):
    t = Tuning(str(tmp_path / "conf" / "worker-tuning.json"))
    assert t.values() == {k: s.default for k, s in SETTINGS.items()}
    assert clean({"sr_overlap": 500, "guard_low": -0.2, "nope": 1, "guard": True}) == {"sr_overlap": 64,
                                                                                         "guard_low": -0.2}
    d = t.change({"sr_overlap": 48, "guard": 0})
    assert {s["name"]: s["value"] for s in d["settings"]}["sr_overlap"] == 48
    assert t.values()["sr_overlap"] == 48 and t.guard() is None
    t.change({"guard": None})
    assert t.guard() == {"low": -0.1, "high": 1.1, "margin": 16, "fade": 8}
    with pytest.raises(ValueError):
        t.change({"tile": 3})
    (tmp_path / "conf" / "worker-tuning.json").write_text("not json")
    assert t.values()["sr_overlap"] == 32                  # a broken file: the defaults


def test_guard_can_be_turned_off():
    from memento.restore.tiling import upscale_tiled

    img = np.full((40, 40, 3), 120, np.uint8)

    def broken(x):
        y = x.copy()
        y[:, :, 10:14, 10:14] = 5.0
        return y
    kept = upscale_tiled(img, broken, scale=1, tile=40, overlap=0)
    off = upscale_tiled(img, broken, scale=1, tile=40, overlap=0, guard_with=None)
    assert np.array_equal(kept, img) and off[12, 12, 0] == 255


# ---- models fetched the first time a run needs them ----

@pytest.fixture()
def mirror(tmp_path, monkeypatch):
    src = tmp_path / "mirror"
    src.mkdir()
    fake = {}
    for m in models.MODELS.values():
        data = ("fake %s" % m.id).encode() * 50
        (src / m.file).parent.mkdir(parents=True, exist_ok=True)
        (src / m.file).write_bytes(data)
        fake[m.id] = models.ModelInfo(**dict(m.__dict__, sha256=hashlib.sha256(data).hexdigest(), size=len(data)))
    monkeypatch.setattr(models, "MODELS", fake)
    monkeypatch.setattr(download, "MODELS", fake)
    monkeypatch.setenv("MEMENTO_MODELS_URL", src.as_uri())
    return src, tmp_path / "models"


def test_missing_and_outdated_models_are_downloaded(mirror):
    src, dest = mirror
    with pytest.raises(models.ModelError, match="missing"):
        models.ModelDir(dest).path("yunet")                  # downloads off: as before
    d = models.ModelDir(dest, download=True)
    seen = []
    p = d.path("yunet", on_bytes=lambda done, total: seen.append((done, total)))
    assert open(p, "rb").read() == (src / models.MODELS["yunet"].file).read_bytes() and seen[-1][0] == seen[-1][1]
    assert d.state()["yunet"] == "ok" and d.state()["sface"] == "missing"
    # a new release of the file (its checksum changed in the code): the old one is replaced on first use
    new = b"new yunet" * 10
    (src / models.MODELS["yunet"].file).write_bytes(new)
    models.MODELS["yunet"] = models.ModelInfo(**dict(models.MODELS["yunet"].__dict__,
                                                     sha256=hashlib.sha256(new).hexdigest()))
    assert d.state()["yunet"] == "outdated"
    assert open(d.path("yunet"), "rb").read() == new
    (src / models.MODELS["sface"].file).write_bytes(b"tampered")
    with pytest.raises(models.ModelError, match="could not be downloaded"):
        d.path("sface")


# ---- CPU or CoreML per run ----

def test_provider_per_run():
    assert Options("general-x4v3", 2, provider="cpu").to_params()["provider"] == "cpu"
    assert Options.from_params("general-x4v3", 2, provider="coreml").provider == "coreml"
    assert Options.from_params("general-x4v3", 2, provider="").provider is None
    with pytest.raises(OptionsError):
        Options("general-x4v3", 2, provider="gpu").validate()


def test_sessions_per_provider_and_reloaded_when_the_file_changes(tmp_path, monkeypatch):
    info = models.MODELS["general-x4v3"]
    path = tmp_path / info.file
    path.write_bytes(b"one")
    monkeypatch.setitem(models.MODELS, info.id, models.ModelInfo(**dict(info.__dict__,
                                                                         sha256=models.sha256_file(path))))

    class Backend(engine.Backend):
        made = []

        def session(self, p, accelerate=True, provider=None):
            self.made.append(provider)
            return object()
    r = engine.Restorer(models.ModelDir(tmp_path), Backend("coreml"))
    a = r._session("general-x4v3")
    assert r._session("general-x4v3") is a and r._session("general-x4v3", "coreml") is a
    b = r._session("general-x4v3", "cpu")
    assert b is not a and Backend.made == ["coreml", "cpu"]
    path.write_bytes(b"two")                                   # replaced on disk (same id, checksum updated)
    monkeypatch.setitem(models.MODELS, info.id, models.ModelInfo(**dict(info.__dict__,
                                                                         sha256=models.sha256_file(path))))
    assert r._session("general-x4v3", "cpu") is not b


def test_a_run_uses_the_settings_and_provider_it_asks_for(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    from test_restore import _install

    _install(monkeypatch, tmp_path, "general-x4v3")
    tuning = Tuning(str(tmp_path / "tuning.json"))
    runner = engine.LocalRunner(engine.Restorer(models.ModelDir(tmp_path), engine.Backend("cpu", 1), tuning))
    seen = []
    real = engine.Upscaler.__call__
    monkeypatch.setattr(engine.Upscaler, "__call__", lambda self, rgb, progress=None: seen.append(
        (self.overlap, self.guard_with)) or real(self, rgb, progress))
    png = engine.encode_png(Image.new("RGB", (50, 40), (10, 200, 30)))
    _, info = runner.run(png, Options("general-x4v3", 2, provider="cpu"))
    assert info["provider"] == "cpu" and info["options"]["provider"] == "cpu"
    tuning.change({"sr_overlap": 4, "guard": 0})               # applies to the next run, no restart
    runner.run(png, Options("general-x4v3", 2))
    assert seen == [(8, {"low": -0.1, "high": 1.1, "margin": 16, "fade": 8}), (4, None)]
    assert "cpu" in runner.describe()["providers"]


def test_older_worker_without_providers_is_refused(monkeypatch):
    from test_restore import FakeRunner

    client = engine.WorkerClient("http://worker", WORKER_TOKEN)
    app = create_worker_app(FakeRunner(), WORKER_TOKEN)        # echoes no options, as workers before ADR 0023
    tc = TestClient(app)

    def request(path, data=None, params=None, timeout=None, content_type=None, method=None):
        r = tc.post(path, content=data, params=params, headers=dict(AUTH, **{"Content-Type": content_type}))
        return r.content, r.headers
    monkeypatch.setattr(client, "_request", request)
    png = engine.encode_png(Image.new("RGB", (10, 8)))
    client.run(png, Options("general-x4v3", 2))
    with pytest.raises(engine.WorkerError, match="CPU or CoreML"):
        client.run(png, Options("general-x4v3", 2, provider="cpu"))


# ---- updates ----

class FakeInstaller:
    def __init__(self, heads, installed=A, fail=()):
        self.heads, self.current, self.fail = heads, installed, set(fail)
        self.installs = []
        self.python = "python"

    def resolve(self, branch):
        if branch not in self.heads:
            raise update.UpdateError("there is no branch %r" % branch)
        return self.heads[branch]

    def install(self, sha):
        self.installs.append(sha)
        if sha in self.fail:
            raise update.UpdateError("the install failed:\nboom")
        self.current = sha
        return "installed %s" % sha

    def check(self, sha):
        pass

    def commit(self):
        return self.current, None


def test_branch_names():
    for ok in ("main", "restore-tile-guard", "feature/x.y_2"):
        assert update.check_branch(ok) == ok
    for bad in ("", "-x", "a..b", "a b", "x;rm", "a" * 101, "x.lock", 7, None, "https://evil/x"):
        with pytest.raises(update.UpdateError):
            update.check_branch(bad)


def test_updater_installs_a_new_commit_and_asks_for_a_restart(tmp_path):
    inst = FakeInstaller({"main": A, "try": B})
    state = update.State(str(tmp_path / "u.json"))
    u = update.Updater(state, inst, every=0, branch="main")
    restarts = []
    u.restart = restarts.append
    u.check_now(wait=True)
    assert u.phase == "up to date" and inst.installs == [] and restarts == []
    u.check_now("try", wait=True)                               # switch branch from memento
    assert inst.installs == [B] and len(restarts) == 1 and "try" in restarts[0]
    st = state.read()
    assert st["branch"] == "try" and st["pending"] and st["previous"] == A and st["history"][0]["to"] == B
    # the new process starts and confirms it
    u2 = update.Updater(state, inst, every=0)
    assert u2.commit == B and u2.branch == "try"
    u2.started()
    assert "pending" not in state.read()
    with pytest.raises(update.UpdateError):
        u2.check_now("no such; branch")


def test_a_failed_install_keeps_the_running_commit(tmp_path):
    inst = FakeInstaller({"main": B}, fail={B})
    state = update.State(str(tmp_path / "u.json"))
    u = update.Updater(state, inst, every=0, branch="main")
    u.restart = lambda reason: pytest.fail("no restart after a failed install")
    u.check_now(wait=True)
    assert u.phase == "failed" and "boom" in u.error and inst.current == A
    assert B in state.read()["failed"]
    u._run("scheduled check")                                   # the schedule does not try the same commit again
    assert inst.installs == [B] and "failed before" in u.error


def test_not_updatable_without_a_git_install(tmp_path):
    class Editable(FakeInstaller):
        def commit(self):
            return None, "memento is installed from a folder (editable)"
    u = update.Updater(update.State(str(tmp_path / "u.json")), Editable({"main": B}), every=0)
    with pytest.raises(update.UpdateError, match="editable"):
        u.check_now()
    assert u.status()["available"] is False


# ---- the worker app: update, restart when idle, settings ----

class IdleRunner:
    where = "fake"

    def __init__(self):
        self.running = False

    def describe(self):
        return {"where": self.where, "provider": "cpu", "providers": ["cpu"], "models": {}}

    def busy(self):
        return self.running

    def run(self, png, opts):
        return b"jpeg", {"seconds": 0}


def test_worker_restarts_when_idle_after_an_update(tmp_path):
    inst = FakeInstaller({"main": A, "next": B})
    u = update.Updater(update.State(str(tmp_path / "u.json")), inst, every=0, branch="main")
    control = Control(u, Tuning(str(tmp_path / "t.json")), supervised=True)
    runner = IdleRunner()
    runner.running = True
    with TestClient(create_worker_app(runner, WORKER_TOKEN, control)) as c:
        h = c.get("/health", headers=AUTH).json()
        assert h["commit"] == A and h["branch"] == "main" and h["restarting"] is None
        assert c.post("/update", json={"branch": "bad branch"}, headers=AUTH).status_code == 409
        r = c.post("/update", json={"branch": "next"}, headers=AUTH)
        assert r.status_code == 200
        for _ in range(100):
            if control.draining:
                break
            time.sleep(0.02)
        assert "updated to bbbbbbbbbbbb" in control.draining
        png = engine.encode_png(Image.new("RGB", (8, 8)))
        r = c.post("/restore", params={"model": "general-x4v3"}, content=png, headers=AUTH)
        assert r.status_code == 503 and r.json()["restarting"]       # new runs wait meanwhile
        time.sleep(0.6)
        assert control.exit_code is None                              # a run is still going
        runner.running = False
        for _ in range(50):
            if control.exit_code:
                break
            time.sleep(0.1)
        assert control.exit_code == update.RESTART
        s = c.get("/update", headers=AUTH).json()
        assert s["branch"] == "next" and s["history"][0]["to"] == B
        assert c.put("/tuning", json={"values": {"min_face": 40}}, headers=AUTH).json()["settings"][-1]["value"] == 40
        assert c.put("/tuning", json={"values": {"x": 1}}, headers=AUTH).status_code == 400


def test_worker_without_supervisor_refuses_updates_and_restarts():
    with TestClient(create_worker_app(IdleRunner(), WORKER_TOKEN)) as c:
        assert c.get("/update", headers=AUTH).json()["available"] is False
        assert c.post("/update", json={}, headers=AUTH).status_code == 404
        assert c.post("/restart", headers=AUTH).status_code == 409
        assert c.get("/tuning", headers=AUTH).status_code == 404
        assert c.post("/update", json={}).status_code == 401


def test_client_waits_for_a_restarting_worker(monkeypatch):
    client = engine.WorkerClient("http://worker", WORKER_TOKEN)
    calls = []

    def once(path, *a, **k):
        calls.append(path)
        if len(calls) < 3:
            raise engine._Restarting("the worker is restarting")
        return json.dumps({"scores": [50.0], "errors": [None]}).encode(), {}
    monkeypatch.setattr(client, "_request_once", once)
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    assert client.quality([b"x"]) == ([50.0], [None]) and len(calls) == 3
    calls.clear()
    with pytest.raises(engine.WorkerError):                    # probes do not wait
        client._request("/health")
    assert calls == ["/health"]


# ---- the supervisor ----

class FakeChild:
    def __init__(self, code, on_wait=None):
        self.code, self.on_wait = code, on_wait

    def wait(self):
        if self.on_wait:
            self.on_wait()
        return self.code

    def poll(self):
        return self.code

    def send_signal(self, sig):
        pass

    def kill(self):
        pass


def test_supervisor_restarts_and_rolls_back(tmp_path):
    state = update.State(str(tmp_path / "u.json"))
    inst = FakeInstaller({}, installed=B)
    out = io.StringIO()
    codes = iter([update.RESTART, 1, 0])
    launched = []

    def popen(cmd, env):
        launched.append(cmd)
        code = next(codes)
        if code == 1:          # the new code dies at start, right after an update to B
            state.update(pending=True, previous=A)
        return FakeChild(code)
    assert update.supervise(["worker", "--follow", "main"], state.path, inst, popen, lambda s: None, out) == 0
    assert len(launched) == 3 and launched[0][-3:] == ["worker", "--follow", "main"]
    assert launched[0][:3] == ["python", "-m", "memento"]
    assert inst.installs == [A]                                 # the previous commit put back
    st = state.read()
    assert st["rolled_back"]["from"] == B and B in st["failed"] and "pending" not in st
    assert "putting aaaaaaaaaaaa back" in out.getvalue()


def test_supervisor_gives_up_on_a_worker_that_keeps_failing(tmp_path):
    state = update.State(str(tmp_path / "u.json"))
    launched = []

    def popen(cmd, env):
        launched.append(env[update.CHILD_ENV])
        return FakeChild(2)
    assert update.supervise(["worker"], state.path, FakeInstaller({}), popen, lambda s: None, io.StringIO()) == 2
    assert launched == ["1", "1"]
    assert update.supervise(["worker"], state.path, FakeInstaller({}),
                            lambda cmd, env: FakeChild(-signal.SIGTERM), lambda s: None, io.StringIO()) == 0


# ---- through memento: the Worker page and the provider of a run ----

def test_worker_page_and_provider_through_memento(inventory, tmp_path):
    from test_restore import FakeRunner

    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])

    class Runner(FakeRunner):
        def __init__(self):
            super().__init__()
            self.asked = []

        def describe(self):
            return dict(super().describe(), providers=["cpu", "coreml"], downloads=True,
                        models={"general-x4v3": True})

        def run(self, png, opts):
            data, info = super().run(png, opts)
            return data, dict(info, provider=opts.provider or "coreml")

        def update_status(self):
            return {"available": True, "branch": "main"}

        def update(self, branch=None):
            self.asked.append(("update", branch))
            return {"branch": branch or "main"}

        def restart(self):
            self.asked.append(("restart",))
            return {"restarting": "asked from memento"}

        def tuning(self):
            return {"settings": []}

        def set_tuning(self, values):
            self.asked.append(("tuning", values))
            return {"settings": [{"name": k, "value": v} for k, v in values.items()]}
    runner = Runner()
    app = create_app(db, token="t", hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", "t")
        st = c.get("/api/restore").json()
        cf = next(m for m in st["models"] if m["id"] == "codeformer")
        assert cf["available"] and not cf["present"]               # offered: the worker downloads it
        assert st["providers"] == ["cpu", "coreml"]
        assert c.get("/api/worker").json()["update"]["branch"] == "main"
        assert c.post("/api/worker/update", json={"branch": "try"}).json() == {"branch": "try"}
        c.post("/api/worker/restart")
        c.put("/api/worker/tuning", json={"values": {"sr_overlap": 40}})
        assert runner.asked == [("update", "try"), ("restart",), ("tuning", {"sr_overlap": 40})]

        h = blake(files["dinner"])
        r = c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2, "provider": "cpu"})
        assert r.status_code == 201 and r.json()["provider"] == "cpu"
        for _ in range(200):
            job = c.get("/api/assets/%s/restorations" % h).json()["items"][0]
            if job["status"] == "done":
                break
            time.sleep(0.02)
        assert job["runner"] == "fake (cpu)" and runner.calls[-1].provider == "cpu"
        c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2})
        for _ in range(200):
            items = c.get("/api/assets/%s/restorations" % h).json()["items"]
            if items[-1]["status"] == "done":
                break
            time.sleep(0.02)
        speeds = c.get("/api/restore").json()["seconds_per_megapixel"]
        assert set(speeds) == {"general-x4v3", "general-x4v3@cpu"}
        assert c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "provider": "gpu"}
                      ).status_code == 400

    app = create_app(db, token="t", hosts=["testserver"], restorations=Restorations(db, FakeRunner()))
    with TestClient(app) as c:
        c.cookies.set("memento_token", "t")
        assert c.get("/api/worker").json()["available"] is False
        assert c.post("/api/worker/restart").status_code == 404
