"""``memento worker``: the restoration and photo-analysis models served over HTTP for memento on another machine
(ADR 0013, ADR 0012).

Typical use: memento runs in a Linux VM next to the backups, and the worker runs on the Mac that hosts it, where
CoreML is much faster. The worker keeps nothing: it receives one decoded picture, returns the result and forgets
both. Every request needs the token (``Authorization: Bearer …``).

Started with ``--follow BRANCH`` it updates itself (ADR 0023): a supervisor process keeps it running, /update
installs the branch's latest commit and the worker restarts with it once no run is in progress; /tuning changes
settings that apply to the next run without a restart.
"""

import json
import logging
import os
import secrets
import stat
import threading
import time
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .. import __version__
from .engine import Cancelled, Options, OptionsError, References

MAX_BODY = 64 * 1024 * 1024
# Requests that go on while the worker drains for a restart: they hold no model run.
ALWAYS = ("/health", "/progress", "/cancel", "/update", "/restart", "/tuning")
log = logging.getLogger("memento.worker")


class Control:
    """The worker's life: updates (restore/update.py), live settings (restore/tuning.py) and restarts.

    supervised: a supervisor process starts the worker again when it quits with update.RESTART; without one a
    restart is refused. The worker app sets 'server' (uvicorn) so a restart can stop it."""

    def __init__(self, updater=None, tuning=None, supervised=False):
        self.updater, self.tuning, self.supervised = updater, tuning, supervised
        self.server = None
        self.draining = None        # why the worker is restarting; new runs get 503 meanwhile
        self.exit_code = None
        self.in_flight = 0
        self._lock = threading.Lock()
        if updater is not None:
            updater.restart = self.restart

    def enter(self):
        with self._lock:
            if self.draining:
                return False
            self.in_flight += 1
            return True

    def leave(self):
        with self._lock:
            self.in_flight -= 1

    def restart(self, reason):
        """Quit for the supervisor once nothing runs; new runs wait (503) meanwhile."""
        if not self.supervised:
            raise RuntimeError("this worker has no supervisor: start it with --follow BRANCH to restart it from memento")
        with self._lock:
            if self.draining:
                return
            self.draining = reason
        log.info("restart: %s; waiting for the runs in progress", reason)

        def wait():
            while self.in_flight > 0 or not self._idle():
                time.sleep(0.5)
            from .update import RESTART
            self.exit_code = RESTART
            log.info("restart: %s", reason)
            if self.server is not None:
                self.server.should_exit = True
        threading.Thread(target=wait, name="memento-restart", daemon=True).start()

    _idle = staticmethod(lambda: True)


def create_worker_app(runner, token, control=None):
    """The worker's HTTP app around a runner (LocalRunner in production, a fake one in tests). control: updates,
    live settings and restarts (ADR 0023); None: none of them."""
    control = control or Control()
    busy = getattr(runner, "busy", None)
    if busy:
        control._idle = lambda: not busy()

    @asynccontextmanager
    async def lifespan(app):
        if control.updater is not None:
            control.updater.started()
            control.updater.start()
        yield
        if control.updater is not None:
            control.updater.stop()

    app = FastAPI(title="memento worker", version=__version__, docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.control = control

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        given = request.headers.get("authorization", "")
        if not (given.startswith("Bearer ") and secrets.compare_digest(given[7:], token)):
            return JSONResponse({"detail": "missing or wrong worker token"}, status_code=401)
        if request.url.path in ALWAYS:
            return await call_next(request)
        if not control.enter():
            return JSONResponse({"detail": "the worker is restarting (%s)" % control.draining, "restarting": True},
                                status_code=503, headers={"Retry-After": "5"})
        try:
            return await call_next(request)
        finally:
            control.leave()

    @app.get("/health")
    def health():
        out = runner.describe()
        out["version"] = __version__
        out["restarting"] = control.draining
        out["supervised"] = control.supervised
        if control.updater is not None:
            u = control.updater
            out["commit"], out["branch"], out["update"] = u.commit, u.branch, u.phase
        return out

    @app.get("/update")
    def update_status():
        """The branch followed, the commit running, the last check and the update in progress (ADR 0023)."""
        if control.updater is None:
            return {"available": False, "reason": "start the worker with --follow BRANCH for updates",
                    "restarting": control.draining}
        return dict(control.updater.status(), restarting=control.draining)

    @app.post("/update")
    def update_now(branch: str = Body(None, embed=True)):
        """Look at the branch now (switching to 'branch' when given; only branch names of the configured
        repository) and install its latest commit if it moved; the worker restarts with it when idle."""
        from .update import UpdateError

        if control.updater is None:
            raise HTTPException(404, "start the worker with --follow BRANCH for updates")
        try:
            return dict(control.updater.check_now(branch), restarting=control.draining)
        except UpdateError as err:
            raise HTTPException(409, str(err))

    @app.post("/restart")
    def restart():
        """Start the worker again once no run is in progress (new code installed by hand, memory freed)."""
        try:
            control.restart("asked from memento")
        except RuntimeError as err:
            raise HTTPException(409, str(err))
        return {"restarting": control.draining}

    @app.get("/tuning")
    def tuning():
        """Settings read at the start of every run: tile overlaps, the tile guard, the smallest face."""
        if control.tuning is None:
            raise HTTPException(404, "this worker has no live settings")
        return control.tuning.describe()

    @app.put("/tuning")
    def tuning_change(values: dict = Body(..., embed=True)):
        """Change settings (null: back to the default); they apply to the next run."""
        if control.tuning is None:
            raise HTTPException(404, "this worker has no live settings")
        try:
            out = control.tuning.change(values)
        except ValueError as err:
            raise HTTPException(400, str(err))
        log.info("settings changed: %s", ", ".join("%s=%s" % kv for kv in values.items()))
        return out

    @app.get("/progress")
    def progress():
        """The run in progress: stage, steps done and in all, seconds, estimated seconds left; null when idle."""
        return {"progress": runner.progress()}

    @app.post("/cancel")
    def cancel():
        """Stop the run in progress at the next tile or face (a model still loading finishes loading first)."""
        return {"stopping": runner.cancel()}

    @app.post("/faces")
    async def faces(request: Request):
        """Where the faces of one picture are, and an identity vector for each (ADR 0015). Kept nowhere."""
        body = await request.body()
        if not body or len(body) > MAX_BODY:
            raise HTTPException(400 if not body else 413, "send one picture as the request body")
        try:
            from starlette.concurrency import run_in_threadpool
            return await run_in_threadpool(runner.faces, body)
        except Exception as err:  # noqa: BLE001  a missing model or an unreadable picture, reported to memento
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))

    @app.post("/orient")
    async def orient(request: Request):
        """Which way up each picture of a zip goes, from its faces (ADR 0021). Kept nowhere."""
        from ..vision.wire import unpack_pictures

        body = await request.body()
        if not body or len(body) > MAX_BODY:
            raise HTTPException(400 if not body else 413, "send the pictures as one zip")
        try:
            blobs = unpack_pictures(body)
        except ValueError as err:
            raise HTTPException(400, str(err))
        try:
            from starlette.concurrency import run_in_threadpool
            votes, errors = await run_in_threadpool(runner.orient, blobs)
        except Exception as err:  # noqa: BLE001  a missing model, reported to memento
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return {"votes": votes, "errors": errors}

    def default_model():
        from ..vision import labels
        return labels.MODEL

    def encoder_name(model):
        from ..vision import labels, siglip
        if model in ("", labels.MODEL, siglip.MODEL):
            return model or labels.MODEL
        raise HTTPException(400, "unknown embedding model %r" % model)

    @app.post("/embed")
    async def embed(request: Request, model: str = ""):
        """Embeddings of a zip of pictures: CLIP for photo analysis (ADR 0012, the default) or SigLIP 2 for scene
        search (ADR 0024, model=SigLIP2-B16-224). Kept nowhere."""
        from ..vision.wire import pack_vectors, unpack_pictures

        body = await request.body()
        if not body or len(body) > MAX_BODY:
            raise HTTPException(400 if not body else 413, "send the pictures as one zip")
        try:
            blobs = unpack_pictures(body)
        except ValueError as err:
            raise HTTPException(400, str(err))
        try:
            from starlette.concurrency import run_in_threadpool
            name = encoder_name(model)
            args = (blobs,) if name == default_model() else (blobs, name)
            vecs, errors = await run_in_threadpool(runner.embed, *args)
        except HTTPException:
            raise
        except Exception as err:  # noqa: BLE001  a missing model, reported to memento
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return pack_vectors(vecs, errors=errors, model=name)

    @app.post("/quality")
    async def quality(request: Request):
        """MUSIQ scores of a zip of previews (weak photos, ADR 0022). Kept nowhere."""
        from ..vision.wire import unpack_pictures

        body = await request.body()
        if not body or len(body) > MAX_BODY:
            raise HTTPException(400 if not body else 413, "send the previews as one zip")
        try:
            blobs = unpack_pictures(body)
        except ValueError as err:
            raise HTTPException(400, str(err))
        try:
            from starlette.concurrency import run_in_threadpool
            scores, errors = await run_in_threadpool(runner.quality, blobs)
        except Exception as err:  # noqa: BLE001  a missing model, reported to memento
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return {"scores": scores, "errors": errors}

    @app.post("/embed-text")
    async def embed_text(request: Request, model: str = ""):
        """Text embeddings, {"prompts": [...]}: CLIP for the labels' prompts (the default), SigLIP 2 for searches."""
        from ..vision.wire import pack_vectors

        try:
            prompts = (await request.json())["prompts"]
            if not (isinstance(prompts, list) and prompts and len(prompts) <= 1000
                    and all(isinstance(p, str) and len(p) <= 300 for p in prompts)):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise HTTPException(400, 'send {"prompts": [up to 1000 short strings]}')
        try:
            from starlette.concurrency import run_in_threadpool
            name = encoder_name(model)
            args = (prompts,) if name == default_model() else (prompts, name)
            vecs = await run_in_threadpool(runner.embed_text, *args)
        except HTTPException:
            raise
        except Exception as err:  # noqa: BLE001
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return pack_vectors(vecs, model=name)

    @app.post("/restore")
    async def restore(request: Request, model: str = "", scale: int = 2, faces: str = "0", references: str = "0",
                      deblur: str = "", deblur_passes: int = 1, provider: str = ""):
        """The picture as the body (PNG), or with references a zip made by References.pack (ADR 0016); deblur: a
        motion-deblur model run first (ADR 0018); provider: cpu or coreml for this run (ADR 0023)."""
        try:
            opts = Options.from_params(model, scale, faces, references, deblur, deblur_passes, provider)
        except OptionsError as err:
            raise HTTPException(400, str(err))
        size = int(request.headers.get("content-length") or 0)
        if size > MAX_BODY:
            raise HTTPException(413, "picture larger than %d MB" % (MAX_BODY >> 20))
        body = await request.body()
        if not body or len(body) > MAX_BODY:
            raise HTTPException(400 if not body else 413, "send one picture as the request body")
        refs = None
        try:
            if request.headers.get("content-type", "").startswith("application/zip"):
                body, refs = References.unpack(body)
            elif opts.references:
                raise OptionsError("references are sent as a zip with the picture")
            from starlette.concurrency import run_in_threadpool
            args = (body, opts, refs) if refs else (body, opts)
            data, info = await run_in_threadpool(runner.run, *args)
        except OptionsError as err:
            raise HTTPException(400, str(err))
        except Cancelled:
            raise HTTPException(409, "stopped")
        except Exception as err:  # noqa: BLE001  model errors are reported to memento, which records them
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return Response(data, media_type="image/jpeg", headers={"X-Memento-Info": json.dumps(info)})

    return app


def read_or_create_token(path):
    """The token stored in 'path' (owner-only file), created with a random value if missing."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        with open(path) as f:
            token = f.read().strip()
        if len(token) < 16:
            raise SystemExit("%s holds no usable token (16 characters or more)." % path)
        return token, False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    token = secrets.token_urlsafe(24)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token, True
