"""``memento worker``: the restoration and photo-analysis models served over HTTP for memento on another machine
(ADR 0013, ADR 0012).

Typical use: memento runs in a Linux VM next to the backups, and the worker runs on the Mac that hosts it, where
CoreML is much faster. The worker keeps nothing: it receives one decoded picture, returns the result and forgets
both. Every request needs the token (``Authorization: Bearer …``).
"""

import json
import os
import secrets
import stat

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .. import __version__
from .engine import Cancelled, Options, OptionsError, References

MAX_BODY = 64 * 1024 * 1024


def create_worker_app(runner, token):
    """The worker's HTTP app around a runner (LocalRunner in production, a fake one in tests)."""
    app = FastAPI(title="memento worker", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        given = request.headers.get("authorization", "")
        if not (given.startswith("Bearer ") and secrets.compare_digest(given[7:], token)):
            return JSONResponse({"detail": "missing or wrong worker token"}, status_code=401)
        return await call_next(request)

    @app.get("/health")
    def health():
        out = runner.describe()
        out["version"] = __version__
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

    @app.post("/embed")
    async def embed(request: Request):
        """CLIP embeddings of a zip of pictures (photo analysis, ADR 0012). Kept nowhere."""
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
            vecs, errors = await run_in_threadpool(runner.embed, blobs)
        except Exception as err:  # noqa: BLE001  a missing model, reported to memento
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return pack_vectors(vecs, errors=errors)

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
    async def embed_text(request: Request):
        """CLIP embeddings of the labels' prompts: {"prompts": [...]}."""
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
            vecs = await run_in_threadpool(runner.embed_text, prompts)
        except Exception as err:  # noqa: BLE001
            raise HTTPException(500, "%s: %s" % (type(err).__name__, err))
        return pack_vectors(vecs)

    @app.post("/restore")
    async def restore(request: Request, model: str = "", scale: int = 2, faces: str = "0", references: str = "0",
                      deblur: str = "", deblur_passes: int = 1):
        """The picture as the body (PNG), or with references a zip made by References.pack (ADR 0016); deblur: a
        motion-deblur model run first (ADR 0018)."""
        try:
            opts = Options.from_params(model, scale, faces, references, deblur, deblur_passes)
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
