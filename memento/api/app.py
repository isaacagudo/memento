"""The local HTTP API and the interface (FastAPI).

The server listens on 127.0.0.1 only. Every request needs the session token: the URL that ``memento serve``
opens carries it once (``/?token=…``), and the server turns it into an HttpOnly cookie.
"""

import json
import mimetypes
import os
import re
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import __version__
from .. import db as mdb
from ..engines import (autorotate, catalog, duplicates, people, preview, quality, rotations, search, tags, videos,
                       vision)
from ..engines.faces import FaceIndex
from ..engines.restorations import Restorations
from ..restore import models as restore_models
from ..restore.engine import (MAX_DEBLUR_MEGAPIXELS, MAX_DEBLUR_PASSES, MAX_SR_MEGAPIXELS, Options, OptionsError,
                              WorkerError)

STATIC = Path(__file__).resolve().parent.parent / "static"
HASH_RE = re.compile(r"^[0-9a-f]{16,128}$")
COOKIE = "memento_token"
PUBLIC_PATHS = ("/favicon.svg",)

NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>memento</title>
<body style="font-family:system-ui;max-width:40em;margin:3em auto;line-height:1.5">
<h1>memento</h1><p>The API is running, but the interface has not been built.</p>
<p>From a source checkout: <code>npm --prefix web ci && npm --prefix web run build</code>, then restart
<code>memento serve</code>. The API is documented at <a href="/docs">/docs</a>.</p></body>"""


class Store:
    """One SQLite connection per worker thread (memento.db + the inventory attached read-only)."""

    def __init__(self, db_path):
        self.db_path = os.path.abspath(db_path)
        self._local = threading.local()

    def con(self):
        c = getattr(self._local, "con", None)
        if c is None:
            c = self._local.con = mdb.connect(self.db_path)
        return c


def create_app(db_path, token=None, hosts=("127.0.0.1", "localhost"), restorations=None, faces=None, rotator=None,
               scanner=None, searcher=None):
    """restorations: the queue of restoration runs (engines/restorations.py); None: restoration not set up.
    faces: the face index (engines/faces.py); rotator: automatic rotation (engines/autorotate.py); by default both
    use the restorations' runner. scanner: the People scan (engines/people.py), on the face index. searcher: reads
    searches (engines/search.py, ADR 0024); by default on the restorations' runner."""
    token = token or secrets.token_urlsafe(18)
    store = Store(db_path)
    restorations = restorations or Restorations(store.db_path)
    faces = faces or FaceIndex(store.db_path, restorations.runner, restorations.unavailable)
    rotator = rotator or autorotate.AutoRotator(store.db_path, restorations.runner, restorations.unavailable)
    scanner = scanner or people.Scanner(store.db_path, faces, restorations.unavailable)
    searcher = searcher or search.Searcher(runner=restorations.runner)

    @asynccontextmanager
    async def lifespan(app):
        restorations.resume()
        yield
        restorations.stop(timeout=2)
        faces.stop(timeout=2)
        rotator.stop(timeout=2)
        scanner.stop(timeout=2)
        tags.close()

    app = FastAPI(title="memento", version=__version__, docs_url="/docs", redoc_url=None, lifespan=lifespan)
    app.state.token = token
    app.state.db_path = store.db_path

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        path = request.url.path
        given = request.query_params.get("token")
        if given is not None and secrets.compare_digest(given, token):
            if request.method == "GET" and not path.startswith("/api/"):
                resp = RedirectResponse(path or "/", status_code=303)
                resp.set_cookie(COOKIE, token, httponly=True, samesite="strict")
                return resp
            return await call_next(request)
        cookie = request.cookies.get(COOKIE, "")
        if (cookie and secrets.compare_digest(cookie, token)) or path in PUBLIC_PATHS:
            return await call_next(request)
        if path.startswith("/api/"):
            return JSONResponse({"detail": "missing or wrong session token"}, status_code=401)
        return HTMLResponse("<p>Open memento from the link printed by <code>memento serve</code>.</p>",
                            status_code=401)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    def filters(kind, camera, source, only, nonpersonal, hide_versions=False):
        try:
            f = catalog.Filters(kind=kind, camera=camera, source=source, only=only, nonpersonal=nonpersonal,
                                hide_versions=hide_versions)
            f.where()
        except ValueError as err:
            raise HTTPException(400, str(err))
        return f

    def check_hash(h):
        if not HASH_RE.match(h):
            raise HTTPException(400, "not a content hash")

    @app.get("/api/summary")
    def summary(nonpersonal: bool = False):
        """Totals, problems inbox counts and the values the filters offer."""
        out = catalog.summary(store.con(), catalog.Filters(nonpersonal=nonpersonal))
        out["version"] = __version__
        out["exiftool"] = tags.status()
        out["vision"] = vision.summary(store.con())
        out["quality"] = quality.summary(store.con())
        out["autorotate"] = autorotate.summary(store.con())
        out["search"] = dict(search.summary(store.con()), where=searcher.where())
        return out

    @app.get("/api/search")
    def find(q: str = Query("", max_length=300), ignore: str = "", person: Optional[int] = None,
             order: str = Query("relevance", pattern="^(relevance|date)$"), offset: int = Query(0, ge=0),
             limit: int = Query(200, ge=1, le=1000), kind: Optional[str] = None, camera: Optional[str] = None,
             source: Optional[int] = None, only: Optional[str] = None, nonpersonal: bool = False,
             hide_versions: bool = False):
        """Photos and videos that match a sentence (ADR 0024), under the timeline filters: the filters understood
        in it (chips; ignore=c0,c1 puts their words back), and the results, best first or by date."""
        if not q.strip():
            raise HTTPException(400, "give a sentence: q=")
        f = filters(kind, camera, source, only, nonpersonal, hide_versions)
        skip = tuple(x for x in ignore.split(",") if x)
        try:
            return search.search(store.con(), searcher, q, f, person=person, ignore=skip, order=order,
                                 offset=offset, limit=limit)
        except search.SearchUnavailable as err:
            raise HTTPException(503, str(err))
        except Exception as err:  # noqa: BLE001  the worker or the model: a message for the interface
            if type(err).__name__ in ("WorkerError", "ModelError"):
                raise HTTPException(502, str(err))
            raise

    @app.get("/api/assets/{h}/similar")
    def similar(h: str, offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=1000),
                t: Optional[float] = Query(None, ge=0), kind: Optional[str] = None, camera: Optional[str] = None,
                source: Optional[int] = None, only: Optional[str] = None, nonpersonal: bool = False,
                hide_versions: bool = False):
        """Photos and videos whose picture looks like this one's, most alike first (ADR 0024). t: for a video,
        the moment (seconds) to look for instead of its thumbnail (ADR 0026)."""
        check_hash(h)
        out = search.similar(store.con(), searcher, h, filters(kind, camera, source, only, nonpersonal,
                                                                hide_versions), offset, limit, t=t)
        if out is None:
            raise HTTPException(404, "this asset is not indexed for search yet: memento search --index")
        return out

    @app.get("/api/assets/{h}/frames")
    def strip(h: str):
        """The strip of a video (ADR 0026): its frames' times and how they were chosen; 404 before
        memento videos --scan read it."""
        check_hash(h)
        out = videos.asset_frames(store.con(), h)
        if out is None:
            raise HTTPException(404, "this video has no strip yet: memento videos --scan")
        return out

    @app.get("/api/assets/{h}/frames/{idx}")
    def strip_frame(h: str, idx: int):
        """One frame of a video's strip, 320 px WebP."""
        check_hash(h)
        if idx < 0:
            raise HTTPException(404, "no such frame")
        p = videos.frame_path(store.db_path, h, idx)
        if not os.path.isfile(p):
            raise HTTPException(404, "no such frame")
        return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/days")
    def days(kind: Optional[str] = None, camera: Optional[str] = None, source: Optional[int] = None,
             only: Optional[str] = None, nonpersonal: bool = False, hide_versions: bool = False):
        """Assets per day ([day, count, suspicious]) and the number without a date."""
        return catalog.days(store.con(), filters(kind, camera, source, only, nonpersonal, hide_versions))

    @app.get("/api/assets")
    def assets(day_from: Optional[str] = Query(None, alias="from"), day_to: Optional[str] = Query(None, alias="to"),
               undated: bool = False, offset: int = 0, limit: int = Query(500, le=5000),
               kind: Optional[str] = None, camera: Optional[str] = None, source: Optional[int] = None,
               only: Optional[str] = None, nonpersonal: bool = False, hide_versions: bool = False):
        """The assets of a date range (days 'YYYY-MM-DD', inclusive), or a page of the undated ones."""
        f = filters(kind, camera, source, only, nonpersonal, hide_versions)
        if undated:
            return {"items": catalog.assets_undated(store.con(), f, max(0, offset), limit)}
        if not day_from or not day_to:
            raise HTTPException(400, "give 'from' and 'to', or 'undated'")
        return {"items": catalog.assets_between(store.con(), f, day_from, day_to)}

    @app.get("/api/assets/{h}")
    def asset(h: str, kind: Optional[str] = None, camera: Optional[str] = None, source: Optional[int] = None,
              only: Optional[str] = None, nonpersonal: bool = False, hide_versions: bool = False):
        """Metadata, timeline date and every copy of one asset, with its neighbours on the timeline."""
        check_hash(h)
        out = catalog.asset(store.con(), h)
        if out is None:
            raise HTTPException(404, "unknown asset")
        out["duplicates"] = duplicates.membership(store.con(), h)
        out["vision"] = vision.asset_info(store.con(), h)
        out["quality"] = quality.asset_info(store.con(), h)
        out["autorotate"] = autorotate.info(store.con(), h)
        prev_h, next_h = catalog.neighbours(store.con(),
                                            filters(kind, camera, source, only, nonpersonal, hide_versions), h)
        out["prev"], out["next"] = prev_h, next_h
        for inst in out["instances"]:
            on_disk = inst["path"] if inst["origin"] == "file" else inst["container"]
            try:
                inst["online"] = os.path.isfile(on_disk)
            except OSError:
                inst["online"] = False
        return out

    def turns_for(h, r):
        """The rotation to draw: the one the URL names (it also keys the browser cache), else the stored one."""
        if r is None:
            return rotations.get(store.con(), h), {"Cache-Control": "private, no-cache"}
        if r not in (0, 1, 2, 3):
            raise HTTPException(400, "r is a number of quarter turns, 0-3")
        return r, {"Cache-Control": "private, max-age=86400"}

    @app.get("/api/assets/{h}/thumb")
    def thumb(h: str, r: Optional[int] = None):
        """archivero's thumbnail, turned by the user's rotation (ADR 0014)."""
        check_hash(h)
        con = store.con()
        row = con.execute("SELECT thumb FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if not row or not row[0]:
            raise HTTPException(404, "no thumbnail")
        root = Path(mdb.thumbs_dir(mdb.get_meta(con, "inventory"))).resolve()
        p = (root / row[0]).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(404, "no thumbnail")
        turns, headers = turns_for(h, r)
        if turns:
            return Response(rotations.rotate_webp(p.read_bytes(), turns), media_type="image/webp", headers=headers)
        return FileResponse(str(p), media_type="image/webp", headers=headers)

    @app.get("/api/assets/{h}/preview")
    def large_preview(h: str, r: Optional[int] = None):
        """1,600 px WebP, rendered from a copy on first view and cached; videos get their thumbnail.
        r: quarter turns clockwise to draw (default: the stored rotation, ADR 0014)."""
        check_hash(h)
        con = store.con()
        row = con.execute("SELECT kind, orientation FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown asset")
        if row[0] == "video":
            return thumb(h, r)
        turns, headers = turns_for(h, r)
        try:
            p = preview.get_preview(con, store.db_path, h, row[0], row[1], turns)
        except Exception:
            p = None
        if p is None:
            return thumb(h, r)
        return FileResponse(p, media_type="image/webp", headers=headers)

    @app.put("/api/assets/{h}/rotation")
    def set_rotation(h: str, turns: int = Body(..., embed=True)):
        """Turn a picture that shows sideways: quarter turns clockwise on top of its own orientation, stored in
        memento.db (0 forgets it). The file is never changed."""
        check_hash(h)
        con = store.con()
        row = con.execute("SELECT kind FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown asset")
        if row[0] not in ("image", "raw"):
            raise HTTPException(400, "only photos can be rotated")
        autorotate.user_turned(con, h)
        return {"rotation": rotations.put(con, h, turns)}

    @app.put("/api/assets/{h}/autorotate")
    def autorotate_decision(h: str, action: str = Body(..., embed=True)):
        """The user's answer to automatic rotation (ADR 0021): "undo" takes back an automatic turn or dismisses a
        suggestion (later runs leave the photo alone); "accept" turns it as the faces suggest."""
        check_hash(h)
        con = store.con()
        try:
            if action == "undo":
                turns = autorotate.undo(con, h)
            elif action == "accept":
                turns = autorotate.accept(con, h)
            else:
                raise HTTPException(400, "action is undo or accept")
        except LookupError as err:
            raise HTTPException(404, str(err))
        except ValueError as err:
            raise HTTPException(409, str(err))
        return {"rotation": turns, "autorotate": autorotate.info(con, h)}

    @app.get("/api/autorotate")
    def autorotate_status():
        """Automatic rotation from faces: the run going on, the latest runs and counts by state."""
        return {**rotator.status(), **autorotate.summary(store.con())}

    @app.post("/api/autorotate")
    def autorotate_start(all_cameras: bool = Body(False, embed=True), again: bool = Body(False, embed=True),
                         suggest_only: bool = Body(False, embed=True)):
        """Start a run in the background on the photos not looked at yet (again: also those with nothing
        decided); see GET /api/autorotate for its progress."""
        try:
            rotator.start(all_cameras=all_cameras, again=again, suggest_only=suggest_only)
        except RuntimeError as err:
            raise HTTPException(409, str(err))
        return {**rotator.status(), **autorotate.summary(store.con())}

    @app.post("/api/autorotate/runs/{run_id}/undo")
    def autorotate_undo_run(run_id: int):
        """Undo every turn of one run that the user has not changed since."""
        con = store.con()
        if con.execute("SELECT 1 FROM main.rot_runs WHERE id = ?", (run_id,)).fetchone() is None:
            raise HTTPException(404, "unknown run")
        return {"undone": autorotate.undo_run(con, run_id)}

    @app.put("/api/assets/{h}/vision/{flag}")
    def vision_mark(h: str, flag: str, value: Optional[bool] = Body(..., embed=True)):
        """The user's answer for a weak-photo flag (blurry, bad_quality, dim_indoors): true, false, or null to go
        back to the CLIP score (ADR 0019). Stored in memento.db."""
        check_hash(h)
        con = store.con()
        row = con.execute("SELECT kind FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown asset")
        if row[0] not in ("image", "raw"):
            raise HTTPException(400, "only photos are analysed")
        try:
            return {"vision": vision.mark(con, h, flag, value)}
        except ValueError as err:
            raise HTTPException(400, str(err))

    @app.put("/api/assets/{h}/quality")
    def quality_mark(h: str, value: Optional[bool] = Body(..., embed=True)):
        """The user's answer for "needs an improvement": true, false, or null to go back to the MUSIQ score
        (ADR 0022). Stored in memento.db."""
        check_hash(h)
        con = store.con()
        row = con.execute("SELECT kind FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown asset")
        if row[0] not in ("image", "raw"):
            raise HTTPException(400, "only photos are rated")
        return {"quality": quality.mark(con, h, value)}

    @app.get("/api/assets/{h}/original")
    def original(h: str):
        """The original file of a copy on disk (videos play from here, with range requests)."""
        check_hash(h)
        for origin, path, _, _ in catalog.readable_instances(store.con(), h):
            if origin == "file":
                media_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
                return FileResponse(path, media_type=media_type, content_disposition_type="inline",
                                    filename=os.path.basename(path))
        raise HTTPException(404, "no copy on disk is reachable now")

    @app.get("/api/assets/{h}/tags")
    def raw_tags(h: str):
        """Raw tags read by ExifTool from a copy on disk."""
        check_hash(h)
        reason = tags.status()
        if reason:
            return {"available": False, "reason": reason}
        for origin, path, _, _ in catalog.readable_instances(store.con(), h):
            if origin == "file":
                try:
                    return {"available": True, "path": path, "groups": tags.read_tags(h, path)}
                except Exception as err:
                    return {"available": False, "reason": "ExifTool could not read it: %s" % err}
        return {"available": False, "reason": "no copy on disk is reachable now (copies inside archives are "
                                              "not read for raw tags)"}

    # ------------------------------------------------------------ near duplicates (ADR 0011)

    @app.get("/api/duplicates/summary")
    def duplicates_summary():
        """Near-duplicate groups, extra versions and the bytes they take; exact copies for comparison."""
        return duplicates.summary(store.con())

    @app.get("/api/duplicates")
    def duplicate_groups(sort: str = "date", offset: int = 0, limit: int = Query(30, le=200),
                         names: Optional[str] = None):
        """A page of near-duplicate groups (sort: saved, versions, date, distance), versions best first."""
        try:
            items = duplicates.groups(store.con(), sort=sort, offset=max(0, offset), limit=limit, names=names)
        except ValueError as err:
            raise HTTPException(400, str(err))
        return {"items": items}

    @app.get("/api/duplicates/separated")
    def separated_versions():
        """Photos the user took out of their group (to undo it)."""
        return {"items": duplicates.separated(store.con())}

    @app.get("/api/duplicates/of/{h}")
    def duplicate_group_of(h: str):
        """The group an asset belongs to."""
        check_hash(h)
        g = duplicates.group_of(store.con(), h)
        if g is None:
            raise HTTPException(404, "not in a near-duplicate group")
        return g

    def decision(h, action):
        check_hash(h)
        con = store.con()
        if not con.execute("SELECT 1 FROM main.dup_candidates WHERE hash = ? UNION "
                           "SELECT 1 FROM main.dup_decisions WHERE hash = ?", (h, h)).fetchone():
            raise HTTPException(404, "not a near-duplicate candidate")
        duplicates.decide(con, h, action)
        return {"duplicates": duplicates.membership(con, h), "group": duplicates.group_of(con, h)}

    @app.post("/api/duplicates/{h}/keep")
    def keep_version(h: str):
        """Keep this version instead of the proposed one (stored in memento.db; nothing is deleted)."""
        return decision(h, "keep")

    @app.post("/api/duplicates/{h}/separate")
    def separate_version(h: str):
        """This photo is not the same picture as the rest of its group: take it out."""
        return decision(h, "separate")

    @app.delete("/api/duplicates/{h}/decision")
    def reset_decision(h: str):
        """Forget the user's decision on this photo and go back to the proposal."""
        return decision(h, None)

    # ------------------------------------------------------------ restoration (ADR 0013)

    @app.get("/api/restore")
    def restore_status():
        """Whether restoration is available, where it runs, and the models it offers."""
        out = restorations.status()
        present = out.get("models") if isinstance(out.get("models"), dict) else {}
        on_disk = dict(present)
        if out.get("downloads"):        # the worker fetches a missing model the first time a run needs it (ADR 0023)
            present = {m: True for m in restore_models.MODELS}
        if not present.get(restore_models.DETECTOR):
            present = dict(present, **{restore_models.FACE_MODEL: False})   # faces need the detector too
        if not (present.get(restore_models.REF_DICT) and present.get(restore_models.FACE_MODEL)):
            present = dict(present, **{restore_models.REF_MODEL: False})     # and references their reader too
        out["models"] = [dict(m, available=bool(present.get(m["id"])), present=bool(on_disk.get(m["id"])))
                         for m in restore_models.describe()]
        out["max_megapixels"] = MAX_SR_MEGAPIXELS
        out["max_deblur_megapixels"] = MAX_DEBLUR_MEGAPIXELS
        out["max_deblur_passes"] = MAX_DEBLUR_PASSES
        out["seconds_per_megapixel"] = restorations.speeds(store.con())
        return out

    @app.get("/api/assets/{h}/restorations")
    def restoration_list(h: str):
        """Restoration runs of one asset, oldest first."""
        check_hash(h)
        return {"items": restorations.list(store.con(), h)}

    @app.post("/api/assets/{h}/restorations", status_code=201)
    def restoration_new(h: str, model: Optional[str] = Body(None), scale: int = Body(2), faces: bool = Body(False),
                        references: bool = Body(False), deblur: Optional[str] = Body(None),
                        deblur_passes: int = Body(1), provider: Optional[str] = Body(None)):
        """Queue a restoration run: motion deblur first (ADR 0018), a super-resolution model, the final scale
        (1, 2, 4) and/or face restoration; references: faces with references chosen are restored with them
        (ADR 0016); provider: cpu or coreml for this run, null for the worker's default (ADR 0023)."""
        check_hash(h)
        try:
            return restorations.submit(store.con(), h, Options(model or None, scale, faces, references,
                                                               deblur or None, deblur_passes, provider or None))
        except OptionsError as err:
            raise HTTPException(400, str(err))
        except LookupError as err:
            raise HTTPException(404, str(err))

    # ------------------------------------------------------------ the model worker's updates (ADR 0023)

    def worker_call(name, *args):
        fn = getattr(restorations.runner, name, None)
        if fn is None:
            raise HTTPException(404, "restoration does not run on a model worker")
        try:
            return fn(*args)
        except WorkerError as err:
            raise HTTPException(502, str(err))

    @app.get("/api/worker")
    def worker_status():
        """The model worker: version and commit, the branch it follows and its updates, its live settings."""
        if not hasattr(restorations.runner, "update_status"):
            return {"available": False, "reason": "restoration does not run on a model worker"}
        out = {"available": True, "health": restorations.status()}
        for key, name in (("update", "update_status"), ("tuning", "tuning")):
            try:
                out[key] = getattr(restorations.runner, name)()
            except WorkerError as err:
                out[key] = {"available": False, "reason": str(err)}
        return out

    @app.post("/api/worker/update")
    def worker_update(branch: Optional[str] = Body(None, embed=True)):
        """Check the followed branch now (or follow 'branch' from now on) and update the worker if it moved."""
        return worker_call("update", branch)

    @app.post("/api/worker/restart")
    def worker_restart():
        """Start the worker again once no run is in progress."""
        return worker_call("restart")

    @app.put("/api/worker/tuning")
    def worker_tuning(values: dict = Body(..., embed=True)):
        """Change the worker's live settings (null: back to the default); they apply to the next run."""
        return worker_call("set_tuning", values)

    @app.get("/api/restorations")
    def restoration_overview(recent: int = 20):
        """The runs of every photo: the pending ones in the order they will run, and the latest finished ones."""
        return restorations.overview(store.con(), recent=min(max(recent, 0), 200))

    @app.get("/api/restorations/{job_id}/image")
    def restoration_image(job_id: int, download: bool = False, v: Optional[str] = None):
        """The restored picture (JPEG). v (when the run was created) keys the browser cache: run ids start
        again in every memento.db, so without it the browser revalidates."""
        job = restorations.get(store.con(), job_id)
        p = restorations.path(job)
        if p is None:
            raise HTTPException(404, "no restored picture for this run")
        name = "%s-%s-x%d%s.jpg" % (job["hash"][:12], job["model"] or "faces", job["scale"],
                                    "-faces" if job["faces"] and job["model"] else "")
        return FileResponse(p, media_type="image/jpeg", filename=name,
                            content_disposition_type="attachment" if download else "inline",
                            headers={"Cache-Control": "private, max-age=86400" if v else "private, no-cache"})

    @app.post("/api/restorations/{job_id}/stop")
    def restoration_stop(job_id: int):
        """Ask the run in progress to stop (at the next tile or face; a model still loading finishes first)."""
        try:
            return {"progress": restorations.stop_run(store.con(), job_id)}
        except LookupError as err:
            raise HTTPException(409, str(err))

    @app.delete("/api/restorations/{job_id}")
    def restoration_delete(job_id: int):
        """Cancel a queued run, or delete a finished or failed one and its picture (only memento's own copy; the
        original is untouched). A running one cannot be stopped."""
        try:
            if not restorations.delete(store.con(), job_id):
                raise HTTPException(409, "the run is in progress")
        except LookupError as err:
            raise HTTPException(404, str(err))
        faces.forget_job(store.con(), job_id)
        return {"deleted": job_id}

    # ------------------------------------------------------------ faces and their references (ADR 0015)

    def face_call(fn, *args):
        try:
            return fn(store.con(), *args)
        except LookupError as err:
            raise HTTPException(404, str(err))
        except ValueError as err:
            raise HTTPException(400, str(err))
        except Exception as err:  # noqa: BLE001  runner, worker or model: shown in the viewer
            raise HTTPException(503, "%s" % err or type(err).__name__)

    @app.get("/api/faces/status")
    def faces_status():
        """Whether faces can be found (the restoration runner is set up), and the background analysis."""
        return faces.status()

    @app.get("/api/assets/{h}/faces")
    def photo_faces(h: str):
        """The faces found in a photo (boxes as the user shows it now), the important ones and their references."""
        check_hash(h)
        return dict(face_call(faces.photo_faces, h), status=faces.status())

    @app.post("/api/assets/{h}/faces/scan")
    def photo_faces_scan(h: str, force: bool = False):
        """Find the faces of a photo now (a fraction of a second; again if the rotation changed, or with force)."""
        check_hash(h)
        face_call(faces.scan_photo, h, force)
        return dict(face_call(faces.photo_faces, h), status=faces.status())

    @app.put("/api/faces/{face_id}")
    def face_mark(face_id: int, important: bool = Body(..., embed=True)):
        """Mark a face as important (one whose restoration matters), or not."""
        return {"important": face_call(faces.mark, face_id, important)}

    @app.put("/api/faces/{face_id}/refs")
    def face_refs(face_id: int, refs: list[int] = Body(..., embed=True)):
        """The references chosen for a face, in order (replaces the previous choice; up to 8)."""
        return {"refs": face_call(faces.set_refs, face_id, refs)}

    @app.get("/api/faces/{face_id}/suggestions")
    def face_suggestions(face_id: int, days: int = Query(30, ge=0, le=36500), weak: bool = False):
        """Faces that may be the same person in photos within +-days (or the same folder, for a photo without a
        date), best references first, and the references already chosen."""
        return face_call(faces.suggestions, face_id, days, weak)

    @app.post("/api/faces/{face_id}/scan-nearby")
    def face_scan_nearby(face_id: int, days: int = Query(30, ge=0, le=36500)):
        """Find, in the background, the faces of the photos around this face's photo (nearest first)."""
        return {"queued": face_call(faces.queue_window, face_id, days), "status": faces.status()}

    @app.get("/api/faces/{face_id}/crop")
    def face_crop(face_id: int, r: Optional[int] = None, v: Optional[str] = None):
        """A face with some margin (WebP), upright as its photo is shown. r and v key the browser cache."""
        if r is not None and r not in (0, 1, 2, 3):
            raise HTTPException(400, "r is a number of quarter turns, 0-3")
        data = face_call(faces.crop, face_id, r)
        return Response(data, media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=86400" if v and r is not None
                                 else "private, no-cache"})

    @app.get("/api/restorations/{job_id}/faces/{face_id}")
    def restoration_face(job_id: int, face_id: int, r: Optional[int] = None, v: Optional[str] = None):
        """A face of the photo in one of its restored pictures (WebP), or in the full-size original when job_id is
        0 (turned r quarter turns, default the user's rotation): the comparison face by face."""
        if r is not None and r not in (0, 1, 2, 3):
            raise HTTPException(400, "r is a number of quarter turns, 0-3")
        data = face_call(faces.run_crop, job_id, face_id, r)
        return Response(data, media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=86400" if v else "private, no-cache"})

    @app.get("/api/faces/{face_id}/thumb")
    def face_thumb(face_id: int, r: Optional[int] = None):
        """A small crop of a face (WebP), upright as its photo is shown: kept when the face was found, so the People
        view needs no photo. r (the photo's rotation) keys the browser cache."""
        data = face_call(faces.thumb, face_id)
        return Response(data, media_type="image/webp",
                        headers={"Cache-Control": "private, max-age=86400" if r is not None else "private, no-cache"})

    @app.get("/api/faces/{face_id}/path")
    def face_path(face_id: int, to: Optional[int] = None):
        """Why a face is in its group of the People tree: the chain of pairs of similar faces from it to 'to'
        (default: the group's most representative face), each with its similarity."""
        return face_call(people.path, face_id, to)

    # ------------------------------------------------------------ People (ADR 0017), phase 1: read only

    @app.get("/api/people")
    def people_status():
        """The scan of every photo's faces (going on or the last one), how far it is, and the tree's numbers."""
        con = store.con()
        last = mdb.get_meta(con, "people_scan")
        return {"scan": scanner.status(), "counts": people.counts(con), **people.summary(con),
                "last_scan": json.loads(last) if last else None}

    @app.post("/api/people/scan")
    def people_scan(start: Optional[str] = Body(None, embed=True), end: Optional[str] = Body(None, embed=True),
                    everything: bool = Body(False, embed=True), retry: bool = Body(False, embed=True)):
        """Find the faces of the photos not analysed yet, in the background: those between start and end (YYYY,
        YYYY-MM or YYYY-MM-DD) from the middle outwards, or every photo. The tree is built again when it ends."""
        try:
            scanner.start(start, end, everything, retry)
        except ValueError as err:
            raise HTTPException(400, str(err))
        except RuntimeError as err:
            raise HTTPException(409 if scanner.status()["available"] else 503, str(err))
        return people_status()

    @app.post("/api/people/scan/stop")
    def people_scan_stop():
        """Stop the scan after the photo being analysed (what it found is kept; a new scan goes on from there)."""
        scanner.stop(timeout=0.1)
        return people_status()

    @app.post("/api/people/tree")
    def people_tree(link: Optional[float] = Body(None, embed=True, ge=0, le=1),
                    cohesion: Optional[float] = Body(None, embed=True, ge=-1, le=1),
                    gate: Optional[dict] = Body(None, embed=True)):
        """Build the tree again from every face found so far (in the background: see GET /api/people). What is not
        given stays as in the last tree: link, cohesion, and the gate's thresholds (people.GATE)."""
        params = people.settings(store.con())
        if link is not None:
            params["link"] = link
        if cohesion is not None:
            params["cohesion"] = cohesion
        if gate:
            if set(gate) - set(people.GATE) or not all(isinstance(v, (int, float)) for v in gate.values()):
                raise HTTPException(422, "the gate's thresholds are: %s" % ", ".join(people.GATE))
            params["gate"] = dict(params["gate"], **gate)
        try:
            scanner.rebuild(**params)
        except RuntimeError as err:
            raise HTTPException(409, str(err))
        return people_status()

    @app.get("/api/people/groups")
    def people_groups(offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=500),
                      min_size: int = Query(3, ge=2)):
        """Groups of similar faces, largest first, each with a few representative faces."""
        return people.groups(store.con(), offset, limit, min_size)

    @app.get("/api/people/groups/{gid}")
    def people_group(gid: int):
        """A group's tree: every merge (the pair of faces that made it, their similarity, the mean similarity of the
        two sides, size, dates) and every face."""
        return face_call(people.group, gid)

    @app.get("/api/people/ungrouped")
    def people_ungrouped(offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=500)):
        """Faces no other face is close enough to, best first."""
        return people.ungrouped(store.con(), offset, limit)

    @app.get("/api/people/left-out")
    def people_left_out(reason: str, offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=500),
                        worst: bool = False):
        """Faces the tree left out for one reason, those nearest to coming in first (worst: the poorest first),
        each with the value that left it out."""
        try:
            return people.left_out_faces(store.con(), reason, offset, limit, worst)
        except ValueError as err:
            raise HTTPException(422, str(err))

    if (STATIC / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
    else:
        @app.get("/", include_in_schema=False)
        def not_built():
            return HTMLResponse(NOT_BUILT)

    return app
