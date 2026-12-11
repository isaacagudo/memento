"""Restoration runs requested from the viewer (ADR 0013).

Each request becomes a row in ``res_jobs``. One background thread takes them in order: it reads a copy of the
picture (a file, or an archive member streamed in memory), sends the decoded picture to the runner (the model
worker, or this process) and writes the result as a new JPEG under ``<memento.db>.restored/``. Sources are only read.
"""

import json
import logging
import os
import threading
import time

from .. import db as mdb
from ..restore.engine import Cancelled, Options, OptionsError, WorkerError, check_size, describe_options, encode_png
from ..restore.enhance import dump_steps, parse_steps
from . import faces as face_index, preview, rotations

log = logging.getLogger("memento.restore")
RETRY_SECONDS = 10      # while the worker does not answer, queued runs wait and memento asks again this often

COLUMNS = ("id", "hash", "model", "scale", "faces", "status", "error", "created", "finished", "seconds", "n_faces",
           "width", "height", "file", "runner", "rotation", "refs", "deblur", "deblur_passes", "provider", "steps")


def _row(r):
    d = dict(zip(COLUMNS, r))
    d["faces"] = bool(d["faces"])
    d["rotation"] = d["rotation"] or 0
    d["refs"] = {int(k): v for k, v in json.loads(d["refs"]).items()} if d["refs"] else None
    d["references"] = bool(d["refs"])
    d["steps"] = json.loads(d["steps"]) if d["steps"] else [s.as_dict() for s in _options(d).steps()]
    return d


def _options(job):
    """The run's Options: from its steps (ADR 0025), or from the columns for runs made before them."""
    if job["steps"]:
        return Options.from_steps(parse_steps(job["steps"]), job["provider"] or None)
    return Options(job["model"], job["scale"], bool(job["faces"]), bool(job["refs"]), job["deblur"],
                   job["deblur_passes"] or 1, job["provider"] or None)


class Restorations:
    """The queue of restoration runs, processed one at a time by a background thread."""

    def __init__(self, db_path, runner=None, unavailable="restoration is not set up"):
        self.db_path, self.runner, self.unavailable = db_path, runner, unavailable
        self.folder = mdb.restored_dir(db_path)
        self._wake = threading.Event()
        self._stop = False
        self._thread = None
        self._lock = threading.Lock()
        self._running = None        # id of the run in progress
        self._stopping = set()      # runs asked to stop
        self._waiting = None        # why queued runs are not starting (the worker does not answer)

    # ---- requests (API threads, each with its own connection) ----

    def status(self):
        if self.runner is None:
            return {"available": False, "reason": self.unavailable}
        out = self.runner.describe()
        out["available"] = "error" not in out
        if not out["available"]:
            out["reason"] = out["error"]
        return out

    def submit(self, con, h, opts):
        if self.runner is None:
            raise OptionsError(self.unavailable)
        opts.validate()
        row = con.execute("SELECT kind, width, height FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise LookupError("unknown asset")
        kind, w, h_px = row
        if kind not in ("image", "raw"):
            raise OptionsError("only photos can be restored")
        if w and h_px:
            check_size(w, h_px, opts)
        turns = rotations.get(con, h)   # the run keeps the rotation chosen when it was requested (ADR 0014)
        plan = None
        if opts.references:             # and the references chosen then (ADR 0016)
            plan = face_index.reference_plan(con, h)
            if not plan:
                raise OptionsError("no face of this photo has references yet: choose them under its faces")
        cur = con.execute("INSERT INTO res_jobs(hash, model, scale, faces, status, created, rotation, refs, deblur, "
                          "deblur_passes, provider, steps) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?)",
                          (h, opts.model, opts.scale, int(opts.faces), time.time(), turns,
                           json.dumps(plan) if plan else None, opts.deblur, opts.deblur_passes, opts.provider,
                           dump_steps(opts.steps())))
        con.commit()
        self._start()
        self._wake.set()
        return self.get(con, cur.lastrowid)

    def list(self, con, h):
        rows = con.execute("SELECT %s FROM res_jobs WHERE hash = ? ORDER BY id" % ", ".join(COLUMNS), (h,))
        return [self._live(_row(r)) for r in rows]

    def overview(self, con, recent=20):
        """The runs of every photo: those not finished yet, in the order they will run (the one in progress
        first), and the latest finished ones (done, failed or stopped), newest first."""
        sql = ("SELECT %s, a.sort_path, a.date FROM res_jobs j LEFT JOIN main.cat_assets a ON a.hash = j.hash "
               "WHERE %%s ORDER BY %%s" % ", ".join("j." + c for c in COLUMNS))

        def rows(where, order, args=()):
            out = []
            for r in con.execute(sql % (where, order), args):
                job = self._live(_row(r[:len(COLUMNS)]))
                path, date = r[len(COLUMNS):]
                job["name"] = os.path.basename(path.rstrip("/")) if path else None
                job["date"] = date
                out.append(job)
            return out
        return {"active": rows("j.status IN ('queued', 'running')", "j.status = 'running' DESC, j.id"),
                "recent": rows("j.status NOT IN ('queued', 'running')", "COALESCE(j.finished, j.created) DESC, "
                               "j.id DESC LIMIT ?", (int(recent),))}

    def _live(self, job):
        if job["status"] == "running":
            job["progress"] = self.progress(job["id"])
        elif job["status"] == "queued" and self._waiting:
            job["note"] = "waiting: %s" % self._waiting
        return job

    def speeds(self, con, recent=5):
        """Seconds per input megapixel of each model, the median of its last finished runs of that model alone
        (no faces; one pass of motion deblur alone for a deblur model): the viewer turns it into an estimate. Runs
        that asked for a provider count under "model@provider" (ADR 0023), the others under the model id."""
        out = {}
        rows = con.execute("SELECT COALESCE(model, deblur), seconds, width, height, scale, provider FROM res_jobs "
                           "WHERE status = 'done' AND faces = 0 AND (model IS NULL) <> (deblur IS NULL) "
                           "AND COALESCE(deblur_passes, 1) = 1 "
                           "AND seconds > 0 AND width > 0 AND height > 0 ORDER BY id DESC").fetchall()
        for model, seconds, w, h, scale, provider in rows:
            per = out.setdefault("%s@%s" % (model, provider) if provider else model, [])
            if len(per) < recent:
                per.append(seconds / max(w * h / (scale * scale) / 1e6, 0.01))
        return {m: sorted(v)[len(v) // 2] for m, v in out.items()}

    def progress(self, job_id):
        """Where the run in progress is (from the runner), or a short note before it reaches the runner."""
        if job_id != self._running:
            return None
        stopping = job_id in self._stopping
        live = getattr(self.runner, "progress", None)
        p = (live() if live else None) or {"stage": "reading the picture"}
        return dict(p, stopping=True) if stopping else p

    def stop_run(self, con, job_id):
        """Ask the run in progress to stop. Returns its progress; raises LookupError if it is not running."""
        job = self.get(con, job_id)
        if job is None or job["status"] != "running" or job_id != self._running:
            raise LookupError("this run is not in progress")
        self._stopping.add(job_id)
        cancel = getattr(self.runner, "cancel", None)
        log.info("restoration #%d: stop requested", job_id)
        try:
            if cancel:
                cancel()
        except WorkerError as err:
            log.warning("restoration #%d: the worker did not take the stop: %s", job_id, err)
            return dict(self.progress(job_id) or {}, stopping=True, note=str(err))
        return dict(self.progress(job_id) or {"stage": "stopping"}, stopping=True)

    def get(self, con, job_id):
        r = con.execute("SELECT %s FROM res_jobs WHERE id = ?" % ", ".join(COLUMNS), (job_id,)).fetchone()
        return _row(r) if r else None

    def path(self, job):
        if not job or not job["file"]:
            return None
        root = os.path.realpath(self.folder)
        p = os.path.realpath(os.path.join(root, job["file"]))
        return p if os.path.dirname(p).startswith(root) and os.path.isfile(p) else None

    def delete(self, con, job_id):
        """Remove a run: a queued one is cancelled, a finished or failed one goes with its file. Returns False
        while it is running (the runner cannot be interrupted)."""
        job = self.get(con, job_id)
        if job is None:
            raise LookupError("unknown restoration")
        if job["status"] == "running":
            return False
        if job["status"] == "queued":
            gone = con.execute("DELETE FROM res_jobs WHERE id = ? AND status = 'queued'", (job_id,)).rowcount
            con.commit()
            return bool(gone)   # 0: the thread took it just now
        p = self.path(job)
        if p:
            os.remove(p)
        con.execute("DELETE FROM res_jobs WHERE id = ?", (job_id,))
        con.commit()
        return True

    # ---- the background thread ----

    def _start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop = False
                self._thread = threading.Thread(target=self._loop, name="memento-restore", daemon=True)
                self._thread.start()

    def resume(self):
        """At server start: runs cut short by a stop go back to the queue; process anything queued."""
        con = mdb.connect(self.db_path)
        try:
            con.execute("UPDATE res_jobs SET status = 'queued' WHERE status = 'running'")
            con.commit()
            pending = con.execute("SELECT COUNT(*) FROM res_jobs WHERE status = 'queued'").fetchone()[0]
        finally:
            con.close()
        if pending and self.runner is not None:
            self._start()
            self._wake.set()

    def stop(self, timeout=None):
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _loop(self):
        con = mdb.connect(self.db_path)
        try:
            while not self._stop:
                job = con.execute("SELECT %s FROM res_jobs WHERE status = 'queued' ORDER BY id LIMIT 1"
                                  % ", ".join(COLUMNS)).fetchone()
                if job is None:
                    self._wake.clear()
                    self._wake.wait(30)
                    continue
                ready = getattr(self.runner, "ready", None)
                why = ready() if ready else None
                if why:
                    if why != self._waiting:
                        log.warning("restorations wait: %s; trying again every %d s", why, RETRY_SECONDS)
                    self._waiting = why
                    self._wake.clear()
                    self._wake.wait(RETRY_SECONDS)
                    continue
                if self._waiting:
                    log.info("the worker answers again")
                    self._waiting = None
                job = _row(job)
                self._running = job["id"]
                taken = con.execute("UPDATE res_jobs SET status = 'running' WHERE id = ? AND status = 'queued'",
                                    (job["id"],)).rowcount
                con.commit()
                if not taken:   # cancelled meanwhile
                    self._running = None
                    continue
                t = time.perf_counter()
                log.info("restoration #%d of %s: %s, started", job["id"], job["hash"][:12],
                         describe_options(_options(job)))
                try:
                    fields = self._process(con, job)
                    fields.update(status="done", error=None)
                    log.info("restoration #%d: done in %.1f s", job["id"], time.perf_counter() - t)
                except Cancelled:
                    fields = {"status": "stopped", "error": None}
                    log.info("restoration #%d: stopped after %.1f s", job["id"], time.perf_counter() - t)
                except Exception as err:  # noqa: BLE001  recorded on the row and shown in the viewer
                    fields = {"status": "failed", "error": str(err) or type(err).__name__}
                    log.warning("restoration #%d: failed after %.1f s: %s", job["id"], time.perf_counter() - t,
                                fields["error"])
                finally:
                    self._running = None
                    self._stopping.discard(job["id"])
                fields["finished"] = time.time()
                con.execute("UPDATE res_jobs SET %s WHERE id = ?" % ", ".join("%s = ?" % k for k in fields),
                            (*fields.values(), job["id"]))
                con.commit()
        finally:
            con.close()

    def _process(self, con, job):
        h = job["hash"]
        row = con.execute("SELECT kind, orientation FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise LookupError("the asset is no longer in the inventory")
        data = preview.read_copy(con, h)
        if data is None:
            raise OSError("no copy of this picture is reachable now")
        im = rotations.apply(preview.open_image(data, row[0], row[1]), job["rotation"]).convert("RGB")
        opts = _options(job).validate()
        check_size(im.width, im.height, opts)
        log.info("restoration #%d: read %.1f MB, %dx%d", job["id"], len(data) / 1e6, im.width, im.height)
        refs = None
        if opts.references:
            refs = face_index.build_references(con, self.db_path, h, job["refs"], job["rotation"], im.width,
                                               im.height)
            if not refs.faces:
                raise OSError("none of the chosen references can be read now")
            log.info("restoration #%d: %d face%s with %d reference%s", job["id"], len(refs.faces),
                     "s" if len(refs.faces) != 1 else "", len(refs.pictures), "s" if len(refs.pictures) != 1 else "")
        if job["id"] in self._stopping:
            raise Cancelled("stopped")
        png = encode_png(im)
        out, info = self.runner.run(png, opts, refs) if refs else self.runner.run(png, opts)
        rel = os.path.join(h[:2], "%s-%d.jpg" % (h, job["id"]))
        dest = os.path.join(self.folder, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            f.write(out)
        os.replace(tmp, dest)
        where = getattr(self.runner, "where", None)
        if where and info.get("provider"):
            where = "%s (%s)" % (where, info["provider"])
        return {"file": rel, "seconds": info.get("seconds"), "n_faces": info.get("faces"),
                "width": info.get("width"), "height": info.get("height"), "runner": where}
