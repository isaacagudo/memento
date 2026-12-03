"""Restoration runs requested from the viewer (ADR 0013).

Each request becomes a row in ``res_jobs``. One background thread takes them in order: it reads a copy of the
picture (a file, or an archive member streamed in memory), sends the decoded picture to the runner (the model
worker, or this process) and writes the result as a new JPEG under ``<memento.db>.restored/``. Sources are only read.
"""

import os
import threading
import time

from .. import db as mdb
from ..restore.engine import Options, OptionsError, check_size, encode_png
from . import preview, rotations

COLUMNS = ("id", "hash", "model", "scale", "faces", "status", "error", "created", "finished", "seconds", "n_faces",
           "width", "height", "file", "runner", "rotation")


def _row(r):
    d = dict(zip(COLUMNS, r))
    d["faces"] = bool(d["faces"])
    d["rotation"] = d["rotation"] or 0
    return d


class Restorations:
    """The queue of restoration runs, processed one at a time by a background thread."""

    def __init__(self, db_path, runner=None, unavailable="restoration is not set up"):
        self.db_path, self.runner, self.unavailable = db_path, runner, unavailable
        self.folder = mdb.restored_dir(db_path)
        self._wake = threading.Event()
        self._stop = False
        self._thread = None
        self._lock = threading.Lock()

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
        cur = con.execute("INSERT INTO res_jobs(hash, model, scale, faces, status, created, rotation) "
                          "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
                          (h, opts.model, opts.scale, int(opts.faces), time.time(), turns))
        con.commit()
        self._start()
        self._wake.set()
        return self.get(con, cur.lastrowid)

    def list(self, con, h):
        rows = con.execute("SELECT %s FROM res_jobs WHERE hash = ? ORDER BY id" % ", ".join(COLUMNS), (h,))
        return [_row(r) for r in rows]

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
                job = _row(job)
                taken = con.execute("UPDATE res_jobs SET status = 'running' WHERE id = ? AND status = 'queued'",
                                    (job["id"],)).rowcount
                con.commit()
                if not taken:   # cancelled meanwhile
                    continue
                try:
                    fields = self._process(con, job)
                    fields.update(status="done", error=None)
                except Exception as err:  # noqa: BLE001  recorded on the row and shown in the viewer
                    fields = {"status": "failed", "error": str(err) or type(err).__name__}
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
        opts = Options(job["model"], job["scale"], job["faces"]).validate()
        check_size(im.width, im.height, opts)
        out, info = self.runner.run(encode_png(im), opts)
        rel = os.path.join(h[:2], "%s-%d.jpg" % (h, job["id"]))
        dest = os.path.join(self.folder, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            f.write(out)
        os.replace(tmp, dest)
        return {"file": rel, "seconds": info.get("seconds"), "n_faces": info.get("faces"),
                "width": info.get("width"), "height": info.get("height"),
                "runner": getattr(self.runner, "where", None)}
