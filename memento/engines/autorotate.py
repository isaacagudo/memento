"""Automatic rotation from faces (ADR 0021): turn the photos that show sideways or upside down, as people usually
face the camera upright.

``run`` reads archivero's 320 px thumbnails (never the backups) and asks a runner (this computer or
``memento worker``) where it finds upright faces when the picture is turned 0, 1, 2 or 3 quarter turns. A clear
answer is applied as a rotation (ADR 0014) and remembered as automatic in ``rot_auto``, so the user can undo it
photo by photo or a whole run at once; an unclear one waits in the "Check rotation" queue as a suggestion. Photos
the user turned by hand, and turns the user undid, are never touched again. Nothing here changes a file.
"""

import json
import logging
import os
import threading
import time

from .. import db as mdb
from . import rotations

log = logging.getLogger("memento.autorotate")

MARGIN = 0.5        # the winning turn needs at least twice the vote of any other one
BATCH = 64

# Queues of the sidebar (catalog.QUEUES).
QUEUE_SQL = {
    "turned_by_faces": "EXISTS (SELECT 1 FROM main.rot_auto r WHERE r.hash = a.hash AND r.state = 'applied')",
    "check_rotation": "EXISTS (SELECT 1 FROM main.rot_auto r WHERE r.hash = a.hash AND r.state = 'check')",
}
# States a later run may look at again (with again=True): nothing was decided on them.
OPEN_STATES = ("check", "upright", "none", "undone", "error")
DONE_STATES = ("applied", "rejected", "accepted", "user")


def decide(votes):
    """(state, turns) from [[vote, faces] x 4]: 'none' without a confident upright face, 'upright' or 'turn' when
    one number of turns clearly wins, else 'check' with the best one as the suggestion."""
    v = [float(x[0]) for x in votes]
    best = max(range(4), key=lambda t: v[t])
    if v[best] <= 0:
        return "none", 0
    second = max(v[t] for t in range(4) if t != best)
    if second > MARGIN * v[best]:
        return "check", best
    return ("upright", 0) if best == 0 else ("turn", best)


def sensor_cameras(con):
    """(make, model) of the cameras that wrote an EXIF orientation other than 'normal' at least once: they have
    an orientation sensor, so their photos are trusted as they are."""
    return {(mk or "", md) for mk, md in con.execute(
        "SELECT DISTINCT make, model FROM inv.media WHERE orientation > 1 AND model IS NOT NULL AND model <> ''")}


def candidates(con, all_cameras=False, everything=False, again=False):
    """[(hash, thumbnail path relative to archivero's thumbnail folder)] of the photos to look at.

    Photos with a thumbnail and no EXIF orientation of their own (a camera that wrote one knew which way was up),
    not turned by the user, not looked at before (again=True: also those with nothing decided on them); personal
    photos only unless everything; cameras with an orientation sensor left out unless all_cameras."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    looked = ("r.state IN (%s)" % ",".join("'%s'" % s for s in DONE_STATES)) if again else "1"
    rows = con.execute(
        "SELECT a.hash, m.thumb, m.make, m.model FROM main.cat_assets a JOIN inv.media m ON m.hash = a.hash "
        "WHERE a.kind IN ('image', 'raw') AND m.thumb IS NOT NULL AND m.thumb <> '' "
        "AND (m.orientation IS NULL OR m.orientation <= 1) %s"
        "AND NOT EXISTS (SELECT 1 FROM main.rotations t WHERE t.hash = a.hash) "
        "AND NOT EXISTS (SELECT 1 FROM main.rot_auto r WHERE r.hash = a.hash AND %s) "
        "ORDER BY a.hash" % (cond, looked)).fetchall()
    if not all_cameras:
        sensors = sensor_cameras(con)
        rows = [r for r in rows if not r[3] or (r[2] or "", r[3]) not in sensors]
    return [(h, rel) for h, rel, _, _ in rows]


def _read(root, rel):
    p = os.path.realpath(os.path.join(root, rel))
    if not p.startswith(os.path.realpath(root) + os.sep):
        raise OSError("thumbnail outside archivero's thumbnail folder")
    with open(p, "rb") as f:
        return f.read()


def run(con, runner, all_cameras=False, everything=False, again=False, suggest_only=False, limit=0, batch=BATCH,
        log=print, progress=None, stop=None):
    """Look at the candidates and turn the clear ones (only suggest with suggest_only). Commits every batch;
    progress(done, total) after each one; stop() true ends the run early. Returns the run's numbers."""
    root = mdb.thumbs_dir(mdb.get_meta(con, "inventory"))
    todo = candidates(con, all_cameras, everything, again)
    if limit:
        todo = todo[:limit]
    params = {"all_cameras": bool(all_cameras), "everything": bool(everything), "again": bool(again),
              "suggest_only": bool(suggest_only)}
    t0 = time.time()
    cur = con.execute("INSERT INTO main.rot_runs(started, params) VALUES (?, ?)", (t0, json.dumps(params)))
    run_id = cur.lastrowid
    con.commit()
    stats = {"run": run_id, "looked": 0, "turned": 0, "to_check": 0, "upright": 0, "none": 0, "failed": 0,
             "clear_suggested": 0, "by_turns": {1: 0, 2: 0, 3: 0}, "total": len(todo), "stopped": False}
    if todo:
        log("%d photos to look at" % len(todo))
    for start in range(0, len(todo), batch):
        if stop and stop():
            stats["stopped"] = True
            break
        part = todo[start:start + batch]
        blobs, rows, missing = [], [], []
        for h, rel in part:
            try:
                blobs.append(_read(root, rel))
                rows.append(h)
            except OSError as err:
                missing.append((h, "%s: %s" % (type(err).__name__, err)))
        votes, errors = runner.orient(blobs) if blobs else ([], [])
        now = time.time()
        for h, v, err in list(zip(rows, votes, errors)) + [(h, None, err) for h, err in missing]:
            if err or v is None:
                _store(con, h, "error", 0, 0, None, run_id, now, err or "no answer")
                stats["failed"] += 1
                continue
            state, turns = decide(v)
            if state == "turn":
                stats["by_turns"][turns] += 1
                if suggest_only:
                    state = "check"
                    stats["clear_suggested"] += 1
            if state == "turn":
                prev = rotations.get(con, h)
                _set_rotation(con, h, turns, now)
                _store(con, h, "applied", turns, prev, v, run_id, now)
                stats["turned"] += 1
            else:
                _store(con, h, state, turns, 0, v, run_id, now)
                stats["to_check" if state == "check" else state] += 1
            stats["looked"] += 1
        con.execute("UPDATE main.rot_runs SET looked = ?, turned = ?, to_check = ? WHERE id = ?",
                    (stats["looked"], stats["turned"], stats["to_check"], run_id))
        con.commit()
        if progress:
            progress(start + len(part), len(todo))
    stats["seconds"] = round(time.time() - t0, 1)
    con.execute("UPDATE main.rot_runs SET finished = ? WHERE id = ?", (time.time(), run_id))
    con.commit()
    return stats


def _set_rotation(con, h, turns, now):
    if turns % 4:
        con.execute("INSERT INTO main.rotations(hash, turns, decided_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(hash) DO UPDATE SET turns = excluded.turns, decided_at = excluded.decided_at",
                    (h, turns % 4, now))
    else:
        con.execute("DELETE FROM main.rotations WHERE hash = ?", (h,))


def _store(con, h, state, turns, prev, votes, run_id, now, error=None):
    con.execute("INSERT INTO main.rot_auto(hash, state, turns, prev, votes, run, at, error) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(hash) DO UPDATE SET state = excluded.state, turns = excluded.turns, prev = excluded.prev, "
                "votes = excluded.votes, run = excluded.run, at = excluded.at, error = excluded.error",
                (h, state, turns, prev, json.dumps(votes) if votes is not None else None, run_id, now, error))


# ---- the user's decisions ----

def info(con, h):
    """What automatic rotation did or suggests for a photo, for the viewer; None if it never looked at it."""
    r = con.execute("SELECT state, turns, prev, run, at, votes FROM main.rot_auto WHERE hash = ?", (h,)).fetchone()
    if r is None:
        return None
    # clear: the faces agree (a suggestion only because the run was told to turn nothing)
    clear = bool(r[5]) and decide(json.loads(r[5]))[0] == "turn"
    return {"state": r[0], "turns": r[1], "prev": r[2], "run": r[3], "at": r[4], "clear": clear}


def _row(con, h):
    r = con.execute("SELECT state, turns, prev FROM main.rot_auto WHERE hash = ?", (h,)).fetchone()
    if r is None:
        raise LookupError("automatic rotation never looked at this photo")
    return r


def undo(con, h):
    """Undo an automatic turn (back to the rotation before it), or dismiss a suggestion. Remembered: later runs
    leave the photo alone. Returns the rotation now shown."""
    state, turns, prev = _row(con, h)
    if state == "applied":
        _set_rotation(con, h, prev, time.time())
    elif state != "check":
        raise ValueError("nothing automatic to undo on this photo")
    con.execute("UPDATE main.rot_auto SET state = 'rejected', at = ? WHERE hash = ?", (time.time(), h))
    con.commit()
    return rotations.get(con, h)


def accept(con, h):
    """Turn a photo as the faces suggest (a photo in "Check rotation"). Returns the rotation now shown."""
    state, turns, _ = _row(con, h)
    if state != "check":
        raise ValueError("no suggestion to accept on this photo")
    prev = rotations.get(con, h)
    now = time.time()
    _set_rotation(con, h, turns, now)
    con.execute("UPDATE main.rot_auto SET state = 'accepted', prev = ?, at = ? WHERE hash = ?", (prev, now, h))
    con.commit()
    return rotations.get(con, h)


def user_turned(con, h):
    """The user turned the photo by hand: that decision wins, the automatic one is forgotten (it leaves the queues
    and later runs skip the photo). Called before the commit of rotations.put()."""
    con.execute("UPDATE main.rot_auto SET state = 'user', at = ? WHERE hash = ? AND state IN ('applied', 'check')",
                (time.time(), h))


def undo_run(con, run_id):
    """Undo every turn of one run that is still as the run left it. Returns how many photos went back."""
    rows = con.execute("SELECT r.hash, r.turns, r.prev, (SELECT t.turns FROM main.rotations t WHERE t.hash = r.hash) "
                       "FROM main.rot_auto r WHERE r.run = ? AND r.state = 'applied'", (run_id,)).fetchall()
    now = time.time()
    n = 0
    for h, turns, prev, current in rows:
        if (current or 0) != turns:
            continue
        _set_rotation(con, h, prev, now)
        con.execute("UPDATE main.rot_auto SET state = 'undone', at = ? WHERE hash = ?", (now, h))
        n += 1
    con.execute("UPDATE main.rot_auto SET state = 'undone', at = ? WHERE run = ? AND state = 'check'", (now, run_id))
    con.execute("UPDATE main.rot_runs SET undone = ? WHERE id = ?", (now, run_id))
    con.commit()
    return n


def summary(con):
    """Counts by state and the latest runs, for the sidebar and the command line."""
    states = dict(con.execute("SELECT state, COUNT(*) FROM main.rot_auto GROUP BY state").fetchall())
    runs = [{"id": r[0], "started": r[1], "finished": r[2], "looked": r[3], "turned": r[4], "to_check": r[5],
             "undone": r[6], "params": json.loads(r[7] or "{}"),
             "still_turned": con.execute("SELECT COUNT(*) FROM main.rot_auto WHERE run = ? AND state = 'applied'",
                                         (r[0],)).fetchone()[0]}
            for r in con.execute("SELECT id, started, finished, looked, turned, to_check, undone, params "
                                 "FROM main.rot_runs ORDER BY id DESC LIMIT 5")]
    return {"states": states, "looked": sum(states.values()), "runs": runs}


class AutoRotator:
    """One run at a time in the background of ``memento serve``, with its progress for the interface."""

    def __init__(self, db_path, runner=None, unavailable=""):
        self.db_path, self.runner = db_path, runner
        self.unavailable = unavailable or "no model runner: start memento serve with --worker or --models"
        self._lock = threading.Lock()
        self._thread = None
        self._stop = False
        self.current = None      # {"done", "total"} while a run goes on
        self.last = None         # numbers of the last run, or {"error"}

    def status(self):
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            return {"available": self.runner is not None, "reason": None if self.runner else self.unavailable,
                    "running": running, "progress": dict(self.current) if running and self.current else None,
                    "last": self.last}

    def start(self, **params):
        if self.runner is None:
            raise RuntimeError(self.unavailable)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("a run is going on already")
            self._stop = False
            self.current = {"done": 0, "total": 0}
            self._thread = threading.Thread(target=self._work, kwargs=params, name="autorotate", daemon=True)
            self._thread.start()

    def _work(self, **params):
        con = mdb.connect(self.db_path)
        try:
            def progress(done, total):
                self.current = {"done": done, "total": total}

            self.last = run(con, self.runner, log=log.info, progress=progress, stop=lambda: self._stop, **params)
        except Exception as err:  # noqa: BLE001  model or worker: shown in the interface
            log.exception("automatic rotation failed")
            self.last = {"error": "%s: %s" % (type(err).__name__, err)}
        finally:
            self.current = None
            con.close()

    def stop(self, timeout=None):
        self._stop = True
        t = self._thread
        if t is not None:
            t.join(timeout)
