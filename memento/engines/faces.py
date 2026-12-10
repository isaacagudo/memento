"""Faces and their references (ADR 0015).

The user marks the faces that matter in a photo and chooses, for each one, better faces of the same person to guide
its restoration. memento finds the faces of a photo when the viewer asks, and suggests references among the faces of
photos taken around the same time: the same person by SFace's identity vector, then the better, closer and
similarly posed faces first. Restored pictures can be references too, marked as such.

Faces are found by the runner that restores (the model worker, or this process), on the preview memento already
caches, turned the way the user shows the photo. Nothing is written outside memento.db.
"""

import collections
import io
import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timedelta

from .. import db as mdb
from . import preview, rotations

log = logging.getLogger("memento.faces")

SAME = 0.363          # SFace cosine similarity above which OpenCV counts two faces as the same person
POSSIBLE = 0.25       # below SAME: shown as a possible match (a small or blurred face scores lower)
WEAK = 0.0            # "show weaker matches": every person around
GUESS_MARGIN = 0.05   # a person this far ahead of the next one is the "best guess" even with a weak match
MAX_WINDOW = 400      # photos analysed around one photo
MAX_SUGGESTIONS = 48
MAX_REFS = 8
CROP_PX = 192
THUMB_PX = 112        # small crops kept when a photo is analysed, for the People view (no preview needed)
JOB_SIDE = 1600       # restored pictures are reduced to this before looking for faces
RETRY_SECONDS = 10


# ---- geometry: fractions of the picture, quarter turns clockwise (ADR 0014) ----

def turn(u, v, turns):
    for _ in range(turns % 4):
        u, v = 1 - v, u
    return u, v


def turn_box(x, y, w, h, turns):
    (u1, v1), (u2, v2) = turn(x, y, turns), turn(x + w, y + h, turns)
    return min(u1, u2), min(v1, v2), abs(u2 - u1), abs(v2 - v1)


def turn_points(points, turns):
    out = []
    for i in range(0, len(points), 2):
        out.extend(turn(points[i], points[i + 1], turns))
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def quality(px, sharpness, yaw):
    """0-1: how much a face can give as a reference. Size counts most (a reference must be larger than the face
    it helps), then sharpness, then how frontal it is."""
    size = min(1.0, max(0.0, ((px or 0) - 24) / (128 - 24)))
    sharp = min(1.0, max(0.0, (math.log10((sharpness or 0) + 1) - 0.8) / 1.7))
    frontal = min(1.0, max(0.0, 1 - abs(yaw or 0) / 0.6))
    return round(0.5 * size + 0.3 * sharp + 0.2 * frontal, 2)


def _group(sim, threshold=SAME):
    """Faces that match each other (single link at SAME): one list of indexes per presumed person."""
    n = len(sim)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                parent[root(i)] = root(j)
    out = collections.defaultdict(list)
    for i in range(n):
        out[root(i)].append(i)
    return list(out.values())


def _vec(blob):
    import numpy as np
    return np.frombuffer(blob, np.float32)


def _date(s):
    try:
        return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S") if s else None
    except ValueError:
        return None


FACE_COLS = "id, hash, job, x, y, w, h, points, px, score, sharpness, yaw, roll, embedding"


def _face(r):
    d = dict(zip(("id", "hash", "job", "x", "y", "w", "h", "points", "px", "score", "sharpness", "yaw", "roll",
                  "embedding"), r))
    d["points"] = json.loads(d["points"])
    d["quality"] = quality(d["px"], d["sharpness"], d["yaw"])
    return d


# ---- references sent with a restoration run (ADR 0016) ----

REF_FACE_PX = 400     # a reference larger than this (face width) is reduced before it is sent: the model sees 512 px
RUN_CROP_PX = 256     # face crops of restored pictures, for the comparison


def reference_plan(con, h):
    """{face id: [reference face ids]} for the faces of photo h that have references, in the user's order."""
    plan = {}
    for face, ref in con.execute("SELECT r.face, r.ref FROM main.face_refs r JOIN main.faces f ON f.id = r.face "
                                 "WHERE f.hash = ? AND f.job = 0 ORDER BY r.face, r.added_at", (h,)):
        plan.setdefault(face, []).append(ref)
    return plan


def _face_picture(con, db_path, f, cache):
    """The full picture a face was found in: the original (upright, before the user's rotation) or the restored
    file. Read once per run (cache)."""
    from PIL import Image

    key = (f["hash"], f["job"])
    if key not in cache:
        if f["job"]:
            rel = con.execute("SELECT file FROM main.res_jobs WHERE id = ?", (f["job"],)).fetchone()
            if not rel or not rel[0]:
                raise LookupError("its restored picture was deleted")
            im = Image.open(os.path.join(mdb.restored_dir(db_path), rel[0]))
        else:
            row = con.execute("SELECT kind, orientation FROM inv.media WHERE hash = ?", (f["hash"],)).fetchone()
            data = preview.read_copy(con, f["hash"]) if row else None
            if data is None:
                raise OSError("no copy of its photo is reachable now")
            im = preview.open_image(data, row[0], row[1])
        cache[key] = im.convert("RGB")
    return cache[key]


def reference_picture(con, db_path, f, cache=None):
    """A reference as sent to the worker: the full-size picture around the face (JPEG) and the face's five points
    in it, in pixels."""
    from PIL import Image

    im = _face_picture(con, db_path, f, {} if cache is None else cache)
    W, H = im.size
    fw = max(f["w"] * W, f["h"] * H)
    k = min(1.0, REF_FACE_PX / max(fw, 1.0))
    side = 2.5 * fw
    cx, cy = (f["x"] + f["w"] / 2) * W, (f["y"] + f["h"] / 2) * H
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    crop = im.crop((x0, y0, x0 + int(round(side)), y0 + int(round(side))))
    if k < 1:
        crop = crop.resize((max(1, int(crop.width * k)), max(1, int(crop.height * k))), Image.LANCZOS)
    p = f["points"]
    points = [[round((p[i] * W - x0) * k, 2), round((p[i + 1] * H - y0) * k, 2)] for i in range(0, 10, 2)]
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=95)
    return buf.getvalue(), points


def build_references(con, db_path, h, plan, turns, width, height):
    """The References for a run on photo h turned 'turns' and sent at width x height, from its plan
    ({face id: [ref ids]}). A reference that cannot be read is left out (logged); so is a face left without any."""
    from ..restore.engine import References

    refs, cache = References(), {}
    for face_id, ref_ids in plan.items():
        r = con.execute("SELECT %s FROM main.faces WHERE id = ? AND hash = ? AND job = 0" % FACE_COLS,
                        (face_id, h)).fetchone()
        if r is None:
            log.info("restoration: face %s is no longer in this photo", face_id)
            continue
        pts = turn_points(_face(r)["points"], turns)
        keys = []
        for ref_id in ref_ids:
            key = str(ref_id)
            if key not in refs.pictures:
                try:
                    rr = con.execute("SELECT %s FROM main.faces WHERE id = ?" % FACE_COLS, (ref_id,)).fetchone()
                    if rr is None:
                        raise LookupError("it was deleted")
                    data, points = reference_picture(con, db_path, _face(rr), cache)
                except (LookupError, OSError, ValueError) as err:
                    log.warning("restoration: reference face %s left out: %s", ref_id, err)
                    continue
                refs.pictures[key] = {"data": data, "points": points}
            keys.append(key)
        if keys:
            refs.faces.append({"points": [[round(pts[i] * width, 2), round(pts[i + 1] * height, 2)]
                                          for i in range(0, 10, 2)], "refs": keys})
    return refs


class FaceIndex:
    """Finds faces through the runner, stores them, and suggests references. Photos around a face are analysed by
    one background thread, nearest first."""

    def __init__(self, db_path, runner=None, unavailable="restoration is not set up"):
        self.db_path, self.runner, self.unavailable = os.path.abspath(db_path), runner, unavailable
        self._queue = collections.deque()
        self._queued = set()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        self._stop = False
        self.done, self.failed, self.current, self.waiting = 0, 0, None, None
        self._originals = {}     # hash -> the full-size original whose faces are being compared

    # ---- status ----

    def status(self):
        if self.runner is None:
            return {"available": False, "reason": self.unavailable}
        with self._lock:
            return {"available": True, "queued": len(self._queue) + (1 if self.current else 0), "done": self.done,
                    "failed": self.failed, "waiting": self.waiting}

    def _runner(self):
        if self.runner is None:
            raise RuntimeError(self.unavailable)
        return self.runner

    # ---- analysing one picture ----

    def picture(self, con, h, keep=True):
        """(the picture whose faces are looked for: the preview as the user shows the photo now, and that rotation).
        keep=False does not write the preview to the cache (a scan of every photo). Picture None: no copy is
        reachable."""
        row = con.execute("SELECT kind, orientation FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise LookupError("unknown asset")
        turns = rotations.get(con, h)
        if keep:
            path = preview.get_preview(con, self.db_path, h, row[0], row[1], turns)
            if path is None:
                return None, turns
            with open(path, "rb") as f:
                return f.read(), turns
        return preview.preview_bytes(con, self.db_path, h, row[0], row[1], turns), turns

    def scan_photo(self, con, h, force=False, picture=None):
        """Find the faces of a photo, as the user shows it now. Returns False when they are already known.
        picture: what picture() returned, read beforehand (a scan reads the next photos while one is analysed)."""
        row = con.execute("SELECT kind, orientation, width, height FROM inv.media WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise LookupError("unknown asset")
        kind, orientation, width, height = row
        if kind not in ("image", "raw"):
            raise ValueError("only photos have faces to find")
        turns = rotations.get(con, h)
        rec = con.execute("SELECT rotation, error FROM main.face_scans WHERE hash = ? AND job = 0", (h,)).fetchone()
        if rec and rec[0] == turns and not rec[1] and not force:
            return False
        runner = self._runner()
        if picture is None or picture[1] != turns:
            picture = self.picture(con, h)
        data = picture[0]
        if data is None:
            self._record(con, h, 0, turns, None, "no copy of this photo is reachable now")
            raise OSError("no copy of this photo is reachable now")
        out = runner.faces(data)
        if width and height and (orientation or 1) >= 5:
            width, height = height, width                 # as the photo's own orientation shows it
        full_w = (height if turns % 2 else width) or out["width"]     # as the user's rotation shows it
        back = (4 - turns) % 4
        found = []
        for f in out["faces"]:
            x, y, w, hh = turn_box(*f["box"], back)
            found.append(dict(f, box=(x, y, w, hh), points=turn_points(f["points"], back),
                              px=round(f["box"][2] * full_w)))
        ids = self._store(con, h, 0, turns, found)
        self._save_thumbs(data, out["faces"], ids, back)
        return True

    def thumb_path(self, face_id):
        return os.path.join(mdb.cache_dir(self.db_path), "faces", "%03d" % (face_id % 1000), "%d.webp" % face_id)

    def _save_thumbs(self, data, analysed, ids, back):
        """Small crops of the faces just found, in the photo's own frame (before the user's rotation, like the
        boxes): the People view shows thousands of faces without reading any photo again."""
        from PIL import Image

        try:
            im = Image.open(io.BytesIO(data)).convert("RGB")
        except OSError as err:
            log.info("faces: no thumbnails: %s", err)
            return
        W, H = im.size
        for f, face_id in zip(analysed, ids):
            x, y, w, h = f["box"]
            side = 1.7 * max(w * W, h * H)
            cx, cy = (x + w / 2) * W, (y + h / 2) * H
            box = tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
            out = rotations.apply(im.crop(box).resize((THUMB_PX, THUMB_PX), Image.LANCZOS), back)
            buf = io.BytesIO()
            out.save(buf, "WEBP", quality=80)
            preview._write(self.thumb_path(face_id), buf.getvalue())

    def thumb(self, con, face_id):
        """A small crop of a face (WebP), upright as its photo is shown now: the one kept when it was found, or
        made now from its photo's preview (and kept)."""
        from PIL import Image

        f = self.face(con, face_id)
        if f["job"]:
            return self.crop(con, face_id)
        path = self.thumb_path(face_id)
        if not os.path.isfile(path):
            im = Image.open(io.BytesIO(self.crop(con, face_id, 0))).resize((THUMB_PX, THUMB_PX), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "WEBP", quality=80)
            preview._write(path, buf.getvalue())
        turns = rotations.get(con, f["hash"])
        with open(path, "rb") as fh:
            data = fh.read()
        return rotations.rotate_webp(data, turns, 80) if turns else data

    def scan_job(self, con, job_id):
        """Find the faces of a restored picture (frame: the file as it is)."""
        from PIL import Image

        job = con.execute("SELECT hash, file, width, status FROM main.res_jobs WHERE id = ?", (job_id,)).fetchone()
        if job is None or job[3] != "done" or not job[1]:
            raise LookupError("no restored picture for this run")
        h, rel, width, _ = job
        path = os.path.join(mdb.restored_dir(self.db_path), rel)
        runner = self._runner()
        im = Image.open(path)
        im.draft("RGB", (JOB_SIDE, JOB_SIDE))
        im = im.convert("RGB")
        im.thumbnail((JOB_SIDE, JOB_SIDE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        out = runner.faces(buf.getvalue())
        found = [dict(f, box=tuple(f["box"]), px=round(f["box"][2] * (width or out["width"]))) for f in out["faces"]]
        self._store(con, h, job_id, 0, found)

    def _record(self, con, h, job, turns, n, error=None):
        con.execute("INSERT INTO main.face_scans(hash, job, rotation, scanned, faces, error) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(hash, job) DO UPDATE SET rotation = excluded.rotation, scanned = excluded.scanned, "
                    "faces = excluded.faces, error = excluded.error", (h, job, turns, time.time(), n, error))
        con.commit()

    def _store(self, con, h, job, turns, found):
        """Replace the faces of one picture, keeping the id (and so the decisions) of a face found again at the
        same place. A face that is no longer found is kept if it carries a decision."""
        import base64

        old = [_face(r) for r in con.execute("SELECT %s FROM main.faces WHERE hash = ? AND job = ?" % FACE_COLS,
                                             (h, job))]
        used = set()
        ids = [None] * len(found)
        for k, f in sorted(enumerate(found), key=lambda kf: -kf[1]["box"][2] * kf[1]["box"][3]):
            best, best_iou = None, 0.4
            for o in old:
                if o["id"] in used:
                    continue
                v = iou(f["box"], (o["x"], o["y"], o["w"], o["h"]))
                if v > best_iou:
                    best, best_iou = o, v
            vals = (*f["box"], json.dumps([round(p, 5) for p in f["points"]]), f["px"], f.get("score"),
                    f.get("sharpness"), f.get("yaw"), f.get("roll"), base64.b64decode(f["embedding"]))
            if best:
                used.add(best["id"])
                con.execute("UPDATE main.faces SET x=?, y=?, w=?, h=?, points=?, px=?, score=?, sharpness=?, yaw=?, "
                            "roll=?, embedding=? WHERE id = ?", (*vals, best["id"]))
                ids[k] = best["id"]
            else:
                ids[k] = con.execute("INSERT INTO main.faces(hash, job, x, y, w, h, points, px, score, sharpness, yaw, "
                                     "roll, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                     (h, job, *vals)).lastrowid
        for o in old:
            if o["id"] not in used and not self._has_decision(con, o["id"]):
                con.execute("DELETE FROM main.faces WHERE id = ?", (o["id"],))
        self._record(con, h, job, turns, len(found))
        return ids

    @staticmethod
    def _has_decision(con, face_id):
        return con.execute("SELECT 1 FROM main.face_marks WHERE face = ? UNION ALL SELECT 1 FROM main.face_refs "
                           "WHERE face = ? OR ref = ? LIMIT 1", (face_id, face_id, face_id)).fetchone() is not None

    # ---- what the viewer shows ----

    def photo_faces(self, con, h):
        """The faces of a photo, boxes as the user shows it now, left to right, with the decisions on each."""
        turns = rotations.get(con, h)
        rec = con.execute("SELECT rotation, scanned, error FROM main.face_scans WHERE hash = ? AND job = 0",
                          (h,)).fetchone()
        out = {"scanned": rec is not None and not rec[2], "stale": bool(rec and rec[0] != turns),
               "error": rec[2] if rec else None, "rotation": turns, "faces": []}
        marks = {r[0] for r in con.execute("SELECT m.face FROM main.face_marks m JOIN main.faces f ON f.id = m.face "
                                           "WHERE f.hash = ? AND f.job = 0", (h,))}
        refs = collections.defaultdict(list)
        for face, ref in con.execute("SELECT r.face, r.ref FROM main.face_refs r JOIN main.faces f ON f.id = r.face "
                                     "WHERE f.hash = ? AND f.job = 0 ORDER BY r.added_at", (h,)):
            refs[face].append(ref)
        for r in con.execute("SELECT %s FROM main.faces WHERE hash = ? AND job = 0" % FACE_COLS, (h,)):
            f = _face(r)
            x, y, w, hh = turn_box(f["x"], f["y"], f["w"], f["h"], turns)
            out["faces"].append({"id": f["id"], "box": [round(v, 5) for v in (x, y, w, hh)], "px": f["px"],
                                 "quality": f["quality"], "yaw": f["yaw"],
                                 "sideways": f["roll"] is not None and 45 < abs(f["roll"]) < 135 and rec[0] == turns,
                                 "important": f["id"] in marks, "refs": refs.get(f["id"], [])})
        out["faces"].sort(key=lambda f: (f["box"][0], f["box"][1]))
        return out

    def face(self, con, face_id):
        r = con.execute("SELECT %s FROM main.faces WHERE id = ?" % FACE_COLS, (face_id,)).fetchone()
        if r is None:
            raise LookupError("unknown face")
        return _face(r)

    def mark(self, con, face_id, important):
        self.face(con, face_id)
        if important:
            con.execute("INSERT OR IGNORE INTO main.face_marks(face, decided_at) VALUES (?, ?)", (face_id, time.time()))
        else:
            con.execute("DELETE FROM main.face_marks WHERE face = ?", (face_id,))
        con.commit()
        return bool(important)

    def set_refs(self, con, face_id, refs):
        """The references of a face, in the user's order (replaces the previous choice)."""
        target = self.face(con, face_id)
        refs = list(dict.fromkeys(int(r) for r in refs))
        if len(refs) > MAX_REFS:
            raise ValueError("up to %d references per face" % MAX_REFS)
        for r in refs:
            if r == face_id:
                raise ValueError("a face cannot be its own reference")
            ref = self.face(con, r)
            if ref["hash"] == target["hash"] and ref["job"] == 0:
                raise ValueError("another face of the same photo is another person")
        now = time.time()
        con.execute("DELETE FROM main.face_refs WHERE face = ?", (face_id,))
        con.executemany("INSERT INTO main.face_refs(face, ref, added_at) VALUES (?, ?, ?)",
                        [(face_id, r, now + i * 1e-3) for i, r in enumerate(refs)])
        if refs:
            con.execute("INSERT OR IGNORE INTO main.face_marks(face, decided_at) VALUES (?, ?)", (face_id, now))
        con.commit()
        return refs

    def forget_job(self, con, job_id):
        """A restored picture was deleted: its faces, and their use as references, go too."""
        ids = [r[0] for r in con.execute("SELECT id FROM main.faces WHERE job = ?", (job_id,))]
        con.executemany("DELETE FROM main.face_refs WHERE ref = ?", [(i,) for i in ids])
        con.execute("DELETE FROM main.faces WHERE job = ?", (job_id,))
        con.execute("DELETE FROM main.face_scans WHERE job = ?", (job_id,))
        con.commit()
        return len(ids)

    # ---- photos around a photo ----

    def window(self, con, h, days):
        """{hash: date} of the photos around h: dated ones within +-days, nearest first; for a photo without a
        date, the photos of its folder. At most MAX_WINDOW."""
        row = con.execute("SELECT date, sort_path FROM main.cat_assets WHERE hash = ?", (h,)).fetchone()
        if row is None:
            raise LookupError("unknown asset")
        date, sort_path = row
        base = "SELECT hash, date FROM main.cat_assets WHERE kind IN ('image', 'raw') AND nonpersonal = 0 AND "
        center = _date(date)
        if center:
            lo, hi = center - timedelta(days=days), center + timedelta(days=days)
            rows = con.execute(base + "day BETWEEN ? AND ? AND date IS NOT NULL",
                               (lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"))).fetchall()
            rows.sort(key=lambda r: abs(((_date(r[1]) or center) - center).total_seconds()))
        elif sort_path:
            folder = os.path.dirname(sort_path.rstrip("/"))
            like = folder.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
            rows = con.execute(base + "sort_path LIKE ? ESCAPE '\\' ORDER BY sort_path", (like,)).fetchall()
        else:
            rows = []
        out = {h: date}
        for hh, d in rows:
            if len(out) >= MAX_WINDOW:
                break
            out.setdefault(hh, d)
        return out

    def queue_window(self, con, face_id, days):
        """Analyse, in the background, the photos (and their restored pictures) around a face's photo that are not
        analysed yet. Returns how many were queued."""
        self._runner()
        target = self.face(con, face_id)
        win = self.window(con, target["hash"], days)
        todo = [("photo", h) for h in self._unscanned(con, win)]
        todo += [("job", j) for (j,) in con.execute(
            "SELECT j.id FROM main.res_jobs j LEFT JOIN main.face_scans s ON s.hash = j.hash AND s.job = j.id "
            "WHERE j.status = 'done' AND j.file IS NOT NULL AND j.hash != ? AND s.hash IS NULL "
            "AND j.hash IN (SELECT value FROM json_each(?))", (target["hash"], json.dumps(list(win))))]
        n = 0
        with self._lock:
            for item in todo:
                if item not in self._queued:
                    self._queued.add(item)
                    self._queue.append(item)
                    n += 1
        if n:
            self._start()
            self._wake.set()
        return n

    @staticmethod
    def _unscanned(con, win):
        done = {h: (t, e) for h, t, e in con.execute(
            "SELECT s.hash, s.rotation, s.error FROM main.face_scans s WHERE s.job = 0 AND s.hash IN "
            "(SELECT value FROM json_each(?))", (json.dumps(list(win)),))}
        turned = dict(con.execute("SELECT hash, turns FROM main.rotations WHERE hash IN (SELECT value FROM json_each(?))",
                                  (json.dumps(list(win)),)).fetchall())
        # an error is final for the background pass (no copy reachable, unreadable picture): the viewer can retry
        return [h for h in win if h not in done or (done[h][0] != turned.get(h, 0) and not done[h][1])]

    def suggestions(self, con, face_id, days=30, weak=False):
        """Faces that may be the same person, around the face's photo, best references first; and the references
        already chosen (wherever they come from)."""
        import numpy as np

        target = self.face(con, face_id)
        win = self.window(con, target["hash"], days)
        center = _date(win.get(target["hash"]))
        chosen = [r for (r,) in con.execute("SELECT ref FROM main.face_refs WHERE face = ? ORDER BY added_at",
                                            (face_id,))]
        rows = [_face(r) for r in con.execute(
            "SELECT %s FROM main.faces f WHERE f.hash IN (SELECT value FROM json_each(?)) AND f.hash != ? AND "
            "(f.job = 0 OR EXISTS (SELECT 1 FROM main.res_jobs j WHERE j.id = f.job AND j.status = 'done'))"
            % ", ".join("f." + c.strip() for c in FACE_COLS.split(",")), (json.dumps(list(win)), target["hash"]))]
        extra = [r for r in chosen if r not in {f["id"] for f in rows}]
        for r in extra:
            try:
                rows.append(dict(self.face(con, r), outside=True))
            except LookupError:
                pass
        dates = dict(con.execute("SELECT hash, date FROM main.cat_assets WHERE hash IN (SELECT value FROM json_each(?))",
                                 (json.dumps(sorted({f["hash"] for f in rows})),)).fetchall())
        tvec = _vec(target["embedding"])
        # The faces around are grouped by person first: good faces of one person match each other well, while a
        # small or blurred face matches each of them only weakly. Comparing the face with a whole group (its best
        # matches in it) ranks people more reliably than any single comparison.
        vecs = np.stack([_vec(f["embedding"]) for f in rows]) if rows else np.zeros((0, 128), np.float32)
        sims = vecs @ tvec
        groups = _group(vecs @ vecs.T) if rows else []
        gsim = [float(np.mean(sorted(sims[g], reverse=True)[:3])) for g in groups]
        order = sorted(range(len(groups)), key=lambda k: -gsim[k])
        best_margin = gsim[order[0]] - (gsim[order[1]] if len(order) > 1 else 0) if order else 0
        floor = WEAK if weak else POSSIBLE
        items = []
        for rank, k in enumerate(order):
            g, gs = groups[k], gsim[order[rank]]
            if gs >= SAME:
                match = "likely"
            elif gs >= POSSIBLE:
                match = "possible"
            elif rank == 0 and best_margin >= GUESS_MARGIN:
                match = "best guess"     # weak for a poor face, but clearly ahead of every other person
            else:
                match = "weak"
            for i in g:
                f = rows[i]
                sim = float(sims[i])
                if gs < floor and match != "best guess" and f["id"] not in chosen:
                    continue
                d = _date(dates.get(f["hash"]))
                delta = (d - center).total_seconds() / 86400 if d and center else None
                pose = 1 - min(1.0, abs((f["yaw"] or 0) - (target["yaw"] or 0)) / 0.5)
                near = 1 - min(1.0, abs(delta) / max(days, 1)) if delta is not None else 0.5
                score = 0.25 * f["quality"] + 0.1 * pose + 0.1 * near + 0.1 * sim - (0.08 if f["job"] else 0)
                items.append({"id": f["id"], "hash": f["hash"], "job": f["job"], "date": dates.get(f["hash"]),
                              "days": round(delta, 1) if delta is not None else None, "similarity": round(sim, 3),
                              "person": rank + 1, "person_similarity": round(gs, 3), "match": match,
                              "quality": f["quality"], "px": f["px"], "yaw": f["yaw"], "restored": bool(f["job"]),
                              "better": f["quality"] > target["quality"], "chosen": f["id"] in chosen,
                              "outside": bool(f.get("outside")), "score": round(score, 3)})
        items.sort(key=lambda i: (i["person"], -i["score"]))
        picked = {i["id"]: i for i in items if i["chosen"]}
        shown = items[:MAX_SUGGESTIONS]
        unscanned = len(self._unscanned(con, win))
        return {"face": {"id": target["id"], "hash": target["hash"], "quality": target["quality"], "px": target["px"],
                         "yaw": target["yaw"]},
                "chosen": [picked[r] for r in chosen if r in picked],
                "suggestions": shown,
                "window": {"days": days, "dated": center is not None, "photos": len(win), "unscanned": unscanned},
                "status": self.status()}

    # ---- face crops ----

    def crop(self, con, face_id, turns=None):
        """WebP of a face with some margin, upright as the user shows its photo (or as its restored picture is)."""
        from PIL import Image

        f = self.face(con, face_id)
        if f["job"]:
            rel = con.execute("SELECT file FROM main.res_jobs WHERE id = ?", (f["job"],)).fetchone()
            if not rel or not rel[0]:
                raise LookupError("the restored picture of this face was deleted")
            im = Image.open(os.path.join(mdb.restored_dir(self.db_path), rel[0]))
            full_w = im.width
            k = min(1.0, 4 * CROP_PX / max(1.0, f["w"] * full_w))
            im.draft("RGB", (int(im.width * k) + 1, int(im.height * k) + 1))
            turns = 0
        else:
            row = con.execute("SELECT kind, orientation FROM inv.media WHERE hash = ?", (f["hash"],)).fetchone()
            path = preview.get_preview(con, self.db_path, f["hash"], row[0], row[1]) if row else None
            if path is None:
                raise OSError("no copy of this photo is reachable now")
            im = Image.open(path)
            turns = rotations.get(con, f["hash"]) if turns is None else turns
        im = im.convert("RGB")
        W, H = im.size
        side = 1.7 * max(f["w"] * W, f["h"] * H)
        cx, cy = (f["x"] + f["w"] / 2) * W, (f["y"] + f["h"] / 2) * H
        box = tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
        out = im.crop(box).resize((CROP_PX, CROP_PX), Image.LANCZOS)
        out = rotations.apply(out, turns)
        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=85)
        return buf.getvalue()

    def run_crop(self, con, job_id, face_id, turns=None, size=RUN_CROP_PX):
        """WebP of a face of a photo in one of its restored pictures (at the place the face has in the photo, as
        the run turned it), or in the full-size original when job_id is 0 (turned 'turns', default the user's
        rotation): for comparing results face by face."""
        from PIL import Image

        f = self.face(con, face_id)
        if f["job"]:
            raise ValueError("not a face of an original photo")
        after = 0
        if job_id:
            job = con.execute("SELECT hash, file, rotation FROM main.res_jobs WHERE id = ?", (job_id,)).fetchone()
            if job is None or job[0] != f["hash"] or not job[1]:
                raise LookupError("no restored picture of this face's photo")
            im = Image.open(os.path.join(mdb.restored_dir(self.db_path), job[1]))
            turns = job[2] or 0
        else:
            with self._lock:
                cached = self._originals.get(f["hash"])
            if cached is None:
                cached = _face_picture(con, self.db_path, f, {})
                with self._lock:
                    self._originals = {f["hash"]: cached}   # the photo being compared, kept while its faces load
            im = cached
            after = rotations.get(con, f["hash"]) if turns is None else turns
            turns = 0
        x, y, w, h = turn_box(f["x"], f["y"], f["w"], f["h"], turns)
        W, H = im.size
        side = 1.7 * max(w * W, h * H)
        cx, cy = (x + w / 2) * W, (y + h / 2) * H
        box = tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
        out = rotations.apply(im.convert("RGB").crop(box).resize((size, size), Image.BICUBIC), after)
        buf = io.BytesIO()
        out.save(buf, "WEBP", quality=90)
        return buf.getvalue()

    # ---- background analysis of the photos around a face ----

    def _start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop = False
                self._thread = threading.Thread(target=self._loop, name="memento-faces", daemon=True)
                self._thread.start()

    def stop(self, timeout=None):
        self._stop = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)

    def _loop(self):
        con = mdb.connect(self.db_path)
        try:
            while not self._stop:
                with self._lock:
                    item = self._queue[0] if self._queue else None
                if item is None:
                    self._wake.wait(30)
                    self._wake.clear()
                    continue
                ready = getattr(self.runner, "ready", None)
                why = ready() if ready else None
                if why:
                    if why != self.waiting:
                        log.warning("faces wait: %s", why)
                    self.waiting = why
                    self._wake.wait(RETRY_SECONDS)
                    self._wake.clear()
                    continue
                self.waiting = None
                with self._lock:
                    self._queue.popleft()
                    self.current = item
                try:
                    if item[0] == "photo":
                        self.scan_photo(con, item[1])
                    else:
                        self.scan_job(con, item[1])
                    self.done += 1
                except Exception as err:  # noqa: BLE001  one unreadable picture must not stop the others
                    self.failed += 1
                    log.info("faces: %s %s: %s", item[0], str(item[1])[:12], err)
                    if item[0] == "photo":
                        try:
                            self._record(con, item[1], 0, rotations.get(con, item[1]), None, str(err) or "failed")
                        except Exception:  # noqa: BLE001
                            pass
                finally:
                    with self._lock:
                        self.current = None
                        self._queued.discard(item)
        finally:
            con.close()
