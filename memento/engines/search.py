"""Scene search (ADR 0024): find photos and videos from a sentence, in Spanish, English or another language.

``index`` embeds archivero's 320 px thumbnails (photos, RAW previews and the frame archivero keeps for each video)
with SigLIP 2, on this computer or on ``memento worker``, and keeps one float16 vector per asset in vis_embeddings,
next to CLIP's. ``search`` takes the exact filters out of the sentence (engines/query.py: dates, videos), narrows the
collection with SQL, then ranks what is left by how well its picture matches the rest of the sentence. Every vector
of the model is held in memory (about 1.5 KB per asset: 38 MB for 25,000), and comparing them all takes
milliseconds, so there is no approximate index.

Videos (ADR 0026): ``index`` also embeds every frame of the strip that ``memento videos --scan`` keeps
(engines/videos.py). A video's score is its best frame's (or its own thumbnail's, if better), and its result says
when: the best moment and the runs of frames that match ("moments").

Each sentence leans towards some pictures more than others whatever they show, so results are judged by how far a
picture's similarity stands above the median similarity of the whole collection to that sentence (its margin), not
by a fixed similarity. Results from ``likely`` (meta search_likely) are the matches; those down to ``floor`` (meta
search_floor) are shown after them as less likely. SigLIP's sigmoid also gives each result the model's own chance
that the sentence describes the picture, shown as is. Nothing here reads or writes the backups.
"""

import os
import threading
import time

import numpy as np

from .. import db as mdb
from ..vision import siglip
from . import catalog, query, videos
from .vision import _blob, _read

MODEL = siglip.MODEL
KINDS = ("image", "raw", "video")
LIKELY = 0.06        # default margin over the median similarity from which a result counts as a match
FLOOR = 0.035        # default margin under which a result is not shown at all
MAX_RESULTS = 1000
MAX_MOMENTS = 8      # moments listed for a video in a result
SIMILAR_MARGIN = 0.10  # "similar photos": least similarity above the median similarity of the collection to the photo


class SearchUnavailable(Exception):
    """No way to read the sentence: neither the text model here nor a worker."""


def pending(con, everything=False, retry=False):
    """[(hash, thumbnail path)] of the assets with a thumbnail and no search vector yet."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    done = "e.vec IS NOT NULL" if retry else "1"
    return con.execute(
        "SELECT a.hash, m.thumb FROM main.cat_assets a JOIN inv.media m ON m.hash = a.hash "
        "WHERE a.kind IN ('image', 'raw', 'video') AND m.thumb IS NOT NULL AND m.thumb <> '' %s"
        "AND NOT EXISTS (SELECT 1 FROM main.vis_embeddings e WHERE e.hash = a.hash AND e.model = ? AND %s) "
        "ORDER BY a.hash" % (cond, done), (MODEL,)).fetchall()


def index(con, runner, batch=64, limit=0, everything=False, retry=False, log=print):
    """Search vectors of the assets that have none. Returns {"done", "failed", "seconds"}; commits every batch, so
    it can be stopped and run again."""
    root = mdb.thumbs_dir(mdb.get_meta(con, "inventory"))
    todo = pending(con, everything, retry)
    if limit:
        todo = todo[:limit]
    t0, done, failed, shown, t1 = time.time(), 0, 0, -1, time.time()
    if todo:
        log("%d photos and videos to index" % len(todo))
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        blobs, rows, missing = [], [], []
        for h, rel in part:
            try:
                blobs.append(_read(root, rel))
                rows.append(h)
            except OSError as err:
                missing.append((h, "%s: %s" % (type(err).__name__, err)))
        vecs, errors = runner.embed(blobs, MODEL) if blobs else (np.zeros((0, 0), np.float32), [])
        now = time.time()
        out = [(h, MODEL, None if err else _blob(v), err, now) for h, v, err in zip(rows, vecs, errors)]
        out += [(h, MODEL, None, err, now) for h, err in missing]
        con.executemany("INSERT OR REPLACE INTO main.vis_embeddings(hash, model, vec, error, at) VALUES (?,?,?,?,?)",
                        out)
        con.commit()
        bad = sum(1 for r in out if r[2] is None)
        failed += bad
        done += len(out) - bad
        n = start + len(part)
        if start == 0:
            t1 = time.time()   # the first batch also loads the model (CoreML compiles it once)
        pct = int(100 * n / len(todo))
        if pct // 10 != shown // 10:
            shown = pct
            left = ""
            if len(part) < n < len(todo):
                left = ", about %.0f s left" % ((time.time() - t1) / (n - len(part)) * (len(todo) - n))
            log("  %d/%d (%d%%), %.0f s%s" % (n, len(todo), pct, time.time() - t0, left))
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def pending_frames(con, everything=False, retry=False):
    """[(hash, idx)] of the strip frames without a search vector yet."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    done = "e.vec IS NOT NULL" if retry else "1"
    return con.execute(
        "SELECT fr.hash, fr.idx FROM main.vid_frames fr JOIN main.cat_assets a ON a.hash = fr.hash "
        "WHERE 1 %s AND NOT EXISTS (SELECT 1 FROM main.vid_frame_vecs e WHERE e.hash = fr.hash AND e.idx = fr.idx "
        "AND e.model = ? AND %s) ORDER BY fr.hash, fr.idx" % (cond, done), (MODEL,)).fetchall()


def index_frames(con, runner, batch=64, limit=0, everything=False, retry=False, log=print):
    """Search vectors of the video frames that have none (the strips of ``memento videos --scan``). Same return
    and resumability as index()."""
    db_path = videos.db_path_of(con)
    todo = pending_frames(con, everything, retry)
    if limit:
        todo = todo[:limit]
    t0, done, failed, shown, t1 = time.time(), 0, 0, -1, time.time()
    if todo:
        log("%d video frames to index" % len(todo))
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        blobs, rows, missing = [], [], []
        for h, i in part:
            try:
                with open(videos.frame_path(db_path, h, i), "rb") as fh:
                    blobs.append(fh.read())
                rows.append((h, i))
            except OSError as err:
                missing.append(((h, i), "%s: %s" % (type(err).__name__, err)))
        vecs, errors = runner.embed(blobs, MODEL) if blobs else (np.zeros((0, 0), np.float32), [])
        now = time.time()
        out = [(h, i, MODEL, None if err else _blob(v), err, now) for (h, i), v, err in zip(rows, vecs, errors)]
        out += [(h, i, MODEL, None, err, now) for (h, i), err in missing]
        con.executemany("INSERT OR REPLACE INTO main.vid_frame_vecs(hash, idx, model, vec, error, at) "
                        "VALUES (?,?,?,?,?,?)", out)
        con.commit()
        bad = sum(1 for r in out if r[3] is None)
        failed += bad
        done += len(out) - bad
        n = start + len(part)
        if start == 0:
            t1 = time.time()
        pct = int(100 * n / len(todo))
        if pct // 10 != shown // 10:
            shown = pct
            left = ""
            if len(part) < n < len(todo):
                left = ", about %.0f s left" % ((time.time() - t1) / (n - len(part)) * (len(todo) - n))
            log("  %d/%d (%d%%), %.0f s%s" % (n, len(todo), pct, time.time() - t0, left))
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def summary(con):
    """How much of the collection can be searched."""
    done, failed = con.execute("SELECT SUM(vec IS NOT NULL), SUM(vec IS NULL) FROM main.vis_embeddings "
                               "WHERE model = ?", (MODEL,)).fetchone()
    total = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE a.nonpersonal = 0 AND a.thumb = 1 "
                        "AND a.kind IN ('image', 'raw', 'video')").fetchone()[0]
    frames_done, frames_total = con.execute(
        "SELECT (SELECT COUNT(*) FROM main.vid_frame_vecs WHERE model = ? AND vec IS NOT NULL), "
        "(SELECT COUNT(*) FROM main.vid_frames)", (MODEL,)).fetchone()
    return {"model": MODEL, "indexed": done or 0, "failed": failed or 0, "indexable": total,
            "likely": cutoffs(con)[0], "frames": frames_done or 0, "frames_total": frames_total or 0,
            "videos": videos.summary(con)}


def cutoffs(con):
    """(likely, floor): the margins over the median similarity that separate matches, less likely results and
    the rest."""
    def num(key, default):
        try:
            v = float(mdb.get_meta(con, key) or default)
        except ValueError:
            return default
        return v if 0 <= v < 1 else default
    return num("search_likely", LIKELY), num("search_floor", FLOOR)


def set_cutoffs(con, likely=None, floor=None):
    for key, v in (("search_likely", likely), ("search_floor", floor)):
        if v is None:
            continue
        if not 0 <= v < 1:
            raise ValueError("%s is a margin of similarity between 0 and 1, not %s" % (key.split("_")[1], v))
        mdb.set_meta(con, key, repr(float(v)))
    con.commit()


class Vectors:
    """Every search vector of memento.db in one matrix, read again when the rows change."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stamp = None
        self.hashes, self.row, self.mat = [], {}, np.zeros((0, 0), np.float32)

    def get(self, con):
        stamp = tuple(con.execute("SELECT COUNT(*), MAX(at) FROM main.vis_embeddings WHERE model = ? "
                                  "AND vec IS NOT NULL", (MODEL,)).fetchone())
        with self._lock:
            if stamp != self._stamp:
                rows = con.execute("SELECT hash, vec FROM main.vis_embeddings WHERE model = ? AND vec IS NOT NULL "
                                   "ORDER BY hash", (MODEL,)).fetchall()
                self.hashes = [h for h, _ in rows]
                self.row = {h: i for i, h in enumerate(self.hashes)}
                self.mat = (np.stack([np.frombuffer(v, np.float16) for _, v in rows]).astype(np.float32)
                            if rows else np.zeros((0, 0), np.float32))
                self._stamp = stamp
            return self.hashes, self.row, self.mat


class FrameVectors:
    """Every search vector of video frames in one matrix, grouped by video (rows in hash, idx order), read again
    when the rows change."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stamp = None
        self.videos, self.group, self.starts, self.ends = [], {}, np.zeros(0, np.int64), np.zeros(0, np.int64)
        self.idx, self.t, self.mat = np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros((0, 0), np.float32)

    def get(self, con):
        stamp = tuple(con.execute("SELECT COUNT(*), MAX(at) FROM main.vid_frame_vecs WHERE model = ? "
                                  "AND vec IS NOT NULL", (MODEL,)).fetchone())
        with self._lock:
            if stamp != self._stamp:
                rows = con.execute(
                    "SELECT e.hash, e.idx, f.t, e.vec FROM main.vid_frame_vecs e JOIN main.vid_frames f "
                    "ON f.hash = e.hash AND f.idx = e.idx WHERE e.model = ? AND e.vec IS NOT NULL "
                    "ORDER BY e.hash, e.idx", (MODEL,)).fetchall()
                self.videos, starts = [], []
                for n, (h, _, _, _) in enumerate(rows):
                    if not self.videos or self.videos[-1] != h:
                        self.videos.append(h)
                        starts.append(n)
                self.group = {h: g for g, h in enumerate(self.videos)}
                self.starts = np.array(starts, np.int64)
                self.ends = np.append(self.starts[1:], len(rows)).astype(np.int64)
                self.idx = np.array([r[1] for r in rows], np.int64)
                self.t = np.array([r[2] for r in rows], np.float32)
                self.mat = (np.stack([np.frombuffer(r[3], np.float16) for r in rows]).astype(np.float32)
                            if rows else np.zeros((0, 0), np.float32))
                self._stamp = stamp
            return self

    def span(self, h):
        """(first row, end row) of a video's frames, or None."""
        g = self.group.get(h)
        return None if g is None else (int(self.starts[g]), int(self.ends[g]))


class Searcher:
    """Reads sentences into vectors: with the text model in this process when its files are in the models folder,
    otherwise on the model worker. Keeps the search vectors in memory, and each sentence's vector in memento.db."""

    def __init__(self, models=None, runner=None, provider="cpu", threads=0):
        self.models_folder, self.runner = models, runner
        self.provider, self.threads = provider, threads
        self.vectors = Vectors()
        self.frames = FrameVectors()
        self._local = None
        self._lock = threading.Lock()

    def _local_files(self):
        if not self.models_folder:
            return False
        from ..restore.models import MODELS, SEARCH_TEXT, SEARCH_TOKENIZER
        folder = os.path.expanduser(self.models_folder)
        return all(os.path.isfile(os.path.join(folder, MODELS[m].file)) for m in (SEARCH_TEXT, SEARCH_TOKENIZER))

    def where(self):
        """Where sentences are read: "this computer", "the worker" or None (search off)."""
        if self._local_files():
            return "this computer"
        if self.runner is not None:
            return "the worker"
        return None

    def _encode(self, text):
        if self._local_files():
            with self._lock:
                if self._local is None:
                    from ..restore.engine import Backend
                    from ..restore.models import ModelDir
                    self._local = siglip.Siglip(ModelDir(self.models_folder), Backend(self.provider, self.threads))
            return self._local.texts([text])[0]
        if self.runner is not None:
            return np.asarray(self.runner.embed_text([text], MODEL), np.float32)[0]
        raise SearchUnavailable("reading a search needs the SigLIP 2 text files (memento models get siglip2-b16) "
                                "or memento serve --worker URL")

    def text_vector(self, con, text):
        row = con.execute("SELECT vec FROM main.search_texts WHERE model = ? AND text = ?", (MODEL, text)).fetchone()
        if row:
            return np.frombuffer(row[0], np.float32).copy()
        vec = np.asarray(self._encode(text), np.float32)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        con.execute("INSERT OR REPLACE INTO main.search_texts(model, text, vec, at) VALUES (?,?,?,?)",
                    (MODEL, text, vec.tobytes(), time.time()))
        con.commit()
        return vec


def person_sql(group):
    """Photos with a face in one People group (ADR 0017)."""
    return ("EXISTS (SELECT 1 FROM main.faces f JOIN main.ppl_faces p ON p.face = f.id "
            "WHERE f.hash = a.hash AND f.job = 0 AND p.grp = ?)", [int(group)])


def _candidates(con, f, extra):
    where, args = f.where()
    conds, extra_args = [where], list(args)
    for cond, a in extra:
        conds.append(cond)
        extra_args += a
    return [r[0] for r in con.execute("SELECT a.hash FROM main.cat_assets a WHERE %s" % " AND ".join(conds),
                                      extra_args)]


def items(con, hashes):
    """Timeline items of these assets, in this order."""
    out = {}
    for i in range(0, len(hashes), 500):
        part = hashes[i:i + 500]
        for r in con.execute("SELECT %s FROM main.cat_assets a WHERE a.hash IN (%s)"
                             % (catalog.ASSET_COLS, ",".join("?" * len(part))), part):
            out[r[0]] = catalog._item(r)
    return [out[h] for h in hashes if h in out]


def _scores(con, searcher, vec, cands, skip=None):
    """How well each candidate matches a unit vector: (base, {hash: (cosine, best frame row or None)}, frame
    cosines, frames). base is the median similarity of every indexed asset (photos and videos' thumbnails) to the
    vector; a video counts with its best frame when that beats its thumbnail. skip: an asset left out."""
    hashes, row, mat = searcher.vectors.get(con)
    fv = searcher.frames.get(con)
    every = mat @ vec if len(hashes) else np.zeros(0, np.float32)
    fcos = fv.mat @ vec if len(fv.videos) else np.zeros(0, np.float32)
    if len(every):
        base = float(np.median(every))   # how much the vector leans to any picture of this collection
    elif len(fcos):
        base = float(np.median(fcos))
    else:
        return 0.0, {}, fcos, fv
    out = {}
    for h in cands:
        if h == skip:
            continue
        best = (float(every[row[h]]), None) if h in row else None
        sp = fv.span(h)
        if sp is not None and sp[1] > sp[0]:
            k = sp[0] + int(np.argmax(fcos[sp[0]:sp[1]]))
            if best is None or float(fcos[k]) > best[0]:
                best = (float(fcos[k]), k)
        if best is not None:
            out[h] = best
    return base, out, fcos, fv


def moments(fv, fcos, h, base, floor):
    """The runs of a video's frames that match (margin >= floor), best first: [{"start", "end", "at", "frame",
    "score"}], times in seconds; "at"/"frame" are the run's best frame."""
    sp = fv.span(h)
    if sp is None:
        return []
    s0, s1 = sp
    ok = fcos[s0:s1] - base >= floor
    runs, i = [], 0
    n = s1 - s0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1] and fv.idx[s0 + j + 1] == fv.idx[s0 + j] + 1:
            j += 1
        k = s0 + i + int(np.argmax(fcos[s0 + i:s0 + j + 1]))
        runs.append({"start": round(float(fv.t[s0 + i]), 2), "end": round(float(fv.t[s0 + j]), 2),
                     "at": round(float(fv.t[k]), 2), "frame": int(fv.idx[k]),
                     "score": round(float(fcos[k]) - base, 4)})
        i = j + 1
    runs.sort(key=lambda m: -m["score"])
    return runs[:MAX_MOMENTS]


def _video_fields(it, fv, fcos, best_row, base, floor):
    """A video result's moment: where its best frame is (even when its thumbnail matched better) and the runs that
    match."""
    sp = fv.span(it["hash"])
    if best_row is None and sp is not None and sp[1] > sp[0]:
        best_row = sp[0] + int(np.argmax(fcos[sp[0]:sp[1]]))
    if best_row is not None:
        it["at"] = round(float(fv.t[best_row]), 2)
        it["frame"] = int(fv.idx[best_row])
    ms = moments(fv, fcos, it["hash"], base, floor)
    if ms:
        it["moments"] = ms


def search(con, searcher, sentence, f, person=None, ignore=(), order="relevance", offset=0, limit=200, today=None):
    """Results of a sentence under the timeline filters f (catalog.Filters).

    {"query": the chips and the description, "total", "likely", "items": [item + "score"], "indexed",
    "missing": assets that pass the filters but have no search vector yet}. A video that matches by its frames
    also has "at" and "frame" (its best moment) and "moments" (ADR 0026)."""
    q = query.parse(sentence, today=today, ignore=ignore)
    extra = [query.sql(q.chips)]
    if person is not None:
        extra.append(person_sql(person))
    cands = _candidates(con, f, extra)
    hashes, row, _ = searcher.vectors.get(con)
    fv = searcher.frames.get(con)
    out = {"query": q.public(), "model": MODEL, "indexed": len(hashes)}
    likely, floor = cutoffs(con)
    if not q.description:
        # only filters: everything that passes them, newest first
        ordered = [h for h, in con.execute(
            "SELECT a.hash FROM main.cat_assets a WHERE a.hash IN (SELECT value FROM json_each(?)) "
            "ORDER BY a.date IS NULL, a.date DESC, a.hash", (_json(cands),))]
        out.update(total=len(ordered), likely=len(ordered), missing=0,
                   items=items(con, ordered[offset:offset + limit]))
        return out
    searchable = [h for h in cands if h in row or h in fv.group]
    out["missing"] = len(cands) - len(searchable)
    if not searchable:
        out.update(total=0, likely=0, items=[])
        return out
    vec = searcher.text_vector(con, q.description)
    base, scores, fcos, fv = _scores(con, searcher, vec, searchable)
    found = sorted((h for h, (c, _) in scores.items() if c - base >= floor),
                   key=lambda h: (-scores[h][0], h))[:MAX_RESULTS]
    n_likely = sum(1 for h in found if scores[h][0] - base >= likely)
    if order == "date":
        found = [h for h, in con.execute(
            "SELECT a.hash FROM main.cat_assets a WHERE a.hash IN (SELECT value FROM json_each(?)) "
            "ORDER BY a.date IS NULL, a.date DESC, a.hash", (_json(found),))]
    page = items(con, found[offset:offset + limit])
    for it in page:
        c, best_row = scores[it["hash"]]
        margin = c - base
        it["score"] = round(margin, 4)
        it["chance"] = round(float(siglip.probability(np, c)), 4)
        it["likely"] = margin >= likely
        if it["hash"] in fv.group:
            _video_fields(it, fv, fcos, best_row, base, floor)
    out.update(total=len(found), likely=n_likely, items=page)
    return out


def similar(con, searcher, h, f, offset=0, limit=200, t=None):
    """Photos and videos whose picture looks like this one's, most alike first (None: the asset has no vector).
    t: for a video, the moment (seconds) whose frame is the example instead of its thumbnail."""
    hashes, row, mat = searcher.vectors.get(con)
    fv = searcher.frames.get(con)
    vec = None
    sp = fv.span(h)
    if t is not None and sp is not None:
        k = sp[0] + int(np.argmin(np.abs(fv.t[sp[0]:sp[1]] - float(t))))
        vec = fv.mat[k]
    elif h in row:
        vec = mat[row[h]]
    elif sp is not None:
        vec = fv.mat[sp[0] + (sp[1] - sp[0]) // 2]
    if vec is None:
        return None
    cands = [x for x in _candidates(con, f, []) if (x in row or x in fv.group) and x != h]
    if not cands:
        return {"total": 0, "items": [], "model": MODEL}
    # like sentences: absolute similarity depends on the picture, so a margin over the median
    base, scores, fcos, fv = _scores(con, searcher, vec, cands, skip=h)
    found = sorted((x for x, (c, _) in scores.items() if c - base >= SIMILAR_MARGIN),
                   key=lambda x: (-scores[x][0], x))[:MAX_RESULTS]
    page = items(con, found[offset:offset + limit])
    for it in page:
        c, best_row = scores[it["hash"]]
        it["score"] = round(c, 4)
        if it["hash"] in fv.group:
            _video_fields(it, fv, fcos, best_row, base, SIMILAR_MARGIN)
    return {"total": len(found), "items": page, "model": MODEL}


def _json(values):
    import json
    return json.dumps(list(values))
