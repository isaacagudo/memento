"""Scene search (ADR 0024): find photos and videos from a sentence, in Spanish, English or another language.

``index`` embeds archivero's 320 px thumbnails (photos, RAW previews and the frame archivero keeps for each video)
with SigLIP 2, on this computer or on ``memento worker``, and keeps one float16 vector per asset in vis_embeddings,
next to CLIP's. ``search`` takes the exact filters out of the sentence (engines/query.py: dates, videos), narrows the
collection with SQL, then ranks what is left by how well its picture matches the rest of the sentence. Every vector
of the model is held in memory (about 1.5 KB per asset: 38 MB for 25,000), and comparing them all takes
milliseconds, so there is no approximate index.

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
from . import catalog, query
from .vision import _blob, _read

MODEL = siglip.MODEL
KINDS = ("image", "raw", "video")
LIKELY = 0.06        # default margin over the median similarity from which a result counts as a match
FLOOR = 0.035        # default margin under which a result is not shown at all
MAX_RESULTS = 1000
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


def summary(con):
    """How much of the collection can be searched."""
    done, failed = con.execute("SELECT SUM(vec IS NOT NULL), SUM(vec IS NULL) FROM main.vis_embeddings "
                               "WHERE model = ?", (MODEL,)).fetchone()
    total = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE a.nonpersonal = 0 AND a.thumb = 1 "
                        "AND a.kind IN ('image', 'raw', 'video')").fetchone()[0]
    return {"model": MODEL, "indexed": done or 0, "failed": failed or 0, "indexable": total,
            "likely": cutoffs(con)[0]}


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


class Searcher:
    """Reads sentences into vectors: with the text model in this process when its files are in the models folder,
    otherwise on the model worker. Keeps the search vectors in memory, and each sentence's vector in memento.db."""

    def __init__(self, models=None, runner=None, provider="cpu", threads=0):
        self.models_folder, self.runner = models, runner
        self.provider, self.threads = provider, threads
        self.vectors = Vectors()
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


def search(con, searcher, sentence, f, person=None, ignore=(), order="relevance", offset=0, limit=200, today=None):
    """Results of a sentence under the timeline filters f (catalog.Filters).

    {"query": the chips and the description, "total", "likely", "items": [item + "score"], "indexed",
    "missing": assets that pass the filters but have no search vector yet}."""
    q = query.parse(sentence, today=today, ignore=ignore)
    extra = [query.sql(q.chips)]
    if person is not None:
        extra.append(person_sql(person))
    cands = _candidates(con, f, extra)
    hashes, row, mat = searcher.vectors.get(con)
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
    idx = np.array([row[h] for h in cands if h in row], np.int64)
    out["missing"] = len(cands) - len(idx)
    if not len(idx):
        out.update(total=0, likely=0, items=[])
        return out
    vec = searcher.text_vector(con, q.description)
    every = mat @ vec
    base = float(np.median(every))      # how much the sentence leans to any picture of this collection
    cos = every[idx]
    keep = cos - base >= floor
    idx, cos = idx[keep], cos[keep]
    top = np.argsort(-cos, kind="stable")[:MAX_RESULTS]
    idx, cos = idx[top], cos[top]
    prob = siglip.probability(np, cos)
    n_likely = int((cos - base >= likely).sum())
    found = [hashes[i] for i in idx]
    score = {h: (float(c) - base, float(p)) for h, c, p in zip(found, cos, prob)}
    if order == "date":
        found = [h for h, in con.execute(
            "SELECT a.hash FROM main.cat_assets a WHERE a.hash IN (SELECT value FROM json_each(?)) "
            "ORDER BY a.date IS NULL, a.date DESC, a.hash", (_json(found),))]
    page = items(con, found[offset:offset + limit])
    for it in page:
        margin, p = score[it["hash"]]
        it["score"] = round(margin, 4)
        it["chance"] = round(p, 4)
        it["likely"] = margin >= likely
    out.update(total=len(found), likely=n_likely, items=page)
    return out


def similar(con, searcher, h, f, offset=0, limit=200):
    """Photos and videos whose picture looks like this one's, most alike first (none: the asset has no vector)."""
    hashes, row, mat = searcher.vectors.get(con)
    if h not in row:
        return None
    cands = _candidates(con, f, [])
    idx = np.array([row[x] for x in cands if x in row and x != h], np.int64)
    if not len(idx):
        return {"total": 0, "items": [], "model": MODEL}
    every = mat @ mat[row[h]]
    base = float(np.median(every))  # like sentences: absolute similarity depends on the picture, so a margin
    cos = every[idx]
    keep = cos - base >= SIMILAR_MARGIN
    idx, cos = idx[keep], cos[keep]
    top = np.argsort(-cos, kind="stable")[:MAX_RESULTS]
    found = [hashes[i] for i in idx[top]]
    score = dict(zip(found, (float(c) for c in cos[top])))
    page = items(con, found[offset:offset + limit])
    for it in page:
        it["score"] = round(score[it["hash"]], 4)
    return {"total": len(found), "items": page, "model": MODEL}


def _json(values):
    import json
    return json.dumps(list(values))
