"""Photo analysis (ADR 0012, ADR 0019): CLIP embeddings of archivero's thumbnails, zero-shot scores and weak-photo
flags in memento.db.

``analyze`` reads the 320 px thumbnails (never the backups), sends them in batches to a runner (this computer or
``memento worker``), keeps one float16 embedding per photo and then scores every embedding against the labels'
prompts. It is resumable: photos that already have an embedding are skipped, and scores are computed again only
when there are new embeddings or the labels changed. Nothing here deletes or moves anything.
"""

import os
import time

import numpy as np

from .. import db as mdb
from ..vision import labels

FLAG_LABELS = tuple(labels.FLAGS)


def _blob(vec):
    return np.asarray(vec, np.float16).tobytes()


def _vec(blob, dtype=np.float16):
    return np.frombuffer(blob, dtype).astype(np.float32)


def pending(con, everything=False, retry=False, model=labels.MODEL):
    """[(hash, thumbnail path relative to archivero's thumbnail folder)] of the photos still to analyse.

    Photos only (images and RAW previews), with a thumbnail; non-personal pictures only with everything=True;
    thumbnails that could not be read before only with retry=True."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    done = "e.vec IS NOT NULL" if retry else "1"
    return con.execute(
        "SELECT a.hash, m.thumb FROM main.cat_assets a JOIN inv.media m ON m.hash = a.hash "
        "WHERE a.kind IN ('image', 'raw') AND m.thumb IS NOT NULL AND m.thumb <> '' %s"
        "AND NOT EXISTS (SELECT 1 FROM main.vis_embeddings e WHERE e.hash = a.hash AND e.model = ? AND %s) "
        "ORDER BY a.hash" % (cond, done), (model,)).fetchall()


def _read(root, rel):
    p = os.path.realpath(os.path.join(root, rel))
    if not p.startswith(os.path.realpath(root) + os.sep):
        raise OSError("thumbnail outside archivero's thumbnail folder")
    with open(p, "rb") as f:
        return f.read()


def embed(con, runner, batch=64, limit=0, everything=False, retry=False, log=print):
    """Embeddings of the photos still to analyse. Returns {"done", "failed", "seconds"}; commits every batch."""
    root = mdb.thumbs_dir(mdb.get_meta(con, "inventory"))
    todo = pending(con, everything, retry)
    if limit:
        todo = todo[:limit]
    t0, done, failed, shown = time.time(), 0, 0, -1
    if todo:
        log("%d photos to analyse" % len(todo))
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        blobs, rows, missing = [], [], []
        for h, rel in part:
            try:
                blobs.append(_read(root, rel))
                rows.append(h)
            except OSError as err:
                missing.append((h, "%s: %s" % (type(err).__name__, err)))
        vecs, errors = runner.embed(blobs) if blobs else (np.zeros((0, 0), np.float32), [])
        now = time.time()
        out = [(h, labels.MODEL, None if err else _blob(v), err, now) for h, v, err in zip(rows, vecs, errors)]
        out += [(h, labels.MODEL, None, err, now) for h, err in missing]
        con.executemany("INSERT OR REPLACE INTO main.vis_embeddings(hash, model, vec, error, at) VALUES (?,?,?,?,?)",
                        out)
        con.commit()
        bad = sum(1 for r in out if r[2] is None)
        failed += bad
        done += len(out) - bad
        n = start + len(part)
        if start == 0:
            t1 = time.time()   # the first batch also loads the model (CoreML compiles it once): not in the estimate
        pct = int(100 * n / len(todo))
        if pct // 10 != shown // 10:
            shown = pct
            left = ""
            if n < len(todo) and n > len(part):
                left = ", about %.0f s left" % ((time.time() - t1) / (n - len(todo[:batch])) * (len(todo) - n))
            log("  %d/%d (%d%%), %.0f s%s" % (n, len(todo), pct, time.time() - t0, left))
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def text_vectors(con, runner, model=labels.MODEL):
    """{prompt: unit vector} of every prompt of the labels; missing ones are asked to the runner and kept."""
    want = labels.prompts()
    have = {p: _vec(v, np.float32) for p, v in con.execute(
        "SELECT prompt, vec FROM main.vis_text WHERE model = ?", (model,))}
    missing = [p for p in want if p not in have]
    if missing:
        vecs = runner.embed_text(missing)
        con.executemany("INSERT OR REPLACE INTO main.vis_text(model, prompt, vec) VALUES (?,?,?)",
                        [(model, p, np.asarray(v, np.float32).tobytes()) for p, v in zip(missing, vecs)])
        con.commit()
        have.update(zip(missing, vecs))
    return {p: have[p] for p in want}


def rescore(con, runner, force=False, chunk=4096, model=labels.MODEL):
    """Scores of every embedding against the labels, when there are new embeddings or the labels changed (or
    force). Returns the number of photos scored, or None when the scores were up to date."""
    count = con.execute("SELECT COUNT(*) FROM main.vis_embeddings WHERE model = ? AND vec IS NOT NULL",
                        (model,)).fetchone()[0]
    stamp = "%s:%s:%d" % (model, labels.version(), count)
    if not force and mdb.get_meta(con, "vision_scores") == stamp:
        return None
    text = text_vectors(con, runner, model)
    con.execute("DELETE FROM main.vis_scores")
    rows = con.execute("SELECT hash, vec FROM main.vis_embeddings WHERE model = ? AND vec IS NOT NULL ORDER BY hash",
                       (model,))
    n = 0
    while True:
        part = rows.fetchmany(chunk)
        if not part:
            break
        emb = np.stack([_vec(v) for _, v in part])
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        scores = labels.score(np, emb, text)
        out = [(h, key, float(s[i])) for key, s in scores.items() for i, (h, _) in enumerate(part)
               if s[i] >= labels.MIN_STORED]
        con.executemany("INSERT INTO main.vis_scores(hash, label, score) VALUES (?,?,?)", out)
        n += len(part)
    mdb.set_meta(con, "vision_scores", stamp)
    mdb.set_meta(con, "vision_model", model)
    con.commit()
    return n


def analyze(con, runner, batch=64, limit=0, everything=False, retry=False, rescore_all=False, log=print):
    """embed() then rescore(): what ``memento analyze`` does."""
    stats = embed(con, runner, batch, limit, everything, retry, log)
    stats["scored"] = rescore(con, runner, force=rescore_all)
    return stats


def summary(con):
    """How much of the collection is analysed, for the interface and the command line."""
    model = mdb.get_meta(con, "vision_model")
    if not model:
        return {"analyzed": 0, "failed": 0, "model": None, "threshold": labels.THRESHOLD}
    done, failed = con.execute("SELECT SUM(vec IS NOT NULL), SUM(vec IS NULL) FROM main.vis_embeddings "
                               "WHERE model = ?", (model,)).fetchone()
    return {"analyzed": done or 0, "failed": failed or 0, "model": model, "threshold": labels.THRESHOLD}


def counts(con):
    """Numbers only, for tuning: photos per flag at several thresholds, marks, and blurry ones by kind of blur."""
    out = {}
    for flag, key in labels.FLAGS.items():
        out[flag] = {"%.2f" % th: con.execute("SELECT COUNT(*) FROM main.vis_scores WHERE label = ? AND score >= ?",
                                              (key, th)).fetchone()[0] for th in (0.7, 0.8, 0.9)}
        out[flag]["queue"] = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE a.nonpersonal = 0 AND %s"
                                         % labels.flag_sql(flag)).fetchone()[0]
        out[flag]["marked_yes"], out[flag]["marked_no"] = (x or 0 for x in con.execute(
            "SELECT SUM(value = 1), SUM(value = 0) FROM main.vis_marks WHERE label = ?", (flag,)).fetchone())
    out["blurry_by_kind"] = dict(con.execute(
        "SELECT CASE WHEN COALESCE(k.score, 0) >= 0.5 THEN 'camera shake' ELSE 'focus' END, COUNT(*) "
        "FROM main.vis_scores s LEFT JOIN main.vis_scores k ON k.hash = s.hash AND k.label = ? "
        "WHERE s.label = ? AND s.score >= ? GROUP BY 1", (labels.MOTION, labels.FLAGS["blurry"], labels.THRESHOLD)))
    return out


def asset_info(con, h):
    """The viewer's view of one photo: its scores, flags and the user's marks; None if it was not analysed."""
    row = con.execute("SELECT vec IS NOT NULL, error FROM main.vis_embeddings WHERE hash = ? AND model = ?",
                      (h, mdb.get_meta(con, "vision_model") or labels.MODEL)).fetchone()
    marks = {k: bool(v) for k, v in con.execute("SELECT label, value FROM main.vis_marks WHERE hash = ?", (h,))}
    if row is None and not marks:
        return None
    raw = dict(con.execute("SELECT label, score FROM main.vis_scores WHERE hash = ?", (h,)).fetchall())
    scores = {flag: round(raw.get(key, 0.0), 3) for flag, key in labels.FLAGS.items()}
    scores["motion"] = round(raw.get(labels.MOTION, 0.0), 3)
    flags = [f for f in FLAG_LABELS if marks.get(f, scores[f] >= labels.THRESHOLD)]
    subject = max(((k.split(".", 1)[1], v) for k, v in raw.items() if k.startswith("subject.")),
                  key=lambda kv: kv[1], default=None)
    return {"analyzed": bool(row and row[0]), "error": row[1] if row else None, "scores": scores, "flags": flags,
            "marks": marks, "threshold": labels.THRESHOLD,
            "subject": {"label": subject[0], "score": round(subject[1], 3)} if subject else None,
            # the Restore panel ticks "Correct motion blur first" for a blurry photo (ADR 0019)
            "suggest_deblur": "blurry" in flags}


def mark(con, h, flag, value):
    """The user's answer for a flag on a photo: True (yes), False (no) or None (forget it, back to the score)."""
    if flag not in labels.FLAGS:
        raise ValueError("unknown flag %r" % flag)
    if value is None:
        con.execute("DELETE FROM main.vis_marks WHERE hash = ? AND label = ?", (h, flag))
    else:
        con.execute("INSERT INTO main.vis_marks(hash, label, value, decided_at) VALUES (?,?,?,?) "
                    "ON CONFLICT(hash, label) DO UPDATE SET value = excluded.value, decided_at = excluded.decided_at",
                    (h, flag, int(bool(value)), time.time()))
    con.commit()
    return asset_info(con, h)
