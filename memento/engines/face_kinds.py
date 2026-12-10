"""What each face is, by CLIP (ADR 0017): a real person or a statue, a painting, a toy, an animal or an object, and
whether sunglasses, a mask or a hand cover it.

The face detector finds faces in statues, paintings, toys, animals and some objects too, and SFace makes them a
little like real people. CLIP looks at each face's small crop (the 112 px thumbnail kept by the scan) and the tree
leaves out what is not a person, and keeps covered faces out of its core. Embeddings are kept in `face_clip`; the
scores come from them and the prompts below, so the prompts can change without looking at the faces again.
"""

import time

import numpy as np

from ..vision import labels

MODEL = labels.MODEL
SCALE = labels.LOGIT_SCALE
BATCH = 64

GROUPS = {
    "kind": {
        "person": ["a photo of a person's face", "a close-up photo of a real human face",
                   "a snapshot of a man, a woman or a child"],
        "statue": ["a photo of a statue", "a stone or bronze sculpture of a head", "a carved bust"],
        "painting": ["a painting of a face", "a drawing or an illustration of a face", "a fresco or a mosaic",
                     "a printed picture of a face on a poster"],
        "toy": ["a doll or a toy", "a mask", "a cartoon character"],
        "animal": ["a photo of an animal", "a photo of a dog or a cat", "a photo of a bird"],
        "object": ["a photo of an object", "a close-up of a thing that is not a face", "a pattern or a texture"],
    },
    "cover": {
        "clear": ["a face with the eyes clearly visible", "a person's face with nothing covering it",
                  "a person wearing glasses", "a snapshot of a person's face", "a blurry photo of a face",
                  "a face in the shade"],
        "covered": ["a person wearing sunglasses", "a face partly covered by a hand, a mask or a scarf",
                    "a face hidden behind something"],
    },
}


def prompts():
    return [p for g in GROUPS.values() for ps in g.values() for p in ps]


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _text(con, runner=None):
    """{prompt: unit vector}; missing prompts are asked to the runner and kept (None without a runner)."""
    want = prompts()
    have = {p: np.frombuffer(v, np.float32) for p, v in con.execute(
        "SELECT prompt, vec FROM main.vis_text WHERE model = ?", (MODEL,))}
    missing = [p for p in want if p not in have]
    if missing:
        if runner is None:
            return None
        vecs = runner.embed_text(missing)
        con.executemany("INSERT OR REPLACE INTO main.vis_text(model, prompt, vec) VALUES (?,?,?)",
                        [(MODEL, p, np.asarray(v, np.float32).tobytes()) for p, v in zip(missing, vecs)])
        con.commit()
        have.update((p, np.asarray(v, np.float32)) for p, v in zip(missing, vecs))
    return {p: have[p] for p in want}


def pending(con, retry=False):
    """Faces of the original photos without a CLIP embedding (failed ones only with retry)."""
    done = "c.vec IS NOT NULL" if retry else "1"
    return [r[0] for r in con.execute(
        "SELECT f.id FROM main.faces f WHERE f.job = 0 AND NOT EXISTS (SELECT 1 FROM main.face_clip c "
        "WHERE c.face = f.id AND c.model = ? AND %s) ORDER BY f.id" % done, (MODEL,))]


def classify(con, runner, index, retry=False, limit=0, progress=None, stop=None):
    """CLIP embeddings of the faces that have none yet, from their thumbnails, in batches. Returns
    {"done", "failed", "seconds"}; commits every batch, so it stops and goes on."""
    t0 = time.time()
    _text(con, runner)
    todo = pending(con, retry)
    if limit:
        todo = todo[:limit]
    done = failed = 0
    for s in range(0, len(todo), BATCH):
        if stop and stop():
            break
        part, blobs, rows = todo[s:s + BATCH], [], []
        out = []
        for f in part:
            try:
                blobs.append(index.thumb(con, f))
                rows.append(f)
            except (OSError, LookupError, ValueError) as err:
                out.append((f, MODEL, None, "%s: %s" % (type(err).__name__, err), time.time()))
        if blobs:
            vecs, errors = runner.embed(blobs)
            for f, v, err in zip(rows, vecs, errors):
                out.append((f, MODEL, None if err else np.asarray(v, np.float16).tobytes(), err, time.time()))
        con.executemany("INSERT OR REPLACE INTO main.face_clip(face, model, vec, error, at) VALUES (?,?,?,?,?)", out)
        con.commit()
        bad = sum(1 for r in out if r[2] is None)
        failed += bad
        done += len(out) - bad
        if progress:
            progress({"done": s + len(part), "total": len(todo), "failed": failed})
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def scores(con):
    """{face id: {"person": P(a real person), "kind": the likeliest kind, "covered": P(covered)}} of every face
    with an embedding; {} before any (or while a prompt has no text vector yet)."""
    text = _text(con)
    rows = con.execute("SELECT face, vec FROM main.face_clip WHERE model = ? AND vec IS NOT NULL",
                       (MODEL,)).fetchall()
    if not rows or text is None:
        return {}
    emb = _unit(np.stack([np.frombuffer(v, np.float16).astype(np.float32) for _, v in rows]))
    out = {}
    probs = {}
    for g, classes in GROUPS.items():
        names = list(classes)
        vecs = _unit(np.stack([np.mean([text[p] for p in classes[n]], axis=0) for n in names]))
        logits = SCALE * emb @ vecs.T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs[g] = (names, p / p.sum(axis=1, keepdims=True))
    kn, kp = probs["kind"]
    cn, cp = probs["cover"]
    pi, ci = kn.index("person"), cn.index("covered")
    for k, (f, _) in enumerate(rows):
        out[f] = {"person": float(kp[k, pi]), "kind": kn[int(kp[k].argmax())], "covered": float(cp[k, ci])}
    return out


def counts(con, min_person=0.5, max_covered=0.5):
    """Numbers only: faces looked at, and how many CLIP sees as each other kind, or covered."""
    total = con.execute("SELECT COUNT(*) FROM main.faces WHERE job = 0").fetchone()[0]
    done, failed = con.execute(
        "SELECT COUNT(vec), COUNT(*) - COUNT(vec) FROM main.face_clip WHERE model = ?", (MODEL,)).fetchone()
    s = scores(con)
    kinds = {}
    for v in s.values():
        if v["person"] < min_person:
            k = v["kind"] if v["kind"] != "person" else "unsure what"
            kinds[k] = kinds.get(k, 0) + 1
    people = [v["covered"] for v in s.values() if v["person"] >= min_person]
    covered = sum(1 for c in people if c > max_covered)
    bands = [(t, sum(1 for c in people if c > t)) for t in (0.5, 0.7, 0.8, 0.9, 0.95)]
    return {"faces": total, "looked": done, "failed": failed, "not_person": kinds, "covered": covered,
            "covered_over": bands, "stale": bool(done) and not s}
