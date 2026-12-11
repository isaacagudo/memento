"""Photos that need an improvement (ADR 0022): a MUSIQ quality score per photo, a few plain measures for the reason,
one queue and the user's marks, in memento.db.

``analyze`` reads each photo's original (a file or an archive member; never written to), makes a preview at most
PREVIEW_PX on its longer side (never enlarged), measures its size, JPEG quality and brightness here, and sends the
previews in batches to a runner (this computer or ``memento worker``) that rates them with MUSIQ. It is resumable:
photos already rated are skipped. The queue is the photos whose score is below the user's cut-off, or that the user
marked; a "no" mark always wins. Nothing here deletes or moves anything.
"""

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .. import db as mdb
from ..restore import enhance
from . import preview as pv

PREVIEW_PX = 1024
MAX_PIXELS = 30e6            # larger pictures are halved before the preview (memory)
DEFAULT_CUTOFF = 50.0        # MUSIQ (KonIQ) runs from about 0 to 100; 50 is the middle of that scale
MODEL = "musiq-koniq"
MARK = "needs_improvement"   # the vis_marks label of the user's answer
# The reason shown with a photo in the queue: plain measures, a hint rather than a verdict (ADR 0022).
SMALL_MP = 1.0               # under one megapixel: enlarge
LOW_JPEG = 60                # JPEG quality estimated from the file's quantization table
DARK = 60                    # mean brightness of the preview, 0-255
BURNT = 0.10                 # share of the preview burnt to white: a blown-out sky or wall
BURNT_QUEUE = 0.20           # a fifth of the picture burnt: in the queue whatever MUSIQ says (unless marked "no")

QUEUE = "needs_improvement"

# libjpeg's standard luminance table (quality 50)
STD_LUMA = (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99)


def cutoff(con):
    """The user's cut-off: photos scoring below it are in the queue."""
    v = mdb.get_meta(con, "quality_cutoff")
    return float(v) if v not in (None, "") else DEFAULT_CUTOFF


def set_cutoff(con, value):
    value = float(value)
    if not 0 <= value <= 100:
        raise ValueError("the cut-off is a MUSIQ score, between 0 and 100")
    mdb.set_meta(con, "quality_cutoff", "%g" % value)
    con.commit()


def queue_sql(alias="a"):
    """SQL condition: the asset 'alias' needs an improvement (score under the cut-off, or marked yes; never if
    marked no). The cut-off is read from memento.db, so changing it needs no restart."""
    mark = "SELECT 1 FROM main.vis_marks m WHERE m.hash = %s.hash AND m.label = '%s' AND m.value = %%d" % (alias, MARK)
    cut = "COALESCE((SELECT CAST(value AS REAL) FROM main.meta WHERE key = 'quality_cutoff'), %r)" % DEFAULT_CUTOFF
    return ("(EXISTS (%s) OR (EXISTS (SELECT 1 FROM main.vis_quality q WHERE q.hash = %s.hash AND (q.score < %s "
            "OR q.burnt >= %r)) AND NOT EXISTS (%s)))" % (mark % 1, alias, cut, BURNT_QUEUE, mark % 0))


QUEUE_SQL = {QUEUE: queue_sql()}


def jpeg_quality(im):
    """Estimated libjpeg quality (1-100) from the luminance quantization table; None if not a JPEG."""
    q = getattr(im, "quantization", None)
    if not q or 0 not in q or len(q[0]) != 64:
        return None
    s = sum(a / b for a, b in zip(sorted(q[0]), sorted(STD_LUMA))) / 64 * 100
    quality = (200 - s) / 2 if s <= 100 else 5000 / s
    return int(round(min(100, max(1, quality))))


def pending(con, everything=False, retry=False):
    """[(hash, kind, orientation, score)] of the photos still to rate: images and RAW previews, personal ones only
    unless everything=True; those that could not be read before only with retry=True. A photo rated before a measure
    was added comes back with its score, to be measured again without rating it again."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    done = "q.score IS NOT NULL" if retry else "1"
    return con.execute(
        "SELECT a.hash, m.kind, m.orientation, (SELECT q.score FROM main.vis_quality q WHERE q.hash = a.hash) "
        "FROM main.cat_assets a JOIN inv.media m ON m.hash = a.hash "
        "WHERE a.kind IN ('image', 'raw') %s"
        "AND NOT EXISTS (SELECT 1 FROM main.vis_quality q WHERE q.hash = a.hash AND %s "
        "AND NOT (q.score IS NOT NULL AND q.burnt IS NULL)) ORDER BY a.hash"
        % (cond, done)).fetchall()


_local = threading.local()


def _con(db_path):
    """One connection per reading thread (sqlite connections are not shared between threads here)."""
    con = getattr(_local, "con", None)
    if con is None or getattr(_local, "path", None) != db_path:
        con = _local.con = mdb.connect(db_path)
        _local.path = db_path
    return con


def prepare(db_path, h, kind, orientation):
    """(preview JPEG bytes, {megapixels, jpeg_quality, brightness, burnt}) of one photo, read from its original."""
    data = pv.read_copy(_con(db_path), h)
    if data is None:
        raise OSError("no readable copy")
    from PIL import Image, ImageStat
    jq = None
    if kind == "image":
        with Image.open(io.BytesIO(data)) as raw:
            jq = jpeg_quality(raw)
    im = pv.open_image(data, kind, orientation)
    if im.width * im.height > MAX_PIXELS:
        im = im.reduce(2)
    im = im.convert("RGB")
    mp = im.width * im.height / 1e6
    im.thumbnail((PREVIEW_PX, PREVIEW_PX), resample=Image.BICUBIC)
    brightness = ImageStat.Stat(im.convert("L")).mean[0]
    # burnt to white: the darkest channel of the pixel at 250 or more
    burnt = sum(_min_channel(im).histogram()[250:]) / (im.width * im.height)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue(), {"megapixels": round(mp, 3), "jpeg_quality": jq, "brightness": round(brightness, 1),
                            "burnt": round(burnt, 4)}


def _min_channel(im):
    """An 'L' picture holding each pixel's darkest channel."""
    from PIL import ImageChops
    r, g, b = im.split()
    return ImageChops.darker(ImageChops.darker(r, g), b)


def analyze(con, runner, db_path, batch=16, jobs=4, limit=0, everything=False, retry=False, log=print):
    """Rate the photos still to rate. Returns {"done", "failed", "seconds"}; commits every batch."""
    todo = pending(con, everything, retry)
    if limit:
        todo = todo[:limit]
    t0, done, failed, shown = time.time(), 0, 0, -1
    if todo:
        log("%d photos to rate" % len(todo))

    def one(row):
        try:
            return row[0], prepare(db_path, *row[:3]), None
        except Exception as err:  # noqa: BLE001  the kind of error only, never a path or the content
            return row[0], None, type(err).__name__

    with ThreadPoolExecutor(max(1, jobs)) as ex:
        for start in range(0, len(todo), batch):
            part = list(ex.map(one, todo[start:start + batch]))
            known = {r[0]: r[3] for r in todo[start:start + batch] if r[3] is not None}
            ok = [(h, got) for h, got, err in part if got is not None]
            new = [(h, got) for h, got in ok if h not in known]     # rated already: measured again only
            scores, errors = runner.quality([got[0] for _, got in new]) if new else ([], [])
            rated = {h: (s, e) for (h, _), s, e in zip(new, scores, errors)}
            rated.update({h: (known[h], None) for h, _ in ok if h in known})
            now = time.time()
            rows = [(h, rated[h][0], m["megapixels"], m["jpeg_quality"], m["brightness"], m["burnt"], rated[h][1], now)
                    for h, (_, m) in ok]
            rows += [(h, known.get(h), None, None, None, None, err, now) for h, got, err in part if got is None]
            con.executemany("INSERT OR REPLACE INTO main.vis_quality(hash, score, megapixels, jpeg_quality, "
                            "brightness, burnt, error, at) VALUES (?,?,?,?,?,?,?,?)", rows)
            mdb.set_meta(con, "quality_model", MODEL)
            con.commit()
            bad = sum(1 for r in rows if r[1] is None)
            failed += bad
            done += len(rows) - bad
            n = start + len(part)
            pct = int(100 * n / len(todo))
            if pct // 10 != shown // 10:
                shown = pct
                left = ""
                if n < len(todo):
                    left = ", about %.0f s left" % ((time.time() - t0) / n * (len(todo) - n))
                log("  %d/%d (%d%%), %.0f s%s" % (n, len(todo), pct, time.time() - t0, left))
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def summary(con):
    """How much of the collection is rated, for the interface and the command line."""
    done, failed = con.execute("SELECT SUM(score IS NOT NULL), SUM(score IS NULL) FROM main.vis_quality").fetchone()
    return {"rated": done or 0, "failed": failed or 0, "cutoff": cutoff(con)}


def counts(con, cuts=(40, 50, 60)):
    """Numbers only, for choosing the cut-off: photos under several scores, the queue, the marks."""
    out = {"under": {"%g" % c: con.execute("SELECT COUNT(*) FROM main.vis_quality WHERE score < ?",
                                            (c,)).fetchone()[0] for c in cuts}}
    out["burnt"] = con.execute("SELECT COUNT(*) FROM main.vis_quality WHERE burnt >= ?",
                               (BURNT_QUEUE,)).fetchone()[0]
    out["queue"] = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE a.nonpersonal = 0 AND %s"
                               % queue_sql()).fetchone()[0]
    out["marked_yes"], out["marked_no"] = (x or 0 for x in con.execute(
        "SELECT SUM(value = 1), SUM(value = 0) FROM main.vis_marks WHERE label = ?", (MARK,)).fetchone())
    return out


def reasons(row):
    """What probably needs fixing, from the measures: a list of 'small', 'compressed', 'dark', 'burnt', or
    ['blurred'] when none of those explains a low score. A hint for the viewer, not a verdict."""
    mp, jq, br, burnt = (tuple(row) + (None,))[:4]
    out = []
    if mp is not None and mp < SMALL_MP:
        out.append("small")
    if jq is not None and jq < LOW_JPEG:
        out.append("compressed")
    if br is not None and br < DARK:
        out.append("dark")
    if burnt is not None and burnt >= BURNT:
        out.append("burnt")
    return out or ["blurred"]


def asset_info(con, h):
    """The viewer's view of one photo: its score, whether it is in the queue, the likely reason and the user's
    mark; None if it was not rated and not marked."""
    row = con.execute("SELECT score, megapixels, jpeg_quality, brightness, burnt, error FROM main.vis_quality "
                      "WHERE hash = ?", (h,)).fetchone()
    m = con.execute("SELECT value FROM main.vis_marks WHERE hash = ? AND label = ?", (h, MARK)).fetchone()
    mark = None if m is None else bool(m[0])
    if row is None and mark is None:
        return None
    score = row[0] if row else None
    cut = cutoff(con)
    burnt = row[4] if row else None
    flagged = mark if mark is not None else (score is not None and (score < cut or (burnt or 0) >= BURNT_QUEUE))
    why = reasons(row[1:5]) if row and score is not None else []
    # modules the Restore panel ticks for this photo, from what was measured (ADR 0022, ADR 0025)
    measures = {"flagged": bool(flagged), "why": why if flagged else [], "burnt": burnt, "score": score}
    suggest = {m.id: True for m in enhance.MODULES.values() if m.suggest(measures)}
    return {"rated": score is not None, "error": row[5] if row else None,
            "score": None if score is None else round(score, 1), "cutoff": cut, "flagged": flagged, "mark": mark,
            "reasons": why if flagged else [],
            "megapixels": row[1] if row else None, "jpeg_quality": row[2] if row else None, "burnt": burnt,
            # the Restore panel ticks "Correct motion blur first" when the likely reason is blur (ADR 0022)
            "suggest": suggest, "suggest_deblur": bool(suggest.get("deblur"))}


def mark(con, h, value):
    """The user's answer: True (needs an improvement), False (it is fine) or None (forget it, back to the score)."""
    if value is None:
        con.execute("DELETE FROM main.vis_marks WHERE hash = ? AND label = ?", (h, MARK))
    else:
        con.execute("INSERT INTO main.vis_marks(hash, label, value, decided_at) VALUES (?,?,?,?) "
                    "ON CONFLICT(hash, label) DO UPDATE SET value = excluded.value, decided_at = excluded.decided_at",
                    (h, MARK, int(bool(value)), time.time()))
    con.commit()
    return asset_info(con, h)
