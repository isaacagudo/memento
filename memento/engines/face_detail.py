"""How much real detail each face holds (ADR 0017): its effective width in pixels.

The box width of a face says how large it is in the picture, not how much of it is really there: a face of an old
or small photo enlarged, blurred, very dark or noisy holds the detail of a much smaller one. The effective width is
measured on the face's 112 px thumbnail (the face fills its middle 60 px): the smallest width it can be reduced to
and enlarged back without losing more than a little of its contrast, after discounting the noise (estimated as
Immerkaer does), so sensor noise does not count as detail. A sharp face reads about 40 or more, a
face of 20 real pixels about 20, a dark noisy one less. Measured once per face, kept in `face_detail`.
"""

import io
import time

import numpy as np

SIDE = 60                          # the face in its thumbnail (112 px, 1.7 times the box): its middle 60 px
WIDTHS = (8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 60)
TAU = 0.10                         # loss allowed, as a share of the face's own contrast (noise discounted)
LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def _noise(a):
    """Immerkaer's estimate of the noise's standard deviation."""
    from numpy.lib.stride_tricks import sliding_window_view

    c = (sliding_window_view(a, (3, 3)) * LAPLACE).sum((-1, -2))
    return float(np.sqrt(np.pi / 2) * np.abs(c).sum() / (6 * (a.shape[0] - 2) * (a.shape[1] - 2)))


def measure_picture(data):
    """(effective width in px, mean brightness 0-255, contrast) of a face thumbnail (bytes)."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        g = im.convert("L")
        w, h = g.size
        m = (w - w * SIDE // 112) // 2, (h - h * SIDE // 112) // 2
        g = g.crop((m[0], m[1], w - m[0], h - m[1])).resize((SIDE, SIDE), Image.BICUBIC)
    a = np.asarray(g, np.float32)
    sigma = _noise(a)
    sd = float(np.sqrt(max(a.var() - sigma ** 2, 1.0)))
    width = SIDE
    for k in WIDTHS:
        b = np.asarray(g.resize((k, k), Image.BOX).resize((SIDE, SIDE), Image.BICUBIC), np.float32)
        if float(np.abs(a - b).mean()) <= TAU * sd + 0.8 * sigma:
            width = k
            break
    return width, float(a.mean()), sd


def pending(con):
    return [r[0] for r in con.execute(
        "SELECT f.id FROM main.faces f WHERE f.job = 0 AND NOT EXISTS "
        "(SELECT 1 FROM main.face_detail d WHERE d.face = f.id) ORDER BY f.id")]


def measure(con, index, progress=None, stop=None):
    """Measure the faces not measured yet, from their thumbnails (no model needed). Returns {"done", "failed",
    "seconds"}; commits every 500 faces."""
    t0 = time.time()
    todo = pending(con)
    done = failed = 0
    out = []
    for k, f in enumerate(todo):
        if stop and stop():
            break
        try:
            w, light, contrast = measure_picture(index.thumb(con, f))
            out.append((f, w, round(light, 1), round(contrast, 1), None))
            done += 1
        except (OSError, LookupError, ValueError) as err:
            out.append((f, None, None, None, "%s: %s" % (type(err).__name__, err)))
            failed += 1
        if len(out) >= 500 or k == len(todo) - 1:
            con.executemany("INSERT OR REPLACE INTO main.face_detail(face, detail, light, contrast, error) "
                            "VALUES (?,?,?,?,?)", out)
            con.commit()
            out = []
            if progress:
                progress({"done": k + 1, "total": len(todo), "failed": failed})
    return {"done": done, "failed": failed, "seconds": round(time.time() - t0, 1)}


def distribution(con):
    """[(range, faces)] of the effective widths measured: numbers to choose the thresholds."""
    bands = ((0, 12, "<12"), (12, 16, "12-15"), (16, 20, "16-19"), (20, 28, "20-27"), (28, 40, "28-39"),
             (40, 99, "40+"))
    rows = [r[0] for r in con.execute("SELECT detail FROM main.face_detail WHERE detail IS NOT NULL")]
    return [(name, sum(1 for d in rows if lo <= d < hi)) for lo, hi, name in bands] if rows else []


def values(con):
    """{face id: effective width} of the faces measured."""
    return dict(con.execute("SELECT face, detail FROM main.face_detail WHERE detail IS NOT NULL"))
