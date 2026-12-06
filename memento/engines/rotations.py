"""Rotations (ADR 0014): the user turns a picture that shows sideways, in quarter turns clockwise.

The turn is a decision stored in memento.db and applied on top of the picture's own orientation wherever memento
draws it: thumbnails, previews and the copy sent to restoration. The files themselves are never changed.
"""

import io
import time

# PIL transpose for each number of quarter turns clockwise.
TRANSPOSE = {1: "ROTATE_270", 2: "ROTATE_180", 3: "ROTATE_90"}


def get(con, h):
    """Quarter turns clockwise chosen for an asset (0: none)."""
    row = con.execute("SELECT turns FROM main.rotations WHERE hash = ?", (h,)).fetchone()
    return row[0] if row else 0


def put(con, h, turns):
    """Store the rotation of an asset (any whole number of quarter turns; 0 forgets it). Returns 0-3."""
    turns = int(turns) % 4
    if turns:
        con.execute("INSERT INTO main.rotations(hash, turns, decided_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(hash) DO UPDATE SET turns = excluded.turns, decided_at = excluded.decided_at",
                    (h, turns, time.time()))
    else:
        con.execute("DELETE FROM main.rotations WHERE hash = ?", (h,))
    con.commit()
    return turns


def apply(im, turns):
    """A PIL image turned by that many quarter turns clockwise."""
    method = TRANSPOSE.get(int(turns or 0) % 4)
    if not method:
        return im
    from PIL import Image
    return im.transpose(getattr(Image.Transpose, method))


def rotate_webp(data, turns, quality=82):
    """WebP bytes of a picture (bytes in any format PIL reads) turned clockwise."""
    from PIL import Image
    im = apply(Image.open(io.BytesIO(data)), turns)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=quality)
    return buf.getvalue()
