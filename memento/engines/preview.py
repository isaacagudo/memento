"""Large previews (1,600 px WebP), rendered on first view and cached in <memento.db>.cache/preview/.

The picture is read from one of its copies: a file on disk, or a member streamed out of its archive in memory
through archivero's backends (nothing is extracted). Sources are only ever opened for reading.
"""

import io
import os
import threading

from ..db import cache_dir
from . import catalog, rotations

PREVIEW_PX = 1600
PREVIEW_QUALITY = 82
MAX_READ = 512 * 1024 * 1024

_lock = threading.Lock()
_heif = None


def _image_module():
    global _heif
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    Image.MAX_IMAGE_PIXELS = None
    if _heif is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _heif = True
        except ImportError:
            _heif = False
    return Image


def preview_path(db_path, h, turns=0):
    name = h + (".r%d" % turns if turns else "") + ".webp"
    return os.path.join(cache_dir(db_path), "preview", h[:2], h[2:4], name)


def read_copy(con, h):
    """Bytes of the first readable copy of an asset, or None."""
    for origin, path, container, inner in catalog.readable_instances(con, h):
        try:
            if origin == "file":
                if os.path.getsize(path) > MAX_READ:
                    continue
                with open(path, "rb") as f:
                    return f.read()
            data = _read_member(con, container, inner)
            if data is not None:
                return data
        except OSError:
            continue
    return None


def _read_member(con, container, inner):
    from archivero.archives import backend_for
    fmt = catalog.inventory_format(con, container)
    backend = backend_for(fmt) if fmt else None
    if backend is None:
        return None
    want = inner.rstrip("/")
    for m, f in backend.streams(container):
        if m.inner_path.rstrip("/") == want:
            if m.size and m.size > MAX_READ:
                return None
            return f.read()
    return None


def largest_embedded_jpeg(Image, data):
    """The largest JPEG preview embedded in a RAW file."""
    best, start = None, 0
    for _ in range(64):
        i = data.find(b"\xff\xd8\xff", start)
        if i < 0:
            break
        start = i + 3
        try:
            im = Image.open(io.BytesIO(data[i:]))
            area = im.size[0] * im.size[1]
        except Exception:
            continue
        if best is None or area > best[0]:
            best = (area, i)
    return Image.open(io.BytesIO(data[best[1]:])) if best else None


TRANSPOSE = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE", 6: "ROTATE_270",
             7: "TRANSVERSE", 8: "ROTATE_90"}


def open_image(data, kind, orientation, draft=None):
    """The picture as a PIL image, upright (orientation applied); RAW files give their largest embedded JPEG.
    'draft' (a size) lets JPEG decoding skip detail a smaller result does not need."""
    Image = _image_module()
    from PIL import ImageOps
    if kind == "raw":
        im = None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:
            im = largest_embedded_jpeg(Image, data)
        if im is None:
            raise ValueError("no preview inside the RAW file")
        im.load()
        method = TRANSPOSE.get(orientation or 1)
        if method:
            im = im.transpose(getattr(Image, method))
    else:
        im = Image.open(io.BytesIO(data))
        if draft and im.format == "JPEG":
            im.draft("RGB", draft)
        im = ImageOps.exif_transpose(im)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA" if "A" in im.getbands() or im.mode == "P" else "RGB")
    return im


def render(data, kind, orientation):
    """WebP bytes of a preview, PREVIEW_PX on the longest side, orientation applied."""
    im = open_image(data, kind, orientation, draft=(PREVIEW_PX, PREVIEW_PX))
    im.thumbnail((PREVIEW_PX, PREVIEW_PX))
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=PREVIEW_QUALITY)
    return buf.getvalue()


def _write(dest, out):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = "%s.%d.tmp" % (dest, threading.get_ident())
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, dest)


def get_preview(con, db_path, h, kind, orientation, turns=0):
    """Path of the cached preview, rendering it first if needed. None when no copy can be read.
    'turns': the user's rotation (ADR 0014), cached as its own file made from the upright preview."""
    dest = preview_path(db_path, h, turns)
    if os.path.isfile(dest):
        return dest
    with _lock:
        if os.path.isfile(dest):
            return dest
        base = preview_path(db_path, h)
        if not os.path.isfile(base):
            data = read_copy(con, h)
            if data is None:
                return None
            _write(base, render(data, kind, orientation))
        if turns:
            with open(base, "rb") as f:
                _write(dest, rotations.rotate_webp(f.read(), turns, PREVIEW_QUALITY))
    return dest


def preview_bytes(con, db_path, h, kind, orientation, turns=0):
    """The preview's WebP bytes, turned 'turns', without writing the cache: read from it when there, else rendered
    in memory. For a scan of every photo, which would otherwise fill the cache with all of them. None when no
    copy can be read."""
    for path, t in ((preview_path(db_path, h, turns), 0), (preview_path(db_path, h), turns)):
        if os.path.isfile(path):
            with open(path, "rb") as f:
                data = f.read()
            break
    else:
        raw = read_copy(con, h)
        if raw is None:
            return None
        data, t = render(raw, kind, orientation), turns
    return rotations.rotate_webp(data, t, PREVIEW_QUALITY) if t else data
