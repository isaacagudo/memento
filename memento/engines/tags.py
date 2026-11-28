"""Raw EXIF / QuickTime / XMP tags through ExifTool, as one persistent process (``-stay_open``).

Optional: without ExifTool (or pyexiftool) the viewer shows only the normalized fields from archivero.
ExifTool only reads here; memento writes metadata only into exported copies (M3).
"""

import shutil
import threading
from collections import OrderedDict

_lock = threading.Lock()
_helper = None
_cache = OrderedDict()
CACHE_SIZE = 256
SKIP_GROUPS = ("ExifTool:", "System:", "File:Directory", "SourceFile")


def status():
    """None when raw tags can be read, else the reason they cannot."""
    try:
        import exiftool  # noqa: F401
    except ImportError:
        return "pyexiftool is not installed (pip install 'memento-photos[exiftool]')"
    if not shutil.which("exiftool"):
        return "ExifTool is not installed (https://exiftool.org)"
    return None


def _get_helper():
    global _helper
    if _helper is None:
        import exiftool
        _helper = exiftool.ExifToolHelper(common_args=["-G1", "-s", "-a", "-api", "LargeFileSupport=1"])
        _helper.run()
    return _helper


def read_tags(h, path):
    """Tags of one file as {group: {tag: value}}, cached by content hash."""
    with _lock:
        if h in _cache:
            _cache.move_to_end(h)
            return _cache[h]
        meta = _get_helper().get_metadata(path)[0]
        groups = OrderedDict()
        for key, value in meta.items():
            if key.startswith(SKIP_GROUPS):
                continue
            group, _, tag = key.partition(":")
            if not tag:
                group, tag = "Other", key
            if isinstance(value, (bytes, bytearray)) or (isinstance(value, str) and value.startswith("(Binary")):
                value = "(binary)"
            groups.setdefault(group, OrderedDict())[tag] = value
        _cache[h] = groups
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
        return groups


def close():
    global _helper
    with _lock:
        if _helper is not None:
            try:
                _helper.terminate()
            except Exception:
                pass
            _helper = None
