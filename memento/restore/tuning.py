"""Worker settings that can change while it runs (ADR 0023): tile overlaps, the tile guard, the smallest face.

They live in a JSON file next to the worker token, written through the worker's /tuning endpoint (from memento's
Worker page) or by hand, and are read again at the start of every run, so a change applies to the next run without
a restart. A value left out, or out of its bounds, takes the default.
"""

import json
import os
import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class Setting:
    default: float
    low: float
    high: float
    integer: bool
    help: str


SETTINGS = {
    "sr_overlap": Setting(32, 0, 64, True, "pixels of overlap between enlarging tiles (more: fewer seams, slower)"),
    "deblur_overlap": Setting(64, 0, 96, True, "pixels of overlap between motion-deblur tiles (long smears need more)"),
    "guard": Setting(1, 0, 1, True, "1: where a model goes out of range, keep the picture there (tile guard); 0: off"),
    "guard_low": Setting(-0.1, -1.0, 0.0, False, "lowest model output accepted (0..1 is the picture's range)"),
    "guard_high": Setting(1.1, 1.0, 2.0, False, "highest model output accepted"),
    "guard_margin": Setting(16, 0, 64, True, "pixels around a bad one that keep the picture too"),
    "guard_fade": Setting(8, 0, 32, True, "pixels over which the kept picture fades back into the model's output"),
    "min_face": Setting(24, 8, 128, True, "smallest face restored without references, in original pixels"),
}


def clean(values):
    """Only known settings, within bounds, of the right type; others dropped."""
    out = {}
    for k, v in (values or {}).items():
        s = SETTINGS.get(k)
        if s is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        v = min(max(float(v), s.low), s.high)
        out[k] = int(round(v)) if s.integer else v
    return out


class Tuning:
    """The settings file, read again when it changes."""

    def __init__(self, path=None):
        self.path = os.path.abspath(os.path.expanduser(path)) if path else None
        self._lock = threading.Lock()
        self._seen, self._values = None, {}

    def values(self):
        """{name: value} for every setting (the file's value or the default)."""
        out = {k: s.default for k, s in SETTINGS.items()}
        out.update(self._read())
        return out

    def _read(self):
        if not self.path:
            return {}
        try:
            st = os.stat(self.path)
        except OSError:
            return {}
        key = (st.st_size, st.st_mtime_ns)
        with self._lock:
            if key != self._seen:
                try:
                    with open(self.path) as f:
                        self._values = clean(json.load(f))
                except (OSError, ValueError, AttributeError):
                    self._values = {}
                self._seen = key
            return dict(self._values)

    def describe(self):
        vals, own = self.values(), self._read()
        return {"path": self.path, "settings": [
            {"name": k, "value": vals[k], "default": s.default, "low": s.low, "high": s.high, "integer": s.integer,
             "changed": k in own, "help": s.help} for k, s in SETTINGS.items()]}

    def change(self, values):
        """Merge 'values' into the file; a value of None goes back to the default. Unknown names: ValueError."""
        unknown = set(values or {}) - set(SETTINGS)
        if unknown:
            raise ValueError("unknown settings: %s" % ", ".join(sorted(unknown)))
        if not self.path:
            raise ValueError("this worker keeps no settings file")
        own = self._read()
        own.update(clean({k: v for k, v in values.items() if v is not None}))
        for k, v in values.items():
            if v is None:
                own.pop(k, None)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(own, f, indent=1, sort_keys=True)
        os.replace(tmp, self.path)
        return self.describe()

    def guard(self):
        """The tile guard's parameters for tiling.upscale_tiled, or None when it is off."""
        v = self.values()
        if not v["guard"]:
            return None
        return {"low": v["guard_low"], "high": v["guard_high"], "margin": v["guard_margin"], "fade": v["guard_fade"]}
