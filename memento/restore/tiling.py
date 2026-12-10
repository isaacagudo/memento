"""Tiled super-resolution with feathered blending.

Runs a fixed-size super-resolution model tile by tile, so peak memory depends on the tile, not on the photo.
Overlapping tiles drop their outer half-overlap (little context there) and blend the rest with linear ramps.
Only the output buffer grows with the photo: (H*scale) x (W*scale) x 3 float32.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

Infer = Callable[[np.ndarray], np.ndarray]  # NCHW float32 in [0, 1] -> NCHW float32, spatially scaled
OnTile = Callable[[int, int], None]         # (tiles done, tiles in all), called before each tile and at the end

# A model's output should stay in [0, 1]; a little overshoot near edges is normal. Far outside it, the network has
# blown up there (NAFNet REDS does on some thin dark lines, on any execution provider): those pixels, and a margin
# around them, take the input picture instead, faded in, so a restoration never shows garbage.
GUARD_LOW, GUARD_HIGH = -0.1, 1.1
GUARD_MARGIN = 16           # output pixels around a bad one that are replaced too
GUARD_FADE = 8              # then faded back to the model's output over this many pixels


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation by a (2r+1) square, with cumulative sums (no scipy)."""
    if r <= 0:
        return mask
    m = mask.astype(np.int32)
    c = np.pad(m, ((r + 1, r), (0, 0))).cumsum(0)
    m = c[2 * r + 1:] - c[:-2 * r - 1]
    c = np.pad(m, ((0, 0), (r + 1, r))).cumsum(1)
    return (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) > 0


GUARD = {"low": GUARD_LOW, "high": GUARD_HIGH, "margin": GUARD_MARGIN, "fade": GUARD_FADE}


def guard(res: np.ndarray, patch: np.ndarray, scale: int, low: float = GUARD_LOW, high: float = GUARD_HIGH,
          margin: int = GUARD_MARGIN, fade: int = GUARD_FADE) -> tuple[np.ndarray, int]:
    """(res with blown-up areas replaced by the input picture, number of bad pixels). res: HxWx3 output of one
    tile; patch: its HxWx3 input in [0, 1] (scale times smaller). The limits can change while the worker runs
    (restore/tuning.py, ADR 0023)."""
    bad = ((res < low) | (res > high) | ~np.isfinite(res)).any(axis=2)
    n = int(bad.sum())
    if not n:
        return res, 0
    core = _dilate(bad, int(margin))
    weight = core.astype(np.float32)
    for k in range(1, int(fade) + 1):   # linear fade outside the core
        ring = _dilate(core, k) & (weight == 0)
        weight[ring] = 1 - k / (fade + 1)
    base = np.repeat(np.repeat(patch, scale, axis=0), scale, axis=1) if scale > 1 else patch
    res = np.where(np.isfinite(res), res, 0)
    return res * (1 - weight[..., None]) + base * weight[..., None], n


def _starts(length: int, tile: int, step: int) -> list[int]:
    """Tile origins along one axis; the last tile is aligned to the end so every pixel is covered."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def _ramp(n_out: int, fade: int, fade_start: bool, fade_end: bool, margin: int = 0) -> np.ndarray:
    """1-D weights on the sides that overlap a neighbour: ~0 over `margin` pixels (where the tile lacked context),
    then a linear ramp over `fade` pixels, then 1."""
    w = np.ones(n_out, np.float32)
    if fade > 0 or margin > 0:
        r = np.concatenate([np.full(margin, 1e-4, np.float32),
                            (np.arange(fade, dtype=np.float32) + 0.5) / max(fade, 1)])
        k = len(r)
        if fade_start:
            w[:k] = np.minimum(w[:k], r)
        if fade_end:
            w[-k:] = np.minimum(w[-k:], r[::-1])
    return w


def upscale_tiled(img: np.ndarray, infer: Infer, scale: int = 4, tile: int = 128, overlap: int = 16,
                  on_tile: Optional[OnTile] = None, report: Optional[dict] = None,
                  guard_with: Optional[dict] = GUARD) -> np.ndarray:
    """Upscale an HxWx3 uint8 RGB image. `tile` and `overlap` are in input pixels. `on_tile` reports progress
    and may raise to stop between tiles.

    tile=128 keeps Real-ESRGAN x4plus under ~0.7 GB on CPU (measured); tile=256 needs ~1.9 GB.
    `report`, if given, gets "guarded": the number of output pixels where the model blew up (see guard()).
    `guard_with`: guard()'s limits (low, high, margin, fade); None turns the guard off.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an HxWx3 RGB image")
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be smaller than the tile")
    h, w = img.shape[:2]
    th, tw = min(tile, h), min(tile, w)
    step = tile - overlap
    ys, xs = _starts(h, th, step), _starts(w, tw, step)
    out = np.zeros((h * scale, w * scale, 3), np.float32)
    weight = np.zeros((h * scale, w * scale, 1), np.float32)
    src = img.astype(np.float32) / 255.0
    total, done, guarded = len(ys) * len(xs), 0, 0
    for y in ys:
        for x in xs:
            if on_tile:
                on_tile(done, total)
            done += 1
            patch = src[y:y + th, x:x + tw].transpose(2, 0, 1)[None]
            res = infer(np.ascontiguousarray(patch))[0].transpose(1, 2, 0)
            if res.shape[:2] != (th * scale, tw * scale):
                raise ValueError("model output %s does not match scale %d" % (res.shape, scale))
            if guard_with is not None:
                res, n_bad = guard(res, src[y:y + th, x:x + tw], scale, **guard_with)
                guarded += n_bad
            # Fade only on sides shared with a neighbouring tile; the overlap actually used can be larger
            # than `overlap` for the last tile, so the fade is capped at the requested overlap.
            margin = (overlap // 2) * scale        # tile borders see too little context: discard them
            fade = overlap * scale - margin
            wy = _ramp(th * scale, fade, y > 0, y + th < h, margin)
            wx = _ramp(tw * scale, fade, x > 0, x + tw < w, margin)
            m = (wy[:, None] * wx[None, :])[..., None]
            oy, ox = y * scale, x * scale
            out[oy:oy + th * scale, ox:ox + tw * scale] += res * m
            weight[oy:oy + th * scale, ox:ox + tw * scale] += m
    if on_tile:
        on_tile(done, total)
    if report is not None:
        report["guarded"] = report.get("guarded", 0) + guarded
    out /= np.maximum(weight, 1e-8)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
