"""MUSIQ on ONNX Runtime (ADR 0022): one technical-quality score per photo, from a 1024 px preview, no torch.

MUSIQ (Ke et al., ICCV 2021, Google Research, Apache-2.0) reads a picture at several scales: resized to 224 and
384 px on its longer side, and at its own size, each cut into 32 px patches with a hashed position and a scale id.
The transformer then rates the whole sequence, whose length depends on the picture's shape. The patch extraction
below is the network's preprocessing written in numpy (it matches pyiqa's to float32 rounding); the network itself
is an ONNX export of the KonIQ-10k checkpoint, whose scores run from about 0 (bad) to 100 (excellent).
"""

from __future__ import annotations

import io
import math
import threading

from ..restore.models import MODELS, MUSIQ_MODEL

PATCH = 32
GRID = 10                  # hashed spatial positions: a 10 x 10 grid
SCALES = (224, 384)        # longer side of the resized copies; the picture at its own size comes last
PREVIEW_PX = 1024          # what memento rates: the photo at about screen size (never enlarged)


def _cubic(np, t, a=-0.75):
    t = np.abs(t)
    return np.where(t <= 1, ((a + 2) * t - (a + 3)) * t * t + 1,
                    np.where(t < 2, ((a * t - 5 * a) * t + 8 * a) * t - 4 * a, 0.0))


def _bicubic_matrix(np, n_in, n_out):
    """Rows: output pixels. Bicubic as torch's interpolate does it (a = -0.75, half-pixel centres, no antialias,
    edges clamped), which is what the network was used with."""
    src = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
    x0 = np.floor(src).astype(int)
    t = src - x0
    m = np.zeros((n_out, n_in))
    for k in range(-1, 3):
        np.add.at(m, (np.arange(n_out), np.clip(x0 + k, 0, n_in - 1)), _cubic(np, t - k))
    return m


def _resize(np, img, longer):
    """(3, h, w) -> aspect-preserving resize so that the longer side is 'longer'."""
    _, h, w = img.shape
    r = longer / max(h, w)
    rh, rw = round(h * r), round(w * r)
    return np.einsum("oh,chw,pw->cop", _bicubic_matrix(np, h, rh), img, _bicubic_matrix(np, w, rw), optimize=True)


def _patches(np, img, max_len, scale_id):
    """(3, h, w) -> (n, 3*32*32 + 3): TensorFlow 'same' padding, patches row by row, then the hashed position,
    the scale id and the mask (1); padded with zero rows (mask 0) or cut to max_len, unless max_len < 0."""
    c, h, w = img.shape
    ch, cw = math.ceil(h / PATCH), math.ceil(w / PATCH)
    ph, pw = ch * PATCH - h, cw * PATCH - w
    p = np.pad(img, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))
    p = p.reshape(c, ch, PATCH, cw, PATCH).transpose(1, 3, 0, 2, 4).reshape(ch * cw, c * PATCH * PATCH)
    pos_h = np.minimum(np.floor(np.arange(ch) * GRID / ch), GRID - 1)
    pos_w = np.minimum(np.floor(np.arange(cw) * GRID / cw), GRID - 1)
    spatial = (pos_h[:, None] * GRID + pos_w[None, :]).reshape(-1)
    out = np.concatenate([p, spatial[:, None], np.full((len(p), 1), scale_id), np.ones((len(p), 1))], axis=1)
    if max_len >= 0:
        if len(out) < max_len:
            out = np.concatenate([out, np.zeros((max_len - len(out), out.shape[1]))])
        out = out[:max_len]
    return out


def network_input(np, rgb):
    """RGB uint8 array (h, w, 3) -> float32 (1, seq, 3075), the patch sequence the network reads."""
    img = (rgb.astype(np.float64) / 255.0 - 0.5) * 2
    img = img.transpose(2, 0, 1)
    parts = [_patches(np, _resize(np, img, n), int(math.ceil(n / PATCH) ** 2), i) for i, n in enumerate(SCALES)]
    parts.append(_patches(np, img, -1, len(SCALES)))
    return np.concatenate(parts)[None].astype(np.float32)


class Musiq:
    """The MUSIQ session of one models folder, loaded on first use and kept."""

    def __init__(self, models, backend):
        self.models, self.backend = models, backend
        self._session = None
        self._lock = threading.Lock()

    def session(self):
        with self._lock:
            if self._session is None:
                self._session = self.backend.session(self.models.path(MUSIQ_MODEL), MODELS[MUSIQ_MODEL].accelerate)
            return self._session

    def scores(self, blobs):
        """([score or None per picture], [None or why it could not be rated]). Pictures are memento's previews
        (JPEG, at most PREVIEW_PX on the longer side); one at a time, as their sequences differ in length."""
        import numpy as np
        from PIL import Image

        session = self.session()
        name = session.get_inputs()[0].name
        out, errors = [], []
        for data in blobs:
            try:
                with Image.open(io.BytesIO(data)) as im:
                    rgb = np.asarray(im.convert("RGB"))
                x = network_input(np, rgb)
                out.append(float(np.asarray(session.run(None, {name: x})[0]).reshape(-1)[0]))
                errors.append(None)
            except Exception as err:  # noqa: BLE001  a damaged preview: reported, the others go on
                out.append(None)
                errors.append("%s: %s" % (type(err).__name__, err))
        return out, errors
