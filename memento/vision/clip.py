"""CLIP ViT-B/32 on ONNX Runtime (ADR 0012): image and text embeddings, nothing else.

The model files are the ONNX export published by the Immich project (OpenAI's MIT weights), kept in the models
folder as ``ViT-B-32__openai/visual/model.onnx``, ``textual/model.onnx`` and ``textual/tokenizer.json`` and checked
by SHA-256 like every other model. Needs onnxruntime, and ``tokenizers`` for the text side
(``pip install 'memento-photos[vision]'``).
"""

from __future__ import annotations

import io
import logging
import threading

from ..restore.models import CLIP_TEXT, CLIP_TOKENIZER, CLIP_VISUAL, MODELS, ModelError
from .labels import MODEL

SIZE = 224
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
CONTEXT = 77
BATCH = 16

log = logging.getLogger("memento.vision")


def preprocess(np, data):
    """A picture (bytes) as CLIP sees it: shortest side to 224 px (bicubic), centre crop, normalised, CHW."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = SIZE / min(w, h)
        im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - SIZE) // 2, (h - SIZE) // 2
        im = im.crop((left, top, left + SIZE, top + SIZE))
        a = np.asarray(im, np.float32) / 255.0
    a = (a - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return a.transpose(2, 0, 1)


def unit(np, x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _run(np, session, name, x, progress=None):
    """Run a model over x in batches (some exports take one item at a time)."""
    fixed = session.get_inputs()[0].shape[0]
    step = fixed if isinstance(fixed, int) and fixed > 0 else BATCH
    out = []
    for i in range(0, len(x), step):
        ro = progress.run_options() if progress else None
        out.append(session.run(None, {name: x[i:i + step]}, ro)[0])
    return np.concatenate(out).astype(np.float32)


class Clip:
    """The CLIP image and text encoders of one models folder, loaded on first use and kept."""

    model = MODEL

    def __init__(self, models, backend):
        self.models, self.backend = models, backend
        self._visual = self._text = self._tok = None
        self._lock = threading.Lock()

    def _visual_session(self):
        with self._lock:
            if self._visual is None:
                self._visual = self.backend.session(self.models.path(CLIP_VISUAL), MODELS[CLIP_VISUAL].accelerate)
            return self._visual

    def _text_session(self):
        with self._lock:
            if self._text is None:
                try:
                    from tokenizers import Tokenizer
                except ImportError:
                    raise ModelError("the CLIP text side needs the 'tokenizers' package: "
                                     "pip install 'memento-photos[vision]'")
                tok = Tokenizer.from_file(self.models.path(CLIP_TOKENIZER))
                eot = tok.token_to_id("<|endoftext|>")
                tok.enable_truncation(CONTEXT)
                tok.enable_padding(length=CONTEXT, pad_id=eot, pad_token="<|endoftext|>")
                self._text = self.backend.session(self.models.path(CLIP_TEXT), MODELS[CLIP_TEXT].accelerate)
                self._tok = tok
            return self._text, self._tok

    def images(self, blobs, progress=None):
        """(unit embeddings (n, d) float32, [None or why a picture could not be read]). Rows of unreadable pictures
        are zeros."""
        import numpy as np

        session = self._visual_session()
        errors, arrays = [], []
        for data in blobs:
            try:
                arrays.append(preprocess(np, data))
                errors.append(None)
            except Exception as err:  # noqa: BLE001  a damaged thumbnail: reported, the others go on
                arrays.append(None)
                errors.append("%s: %s" % (type(err).__name__, err))
        ok = [a for a in arrays if a is not None]
        if not ok:
            return np.zeros((len(blobs), 0), np.float32), errors
        vecs = unit(np, _run(np, session, session.get_inputs()[0].name, np.stack(ok), progress))
        out = np.zeros((len(blobs), vecs.shape[1]), np.float32)
        out[[i for i, a in enumerate(arrays) if a is not None]] = vecs
        return out, errors

    def texts(self, prompts):
        """Unit text embeddings (n, d) float32 of prompts."""
        import numpy as np

        session, tok = self._text_session()
        inp = session.get_inputs()[0]
        dtype = np.int32 if "int32" in inp.type else np.int64
        ids = np.array([e.ids for e in tok.encode_batch(list(prompts))], dtype)
        return unit(np, _run(np, session, inp.name, ids))
