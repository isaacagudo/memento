"""SigLIP 2 on ONNX Runtime (ADR 0024): image and text embeddings for scene search, in any language.

The files are Google's SigLIP 2 B/16 (224 px) weights exported by ``scripts/export_search_model.py``: an image
encoder, a text encoder and the Gemma tokenizer, checked by SHA-256 like every model. The preprocessing is the one
of Google's demo: the picture squashed to 224 x 224 (no crop, so the whole photo counts) with values in [-1, 1]; the
text lowercased, without a start token, with the end token kept last when cut, padded with 0 to 64 tokens.

Unlike CLIP, SigLIP was trained to answer each (text, picture) pair on its own with a sigmoid, so
``sigmoid(exp(T) * cosine + B)`` reads as a chance that the text describes the picture; search uses it to tell
good matches from weak ones.
"""

from __future__ import annotations

import io
import math
import threading

from ..restore.models import MODELS, SEARCH_TEXT, SEARCH_TOKENIZER, SEARCH_VISUAL, ModelError

MODEL = "SigLIP2-B16-224"      # vis_embeddings.model of its vectors
SIZE = 224
SEQLEN = 64
PAD, EOS = 0, 1
# the learned temperature (log) and bias of this checkpoint (scripts/export_search_model.py prints them)
T, B = 4.724453449249268, -16.771724700927734
BATCH = 16


def preprocess(np, data):
    """A picture (bytes) as SigLIP 2 sees it: squashed to 224 x 224 (bilinear), values in [-1, 1], CHW."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(im, np.float32)
    return (a / 127.5 - 1.0).transpose(2, 0, 1)


def token_ids(np, tok, texts):
    """(n, 64) int64 token ids: lowercase, no start token, the end token last even when the text is cut."""
    out = np.full((len(texts), SEQLEN), PAD, np.int64)
    for i, s in enumerate(texts):
        ids = tok.encode(s.lower(), add_special_tokens=False).ids[:SEQLEN - 1] + [EOS]
        out[i, :len(ids)] = ids
    return out


def probability(np, cosine):
    """The model's chance that a text describes a picture, from their cosine similarity."""
    return 1.0 / (1.0 + np.exp(-(math.exp(T) * np.asarray(cosine, np.float32) + B)))


def cosine_for(p):
    """The cosine similarity at which probability() reaches p (0 < p < 1)."""
    return (math.log(p / (1.0 - p)) - B) / math.exp(T)


def unit(np, x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Siglip:
    """The SigLIP 2 encoders of one models folder, loaded on first use and kept."""

    model = MODEL

    def __init__(self, models, backend):
        self.models, self.backend = models, backend
        self._visual = self._text = self._tok = None
        self._lock = threading.Lock()

    def _visual_session(self):
        with self._lock:
            if self._visual is None:
                self._visual = self.backend.session(self.models.path(SEARCH_VISUAL), MODELS[SEARCH_VISUAL].accelerate)
            return self._visual

    def _text_session(self):
        with self._lock:
            if self._text is None:
                try:
                    from tokenizers import Tokenizer
                except ImportError:
                    raise ModelError("scene search needs the 'tokenizers' package: pip install 'memento-photos[vision]'")
                tok = Tokenizer.from_file(self.models.path(SEARCH_TOKENIZER))
                tok.no_padding()
                tok.no_truncation()
                # the text tower runs on the CPU: one search is a few tens of milliseconds
                self._text = self.backend.session(self.models.path(SEARCH_TEXT), False)
                self._tok = tok
            return self._text, self._tok

    def images(self, blobs, progress=None):
        """(unit embeddings (n, d) float32, [None or why a picture could not be read]); unreadable rows are zeros."""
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
        name = session.get_inputs()[0].name
        vecs = []
        x = np.stack(ok)
        for i in range(0, len(x), BATCH):
            ro = progress.run_options() if progress else None
            vecs.append(session.run(None, {name: x[i:i + BATCH]}, ro)[0])
        vecs = unit(np, np.concatenate(vecs).astype(np.float32))
        out = np.zeros((len(blobs), vecs.shape[1]), np.float32)
        out[[i for i, a in enumerate(arrays) if a is not None]] = vecs
        return out, errors

    def texts(self, texts):
        """Unit text embeddings (n, d) float32."""
        import numpy as np

        session, tok = self._text_session()
        ids = token_ids(np, tok, list(texts))
        name = session.get_inputs()[0].name
        return unit(np, session.run(None, {name: ids})[0].astype(np.float32))
