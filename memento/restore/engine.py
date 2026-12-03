"""Restoration engine: super-resolution tile by tile, then face restoration, on ONNX Runtime.

Needs the optional extra ``memento-photos[restore]`` (onnxruntime, numpy, opencv-python-headless). The execution
provider (CPU, CoreML, CUDA) is configuration; CoreML falls back to the CPU when it refuses a model.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from dataclasses import asdict, dataclass

from .models import DETECTOR, FACE_MODEL, MODELS, ModelDir, ModelError

SCALES = (1, 2, 4)
MAX_SR_MEGAPIXELS = 2.5      # input size for super-resolution: x4 of 2.5 MP is 40 MP, about 0.5 GB while blending
MAX_MEGAPIXELS = 40.0        # any input (faces only)
JPEG_QUALITY = 95

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "coreml": [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
               "CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
}


class OptionsError(ValueError):
    """The requested combination of model, scale and faces is not valid."""


@dataclass(frozen=True)
class Options:
    model: str | None = "general-x4v3"   # super-resolution model, or None for faces only
    scale: int = 2                        # final size against the original: 1, 2 or 4
    faces: bool = False                   # restore faces after super-resolution

    def validate(self):
        if self.scale not in SCALES:
            raise OptionsError("scale must be one of %s" % ", ".join(map(str, SCALES)))
        if self.model is None:
            if not self.faces:
                raise OptionsError("choose a super-resolution model, faces, or both")
            if self.scale != 1:
                raise OptionsError("without a super-resolution model the scale is 1")
            return self
        info = MODELS.get(self.model)
        if info is None or info.kind != "sr":
            raise OptionsError("unknown super-resolution model %r" % self.model)
        if self.scale > info.scale:
            raise OptionsError("%s enlarges up to x%d" % (info.label, info.scale))
        return self

    def to_params(self):
        return {"model": self.model or "", "scale": str(self.scale), "faces": "1" if self.faces else "0"}

    @classmethod
    def from_params(cls, model=None, scale=2, faces=False):
        faces = faces in (True, 1, "1", "true", "yes")
        try:
            scale = int(scale)
        except (TypeError, ValueError):
            raise OptionsError("scale must be a number")
        return cls(model or None, scale, faces).validate()


def check_size(width, height, opts):
    mp = width * height / 1e6
    if opts.model and mp > MAX_SR_MEGAPIXELS:
        raise OptionsError("%.1f MP is too large to enlarge (up to %.1f MP); it does not need it either"
                           % (mp, MAX_SR_MEGAPIXELS))
    if mp > MAX_MEGAPIXELS:
        raise OptionsError("%.0f MP is too large (up to %.0f MP)" % (mp, MAX_MEGAPIXELS))


class Backend:
    """Creates ONNX Runtime sessions for one execution provider."""

    def __init__(self, provider="cpu", threads=0, cache_dir=None):
        if provider not in PROVIDERS:
            raise ValueError("provider must be one of %s" % ", ".join(PROVIDERS))
        self.provider, self.threads = provider, threads
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/memento/coreml")

    def session(self, path, accelerate=True):
        """accelerate=False: the CPU even when the backend has another provider (for models CoreML splits up)."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        provider = self.provider if accelerate else "cpu"
        providers = PROVIDERS[provider]
        if provider == "coreml":
            os.makedirs(self.cache_dir, exist_ok=True)
            name, conf = providers[0]
            providers = [(name, dict(conf, ModelCacheDirectory=self.cache_dir))] + providers[1:]
        try:
            return ort.InferenceSession(path, sess_options=opts, providers=providers)
        except Exception:  # noqa: BLE001  CoreML or CUDA refused the model: the CPU always works
            if provider == "cpu":
                raise
            return ort.InferenceSession(path, sess_options=opts, providers=PROVIDERS["cpu"])


class Upscaler:
    """A fixed-size super-resolution model run tile by tile."""

    def __init__(self, session, overlap=32):
        from .tiling import upscale_tiled

        self._tiled = upscale_tiled
        self.sess = session
        inp, out = session.get_inputs()[0], session.get_outputs()[0]
        self.name, self.tile = inp.name, int(inp.shape[2])
        self.scale = int(out.shape[2]) // self.tile
        self.overlap = min(overlap, self.tile // 4)

    def __call__(self, rgb):
        import numpy as np

        h, w = rgb.shape[:2]
        ph, pw = max(0, self.tile - h), max(0, self.tile - w)   # smaller than one tile: pad, then crop
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        out = self._tiled(rgb, lambda x: self.sess.run(None, {self.name: x})[0], self.scale, self.tile, self.overlap)
        return out[: h * self.scale, : w * self.scale]


# Five-point template of the 512 px face crops the face models were trained on (FFHQ alignment).
FACE_TEMPLATE = ((192.98138, 239.94708), (318.90277, 240.19360), (256.63416, 314.01935),
                 (201.26117, 371.41043), (313.08905, 371.15118))


class FaceRestorer:
    """Finds faces with YuNet, restores each aligned 512 px crop and pastes it back inside a soft oval."""

    def __init__(self, session, detector_path, min_face=24):
        import cv2
        import numpy as np

        self.cv2, self.np = cv2, np
        self.sess, self.detector_path, self.min_face = session, detector_path, min_face
        self.name = session.get_inputs()[0].name
        self.template = np.array(FACE_TEMPLATE, np.float32)
        mask = np.zeros((512, 512), np.float32)
        cv2.ellipse(mask, (256, 270), (215, 250), 0, 0, 360, 1.0, -1)   # the face only: hair and background stay
        self.mask = mask

    def detect(self, rgb):
        cv2 = self.cv2
        h, w = rgb.shape[:2]
        s = min(1.0, 1024.0 / max(h, w))
        small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        det = cv2.FaceDetectorYN.create(self.detector_path, "", (small.shape[1], small.shape[0]), 0.6, 0.3)
        _, faces = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        return [] if faces is None else [(f[4:14].reshape(5, 2) / s, float(f[2]) / s) for f in faces]

    def __call__(self, rgb, enlarged=1.0):
        """Restore the faces of rgb; 'enlarged' converts min_face from original pixels to rgb's pixels."""
        cv2, np = self.cv2, self.np
        h, w = rgb.shape[:2]
        out, n = rgb.astype(np.float32), 0
        for points, width in self.detect(rgb):
            if width < self.min_face * enlarged:
                continue   # too small to hold real detail: the model would invent the face
            M, _ = cv2.estimateAffinePartial2D(points.astype(np.float32), self.template, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            x = np.ascontiguousarray((crop.astype(np.float32) / 255).transpose(2, 0, 1)[None])
            face = np.clip(self.sess.run(None, {self.name: x})[0][0].transpose(1, 2, 0) * 255, 0, 255)
            inv = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(face, inv, (w, h), flags=cv2.INTER_LANCZOS4)
            mask = cv2.warpAffine(self.mask, inv, (w, h))
            e = max(1, int(np.sqrt(mask.sum())) // 20)    # erode and feather in proportion to the face
            mask = cv2.erode(mask, np.ones((e, e), np.uint8))
            mask = cv2.GaussianBlur(mask, (2 * e + 1, 2 * e + 1), 0)[..., None]
            out = out * (1 - mask) + back * mask
            n += 1
        return np.clip(out + 0.5, 0, 255).astype(np.uint8), n


class Restorer:
    """Runs Options on a decoded picture. Sessions are created on first use and kept."""

    def __init__(self, models: ModelDir, backend: Backend):
        self.models, self.backend = models, backend
        self._sessions = {}
        self._lock = threading.Lock()

    def _session(self, model_id):
        with self._lock:
            s = self._sessions.get(model_id)
            if s is None:
                s = self._sessions[model_id] = self.backend.session(self.models.path(model_id),
                                                                    MODELS[model_id].accelerate)
            return s

    def __call__(self, im, opts: Options):
        """PIL image in, (PIL image, number of faces restored) out."""
        import numpy as np
        from PIL import Image

        opts.validate()
        im = im.convert("RGB")
        w, h = im.size
        check_size(w, h, opts)
        rgb = np.asarray(im)
        if opts.model:
            rgb = Upscaler(self._session(opts.model))(rgb)
            if rgb.shape[1] != w * opts.scale:
                rgb = np.asarray(Image.fromarray(rgb).resize((w * opts.scale, h * opts.scale), Image.LANCZOS))
        n = 0
        if opts.faces:
            fr = FaceRestorer(self._session(FACE_MODEL), self.models.path(DETECTOR))
            rgb, n = fr(rgb, enlarged=opts.scale)
        return Image.fromarray(rgb), n


def encode_png(im):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def decode(data):
    from PIL import Image

    im = Image.open(io.BytesIO(data))
    im.load()
    return im


class LocalRunner:
    """Restores in this process. Both runners take PNG bytes and return (JPEG bytes, info)."""

    def __init__(self, restorer, where="this computer"):
        self.restorer, self.where = restorer, where

    def describe(self):
        return {"where": self.where, "provider": self.restorer.backend.provider,
                "models": self.restorer.models.available()}

    def run(self, png, opts: Options):
        t = time.perf_counter()
        out, n = self.restorer(decode(png), opts)
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=JPEG_QUALITY)
        info = {"seconds": round(time.perf_counter() - t, 2), "faces": n, "width": out.width,
                "height": out.height, "options": asdict(opts)}
        return buf.getvalue(), info


class WorkerError(Exception):
    """The model worker could not be reached or refused the job."""


class WorkerClient:
    """Sends a picture to ``memento worker`` over HTTP (urllib, no extra dependency)."""

    def __init__(self, url, token, timeout=900):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout
        self.where = "worker at %s" % self.url

    def _request(self, path, data=None, params=None, timeout=None):
        import urllib.error
        import urllib.parse
        import urllib.request

        q = "?" + urllib.parse.urlencode(params) if params else ""
        req = urllib.request.Request(self.url + path + q, data=data, method="POST" if data is not None else "GET")
        req.add_header("Authorization", "Bearer " + self.token)
        if data is not None:
            req.add_header("Content-Type", "image/png")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read()).get("detail", err.reason)
            except Exception:  # noqa: BLE001
                detail = err.reason
            raise WorkerError("worker: %s" % detail)
        except (urllib.error.URLError, OSError) as err:
            raise WorkerError("cannot reach the worker at %s (%s)" % (self.url, getattr(err, "reason", err)))

    def describe(self):
        try:
            body, _ = self._request("/health", timeout=5)
            out = json.loads(body)
        except (WorkerError, ValueError) as err:
            return {"where": self.where, "error": str(err)}
        out["where"] = self.where
        return out

    def run(self, png, opts: Options):
        body, headers = self._request("/restore", data=png, params=opts.to_params())
        return body, json.loads(headers.get("X-Memento-Info") or "{}")
