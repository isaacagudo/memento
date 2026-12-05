"""Restoration engine: super-resolution tile by tile, then face restoration, on ONNX Runtime.

Needs the optional extra ``memento-photos[restore]`` (onnxruntime, numpy, opencv-python-headless). The execution
provider (CPU, CoreML, CUDA) is configuration; CoreML falls back to the CPU when it refuses a model.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass

from .models import DETECTOR, FACE_MODEL, MODELS, RECOGNIZER, ModelDir, ModelError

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


log = logging.getLogger("memento.restore")


class OptionsError(ValueError):
    """The requested combination of model, scale and faces is not valid."""


class Cancelled(Exception):
    """The run was stopped on request."""


class Progress:
    """Where a run is (stage, steps done), for the viewer and the log; also carries the request to stop it.

    A stop is honoured between tiles and between faces, and interrupts the model call in progress
    (ONNX Runtime's RunOptions.terminate). Loading a model (CoreML compiles it the first time) cannot be interrupted:
    the run stops as soon as the model is ready.
    """

    LOG_EVERY = 10          # percent

    def __init__(self, label=""):
        self.label = label
        self.started = time.time()
        self.stage, self.done, self.total = "starting", 0, 0
        self.stage_started = self.started
        self.cancelled = False
        self._logged = -1
        self._run_options = []

    def run_options(self):
        """RunOptions for one model call, terminated if a stop arrives meanwhile."""
        try:
            import onnxruntime as ort
        except ImportError:
            return None
        ro = ort.RunOptions()
        if self.cancelled:
            ro.terminate = True
        self._run_options.append(ro)
        return ro

    def set(self, stage, done=0, total=0):
        if stage != self.stage:
            self.stage_started = time.time()
            self._logged = -1
        self.stage, self.done, self.total = stage, done, total
        self.check()
        if total:
            pct = int(100 * done / total)
            if pct // self.LOG_EVERY != self._logged // self.LOG_EVERY or done == total:
                self._logged = pct
                eta = self.eta()
                log.info("%s%s: %d/%d (%d%%), %.1f s%s", self.label and self.label + " ", stage, done, total, pct,
                         time.time() - self.stage_started, ", about %.0f s left" % eta if eta is not None else "")
            else:
                log.debug("%s: %d/%d", stage, done, total)

    def eta(self):
        if not self.total or not self.done:
            return None
        spent = time.time() - self.stage_started
        return spent / self.done * (self.total - self.done)

    def check(self):
        if self.cancelled:
            raise Cancelled("stopped")

    def cancel(self):
        self.cancelled = True
        for ro in self._run_options:
            ro.terminate = True

    def snapshot(self):
        eta = self.eta()
        return {"stage": self.stage, "done": self.done, "total": self.total,
                "percent": round(100 * self.done / self.total) if self.total else None,
                "elapsed": round(time.time() - self.started, 1), "eta": round(eta) if eta is not None else None,
                "stopping": self.cancelled}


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
        t = time.perf_counter()
        log.info("loading %s on %s%s", os.path.basename(path), provider,
                 " (CoreML compiles it the first time: this can take minutes)" if provider == "coreml" else "")
        try:
            s = ort.InferenceSession(path, sess_options=opts, providers=providers)
        except Exception as err:  # noqa: BLE001  CoreML or CUDA refused the model: the CPU always works
            if provider == "cpu":
                raise
            log.warning("%s refused %s (%s); using the CPU", provider, os.path.basename(path), err)
            s = ort.InferenceSession(path, sess_options=opts, providers=PROVIDERS["cpu"])
        log.info("loaded %s in %.1f s, providers: %s", os.path.basename(path), time.perf_counter() - t,
                 ", ".join(s.get_providers()))
        return s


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

    def __call__(self, rgb, progress=None):
        import numpy as np

        h, w = rgb.shape[:2]
        ph, pw = max(0, self.tile - h), max(0, self.tile - w)   # smaller than one tile: pad, then crop
        if ph or pw:
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")

        def infer(x):
            try:
                return self.sess.run(None, {self.name: x}, progress.run_options() if progress else None)[0]
            except Exception:
                if progress:
                    progress.check()   # a stop that interrupted the call
                raise
        on_tile = (lambda done, total: progress.set("enlarging", done, total)) if progress else None
        out = self._tiled(rgb, infer, self.scale, self.tile, self.overlap, on_tile=on_tile)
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

    def __call__(self, rgb, enlarged=1.0, progress=None):
        """Restore the faces of rgb; 'enlarged' converts min_face from original pixels to rgb's pixels."""
        cv2, np = self.cv2, self.np
        h, w = rgb.shape[:2]
        out, n = rgb.astype(np.float32), 0
        found = self.detect(rgb)
        big = [f for f in found if f[1] >= self.min_face * enlarged]   # smaller: the model would invent the face
        log.info("faces: %d found, %d large enough to restore", len(found), len(big))
        for i, (points, width) in enumerate(big):
            if progress:
                progress.set("faces", i, len(big))
            M, _ = cv2.estimateAffinePartial2D(points.astype(np.float32), self.template, method=cv2.LMEDS)
            if M is None:
                continue
            crop = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            x = np.ascontiguousarray((crop.astype(np.float32) / 255).transpose(2, 0, 1)[None])
            try:
                y = self.sess.run(None, {self.name: x}, progress.run_options() if progress else None)[0]
            except Exception:
                if progress:
                    progress.check()
                raise
            face = np.clip(y[0].transpose(1, 2, 0) * 255, 0, 255)
            inv = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(face, inv, (w, h), flags=cv2.INTER_LANCZOS4)
            mask = cv2.warpAffine(self.mask, inv, (w, h))
            e = max(1, int(np.sqrt(mask.sum())) // 20)    # erode and feather in proportion to the face
            mask = cv2.erode(mask, np.ones((e, e), np.uint8))
            mask = cv2.GaussianBlur(mask, (2 * e + 1, 2 * e + 1), 0)[..., None]
            out = out * (1 - mask) + back * mask
            n += 1
        if progress and big:
            progress.set("faces", len(big), len(big))
        return np.clip(out + 0.5, 0, 255).astype(np.uint8), n


class Restorer:
    """Runs Options on a decoded picture. Sessions are created on first use and kept."""

    def __init__(self, models: ModelDir, backend: Backend):
        self.models, self.backend = models, backend
        self._sessions = {}
        self._lock = threading.Lock()
        self._analyzer = None

    def analyzer(self):
        """The face analyzer (ADR 0015), created on first use."""
        with self._lock:
            if self._analyzer is None:
                from .faces import FaceAnalyzer
                self._analyzer = FaceAnalyzer(self.models.path(DETECTOR), self.models.path(RECOGNIZER))
            return self._analyzer

    def _session(self, model_id):
        with self._lock:
            s = self._sessions.get(model_id)
            if s is None:
                s = self._sessions[model_id] = self.backend.session(self.models.path(model_id),
                                                                    MODELS[model_id].accelerate)
            return s

    def __call__(self, im, opts: Options, progress=None):
        """PIL image in, (PIL image, number of faces restored) out. 'progress' (Progress) follows and stops it."""
        import numpy as np
        from PIL import Image

        opts.validate()
        progress = progress or Progress()
        im = im.convert("RGB")
        w, h = im.size
        check_size(w, h, opts)
        rgb = np.asarray(im)
        if opts.model:
            progress.set("loading model")
            sess = self._session(opts.model)
            progress.check()
            rgb = Upscaler(sess)(rgb, progress)
            if rgb.shape[1] != w * opts.scale:
                rgb = np.asarray(Image.fromarray(rgb).resize((w * opts.scale, h * opts.scale), Image.LANCZOS))
        n = 0
        if opts.faces:
            progress.set("loading face model")
            fr = FaceRestorer(self._session(FACE_MODEL), self.models.path(DETECTOR))
            progress.set("finding faces")
            rgb, n = fr(rgb, enlarged=opts.scale, progress=progress)
        progress.set("saving")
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


def describe_options(opts):
    return "%s%s%s" % (opts.model or "faces only", " x%d" % opts.scale if opts.model else "",
                       " + faces" if opts.faces and opts.model else "")


class LocalRunner:
    """Restores in this process, one picture at a time. Both runners take PNG bytes and return (JPEG bytes, info),
    report the run in progress (progress()) and can stop it (cancel())."""

    def __init__(self, restorer, where="this computer"):
        self.restorer, self.where = restorer, where
        self._busy = threading.Lock()
        self.current = None

    def describe(self):
        return {"where": self.where, "provider": self.restorer.backend.provider,
                "models": self.restorer.models.available()}

    def progress(self):
        p = self.current
        return p.snapshot() if p else None

    def cancel(self):
        p = self.current
        if p is None:
            return False
        log.info("stop requested (%s)", p.stage)
        p.cancel()
        return True

    def faces(self, data):
        """The faces of a picture (restore/faces.py). Not queued behind a restoration: it takes a fraction of a
        second and only needs the CPU."""
        t = time.perf_counter()
        out = self.restorer.analyzer()(data)
        log.debug("faces: %d in a %dx%d picture, %.2f s", len(out["faces"]), out["width"], out["height"],
                  time.perf_counter() - t)
        return out

    def run(self, png, opts: Options):
        with self._busy:
            t = time.perf_counter()
            im = decode(png)
            label = "%dx%d %s" % (im.width, im.height, describe_options(opts))
            self.current = progress = Progress(label)
            log.info("restore %s: started", label)
            try:
                out, n = self.restorer(im, opts, progress)
                buf = io.BytesIO()
                out.save(buf, "JPEG", quality=JPEG_QUALITY)
            except Cancelled:
                log.info("restore %s: stopped after %.1f s", label, time.perf_counter() - t)
                raise
            except Exception:
                log.exception("restore %s: failed", label)
                raise
            finally:
                self.current = None
            info = {"seconds": round(time.perf_counter() - t, 2), "faces": n, "width": out.width,
                    "height": out.height, "options": asdict(opts)}
            log.info("restore %s: done in %.1f s, %dx%d", label, info["seconds"], out.width, out.height)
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
        if data:
            req.add_header("Content-Type", "application/octet-stream" if path == "/faces" else "image/png")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read()).get("detail", err.reason)
            except Exception:  # noqa: BLE001
                detail = err.reason
            if err.code == 409 and path == "/restore":
                raise Cancelled(detail)
            raise WorkerError("worker: %s" % detail)
        except (urllib.error.URLError, OSError) as err:
            raise WorkerError("cannot reach the worker at %s (%s)" % (self.url, getattr(err, "reason", err)))

    def ready(self):
        """None when the worker answers, else why not (memento then keeps its runs queued)."""
        try:
            self._request("/health", timeout=5)
            return None
        except WorkerError as err:
            return str(err)

    def describe(self):
        try:
            body, _ = self._request("/health", timeout=5)
            out = json.loads(body)
        except (WorkerError, ValueError) as err:
            return {"where": self.where, "error": str(err)}
        out["where"] = self.where
        return out

    def progress(self):
        try:
            body, _ = self._request("/progress", timeout=5)
            return json.loads(body).get("progress")
        except (WorkerError, ValueError) as err:
            return {"stage": "no answer from the worker (%s)" % err, "unreachable": True}

    def cancel(self):
        body, _ = self._request("/cancel", data=b"", timeout=10)
        return bool(json.loads(body).get("stopping"))

    def faces(self, data):
        body, _ = self._request("/faces", data=data, timeout=120)
        return json.loads(body)

    def run(self, png, opts: Options):
        t = time.perf_counter()
        log.info("sending %.1f MB to %s: %s", len(png) / 1e6, self.url, describe_options(opts))
        body, headers = self._request("/restore", data=png, params=opts.to_params())
        log.info("worker answered in %.1f s", time.perf_counter() - t)
        return body, json.loads(headers.get("X-Memento-Info") or "{}")
