"""Restoration engine: optional motion deblur, super-resolution tile by tile, then face restoration, on ONNX
Runtime.

Needs the optional extra ``memento-photos[restore]`` (onnxruntime, numpy, opencv-python-headless). The execution
provider (CPU, CoreML, CUDA) is the worker's default, and each run can ask for another one (ADR 0023); CoreML falls
back to the CPU when it refuses a model.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field

from .models import DETECTOR, FACE_MODEL, MODELS, RECOGNIZER, REF_DICT, REF_MODEL, ModelDir, ModelError

SCALES = (1, 2, 4)
MAX_SR_MEGAPIXELS = 2.5      # input size for super-resolution: x4 of 2.5 MP is 40 MP, about 0.5 GB while blending
MAX_DEBLUR_MEGAPIXELS = 16.0 # motion deblur at the original size: about 1 min on a Mac with CoreML (ADR 0018)
MAX_MEGAPIXELS = 40.0        # any input (faces only)
DEBLUR_OVERLAP = 64          # long smears need more context at the tile borders than enlarging does
DEBLUR_CACHE = 6             # deblurred pictures kept in memory (one per pass), reused by the next runs of a photo
MAX_DEBLUR_PASSES = 3        # a second pass can sharpen more; a third rarely helps (ADR 0018)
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
    references: bool = False              # faces sent with references: DMDNet with them (ADR 0016)
    deblur: str | None = None             # motion-deblur model run first, at the original size (ADR 0018)
    deblur_passes: int = 1                # times the deblur model runs, each on the previous result
    provider: str | None = None           # "cpu", "coreml", "cuda", or None: the worker's default (ADR 0023)

    def validate(self):
        if self.provider is not None and self.provider not in PROVIDERS:
            raise OptionsError("provider must be one of %s" % ", ".join(PROVIDERS))
        if self.references and not self.faces:
            raise OptionsError("references are used when restoring faces")
        if self.scale not in SCALES:
            raise OptionsError("scale must be one of %s" % ", ".join(map(str, SCALES)))
        if self.deblur is not None:
            info = MODELS.get(self.deblur)
            if info is None or info.kind != "deblur":
                raise OptionsError("unknown motion-deblur model %r" % self.deblur)
        if not 1 <= self.deblur_passes <= MAX_DEBLUR_PASSES:
            raise OptionsError("motion deblur runs 1 to %d times" % MAX_DEBLUR_PASSES)
        if self.deblur_passes > 1 and not self.deblur:
            raise OptionsError("passes are for motion deblur")
        if self.model is None:
            if not self.faces and not self.deblur:
                raise OptionsError("choose motion deblur, a super-resolution model, faces, or several")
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
        return {"model": self.model or "", "scale": str(self.scale), "faces": "1" if self.faces else "0",
                "references": "1" if self.references else "0", "deblur": self.deblur or "",
                "deblur_passes": str(self.deblur_passes), "provider": self.provider or ""}

    @classmethod
    def from_params(cls, model=None, scale=2, faces=False, references=False, deblur=None, deblur_passes=1,
                    provider=None):
        yes = (True, 1, "1", "true", "yes")
        try:
            scale, deblur_passes = int(scale), int(deblur_passes or 1)
        except (TypeError, ValueError):
            raise OptionsError("scale and passes must be numbers")
        return cls(model or None, scale, faces in yes, references in yes, deblur or None, deblur_passes,
                   provider or None).validate()


@dataclass
class References:
    """The faces of a picture to restore with references of the same person (ADR 0016): for each face its five
    points (eyes, nose, mouth corners, in the picture's pixels) and the keys of its references, in the user's order;
    for each reference, a picture around it (JPEG) and its five points in that picture."""
    faces: list = field(default_factory=list)       # [{"points": [[x, y]] * 5, "refs": [key, ...]}]
    pictures: dict = field(default_factory=dict)    # key -> {"data": JPEG bytes, "points": [[x, y]] * 5}

    def pack(self, png):
        """One body for the worker: a zip with the picture, the references and their points."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            z.writestr("picture.png", png)
            z.writestr("references.json", json.dumps({
                "faces": self.faces, "refs": {k: {"points": v["points"]} for k, v in self.pictures.items()}}))
            for k, v in self.pictures.items():
                z.writestr("refs/%s.jpg" % k, v["data"])
        return buf.getvalue()

    @classmethod
    def unpack(cls, data):
        """(PNG bytes, References) from a body made by pack()."""
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                plan = json.loads(z.read("references.json"))
                pictures = {str(k): {"data": z.read("refs/%s.jpg" % k), "points": v["points"]}
                            for k, v in plan.get("refs", {}).items()}
                faces = [{"points": f["points"], "refs": [str(r) for r in f["refs"]]} for f in plan.get("faces", [])]
                png = z.read("picture.png")
        except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as err:
            raise OptionsError("not a picture with references: %s" % err)
        refs = cls(faces, pictures)
        refs.check()
        return png, refs

    def check(self):
        for f in self.faces:
            if len(f["points"]) != 5 or not f["refs"] or any(r not in self.pictures for r in f["refs"]):
                raise OptionsError("each face needs five points and references sent with it")
        return self


def check_size(width, height, opts):
    mp = width * height / 1e6
    if opts.model and mp > MAX_SR_MEGAPIXELS:
        raise OptionsError("%.1f MP is too large to enlarge (up to %.1f MP); it does not need it either"
                           % (mp, MAX_SR_MEGAPIXELS))
    if opts.deblur and mp > MAX_DEBLUR_MEGAPIXELS:
        raise OptionsError("%.1f MP is too large for motion deblur (up to %.0f MP)" % (mp, MAX_DEBLUR_MEGAPIXELS))
    if mp > MAX_MEGAPIXELS:
        raise OptionsError("%.0f MP is too large (up to %.0f MP)" % (mp, MAX_MEGAPIXELS))


class Backend:
    """Creates ONNX Runtime sessions for one execution provider."""

    def __init__(self, provider="cpu", threads=0, cache_dir=None):
        if provider not in PROVIDERS:
            raise ValueError("provider must be one of %s" % ", ".join(PROVIDERS))
        self.provider, self.threads = provider, threads
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/memento/coreml")

    def providers(self):
        """The providers this machine's ONNX Runtime offers, of those memento knows (the CPU always)."""
        try:
            import onnxruntime as ort
            have = set(ort.get_available_providers())
        except ImportError:
            return ["cpu"]
        return [p for p, conf in PROVIDERS.items()
                if p == "cpu" or (conf[0][0] if isinstance(conf[0], tuple) else conf[0]) in have]

    def session(self, path, accelerate=True, provider=None):
        """accelerate=False: the CPU even when the backend has another provider (for models CoreML splits up).
        provider: this session's provider instead of the backend's default (a run that asks for one, ADR 0023)."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if self.threads:
            opts.intra_op_num_threads = self.threads
        provider = (provider or self.provider) if accelerate else "cpu"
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
    """A fixed-size super-resolution model run tile by tile; also a same-size model (motion deblur, scale 1)."""

    def __init__(self, session, overlap=32, stage="enlarging", guard_with="default"):
        from .tiling import upscale_tiled

        self._tiled = upscale_tiled
        self.sess = session
        inp, out = session.get_inputs()[0], session.get_outputs()[0]
        self.name, self.tile = inp.name, int(inp.shape[2])
        self.scale = int(out.shape[2]) // self.tile
        self.overlap = min(overlap, self.tile // 4)
        self.stage = stage
        self.guard_with = guard_with      # the tile guard's limits; None: off; "default": tiling.GUARD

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
        on_tile = (lambda done, total: progress.set(self.stage, done, total)) if progress else None
        report = {}
        kw = {} if self.guard_with == "default" else {"guard_with": self.guard_with}
        out = self._tiled(rgb, infer, self.scale, self.tile, self.overlap, on_tile=on_tile, report=report, **kw)
        if report.get("guarded"):
            log.warning("%s: the model went out of range on %d pixels; the picture was kept there, faded in",
                        self.stage, report["guarded"])
        return out[: h * self.scale, : w * self.scale]


# Five-point template of the 512 px face crops the face models were trained on (FFHQ alignment).
FACE_TEMPLATE = ((192.98138, 239.94708), (318.90277, 240.19360), (256.63416, 314.01935),
                 (201.26117, 371.41043), (313.08905, 371.15118))


def align(cv2, np, rgb, points, size=512):
    """The face of rgb whose five points are given, aligned to the 512 px template: (crop, affine matrix)."""
    M, _ = cv2.estimateAffinePartial2D(np.asarray(points, np.float32).reshape(5, 2),
                                       np.array(FACE_TEMPLATE, np.float32), method=cv2.LMEDS)
    if M is None:
        return None, None
    crop = cv2.warpAffine(rgb, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return crop, M


class ReferenceModel:
    """DMDNet in two ONNX models (ADR 0016): each reference, aligned, becomes dictionary entries; the aligned face
    is restored copying from the entries of its references. Pictures in [-1, 1]."""

    def __init__(self, dict_session, session):
        self.dict, self.sess = dict_session, session
        self.ref_name = dict_session.get_inputs()[0].name
        self.keys = [o.name for o in dict_session.get_outputs()]

    @staticmethod
    def _tensor(np, crop):
        return np.ascontiguousarray((crop.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])

    def entries(self, np, crop, progress=None):
        return self.dict.run(None, {self.ref_name: self._tensor(np, crop)},
                             progress.run_options() if progress else None)

    def __call__(self, np, crop, entries, progress=None):
        """crop: the aligned face (uint8); entries: one list per reference, from entries()."""
        feed = {"face": self._tensor(np, crop)}
        for i, k in enumerate(self.keys):
            feed[k] = np.concatenate([e[i] for e in entries])
        y = self.sess.run(None, feed, progress.run_options() if progress else None)[0]
        return np.clip((y[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255)


class FaceRestorer:
    """Finds faces with YuNet, restores each aligned 512 px crop and pastes it back inside a soft oval. Faces sent
    with references are restored with them (ReferenceModel); the others with CodeFormer."""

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

    @staticmethod
    def match(targets, found):
        """Pair each face sent with references with the face found at its place (eyes within a third of the
        distance between them); a face not found is restored at the points sent."""
        pairs, free = [], list(found)
        for t in targets:
            p = t["points"]
            eyes, span = (p[0] + p[1]) / 2, max(1.0, float(((p[0] - p[1]) ** 2).sum() ** 0.5))
            best, dist = None, span / 3
            for f in free:
                d = float((((f[0][0] + f[0][1]) / 2 - eyes) ** 2).sum() ** 0.5)
                if d < dist:
                    best, dist = f, d
            if best is not None:
                free.remove(best)
            pairs.append((best[0] if best is not None else p, t))
        return pairs, free

    def __call__(self, rgb, enlarged=1.0, progress=None, targets=(), reference_model=None, source=None):
        """Restore the faces of rgb; 'enlarged' converts min_face from original pixels to rgb's pixels. targets:
        [{"points": (5, 2) array in rgb's pixels, "entries": [...]}] restored with reference_model, at any size (the
        user chose them), from 'source' (the picture before enlarging) when given: the reference model was trained on
        degraded faces, not on enlarged ones. Returns (picture, faces restored, of which with references)."""
        cv2, np = self.cv2, self.np
        h, w = rgb.shape[:2]
        out, n, n_refs = rgb.astype(np.float32), 0, 0
        found = self.detect(rgb)
        pairs, others = self.match(targets, found)
        big = [f for f in others if f[1] >= self.min_face * enlarged]   # smaller: the model would invent the face
        log.info("faces: %d found, %d with references, %d others large enough to restore", len(found), len(pairs),
                 len(big))
        work = pairs + [(points, None) for points, _ in big]
        for i, (points, target) in enumerate(work):
            if progress:
                progress.set("faces", i, len(work))
            if target is not None and source is not None and enlarged != 1:
                crop, M = align(cv2, np, source, np.asarray(points, np.float32) / enlarged)
                if M is not None:
                    M = np.hstack([M[:, :2] / enlarged, M[:, 2:]])   # from the enlarged picture to the crop
            else:
                crop, M = align(cv2, np, rgb, points)
            if M is None:
                continue
            try:
                if target is not None:
                    face = reference_model(np, crop, target["entries"], progress)
                else:
                    x = np.ascontiguousarray((crop.astype(np.float32) / 255).transpose(2, 0, 1)[None])
                    y = self.sess.run(None, {self.name: x}, progress.run_options() if progress else None)[0]
                    face = np.clip(y[0].transpose(1, 2, 0) * 255, 0, 255)
            except Exception:
                if progress:
                    progress.check()
                raise
            n_refs += target is not None
            inv = cv2.invertAffineTransform(M)
            back = cv2.warpAffine(face, inv, (w, h), flags=cv2.INTER_LANCZOS4)
            mask = cv2.warpAffine(self.mask, inv, (w, h))
            e = max(1, int(np.sqrt(mask.sum())) // 20)    # erode and feather in proportion to the face
            mask = cv2.erode(mask, np.ones((e, e), np.uint8))
            mask = cv2.GaussianBlur(mask, (2 * e + 1, 2 * e + 1), 0)[..., None]
            out = out * (1 - mask) + back * mask
            n += 1
        if progress and work:
            progress.set("faces", len(work), len(work))
        return np.clip(out + 0.5, 0, 255).astype(np.uint8), n, n_refs


class Restorer:
    """Runs Options on a decoded picture. Sessions are created on first use and kept, one per model and provider;
    a model file replaced on disk gets a new session. 'tuning' (restore/tuning.py) is read at the start of every
    run (ADR 0023)."""

    def __init__(self, models: ModelDir, backend: Backend, tuning=None):
        from .tuning import Tuning

        self.models, self.backend = models, backend
        self.tuning = tuning or Tuning()
        self._sessions = {}
        self._lock = threading.Lock()
        self._analyzer = None
        self._clip = None
        self._siglip = None
        self._musiq = None
        self._orienter = None
        self._deblurred = {}    # (picture digest, model, passes) -> deblurred picture, the latest DEBLUR_CACHE

    def analyzer(self):
        """The face analyzer (ADR 0015), created on first use."""
        with self._lock:
            if self._analyzer is None:
                from .faces import FaceAnalyzer
                self._analyzer = FaceAnalyzer(self.models.path(DETECTOR), self.models.path(RECOGNIZER))
            return self._analyzer

    def orienter(self):
        """Which way up a picture goes, from its faces (ADR 0021): YuNet only, created on first use."""
        with self._lock:
            if self._orienter is None:
                from .faces import Orienter
                self._orienter = Orienter(self.models.path(DETECTOR))
            return self._orienter

    def clip(self):
        """The CLIP encoders for photo analysis (ADR 0012), created on first use."""
        with self._lock:
            if self._clip is None:
                from ..vision.clip import Clip
                self._clip = Clip(self.models, self.backend)
            return self._clip

    def siglip(self):
        """The SigLIP 2 encoders for scene search (ADR 0024), created on first use."""
        with self._lock:
            if self._siglip is None:
                from ..vision.siglip import Siglip
                self._siglip = Siglip(self.models, self.backend)
            return self._siglip

    def encoder(self, model=None):
        """The encoders whose vectors are labelled 'model' in vis_embeddings: CLIP (photo analysis, the default)
        or SigLIP 2 (scene search). ValueError for another name."""
        from ..vision import labels, siglip
        if model in (None, "", labels.MODEL):
            return self.clip()
        if model == siglip.MODEL:
            return self.siglip()
        raise ValueError("unknown embedding model %r" % model)

    def musiq(self):
        """MUSIQ for weak photos (ADR 0022), created on first use."""
        with self._lock:
            if self._musiq is None:
                from ..vision.musiq import Musiq
                self._musiq = Musiq(self.models, self.backend)
            return self._musiq

    def _session(self, model_id, provider=None, progress=None):
        """The session of a model on 'provider' (None: the worker's default), downloading the file first when it
        is missing and downloads are on."""
        info = MODELS[model_id]
        on_bytes = None
        if progress:
            def on_bytes(done, total):
                progress.set("downloading %s (%d MB)" % (info.label, (total or info.size) >> 20), done >> 20,
                             (total or info.size) >> 20)
        path = self.models.path(model_id, on_bytes)
        st = os.stat(path)
        prov = (provider or self.backend.provider) if info.accelerate else "cpu"
        key = (model_id, prov)
        with self._lock:
            s = self._sessions.get(key)
            if s is not None and s[0] == (st.st_size, st.st_mtime):
                return s[1]
            if s is not None:
                log.info("%s changed on disk: loading it again", os.path.basename(path))
            sess = self.backend.session(path, info.accelerate, prov)
            self._sessions[key] = ((st.st_size, st.st_mtime), sess)
            return sess

    def used(self, provider=None):
        """The provider a run on 'provider' uses for its accelerated models."""
        return provider or self.backend.provider

    def reference_targets(self, refs: References, scale, progress, provider=None):
        """The faces to restore with references, their points in the enlarged picture and the dictionary entries
        of their references (each reference read once)."""
        import cv2
        import numpy as np

        if not refs or not refs.faces:
            raise OptionsError("no face was sent with references")
        progress.set("loading reference model")
        model = ReferenceModel(self._session(REF_DICT, provider, progress), self._session(REF_MODEL, provider, progress))
        keys = list(dict.fromkeys(k for f in refs.faces for k in f["refs"]))
        entries = {}
        for i, k in enumerate(keys):
            progress.set("reading references", i, len(keys))
            pic = refs.pictures[k]
            rgb = np.asarray(decode(pic["data"]).convert("RGB"))
            crop, _ = align(cv2, np, rgb, pic["points"])
            if crop is not None:
                entries[k] = model.entries(np, crop, progress)
        progress.set("reading references", len(keys), len(keys))
        targets = []
        for f in refs.faces:
            got = [entries[k] for k in f["refs"] if k in entries]
            if got:
                targets.append({"points": np.asarray(f["points"], np.float32).reshape(5, 2) * scale, "entries": got})
        return targets, model

    def deblur(self, rgb, model_id, progress, passes=1, provider=None, overlap=DEBLUR_OVERLAP, guard_with="default"):
        """Motion deblur at the original size, 'passes' times, each pass on the previous result. Every pass is kept
        for the next runs on the same picture: changing only the enlarging or the faces, or asking one more pass,
        does not redo the passes already made."""
        import hashlib

        digest = hashlib.sha256(rgb.tobytes() + repr(rgb.shape).encode()
                                + repr((self.used(provider), overlap, guard_with)).encode()).hexdigest()
        done, out = 0, rgb
        with self._lock:
            for n in range(passes, 0, -1):
                hit = self._deblurred.get((digest, model_id, n))
                if hit is not None:
                    done, out = n, hit
                    break
        if done:
            log.info("motion deblur: reusing %d pass%s of an earlier run", done, "es" if done > 1 else "")
        if done == passes:
            return out
        progress.set("loading deblur model")
        sess = self._session(model_id, provider, progress)
        progress.check()
        for n in range(done + 1, passes + 1):
            stage = "removing motion blur" + (" (pass %d of %d)" % (n, passes) if passes > 1 else "")
            nxt = Upscaler(sess, overlap, stage, guard_with)(out, progress)
            if nxt.shape != out.shape:
                raise ModelError("%s changed the picture size" % MODELS[model_id].label)
            out = nxt
            with self._lock:
                self._deblurred[(digest, model_id, n)] = out
                while len(self._deblurred) > DEBLUR_CACHE:
                    self._deblurred.pop(next(iter(self._deblurred)))
        return out

    def __call__(self, im, opts: Options, progress=None, references: References = None):
        """PIL image in, (PIL image, {"faces": restored, "faces_with_references": of which with references}) out.
        'progress' (Progress) follows and stops it."""
        import numpy as np
        from PIL import Image

        opts.validate()
        progress = progress or Progress()
        im = im.convert("RGB")
        w, h = im.size
        check_size(w, h, opts)
        tune = self.tuning.values()                 # read for every run: a change applies to the next one
        guard_with = self.tuning.guard()
        prov = opts.provider
        rgb = np.asarray(im)
        if opts.deblur:
            rgb = self.deblur(rgb, opts.deblur, progress, opts.deblur_passes, prov, tune["deblur_overlap"],
                              guard_with)
        source = rgb             # what the reference model sees: the picture before enlarging (deblurred or not)
        if opts.model:
            progress.set("loading model")
            sess = self._session(opts.model, prov, progress)
            progress.check()
            rgb = Upscaler(sess, tune["sr_overlap"], guard_with=guard_with)(rgb, progress)
            if rgb.shape[1] != w * opts.scale:
                rgb = np.asarray(Image.fromarray(rgb).resize((w * opts.scale, h * opts.scale), Image.LANCZOS))
        n = n_refs = 0
        if opts.faces:
            targets, ref_model = (self.reference_targets(references, opts.scale, progress, prov) if opts.references
                                  else ((), None))
            progress.set("loading face model")
            fr = FaceRestorer(self._session(FACE_MODEL, prov, progress), self.models.path(DETECTOR),
                              min_face=tune["min_face"])
            progress.set("finding faces")
            rgb, n, n_refs = fr(rgb, enlarged=opts.scale, progress=progress, targets=targets,
                                reference_model=ref_model, source=source)
        progress.set("saving")
        return Image.fromarray(rgb), {"faces": n, "faces_with_references": n_refs, "provider": self.used(prov)}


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
    d = "%s%s" % (opts.deblur, " x%d passes" % opts.deblur_passes if opts.deblur_passes > 1 else "")
    first = d + " + " if opts.deblur else ""
    if not opts.model and not opts.faces:
        return "%s only" % d
    return "%s%s%s%s%s" % (first, opts.model or "faces only", " x%d" % opts.scale if opts.model else "",
                           " + faces" if opts.faces and opts.model else "",
                           " with references" if opts.references else "")


class LocalRunner:
    """Restores in this process, one picture at a time. Both runners take PNG bytes and return (JPEG bytes, info),
    report the run in progress (progress()) and can stop it (cancel())."""

    def __init__(self, restorer, where="this computer"):
        self.restorer, self.where = restorer, where
        self._busy = threading.Lock()
        self._clip_busy = threading.Lock()
        self.current = None

    def describe(self):
        r = self.restorer
        return {"where": self.where, "provider": r.backend.provider, "providers": r.backend.providers(),
                "models": r.models.available(), "downloads": bool(getattr(r.models, "download", False))}

    def busy(self):
        """True while a restoration runs (the worker restarts for an update only when idle)."""
        return self.current is not None or self._busy.locked()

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

    def orient(self, blobs):
        """Which way up each picture goes, from its faces (ADR 0021): ([[vote, faces] x 4] or None per picture,
        [None or error] per picture). Thumbnails only: a few milliseconds each, on the CPU."""
        orienter = self.restorer.orienter()
        t = time.perf_counter()
        votes, errors = [], []
        for data in blobs:
            try:
                votes.append(orienter(data)["votes"])
                errors.append(None)
            except ValueError as err:
                votes.append(None)
                errors.append(str(err))
        log.debug("orient: %d pictures, %.2f s", len(blobs), time.perf_counter() - t)
        return votes, errors

    def embed(self, blobs, model=None):
        """Embeddings of pictures, by CLIP (photo analysis, ADR 0012; the default) or SigLIP 2 (scene search,
        ADR 0024): (unit vectors, [None or error] per picture). Not queued behind a restoration: a batch of
        thumbnails takes well under a second on a GPU."""
        encoder = self.restorer.encoder(model)
        with self._clip_busy:
            t = time.perf_counter()
            vecs, errors = encoder.images(blobs)
            log.debug("embed (%s): %d pictures, %.2f s", encoder.model, len(blobs), time.perf_counter() - t)
            return vecs, errors

    def embed_text(self, prompts, model=None):
        """Text embeddings (unit vectors): the labels' prompts for CLIP, or searches for SigLIP 2."""
        encoder = self.restorer.encoder(model)
        with self._clip_busy:
            return encoder.texts(prompts)

    def quality(self, blobs):
        """MUSIQ scores of previews (ADR 0022): ([score or None], [None or error]) per picture. On the CPU, about
        half a second per 1024 px preview; not queued behind a restoration."""
        with self._clip_busy:
            t = time.perf_counter()
            scores, errors = self.restorer.musiq().scores(blobs)
            log.debug("quality: %d pictures, %.2f s", len(blobs), time.perf_counter() - t)
            return scores, errors

    def run(self, png, opts: Options, references: References = None):
        with self._busy:
            t = time.perf_counter()
            im = decode(png)
            label = "%dx%d %s" % (im.width, im.height, describe_options(opts))
            self.current = progress = Progress(label)
            log.info("restore %s: started", label)
            try:
                out, counts = self.restorer(im, opts, progress, references)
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
            info = {"seconds": round(time.perf_counter() - t, 2), **counts, "width": out.width,
                    "height": out.height, "options": asdict(opts)}
            log.info("restore %s: done in %.1f s, %dx%d", label, info["seconds"], out.width, out.height)
            return buf.getvalue(), info


class WorkerError(Exception):
    """The model worker could not be reached or refused the job."""


class WorkerClient:
    """Sends a picture to ``memento worker`` over HTTP (urllib, no extra dependency)."""

    PROBES = ("/health", "/progress", "/cancel", "/update", "/restart", "/tuning")
    RESTART_WAIT = 120     # seconds a run waits for a worker that is restarting (an update, ADR 0023)

    def __init__(self, url, token, timeout=900):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout
        self.where = "worker at %s" % self.url

    def _request(self, path, data=None, params=None, timeout=None, content_type=None, method=None):
        """One request; while the worker restarts (503, or the port closed for a moment) a run waits for it."""
        deadline = time.time() + (0 if path in self.PROBES else self.RESTART_WAIT)
        while True:
            try:
                return self._request_once(path, data, params, timeout, content_type, method)
            except _Restarting as err:
                if time.time() >= deadline:
                    raise WorkerError(str(err))
                log.info("the worker is restarting; %s waits", path)
                time.sleep(2)

    def _request_once(self, path, data=None, params=None, timeout=None, content_type=None, method=None):
        import urllib.error
        import urllib.parse
        import urllib.request

        q = "?" + urllib.parse.urlencode(params) if params else ""
        req = urllib.request.Request(self.url + path + q, data=data,
                                     method=method or ("POST" if data is not None else "GET"))
        req.add_header("Authorization", "Bearer " + self.token)
        if data:
            req.add_header("Content-Type", content_type or ("application/octet-stream" if path == "/faces"
                                                            else "image/png"))
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as err:
            try:
                body = json.loads(err.read())
                detail = body.get("detail", err.reason)
            except Exception:  # noqa: BLE001
                body, detail = {}, err.reason
            if err.code == 503 and body.get("restarting"):
                raise _Restarting(detail)
            if err.code == 409 and path == "/restore":
                raise Cancelled(detail)
            if err.code == 404 and path.startswith("/embed"):
                raise WorkerError("the worker does not know photo analysis yet: update memento on the worker")
            if err.code == 404 and path == "/orient":
                raise WorkerError("the worker does not know automatic rotation yet: update memento on the worker")
            if err.code == 404 and path in ("/update", "/tuning", "/restart") and "detail" not in body:
                raise WorkerError("the worker does not know updates yet: update memento on the worker by hand once")
            raise WorkerError("worker: %s" % detail)
        except (urllib.error.URLError, OSError) as err:
            reason = getattr(err, "reason", err)
            if isinstance(reason, ConnectionRefusedError):     # also a worker between two processes
                raise _Restarting("cannot reach the worker at %s (%s)" % (self.url, reason))
            raise WorkerError("cannot reach the worker at %s (%s)" % (self.url, reason))

    def ready(self):
        """None when the worker answers and takes runs, else why not (memento then keeps its runs queued)."""
        try:
            body, _ = self._request("/health", timeout=5)
        except WorkerError as err:
            return str(err)
        try:
            restarting = json.loads(body).get("restarting")
        except (ValueError, AttributeError):
            restarting = None
        return "the worker is restarting (%s)" % restarting if restarting else None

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

    # ---- the worker's updates and live settings (ADR 0023) ----

    def _json(self, path, payload=None, method=None, timeout=10):
        data = json.dumps(payload).encode() if payload is not None else (b"" if method == "POST" else None)
        body, _ = self._request(path, data=data, timeout=timeout, content_type="application/json", method=method)
        return json.loads(body)

    def update_status(self):
        return self._json("/update")

    def update(self, branch=None):
        return self._json("/update", {"branch": branch} if branch else {}, method="POST")

    def restart(self):
        return self._json("/restart", method="POST")

    def tuning(self):
        return self._json("/tuning")

    def set_tuning(self, values):
        return self._json("/tuning", {"values": values}, method="PUT")

    def faces(self, data):
        body, _ = self._request("/faces", data=data, timeout=120)
        return json.loads(body)

    def orient(self, blobs):
        from ..vision.wire import pack_pictures

        body, _ = self._request("/orient", data=pack_pictures(blobs), timeout=300, content_type="application/zip")
        out = json.loads(body)
        return out["votes"], out.get("errors") or [None] * len(blobs)

    def _check_model(self, out, model):
        """A worker older than scene search ignores ?model= and answers with CLIP: refuse its vectors."""
        if model and out.get("model") != model:
            raise WorkerError("the worker does not know the %s model: update memento on the worker" % model)

    def embed(self, blobs, model=None):
        from ..vision.wire import pack_pictures, unpack_vectors

        body, _ = self._request("/embed", data=pack_pictures(blobs), params={"model": model} if model else None,
                                timeout=300, content_type="application/zip")
        out = json.loads(body)
        self._check_model(out, model)
        return unpack_vectors(out), out.get("errors") or [None] * len(blobs)

    def embed_text(self, prompts, model=None):
        from ..vision.wire import unpack_vectors

        body, _ = self._request("/embed-text", data=json.dumps({"prompts": list(prompts)}).encode(),
                                params={"model": model} if model else None, timeout=300,
                                content_type="application/json")
        out = json.loads(body)
        self._check_model(out, model)
        return unpack_vectors(out)

    def quality(self, blobs):
        from ..vision.wire import pack_pictures

        body, _ = self._request("/quality", data=pack_pictures(blobs), timeout=600, content_type="application/zip")
        out = json.loads(body)
        return out["scores"], out.get("errors") or [None] * len(blobs)

    def run(self, png, opts: Options, references: References = None):
        t = time.perf_counter()
        body = references.pack(png) if opts.references and references else png
        log.info("sending %.1f MB to %s: %s", len(body) / 1e6, self.url, describe_options(opts))
        body, headers = self._request("/restore", data=body, params=opts.to_params(),
                                      content_type="application/zip" if body is not png else "image/png")
        log.info("worker answered in %.1f s", time.perf_counter() - t)
        info = json.loads(headers.get("X-Memento-Info") or "{}")
        echo = info.get("options") or {}
        if opts.deblur and (echo.get("deblur"), echo.get("deblur_passes", 1)) != (opts.deblur, opts.deblur_passes):
            # a worker older than ADR 0018 ignores the parameter: its result would be without the deblur
            raise WorkerError("the worker does not know motion deblur yet: update memento on the worker")
        if opts.provider and echo.get("provider") != opts.provider:
            raise WorkerError("the worker cannot choose CPU or CoreML per run yet: update memento on the worker")
        return body, info


class _Restarting(Exception):
    """The worker is between two processes (an update or a restart): try again shortly."""
