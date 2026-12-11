"""The restoration models memento knows: file name, SHA-256, licence and what each one does.

Models are local ONNX files in one folder. A file is used only if its SHA-256 matches the one recorded here (or,
for files rebuilt by scripts/export_restore_models.py with different bytes, the one that script recorded in the
folder), so a wrong or damaged file is refused instead of producing odd pictures. memento downloads them with
'memento models get'; a worker started with downloads on (the default, ADR 0023) also fetches a missing or
outdated file from its source the first time a run needs it, checked the same way.
"""

import hashlib
import json
import os
import threading
from dataclasses import dataclass

# Where 'memento models get' downloads the files from. The four models converted to ONNX by
# scripts/export_restore_models.py are published as assets of a memento release; YuNet and SFace come from OpenCV
# Zoo. MEMENTO_MODELS_URL (a folder URL, http(s) or file) replaces every source, for a mirror.
RELEASE = "https://github.com/isaacagudo/memento/releases/download/models-v1/"
OPENCV_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
# CLIP ViT-B/32 (OpenAI weights, MIT) as exported to ONNX by the Immich project (ADR 0012, ADR 0019).
IMMICH_CLIP = "https://huggingface.co/immich-app/ViT-B-32__openai/resolve/main/"


@dataclass(frozen=True)
class ModelInfo:
    id: str
    kind: str          # "deblur" (motion deblur, same size), "sr" (super-resolution), "face" (face restoration),
                       # "face-refs" (face restoration with
                       # references of the same person) and its "refs-dict", "detector" or "recognizer";
                       # "clip", "clip-text", "clip-tokenizer" (photo analysis, ADR 0012); "quality" (ADR 0022);
                       # "search", "search-text", "search-tokenizer" (scene search, ADR 0024)
    file: str          # path inside the models folder
    sha256: str
    label: str
    licence: str
    scale: int = 1     # sr: output / input size
    note: str = ""
    accelerate: bool = True   # False: always on the CPU (CoreML splits the model into many parts and runs it slower)
    size: int = 0             # bytes, for the download
    url: str = ""             # default: the memento release
    recommended: bool = True  # offered first by 'memento models get'
    needs: tuple = ()         # other files this model works with (downloaded with it)

    def source(self):
        mirror = os.environ.get("MEMENTO_MODELS_URL")
        if mirror:
            return mirror.rstrip("/") + "/" + self.file
        return self.url or RELEASE + self.file


MUSIQ_FILE_ID = "musiq-koniq"
MUSIQ_SHA256 = "d7518e529bfceb2003c26cca40452a0f8244c694fc092f6c0c49f13a1a01b1a9"

MODELS = {m.id: m for m in (
    ModelInfo("general-x4v3", "sr", "realesr-general-x4v3-dn0.5_256.onnx",
              "52b9ff12b7bfc9d35f6731abecd3e57464407dd05a8475fe3f96742cf09e3530",
              "Real-ESRGAN general v3", "BSD-3-Clause", 4, "fast and natural, mild noise removal", size=4866394),
    ModelInfo("swinir-l", "sr", "SwinIR-L_realx4_128.onnx",
              "f3cfe132855eda3b8c57725564bf86ef53eb7dfff8d4f6ad8549d0dbb6f7d552",
              "SwinIR-L", "Apache-2.0", 4, "most detail, slow", accelerate=False, size=129644223,
              recommended=False),
    ModelInfo("esrgan-x4plus", "sr", "RealESRGAN_x4plus_128.onnx",
              "7a0dbc57329d73e830c06e637c36968aa4bbfa3ee9e3f059f14535e4bd1fc234",
              "Real-ESRGAN x4plus", "BSD-3-Clause", 4, "strong, painterly on noisy photos", size=67046612,
              recommended=False),
    ModelInfo("codeformer", "face", "CodeFormer_w0.7_512.onnx",
              "452016fa794da6fc159dc2ffa9943dc385545b269dcd95bc84da1bd7f88763ad",
              "CodeFormer", "S-Lab License 1.0 (non-commercial use only)", 1, "rebuilds faces; may change features",
              size=376839545),
    ModelInfo("yunet", "detector", "face_detection_yunet_2023mar.onnx",
              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
              "YuNet face detector", "MIT", note="finds faces", size=232589,
              url=OPENCV_ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    ModelInfo("sface", "recognizer", "face_recognition_sface_2021dec.onnx",
              "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
              "SFace face recognizer", "Apache-2.0", note="tells whether two faces are the same person (ADR 0015)",
              size=38696353, url=OPENCV_ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx"),
    ModelInfo("dmdnet", "face-refs", "DMDNet_restore_512.onnx",
              "ab358d0b9196bf3674c64ddfe12522b691c6b7ff80459d8b83cb524b31de0271",
              "DMDNet with references", "CC BY-NC-SA 4.0 (non-commercial use only)", 1,
              "rebuilds a face from good pictures of the same person (ADR 0016)", size=335234023,
              recommended=False, needs=("dmdnet-dict",)),
    ModelInfo("dmdnet-dict", "refs-dict", "DMDNet_references_512.onnx",
              "45dc2c824b6f2cb47cd80536eb2e2d3de6d9e8a6a5577847cd52c2d962eecef3",
              "DMDNet reference reader", "CC BY-NC-SA 4.0 (non-commercial use only)",
              note="turns each reference into what DMDNet copies from", size=44946927, recommended=False),
    ModelInfo("nafnet-reds", "deblur", "NAFNet-REDS-width64_384.onnx",
              "6c49fc3b3f06b51879c9fd462d534bb9988c879dd2a29ab3635080f2d22018aa",
              "NAFNet REDS", "MIT", 1, "removes motion blur; trained with JPEG artefacts, safest on old photos",
              size=136776389, recommended=False),
    ModelInfo("nafnet-gopro", "deblur", "NAFNet-GoPro-width64_384.onnx",
              "43d83898bfa2444bb1ec80febee4edd1060fc1cf2e57242ab32101e03e137192",
              "NAFNet GoPro", "MIT", 1, "removes motion blur; sharper on clean photos, can sharpen JPEG blocks",
              size=136776389, recommended=False),
    ModelInfo("clip-b32", "clip", "ViT-B-32__openai/visual/model.onnx",
              "33a3df41ceef21acdf371af00f6dd0456ec1f9eba24d03a7720f9c3734e40859",
              "CLIP ViT-B/32 image encoder", "MIT", note="scores photos: blurry, weak, what they show (ADR 0019)",
              size=351_500_000, url=IMMICH_CLIP + "visual/model.onnx", recommended=False,
              needs=("clip-b32-text", "clip-b32-tokenizer")),
    ModelInfo("clip-b32-text", "clip-text", "ViT-B-32__openai/textual/model.onnx",
              "b80cf0af751533a6712d92247f0ddc0c95208748bc59a1a27f33e67be6864e3b",
              "CLIP ViT-B/32 text encoder", "MIT", note="reads the labels' prompts once",
              size=254_000_000, url=IMMICH_CLIP + "textual/model.onnx", recommended=False),
    ModelInfo("clip-b32-tokenizer", "clip-tokenizer", "ViT-B-32__openai/textual/tokenizer.json",
              "6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35", "CLIP tokenizer", "MIT", note="splits the prompts into tokens",
              size=3_640_000, url=IMMICH_CLIP + "textual/tokenizer.json", recommended=False),
    # MUSIQ, Google Research's KonIQ-10k checkpoint (Apache-2.0), exported to ONNX by scripts/export_quality_model.py
    # with a dynamic sequence length; CPU only: CoreML handles that dynamic shape poorly (ADR 0022).
    ModelInfo(MUSIQ_FILE_ID, "quality", "MUSIQ_koniq.onnx", MUSIQ_SHA256,
              "MUSIQ (KonIQ-10k)", "Apache-2.0", note="rates each photo's technical quality: weak photos (ADR 0022)",
              accelerate=False, size=109_615_872, recommended=False),
    # SigLIP 2 B/16 at 224 px (Google, big_vision, Apache-2.0), exported to ONNX by scripts/export_search_model.py:
    # scene search in any language (ADR 0024). The text tower keeps its vocabulary table in float16.
    ModelInfo("siglip2-b16", "search", "SigLIP2-B16-224_visual.onnx",
              "643f312d44608ed499609efa7868368b3babca4c1539263372b628b054e162be",
              "SigLIP 2 B/16 image encoder", "Apache-2.0", note="finds photos from a sentence, in any language "
              "(ADR 0024)", size=371_678_150, recommended=False, needs=("siglip2-b16-text", "siglip2-b16-tokenizer")),
    ModelInfo("siglip2-b16-text", "search-text", "SigLIP2-B16-224_textual.onnx",
              "fba1ea1c91f361047dc4c2780b398a9e31c7dea56e45afbbe4d023c0444c1bf8",
              "SigLIP 2 B/16 text encoder", "Apache-2.0", note="reads each search, where memento serve runs",
              size=736_129_599, recommended=False, needs=("siglip2-b16-tokenizer",)),
    ModelInfo("siglip2-b16-tokenizer", "search-tokenizer", "SigLIP2-B16-224_tokenizer.json",
              "796a32cedbafda0aa9d802a5852b70635e7837619033be05e260912e3266664f", "Gemma tokenizer (SigLIP 2)",
              "Apache-2.0", note="splits a search into tokens", size=34_361_883, recommended=False),
)}

FACE_MODEL, DETECTOR, RECOGNIZER = "codeformer", "yunet", "sface"
DEBLUR_MODEL = "nafnet-reds"      # the default motion-deblur model (ADR 0018)
REF_MODEL, REF_DICT = "dmdnet", "dmdnet-dict"
CLIP_VISUAL, CLIP_TEXT, CLIP_TOKENIZER = "clip-b32", "clip-b32-text", "clip-b32-tokenizer"
MUSIQ_MODEL = MUSIQ_FILE_ID
SEARCH_VISUAL, SEARCH_TEXT, SEARCH_TOKENIZER = "siglip2-b16", "siglip2-b16-text", "siglip2-b16-tokenizer"


class ModelError(Exception):
    """A model file is missing or is not the expected one."""


class ModelDir:
    """A folder of model files, each checked by SHA-256 once per process."""

    def __init__(self, folder, download=False):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        self.download = download          # fetch a missing or outdated file on first use (ADR 0023)
        self._checked = {}
        self._lock = threading.Lock()
        self._fetching = threading.Lock()

    def path(self, model_id, on_bytes=None):
        """Path of a verified model file; raises ModelError otherwise. With downloads on, a missing or outdated
        file is fetched first; on_bytes(done, total) follows the download."""
        info = MODELS.get(model_id)
        if info is None:
            raise ModelError("unknown model %r" % model_id)
        p = os.path.join(self.folder, info.file)
        if self.download and not self._ok(p, info):
            with self._fetching:              # one download at a time; a second caller finds the file there
                if not self._ok(p, info):
                    self._fetch(model_id, on_bytes)
        if not os.path.isfile(p):
            raise ModelError("%s is missing: expected %s" % (info.label, p))
        if not self._ok(p, info):
            raise ModelError("%s does not match the expected SHA-256; get the file again" % p)
        return p

    def _ok(self, p, info):
        try:
            st = os.stat(p)
        except OSError:
            return False
        key = (p, st.st_size, st.st_mtime, info.sha256)
        with self._lock:
            ok = self._checked.get(key)
            if ok is None:
                got = sha256_file(p)
                ok = self._checked[key] = got == info.sha256 or got == self._local_checksums().get(info.file)
        return ok

    def _fetch(self, model_id, on_bytes):
        import io
        import logging
        from . import download

        log = logging.getLogger("memento.restore")
        info = MODELS[model_id]
        log.info("downloading %s (%s) from %s", info.label, download.mb(info.size), info.source())
        try:
            download.fetch(model_id, self.folder, out=io.StringIO(), on_bytes=on_bytes)
        except Exception as err:  # noqa: BLE001  network or checksum: the run fails with the reason
            raise ModelError("%s could not be downloaded: %s" % (info.label, err))
        log.info("downloaded %s", info.file)

    def _local_checksums(self):
        """Hashes recorded by scripts/export_restore_models.py for files it rebuilt with other bytes."""
        try:
            with open(os.path.join(self.folder, "local-checksums.json")) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def available(self):
        """{model id: True if its file is present} without hashing (cheap, for status pages)."""
        return {m.id: os.path.isfile(os.path.join(self.folder, m.file)) for m in MODELS.values()}

    def state(self):
        """{model id: "ok" | "missing" | "outdated"}: present files hashed once (cached by size and time)."""
        out = {}
        for m in MODELS.values():
            p = os.path.join(self.folder, m.file)
            out[m.id] = "missing" if not os.path.isfile(p) else "ok" if self._ok(p, m) else "outdated"
        return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe():
    """Public description of the models, for the API."""
    return [{"id": m.id, "kind": m.kind, "label": m.label, "licence": m.licence, "scale": m.scale, "note": m.note,
             "size": m.size}
            for m in MODELS.values() if m.kind in ("deblur", "sr", "face", "face-refs")]
