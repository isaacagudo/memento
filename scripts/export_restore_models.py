#!/usr/bin/env python3
"""Rebuild memento's restoration models (ADR 0013) as ONNX files from the official weights.

Downloads the official PyTorch weights from the projects' GitHub releases, clones the repositories that define
SwinIR and CodeFormer, exports each model with a fixed input tile, checks it against PyTorch, and copies the YuNet
face detector and the SFace face recognizer from OpenCV Zoo. Needs PyTorch, timm, einops and onnx (only here, not to run memento):

    pip install torch timm einops onnx onnxruntime
    python scripts/export_restore_models.py --out ~/memento-models

Files whose bytes differ from memento's recorded SHA-256 (another PyTorch version can serialize differently) are
listed in <out>/local-checksums.json, which memento accepts for files in that folder.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import types
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WEIGHTS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "realesr-general-x4v3.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    "realesr-general-wdn-x4v3.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    "swinir_realL_x4_gan.pth": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
                               "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
    "codeformer.pth": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
}
REPOS = {"SwinIR": "https://github.com/JingyunLiang/SwinIR", "CodeFormer": "https://github.com/sczhou/CodeFormer"}
SFACE = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/"
         "face_recognition_sface_2021dec.onnx")
YUNET = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
         "face_detection_yunet_2023mar.onnx")


def fetch(url, dest):
    if not os.path.isfile(dest):
        print("downloading", url)
        with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(dest + ".part", dest)
    return dest


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="models folder to write")
    ap.add_argument("--work", default=None, help="downloads and clones (default: <out>/.build)")
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    work = os.path.abspath(os.path.expanduser(a.work or os.path.join(out, ".build")))
    os.makedirs(work, exist_ok=True)

    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from memento.restore.models import MODELS

    torch.set_grad_enabled(False)
    w = {name: fetch(url, os.path.join(work, name)) for name, url in WEIGHTS.items()}
    for name, url in REPOS.items():
        if not os.path.isdir(os.path.join(work, name)):
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, os.path.join(work, name)], check=True)

    def params(path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        return sd.get("params_ema", sd.get("params", sd))

    class RDB(nn.Module):
        def __init__(s, nf=64, gc=32):
            super().__init__()
            s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1); s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1); s.l = nn.LeakyReLU(0.2)

        def forward(s, x):
            x1 = s.l(s.conv1(x)); x2 = s.l(s.conv2(torch.cat((x, x1), 1)))
            x3 = s.l(s.conv3(torch.cat((x, x1, x2), 1))); x4 = s.l(s.conv4(torch.cat((x, x1, x2, x3), 1)))
            return s.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x

    class RRDB(nn.Module):
        def __init__(s):
            super().__init__(); s.rdb1 = RDB(); s.rdb2 = RDB(); s.rdb3 = RDB()

        def forward(s, x):
            return s.rdb3(s.rdb2(s.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):   # Real-ESRGAN x4plus (basicsr names)
        def __init__(s, nb=23):
            super().__init__()
            s.conv_first = nn.Conv2d(3, 64, 3, 1, 1); s.body = nn.Sequential(*[RRDB() for _ in range(nb)])
            s.conv_body = nn.Conv2d(64, 64, 3, 1, 1); s.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
            s.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1); s.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
            s.conv_last = nn.Conv2d(64, 3, 3, 1, 1); s.l = nn.LeakyReLU(0.2)

        def forward(s, x):
            f = s.conv_first(x); f = f + s.conv_body(s.body(f))
            f = s.l(s.conv_up1(F.interpolate(f, scale_factor=2, mode="nearest")))
            f = s.l(s.conv_up2(F.interpolate(f, scale_factor=2, mode="nearest")))
            return s.conv_last(s.l(s.conv_hr(f)))

    class SRVGGNetCompact(nn.Module):   # Real-ESRGAN general v3 (basicsr names)
        def __init__(s, num_feat=64, num_conv=32, upscale=4):
            super().__init__()
            s.upscale = upscale
            layers = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                layers += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            layers.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
            s.body = nn.ModuleList(layers)
            s.upsampler = nn.PixelShuffle(upscale)

        def forward(s, x):
            out = x
            for layer in s.body:
                out = layer(out)
            return s.upsampler(out) + F.interpolate(x, scale_factor=s.upscale, mode="nearest")

    def load_module(name, path, patch=None):
        src = open(path).read()
        if patch:
            src = patch(src)
        mod = types.ModuleType(name)
        mod.__file__ = path
        sys.modules[name] = mod
        exec(compile(src, path, "exec"), mod.__dict__)
        return mod

    def stub_basicsr():
        class Registry:
            def register(self, obj=None, **kw):
                return obj if obj is not None else (lambda o: o)
        for name in ("basicsr", "basicsr.utils", "basicsr.utils.registry", "basicsr.archs"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["basicsr.utils.registry"].ARCH_REGISTRY = Registry()
        import logging
        sys.modules["basicsr.utils"].get_root_logger = lambda *x, **k: logging.getLogger("basicsr")

    class Unit(nn.Module):   # CodeFormer in [-1, 1] wrapped to [0, 1], fidelity fixed
        def __init__(s, net, fidelity):
            super().__init__(); s.net, s.w = net, fidelity

        def forward(s, x):
            return s.net(x * 2 - 1, w=s.w, adain=True)[0] * 0.5 + 0.5

    def export(model, size, model_id):
        info = MODELS[model_id]
        dest = os.path.join(out, info.file)
        x = torch.rand(1, 3, size, size)
        torch.onnx.export(model.eval(), x, dest, input_names=["input"], output_names=["output"], opset_version=17,
                          dynamo=False)
        ref = model(x).numpy()
        got = ort.InferenceSession(dest, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
        print("%-40s max diff vs PyTorch %.1e" % (info.file, float(np.abs(got - ref).max())))

    os.makedirs(out, exist_ok=True)
    n = SRVGGNetCompact()
    a_, b_ = params(w["realesr-general-x4v3.pth"]), params(w["realesr-general-wdn-x4v3.pth"])
    n.load_state_dict({k: 0.5 * a_[k] + 0.5 * b_[k] for k in a_})     # Real-ESRGAN's "-dn 0.5"
    export(n, 256, "general-x4v3")

    n = RRDBNet(); n.load_state_dict(params(w["RealESRGAN_x4plus.pth"]))
    export(n, 128, "esrgan-x4plus")

    sys.path.insert(0, os.path.join(work, "SwinIR", "models"))
    from network_swinir import SwinIR
    n = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6] * 9, embed_dim=240,
               num_heads=[8] * 9, mlp_ratio=2, upsampler="nearest+conv", resi_connection="3conv")
    n.load_state_dict(params(w["swinir_realL_x4_gan.pth"]))
    export(n, 128, "swinir-l")

    stub_basicsr()
    archs = os.path.join(work, "CodeFormer", "basicsr", "archs")
    sys.modules["basicsr.archs.vqgan_arch"] = load_module("basicsr.archs.vqgan_arch",
                                                          os.path.join(archs, "vqgan_arch.py"))
    cf = load_module("basicsr.archs.codeformer_arch", os.path.join(archs, "codeformer_arch.py"),
                     patch=lambda s: s.replace("str(x.shape[-1])", "str(int(x.shape[-1]))"))   # traceable keys
    n = cf.CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                      connect_list=["32", "64", "128", "256"])
    n.load_state_dict(params(w["codeformer.pth"]))
    export(Unit(n.eval(), 0.7), 512, "codeformer")

    fetch(YUNET, os.path.join(out, MODELS["yunet"].file))
    fetch(SFACE, os.path.join(out, MODELS["sface"].file))

    local = {}
    for m in MODELS.values():
        got = sha256(os.path.join(out, m.file))
        same = got == m.sha256
        print("%-40s %s" % (m.file, "matches memento's SHA-256" if same else "differs: listed in local-checksums.json"))
        if not same:
            local[m.file] = got
    path = os.path.join(out, "local-checksums.json")
    if local:
        with open(path, "w") as f:
            json.dump(local, f, indent=1)
    elif os.path.isfile(path):
        os.remove(path)
    print("Models in %s. Start: memento worker --models %s" % (out, out))


if __name__ == "__main__":
    main()
