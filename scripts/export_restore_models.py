#!/usr/bin/env python3
"""Rebuild memento's restoration models (ADR 0013) as ONNX files from the official weights.

Downloads the official PyTorch weights from the projects' GitHub releases, clones the repositories that define
SwinIR, CodeFormer, DMDNet and NAFNet, exports each model with a fixed input tile, checks it against PyTorch, and
copies the YuNet face detector and the SFace face recognizer from OpenCV Zoo.

NAFNet's weights (motion deblur, ADR 0018) are published on Google Drive only: download NAFNet-REDS-width64.pth and
NAFNet-GoPro-width64.pth from the links in https://github.com/megvii-research/NAFNet (docs/REDS.md, docs/GoPro.md)
and pass their folder with --nafnet; without it the two deblur models are skipped. Needs PyTorch, torchvision, scipy, timm, einops and
onnx (only here, not to run memento):

    pip install torch torchvision scipy timm einops onnx onnxruntime
    python scripts/export_restore_models.py --out ~/memento-models [--nafnet ~/Downloads]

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
    "DMDNet.pth": "https://github.com/csxmli2016/DMDNet/releases/download/v1/DMDNet.pth",
}
REPOS = {"SwinIR": "https://github.com/JingyunLiang/SwinIR", "CodeFormer": "https://github.com/sczhou/CodeFormer",
         "DMDNet": "https://github.com/csxmli2016/DMDNet", "NAFNet": "https://github.com/megvii-research/NAFNet"}
NAFNET = {"nafnet-reds": "NAFNet-REDS-width64.pth", "nafnet-gopro": "NAFNet-GoPro-width64.pth"}
DEBLUR_TILE = 384   # NAFNet pools over the whole tile (channel attention): 384 beat 256 in the tests (ADR 0018)
# DMDNet's eye, eye, nose and mouth boxes in a 512 px face aligned by five points (FFHQ template): faces are aligned
# before the model, so the boxes are the same for every face and no 68-point landmark detector is needed (ADR 0016).
DMDNET_BOXES = [[148, 184, 234, 269], [275, 184, 361, 270], [224, 276, 286, 338], [195, 318, 315, 437]]
DMDNET_KEYS = ["%s%d%s" % (c, s, kv) for s in (256, 128, 64) for c in ("LE", "RE", "MO") for kv in ("Key", "Value")]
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
    ap.add_argument("--nafnet", default=None, help="folder with NAFNet's official .pth files (Google Drive)")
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

    export_dmdnet(os.path.join(work, "DMDNet"), w["DMDNet.pth"], out, MODELS)

    skipped = set()
    if a.nafnet:
        export_nafnet(os.path.join(work, "NAFNet"), os.path.expanduser(a.nafnet), out, MODELS, load_module)
    else:
        skipped = set(NAFNET)
        print("NAFNet (motion deblur) skipped: pass --nafnet FOLDER with its .pth files")

    fetch(YUNET, os.path.join(out, MODELS["yunet"].file))
    fetch(SFACE, os.path.join(out, MODELS["sface"].file))

    local = {}
    for m in MODELS.values():
        if m.id in skipped:
            continue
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


def store_half(path, min_size=1024):
    """Store the model's weights as float16, each cast back to float32 inside the graph (ONNX Runtime folds the casts
    when it loads the model): half the download, the same computation, outputs within 1e-3."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(path)
    g = m.graph
    inits, casts = [], []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_size:
            half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
            inits.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            inits.append(init)
    del g.initializer[:]
    g.initializer.extend(inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.save(m, path)


def export_dmdnet(repo, weights, out, MODELS):
    """DMDNet in two models: one reference -> its dictionary entries ("dmdnet-dict"); the aligned face and the
    entries of 1 to 8 references -> the restored face ("dmdnet"). Inputs and outputs in [-1, 1]."""
    import types

    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, repo)
    from models.DMDNet import DMDNet

    torch.set_grad_enabled(False)
    net = DMDNet().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    box = torch.tensor([DMDNET_BOXES])

    def read_mem(self, k, v, q):
        # DMDNet's readMem, with the number of entries (references) read from the graph instead of traced as a
        # constant (it scales the softmax), so one model takes any number of references
        sim = F.conv2d(q, k)
        score = F.softmax(sim / torch.sqrt(torch._shape_as_tensor(sim)[1].to(sim.dtype)), dim=1)
        sb = score.size(0)
        v_in = v.reshape(v.size(0), -1).unsqueeze(0).repeat(sb, 1, 1)
        out = torch.bmm(score.reshape(sb, -1).unsqueeze(1), v_in).squeeze(1)
        return out.reshape(sb, v.size(1), v.size(2), v.size(3)), None
    net.readMem = types.MethodType(read_mem, net)

    class Dict(torch.nn.Module):   # the network as a submodule: its weights are the model's, not constants
        def __init__(s):
            super().__init__(); s.net = net

        def forward(s, ref):
            mem = dict(kv for m in s.net.memorize(ref, box) for kv in m.items())
            return tuple(mem[k] for k in DMDNET_KEYS)

    class Restore(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.net = net

        def forward(s, lq, *entries):
            d = dict(zip(DMDNET_KEYS, entries))
            sp = [{k: d[k] for k in DMDNET_KEYS if k[2:].startswith(str(size))} for size in (256, 128, 64)]
            return s.net(lq=lq, loc=box, sp_256=sp[0], sp_128=sp[1], sp_64=sp[2])[1]

    rng = np.random.default_rng(0)
    faces = torch.from_numpy(rng.uniform(-1, 1, (4, 3, 512, 512)).astype(np.float32))
    dict_path = os.path.join(out, MODELS["dmdnet-dict"].file)
    main_path = os.path.join(out, MODELS["dmdnet"].file)
    torch.onnx.export(Dict().eval(), (faces[:1],), dict_path, input_names=["reference"], output_names=DMDNET_KEYS,
                      opset_version=17, dynamo=False)
    entries = [torch.cat(e) for e in zip(*[Dict()(faces[i:i + 1]) for i in range(1, 4)])]
    torch.onnx.export(Restore().eval(), (faces[:1], *entries), main_path, input_names=["face"] + DMDNET_KEYS,
                      output_names=["restored"], dynamic_axes={k: {0: "references"} for k in DMDNET_KEYS},
                      opset_version=17, dynamo=False)
    for path in (dict_path, main_path):
        store_half(path)
    sd = ort.InferenceSession(dict_path, providers=["CPUExecutionProvider"])
    sm = ort.InferenceSession(main_path, providers=["CPUExecutionProvider"])
    for n in (1, 3):
        refs = faces[1:1 + n]
        sp = net.generate_specific_dictionary(sp_imgs=refs, sp_locs=box.repeat(n, 1, 1))
        want = net(lq=faces[:1], loc=box, sp_256=sp[0], sp_128=sp[1], sp_64=sp[2])[1].numpy()
        got_entries = [np.concatenate(e) for e in zip(*[sd.run(None, {"reference": refs[i:i + 1].numpy()})
                                                         for i in range(n)])]
        got = sm.run(None, {"face": faces[:1].numpy(), **dict(zip(DMDNET_KEYS, got_entries))})[0]
        print("%-40s max diff vs PyTorch %.1e (%d references; weights as float16)" % (MODELS["dmdnet"].file,
                                                                 float(np.abs(got - want).max()), n))


if __name__ == "__main__":
    main()


def test_picture(size, seed=0):
    """A synthetic photo-like picture (flat areas, edges, a horizontal smear, a little noise) in [0, 1], NCHW. White
    noise is a poor check for NAFNet: its deep stack of LayerNorms is ill-conditioned on it in float32."""
    import numpy as np

    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32) + rng.random(3)
    for _ in range(40):
        x0, y0 = rng.integers(0, size, 2)
        w, h = rng.integers(8, size // 2, 2)
        img[y0:y0 + h, x0:x0 + w] = rng.random(3)
    k = np.ones(15, np.float32) / 15
    img = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, img)
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1).astype(np.float32)
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def export_nafnet(repo, folder, out, MODELS, load_module):
    """NAFNet width 64 (REDS and GoPro), motion deblur at the same size, fixed DEBLUR_TILE input, weights stored as
    float16 (ADR 0018)."""
    import numpy as np
    import onnxruntime as ort
    import torch

    archs = os.path.join(repo, "basicsr", "models", "archs")
    for name in ("basicsr.models", "basicsr.models.archs"):
        sys.modules.setdefault(name, types.ModuleType(name))
    for name in ("arch_util", "local_arch", "NAFNet_arch"):
        load_module("basicsr.models.archs." + name, os.path.join(archs, name + ".py"))
    NAFNet = sys.modules["basicsr.models.archs.NAFNet_arch"].NAFNet
    x = torch.from_numpy(test_picture(DEBLUR_TILE))
    for model_id, pth in NAFNET.items():
        info = MODELS[model_id]
        net = NAFNet(img_channel=3, width=64, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28], dec_blk_nums=[1, 1, 1, 1])
        sd = torch.load(os.path.join(folder, pth), map_location="cpu", weights_only=True)
        net.load_state_dict(sd.get("params", sd))
        net.eval()
        dest = os.path.join(out, info.file)
        torch.onnx.export(net, x, dest, input_names=["input"], output_names=["output"], opset_version=17,
                          dynamo=False)
        store_half(dest)   # half the download; the same results on the deblur tests (ADR 0018)
        got = ort.InferenceSession(dest, providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
        print("%-40s max diff vs PyTorch %.1e (float16 weights)" % (info.file, float(np.abs(got - net(x).numpy()).max())))
