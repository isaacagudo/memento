#!/usr/bin/env python3
"""Rebuild memento's quality model (ADR 0022), MUSIQ trained on KonIQ-10k, as one ONNX file from Google's weights.

Downloads Google's checkpoint (koniq_ckpt.npz, published with https://github.com/google-research/google-research/
tree/master/musiq, Apache-2.0), loads it into the PyTorch definition of the network from pyiqa (used here only as a
tool to export; memento does not ship or import it), and exports the network from its patch sequence to the score,
with a dynamic sequence length. It then checks the file three ways on synthetic pictures: memento's numpy input +
onnxruntime against PyTorch on the same input, and against pyiqa's own preprocessing and network. Needs PyTorch,
pyiqa, onnx, onnxscript and onnxruntime (only here, not to run memento):

    pip install torch pyiqa onnx onnxscript onnxruntime
    python scripts/export_quality_model.py --out ~/memento-models

If the file's bytes differ from memento's recorded SHA-256 (another PyTorch version can serialize differently), it is
listed in <out>/local-checksums.json, which memento accepts for files in that folder.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CHECKPOINT = "https://storage.googleapis.com/gresearch/musiq/koniq_ckpt.npz"
CHECKPOINT_SHA256 = "d71564b2daab6cc3249ee9fbc67c571405ec5eb7e007e6a128e2944829a7a9d7"


def fetch(url, dest):
    if not os.path.exists(dest):
        print("Downloading %s" % url)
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


def state_dict(np, npz_path):
    """Google's checkpoint (Flax names, kernels as HWIO / in-out) -> the names and layouts of pyiqa's MUSIQ."""
    z = np.load(npz_path)
    sd = {}
    for k in z.files:
        if not k.startswith("opt/target/"):
            continue                                     # optimizer state
        v, name = z[k], k[len("opt/target/"):]
        m = re.match(r"Transformer/encoderblock_(\d+)/([^/]+)/(.+)", name)
        if m:
            pre = "transformer_encoder.transformer.encoderblock_%s." % m.group(1)
            part, rest = m.group(2), m.group(3).split("/")
            if part in ("LayerNorm_0", "LayerNorm_2"):
                sd[pre + ("norm1." if part == "LayerNorm_0" else "norm2.") +
                   ("weight" if rest[0] == "scale" else "bias")] = v
            elif part == "MlpBlock_3":
                fc = {"Dense_0": "fc1", "Dense_1": "fc2"}[rest[0]]
                sd[pre + "mlp.%s.%s" % (fc, "weight" if rest[1] == "kernel" else "bias")] = (
                    v.T if rest[1] == "kernel" else v)
            elif part == "MultiHeadDotProductAttention_1":
                if rest[1] == "kernel":                  # (384, heads, 64) or, for out, (heads, 64, 384)
                    sd[pre + "attention.%s.weight" % rest[0]] = v.reshape(v.shape[0] if rest[0] != "out"
                                                                            else -1, -1 if rest[0] != "out"
                                                                            else v.shape[-1]).T
                else:
                    sd[pre + "attention.%s.bias" % rest[0]] = v.reshape(-1)
            else:
                raise KeyError(k)
        elif name == "Transformer/cls":
            sd["transformer_encoder.cls"] = v
        elif name.startswith("Transformer/encoder_norm/"):
            sd["transformer_encoder.encoder_norm." + ("weight" if name.endswith("scale") else "bias")] = v
        elif name == "Transformer/posembed_input/pos_embedding":
            sd["transformer_encoder.posembed_input.position_emb"] = v
        elif name == "Transformer/scaleembed_input/scale_embedding":
            sd["transformer_encoder.scaleembed_input.scale_emb"] = v.reshape(v.shape[-2], v.shape[-1])
        elif name.endswith("/kernel") and v.ndim == 4:   # convolutions: HWIO -> OIHW
            sd[name.replace("block1/unit1/", "block1.").replace("/kernel", ".weight")] = v.transpose(3, 2, 0, 1)
        elif re.search(r"gn\w*/(scale|bias)$", name):  # group norms: (1, 1, 1, C) -> (C,)
            sd[name.replace("block1/unit1/", "block1.").replace("/scale", ".weight").replace("/bias", ".bias")] = (
                v.reshape(-1))
        elif name in ("embedding/kernel", "head/kernel"):
            sd[name.split("/")[0] + ".weight"] = v.T
        elif name in ("embedding/bias", "head/bias"):
            sd[name.split("/")[0] + ".bias"] = v
        else:
            raise KeyError(k)
    return sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="models folder to write")
    ap.add_argument("--work", default=None, help="downloads (default: <out>/.build)")
    a = ap.parse_args()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from pyiqa.archs.musiq_arch import MUSIQ

    from memento.restore.models import MODELS, MUSIQ_MODEL
    from memento.vision.musiq import network_input

    out = os.path.expanduser(a.out)
    work = os.path.expanduser(a.work or os.path.join(out, ".build"))
    os.makedirs(work, exist_ok=True)
    npz = fetch(CHECKPOINT, os.path.join(work, "koniq_ckpt.npz"))
    if sha256(npz) != CHECKPOINT_SHA256:
        sys.exit("%s is not the checkpoint memento was built from" % npz)

    net = MUSIQ(pretrained=False, num_class=1).eval()
    weights = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in state_dict(np, npz).items()}
    net.load_state_dict(weights, strict=True)

    class Patches(torch.nn.Module):
        """The network from memento's input (1, sequence, 3 * 32 * 32 + 3) to the score."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            m = self.m
            b, seq_len, _ = x.shape
            sp, sc, mask = x[:, :, -3], x[:, :, -2], x[:, :, -1] > 0.5
            y = x[:, :, :-3].reshape(-1, 3, m.patch_size, m.patch_size)
            y = m.block1(m.root_pool(m.gn_root(m.conv_root(y))))
            y = y.permute(0, 2, 3, 1).reshape(b, seq_len, -1)
            y = m.transformer_encoder(m.embedding(y), sp, sc, mask)
            return m.head(y[:, 0])

    wrapped = Patches(net).eval()
    rng = np.random.default_rng(0)
    pictures = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((480, 640), (1024, 683), (300, 1024))]
    sample = torch.from_numpy(network_input(np, pictures[0]))

    info = MODELS[MUSIQ_MODEL]
    path = os.path.join(out, info.file)
    from torch.export import Dim
    torch.onnx.export(wrapped, (sample,), path, dynamo=True, opset_version=18,
                      dynamic_shapes={"x": {1: Dim("seq", min=8, max=8192)}},
                      input_names=["patches"], output_names=["score"])
    model = onnx.load(path)                              # one self-contained file
    if os.path.exists(path + ".data"):
        os.remove(path + ".data")
    onnx.save_model(model, path, save_as_external_data=False)

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst_torch = worst_pyiqa = 0.0
    for rgb in pictures:
        x = network_input(np, rgb)
        got = float(session.run(None, {session.get_inputs()[0].name: x})[0].reshape(-1)[0])
        with torch.no_grad():
            ref = float(wrapped(torch.from_numpy(x)).reshape(-1)[0])
            full = float(net(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255).reshape(-1)[0])
        worst_torch = max(worst_torch, abs(got - ref))
        worst_pyiqa = max(worst_pyiqa, abs(got - full))
    print("Largest score difference: onnx vs torch %.2e, memento's input + onnx vs pyiqa %.2e" % (
        worst_torch, worst_pyiqa))
    if worst_torch > 1e-3 or worst_pyiqa > 1e-2:
        sys.exit("the exported model does not match")

    digest = sha256(path)
    print("%s: %.1f MB, SHA-256 %s" % (info.file, os.path.getsize(path) / 1e6, digest))
    if digest != info.sha256:
        local = os.path.join(out, "local-checksums.json")
        known = json.load(open(local)) if os.path.exists(local) else {}
        known[info.file] = digest
        with open(local, "w") as f:
            json.dump(known, f, indent=2, sort_keys=True)
        print("Not the recorded SHA-256 (%s...): recorded in %s" % (info.sha256[:12], local))


if __name__ == "__main__":
    main()
