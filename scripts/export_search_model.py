#!/usr/bin/env python3
"""Rebuild memento's scene-search model (ADR 0024), SigLIP 2 B/16 at 224 px, as ONNX files from Google's weights.

Downloads Google's SigLIP 2 checkpoint and the Gemma tokenizer it was trained with (google-research/big_vision,
Apache-2.0: storage.googleapis.com/big_vision/siglip2/siglip2_b16_224.npz and big_vision/gemma_tokenizer.model),
loads the weights into a small PyTorch definition of the two towers (written here from big_vision's vit.py and
text_transformer.py), and writes the three files memento's models list names:

    SigLIP2-B16-224_visual.onnx     pixels [N, 3, 224, 224] in [-1, 1] -> embedding [N, 768] (not normalised)
    SigLIP2-B16-224_textual.onnx    token ids [N, 64] (int64)          -> embedding [N, 768] (not normalised);
                                    its 256k-token vocabulary is kept in float16 (half the size, same answers)
    SigLIP2-B16-224_tokenizer.json  the Gemma tokenizer for the `tokenizers` package

Preprocessing, as in Google's SigLIP 2 demo colab (memento/vision/siglip.py does the same):
    image: resize to 224 x 224 (squash, no crop), bilinear, values to [-1, 1]
    text:  lowercase, Gemma tokens, no BOS, EOS (id 1) kept as last token when truncated, pad with 0 to 64

With --check, the same weights are loaded into Hugging Face transformers' SiglipModel (a second implementation of
the towers) and compared with PyTorch and ONNX Runtime on public pictures from scikit-image, and Spanish and English
sentences must pick the right picture. Needs PyTorch, onnx, onnxruntime, tokenizers, sentencepiece, protobuf and,
for --check, transformers and scikit-image (only here, not to run memento):

    pip install torch onnx onnxruntime tokenizers sentencepiece protobuf transformers scikit-image
    python scripts/export_search_model.py --out ~/memento-models --check

If a file's bytes differ from memento's recorded SHA-256 (another PyTorch version can serialize differently), it is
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

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CHECKPOINT = "https://storage.googleapis.com/big_vision/siglip2/siglip2_b16_224.npz"
CHECKPOINT_SHA256 = "74abfd2488a01f78c1cce5a38861dc929ea42aeabe8f622eaaa60ddfffeaad4e"
TOKENIZER = "https://storage.googleapis.com/big_vision/gemma_tokenizer.model"
TOKENIZER_SHA256 = "6969e64047744a44bb3abfb5c50f8de0f7ed8b571d5444426ef931f651d1a0ef"

VARIANTS = {  # width, depth, mlp, heads (big_vision vit.decode_variant)
    "B": (768, 12, 3072, 12),
}
SEQLEN = 64


def fetch(url, dest, digest):
    if not os.path.exists(dest):
        print("Downloading %s" % url)
        with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(dest + ".part", dest)
    if sha256(dest) != digest:
        sys.exit("%s is not the file memento was built from" % dest)
    return dest


def torch_model(npz_path):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    z = np.load(npz_path)
    p = {k[len("params/"):]: z[k] for k in z.files}
    m = re.search(r"siglip2_([a-z0-9]+?)(\d+)_(\d+)\.npz$", os.path.basename(npz_path))
    vname = {"b": "B", "l": "L", "so400m": "So400m"}[m.group(1)]
    patch, res = int(m.group(2)), int(m.group(3))
    width, depth, mlp, heads = VARIANTS[vname]
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))

        def forward(self, xq, xkv):
            n, lq, _ = xq.shape
            lk = xkv.shape[1]
            hd = width // heads
            q = self.q(xq).view(n, lq, heads, hd).transpose(1, 2)
            k = self.k(xkv).view(n, lk, heads, hd).transpose(1, 2)
            v = self.v(xkv).view(n, lk, heads, hd).transpose(1, 2)
            a = torch.softmax(q @ k.transpose(-1, -2) / (hd ** 0.5), dim=-1)
            return self.o((a @ v).transpose(1, 2).reshape(n, lq, width))

        def load(self, pre, i=None):
            for name, lin in (("query", self.q), ("key", self.k), ("value", self.v)):
                w, b = p[pre + name + "/kernel"], p[pre + name + "/bias"]
                if i is not None:
                    w, b = w[i], b[i]
                lin.weight.data = t(w.reshape(width, width).T)
                lin.bias.data = t(b.reshape(width))
            w, b = p[pre + "out/kernel"], p[pre + "out/bias"]
            if i is not None:
                w, b = w[i], b[i]
            self.o.weight.data = t(w.reshape(width, width).T)
            self.o.bias.data = t(b)

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(width, mlp), nn.Linear(mlp, width)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))

        def load(self, pre, i=None):
            for name, lin in (("Dense_0", self.fc1), ("Dense_1", self.fc2)):
                w, b = p[pre + name + "/kernel"], p[pre + name + "/bias"]
                if i is not None:
                    w, b = w[i], b[i]
                lin.weight.data, lin.bias.data = t(w.T), t(b)

    def ln_load(ln, pre, i=None):
        s, b = p[pre + "/scale"], p[pre + "/bias"]
        if i is not None:
            s, b = s[i], b[i]
        ln.weight.data, ln.bias.data = t(s), t(b)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln0, self.ln1 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
            self.attn, self.mlp = Attn(), Mlp()

        def forward(self, x):
            y = self.ln0(x)
            x = x + self.attn(y, y)
            return x + self.mlp(self.ln1(x))

        def load(self, pre, i):
            ln_load(self.ln0, pre + "LayerNorm_0", i)
            ln_load(self.ln1, pre + "LayerNorm_1", i)
            self.attn.load(pre + "MultiHeadDotProductAttention_0/", i)
            self.mlp.load(pre + "MlpBlock_0/", i)

    class Encoder(nn.Module):
        def __init__(self, pre):
            super().__init__()
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.norm = nn.LayerNorm(width, eps=1e-6)
            for i, b in enumerate(self.blocks):
                b.load(pre + "encoderblock/", i)
            ln_load(self.norm, pre + "encoder_norm")

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.norm(x)

    class Visual(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = nn.Conv2d(3, width, patch, patch)
            self.patch.weight.data = t(p["img/embedding/kernel"].transpose(3, 2, 0, 1))
            self.patch.bias.data = t(p["img/embedding/bias"])
            self.pos = nn.Parameter(t(p["img/pos_embedding"]))
            self.enc = Encoder("img/Transformer/")
            self.probe = nn.Parameter(t(p["img/MAPHead_0/probe"]))
            self.map_attn, self.map_mlp = Attn(), Mlp()
            self.map_attn.load("img/MAPHead_0/MultiHeadDotProductAttention_0/")
            self.map_mlp.load("img/MAPHead_0/MlpBlock_0/")
            self.map_ln = nn.LayerNorm(width, eps=1e-6)
            ln_load(self.map_ln, "img/MAPHead_0/LayerNorm_0")

        def forward(self, pixels):
            x = self.patch(pixels).flatten(2).transpose(1, 2) + self.pos
            x = self.enc(x)
            q = self.probe.expand(x.shape[0], -1, -1)
            y = self.map_attn(q, x)
            y = y + self.map_mlp(self.map_ln(y))
            return y[:, 0]

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(*p["txt/Embed_0/embedding"].shape)
            self.emb.weight.data = t(p["txt/Embed_0/embedding"])
            self.pos = nn.Parameter(t(p["txt/pos_embedding"]))
            self.enc = Encoder("txt/Encoder_0/")
            self.head = nn.Linear(width, p["txt/head/kernel"].shape[1])
            self.head.weight.data, self.head.bias.data = t(p["txt/head/kernel"].T), t(p["txt/head/bias"])

        def forward(self, ids):
            x = self.enc(self.emb(ids) + self.pos)
            return self.head(x[:, -1])

    info = {"variant": vname, "patch": patch, "resolution": res, "width": width,
            "t": float(p["t"][0]), "b": float(p["b"][0])}
    return Visual().eval(), Text().eval(), info


class Tokens:
    """SigLIP 2 text preprocessing on a tokenizer.json (lowercase, no BOS, sticky EOS, pad 0 to 64)."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(path)
        self.tok.no_padding()
        self.tok.no_truncation()

    def __call__(self, texts):
        out = np.zeros((len(texts), SEQLEN), np.int64)
        for i, s in enumerate(texts):
            ids = [x for x in self.tok.encode(s.lower(), add_special_tokens=False).ids][:SEQLEN - 1] + [1]
            out[i, :len(ids)] = ids
        return out


def make_tokenizer_json(spm_path, dest):
    """Gemma's sentencepiece model -> tokenizer.json (transformers' converter), checked against sentencepiece."""
    from transformers.convert_slow_tokenizer import GemmaConverter
    import sentencepiece as spm

    class _Slow:
        vocab_file = spm_path
        add_prefix_space = False
        legacy = False
        pad_token, eos_token, bos_token, unk_token = "<pad>", "<eos>", "<bos>", "<unk>"
        def __init__(self):
            self.sp = spm.SentencePieceProcessor(model_file=spm_path)

    from transformers.convert_slow_tokenizer import GemmaSentencePieceExtractor

    class _Extractor(GemmaSentencePieceExtractor):       # transformers 5 forgets to load the model it reads from
        def __init__(self, model):
            super().__init__(model)
            self.sp = spm.SentencePieceProcessor(model_file=model)

    class _Converter(GemmaConverter):
        SpmExtractor = _Extractor

    tk = _Converter(_Slow()).converted()
    tk.post_processor = None
    tk.save(dest)
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    tok = Tokens(dest)
    samples = ["niños en la playa al atardecer", "Cumpleaños con tarta y velas", "perro en el sofá",
               "a cow on the beach", "nieve en la montaña, año 2009", "fiesta de navidad en casa de los abuelos",
               "señal de tráfico: ¡ojo! 50 km/h", "一杯冷饮", "  dos   espacios ", "x" * 300]
    bad = 0
    for s in samples:
        want = sp.encode(s.lower())[:SEQLEN - 1] + [1]
        got = [int(x) for x in tok([s])[0] if x]
        if want != got:
            bad += 1
            print("tokenizer mismatch for %r:\n  spm %s\n  tok %s" % (s, want[:20], got[:20]))
    print("tokenizer.json vs sentencepiece: %d/%d samples identical" % (len(samples) - bad, len(samples)))
    return bad == 0


def half_vocabulary(path):
    """Keep the text tower's vocabulary table (256,000 x width, most of the file) in float16 and cast the looked-up
    rows back to float32: half the file and the memory, the rest of the model untouched."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(path)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    for node in g.node:
        if node.op_type == "Gather" and node.input[0] in inits:
            table = inits[node.input[0]]
            if table.dims[0] < 100_000:
                continue
            arr = numpy_helper.to_array(table).astype(np.float16)
            table.CopyFrom(numpy_helper.from_array(arr, table.name))
            out = node.output[0]
            node.output[0] = out + "_f16"
            cast = helper.make_node("Cast", [out + "_f16"], [out], to=TensorProto.FLOAT, name=node.name + "_to_f32")
            g.node.insert(list(g.node).index(node) + 1, cast)
            onnx.save(m, path)
            return True
    raise SystemExit("no vocabulary table found in %s" % path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_images(res):
    """Public test pictures (scikit-image's data set), resized as SigLIP 2 expects."""
    from PIL import Image
    from skimage import data
    names = ["astronaut", "chelsea", "coffee", "rocket", "camera", "horse"]
    imgs = []
    for n in names:
        a = getattr(data, n)()
        if a.dtype == bool:
            a = (a * 255).astype(np.uint8)
        im = Image.fromarray(a).convert("RGB").resize((res, res), Image.BILINEAR)
        imgs.append(np.asarray(im, np.float32) / 127.5 - 1.0)
    return names, np.stack(imgs).transpose(0, 3, 1, 2)


def hf_reference(npz_path, info, pixels, ids):
    """The same weights in Hugging Face transformers' SiglipModel, a second implementation of the two towers."""
    import torch
    from transformers import SiglipConfig, SiglipModel
    z = np.load(npz_path)
    p = {k[len("params/"):]: z[k] for k in z.files}
    w = info["width"]
    vocab, depth, mlp, heads = p["txt/Embed_0/embedding"].shape[0], *VARIANTS[info["variant"]][1:]
    common = dict(hidden_size=w, intermediate_size=mlp, num_hidden_layers=depth, num_attention_heads=heads,
                  hidden_act="gelu_pytorch_tanh", layer_norm_eps=1e-6)
    cfg = SiglipConfig(text_config=dict(common, vocab_size=vocab, max_position_embeddings=SEQLEN, projection_size=w),
                       vision_config=dict(common, image_size=info["resolution"], patch_size=info["patch"]))
    model = SiglipModel(cfg).eval()
    sd = {}
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

    def blocks(pre_np, pre_hf):
        for i in range(depth):
            b = pre_np + "encoderblock/"
            L = "%s.encoder.layers.%d." % (pre_hf, i)
            for ln, name in (("layer_norm1", "LayerNorm_0"), ("layer_norm2", "LayerNorm_1")):
                sd[L + ln + ".weight"], sd[L + ln + ".bias"] = T(p[b + name + "/scale"][i]), T(p[b + name + "/bias"][i])
            a = b + "MultiHeadDotProductAttention_0/"
            for hf, name in (("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value")):
                sd[L + "self_attn.%s.weight" % hf] = T(p[a + name + "/kernel"][i].reshape(w, w).T)
                sd[L + "self_attn.%s.bias" % hf] = T(p[a + name + "/bias"][i].reshape(w))
            sd[L + "self_attn.out_proj.weight"] = T(p[a + "out/kernel"][i].reshape(w, w).T)
            sd[L + "self_attn.out_proj.bias"] = T(p[a + "out/bias"][i])
            for hf, name in (("fc1", "Dense_0"), ("fc2", "Dense_1")):
                sd[L + "mlp.%s.weight" % hf] = T(p[b + "MlpBlock_0/" + name + "/kernel"][i].T)
                sd[L + "mlp.%s.bias" % hf] = T(p[b + "MlpBlock_0/" + name + "/bias"][i])

    blocks("img/Transformer/", "vision_model")
    blocks("txt/Encoder_0/", "text_model")
    sd["vision_model.embeddings.patch_embedding.weight"] = T(p["img/embedding/kernel"].transpose(3, 2, 0, 1))
    sd["vision_model.embeddings.patch_embedding.bias"] = T(p["img/embedding/bias"])
    sd["vision_model.embeddings.position_embedding.weight"] = T(p["img/pos_embedding"][0])
    sd["vision_model.post_layernorm.weight"] = T(p["img/Transformer/encoder_norm/scale"])
    sd["vision_model.post_layernorm.bias"] = T(p["img/Transformer/encoder_norm/bias"])
    h = "img/MAPHead_0/"
    sd["vision_model.head.probe"] = T(p[h + "probe"])
    a = h + "MultiHeadDotProductAttention_0/"
    sd["vision_model.head.attention.in_proj_weight"] = torch.cat(
        [T(p[a + n + "/kernel"].reshape(w, w).T) for n in ("query", "key", "value")])
    sd["vision_model.head.attention.in_proj_bias"] = torch.cat(
        [T(p[a + n + "/bias"].reshape(w)) for n in ("query", "key", "value")])
    sd["vision_model.head.attention.out_proj.weight"] = T(p[a + "out/kernel"].reshape(w, w).T)
    sd["vision_model.head.attention.out_proj.bias"] = T(p[a + "out/bias"])
    sd["vision_model.head.layernorm.weight"] = T(p[h + "LayerNorm_0/scale"])
    sd["vision_model.head.layernorm.bias"] = T(p[h + "LayerNorm_0/bias"])
    for hf, name in (("fc1", "Dense_0"), ("fc2", "Dense_1")):
        sd["vision_model.head.mlp.%s.weight" % hf] = T(p[h + "MlpBlock_0/" + name + "/kernel"].T)
        sd["vision_model.head.mlp.%s.bias" % hf] = T(p[h + "MlpBlock_0/" + name + "/bias"])
    sd["text_model.embeddings.token_embedding.weight"] = T(p["txt/Embed_0/embedding"])
    sd["text_model.embeddings.position_embedding.weight"] = T(p["txt/pos_embedding"][0])
    sd["text_model.final_layer_norm.weight"] = T(p["txt/Encoder_0/encoder_norm/scale"])
    sd["text_model.final_layer_norm.bias"] = T(p["txt/Encoder_0/encoder_norm/bias"])
    sd["text_model.head.weight"], sd["text_model.head.bias"] = T(p["txt/head/kernel"].T), T(p["txt/head/bias"])
    sd["logit_scale"], sd["logit_bias"] = T(p["t"]), T(p["b"])
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "position_ids" not in k]
    if missing or unexpected:
        raise SystemExit("HF mapping incomplete: missing %s, unexpected %s" % (missing, unexpected))
    with torch.no_grad():
        zi = model.get_image_features(pixel_values=torch.from_numpy(pixels))
        zt = model.get_text_features(input_ids=torch.from_numpy(ids))
    zi = getattr(zi, "pooler_output", zi)
    zt = getattr(zt, "pooler_output", zt)
    return zi.numpy(), zt.numpy()


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    from memento.restore.models import MODELS, SEARCH_TEXT, SEARCH_TOKENIZER, SEARCH_VISUAL

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="models folder to write")
    ap.add_argument("--work", default=None, help="downloads (default: <out>/.build)")
    ap.add_argument("--check", action="store_true", help="compare with transformers' SiglipModel and try sentences")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    work = os.path.expanduser(a.work) if a.work else os.path.join(out, ".build")
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    npz = fetch(CHECKPOINT, os.path.join(work, "siglip2_b16_224.npz"), CHECKPOINT_SHA256)
    spm = fetch(TOKENIZER, os.path.join(work, "gemma_tokenizer.model"), TOKENIZER_SHA256)

    import torch
    visual, text, info = torch_model(npz)
    res = info["resolution"]
    vis_path, txt_path, tok_path = (os.path.join(out, MODELS[m].file) for m in (SEARCH_VISUAL, SEARCH_TEXT,
                                                                                 SEARCH_TOKENIZER))
    make_tokenizer_json(spm, tok_path)
    tokens = Tokens(tok_path)
    with torch.no_grad():
        torch.onnx.export(visual, (torch.zeros(1, 3, res, res),), vis_path,
                          input_names=["pixels"], output_names=["embedding"],
                          dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
        torch.onnx.export(text, (torch.zeros(1, SEQLEN, dtype=torch.long),), txt_path,
                          input_names=["ids"], output_names=["embedding"],
                          dynamic_axes={"ids": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    half_vocabulary(txt_path)

    local = os.path.join(out, "local-checksums.json")
    for m, path in ((SEARCH_VISUAL, vis_path), (SEARCH_TEXT, txt_path), (SEARCH_TOKENIZER, tok_path)):
        digest = sha256(path)
        print("%s: %.1f MB, SHA-256 %s" % (MODELS[m].file, os.path.getsize(path) / 1e6, digest))
        if digest != MODELS[m].sha256:
            known = json.load(open(local)) if os.path.exists(local) else {}
            known[MODELS[m].file] = digest
            with open(local, "w") as f:
                json.dump(known, f, indent=2, sort_keys=True)
            print("Not the recorded SHA-256 (%s...): recorded in %s" % (MODELS[m].sha256[:12], local))

    if not a.check:
        return
    import onnxruntime as ort
    names, pixels = sample_images(res)
    prompts = ["una foto de un astronauta", "un gato", "una taza de caf\u00e9", "un cohete",
               "un fot\u00f3grafo con su c\u00e1mara", "un caballo", "a photo of an astronaut", "a cat",
               "a cup of coffee", "a rocket", "a cameraman", "a horse"]
    ids = tokens(prompts)
    with torch.no_grad():
        ti = visual(torch.from_numpy(pixels)).numpy()
        tt = text(torch.from_numpy(ids)).numpy()
    vi = ort.InferenceSession(vis_path, providers=["CPUExecutionProvider"])
    te = ort.InferenceSession(txt_path, providers=["CPUExecutionProvider"])
    oi = vi.run(None, {"pixels": pixels})[0]
    ot = te.run(None, {"ids": ids})[0]
    ji, jt = hf_reference(npz, info, pixels, ids)
    cos = lambda x, y: float(np.min(np.sum(unit(x) * unit(y), -1)))
    print("image: least cosine torch-transformers %.6f, onnx-transformers %.6f" % (cos(ti, ji), cos(oi, ji)))
    print("text:  least cosine torch-transformers %.6f, onnx-transformers %.6f" % (cos(tt, jt), cos(ot, jt)))
    p = 1 / (1 + np.exp(-(unit(ot) @ unit(oi).T * np.exp(info["t"]) + info["b"])))
    hits = sum(int(np.argmax(row) == i % len(names)) for i, row in enumerate(p))
    print("sentence -> right picture: %d/%d" % (hits, len(prompts)))
    if min(cos(oi, ji), cos(ot, jt)) < 0.999 or hits < len(prompts):
        sys.exit("the exported model does not match")


if __name__ == "__main__":
    main()
