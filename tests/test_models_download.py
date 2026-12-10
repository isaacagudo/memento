"""memento models: list and download the restoration models, checked by SHA-256 (from a file:// mirror here)."""

import hashlib
import io
import os

import pytest

from memento.cli import main
from memento.restore import download, models


@pytest.fixture()
def mirror(tmp_path, monkeypatch):
    """Every model as a small fake file in a mirror folder, with MODELS recording their checksums."""
    src = tmp_path / "mirror"
    src.mkdir()
    fake = {}
    for m in models.MODELS.values():
        data = ("fake %s" % m.id).encode() * 100
        (src / m.file).parent.mkdir(parents=True, exist_ok=True)
        (src / m.file).write_bytes(data)
        fake[m.id] = models.ModelInfo(**dict(m.__dict__, sha256=hashlib.sha256(data).hexdigest(), size=len(data)))
    monkeypatch.setattr(models, "MODELS", fake)
    monkeypatch.setattr(download, "MODELS", fake)
    monkeypatch.setenv("MEMENTO_MODELS_URL", src.as_uri())
    return src, tmp_path / "models"


def test_sources():
    assert models.MODELS["codeformer"].source() == models.RELEASE + models.MODELS["codeformer"].file
    assert models.MODELS["sface"].source().startswith(models.OPENCV_ZOO)
    assert all(m.size > 0 for m in models.MODELS.values())
    assert {m.id for m in models.MODELS.values() if m.recommended} == {"general-x4v3", "codeformer", "yunet", "sface"}


def test_clip_files_land_in_their_folder(mirror):
    """CLIP comes as three files in a model folder (Immich's layout); asking for the image encoder brings all."""
    _, dest = mirror
    assert models.MODELS["clip-b32"].source().endswith("/ViT-B-32__openai/visual/model.onnx")
    assert download.get(["clip-b32"], str(dest), out=io.StringIO()) == []
    for i in ("clip-b32", "clip-b32-text", "clip-b32-tokenizer"):
        assert (dest / models.MODELS[i].file).is_file()
        assert models.ModelDir(str(dest)).path(i)
    assert sorted(os.listdir(dest / "ViT-B-32__openai")) == ["textual", "visual"]


def test_get_checks_and_skips(mirror, capsys):
    src, dest = mirror
    main(["models", "get", "yunet", "sface", "--dir", str(dest)])
    assert sorted(os.listdir(dest)) == sorted([models.MODELS["yunet"].file, models.MODELS["sface"].file])
    st = download.state(str(dest))
    assert st["yunet"] == st["sface"] == "ok" and st["codeformer"] == "missing"
    assert download.fetch("yunet", str(dest), out=io.StringIO()) is False          # already there

    (src / models.MODELS["codeformer"].file).write_bytes(b"tampered")
    out = io.StringIO()
    assert download.get(["codeformer", "general-x4v3"], str(dest), out=out) == ["codeformer"]
    assert "SHA-256" in out.getvalue()
    assert not os.path.exists(dest / models.MODELS["codeformer"].file)
    assert not any(f.endswith(".part") for f in os.listdir(dest))
    assert download.state(str(dest))["general-x4v3"] == "ok"

    (dest / models.MODELS["swinir-l"].file).write_bytes(b"wrong")
    assert download.state(str(dest))["swinir-l"] == "wrong"
    with pytest.raises(SystemExit):
        main(["models", "get", "nope", "--dir", str(dest)])


def test_recommended_without_a_terminal(mirror, monkeypatch):
    _, dest = mirror
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    main(["models", "get", "--dir", str(dest)])
    st = download.state(str(dest))
    assert {k for k, v in st.items() if v == "ok"} == {"general-x4v3", "codeformer", "yunet", "sface"}


def test_choose(mirror):
    _, dest = mirror
    out = io.StringIO()
    assert download.choose(str(dest), ask=lambda _: "", out=out) == ["general-x4v3", "codeformer", "yunet", "sface"]
    assert "(recommended)" in out.getvalue()
    assert download.choose(str(dest), ask=lambda _: "2 5", out=out) == ["swinir-l", "yunet"]
    assert download.choose(str(dest), ask=lambda _: "sface,1", out=out) == ["sface", "general-x4v3"]
    assert len(download.choose(str(dest), ask=lambda _: "all", out=out)) == len(models.MODELS)
    with pytest.raises(ValueError):
        download.choose(str(dest), ask=lambda _: "99", out=out)


def test_worker_without_models_says_how_to_get_them(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with pytest.raises(SystemExit) as err:
        main(["worker", "--models", str(tmp_path / "empty"), "--token-file", str(tmp_path / "token"), "--no-download"])
    assert "memento models get" in str(err.value)
