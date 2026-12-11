"""Scene search (ADR 0024): what a sentence asks for, the index, the ranking, the API, the worker and the CLI."""

import datetime as dt
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import catalog, query, search
from memento.restore import engine, models
from memento.restore.worker import create_worker_app
from memento.vision import labels, siglip, wire

from conftest import blake, snapshot

np = pytest.importorskip("numpy")
TOKEN = "test-token"
WORKER_TOKEN = "worker-token-0123456789"
DIM = 8
TODAY = dt.date(2026, 12, 11)
WORDS = {"rojo": [2, -1, -1], "red": [2, -1, -1], "verde": [-1, 2, -1], "azul": [-1, -1, 2], "blue": [-1, -1, 2]}


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class FakeSiglip:
    """Stands in for SigLIP 2: a picture points along its colour, a sentence along the colour words it holds."""

    where = "fake"

    def __init__(self):
        self.texts, self.pictures, self.models = [], 0, set()

    def embed(self, blobs, model=None):
        self.models.add(model)
        out, errors = np.zeros((len(blobs), DIM), np.float32), []
        for i, data in enumerate(blobs):
            try:
                rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.float32).reshape(-1, 3).mean(0)
            except Exception as err:  # noqa: BLE001
                errors.append(str(err))
                continue
            out[i, :3] = _unit(rgb - rgb.mean())
            errors.append(None)
        self.pictures += len(blobs)
        return out, errors

    def embed_text(self, texts, model=None):
        self.models.add(model)
        self.texts += list(texts)
        out = []
        for t in texts:
            v = np.zeros(DIM, np.float32)
            for w in t.lower().split():
                if w in WORDS:
                    v[:3] += WORDS[w]
            v[5] = 12 if v.any() else 1     # a large share unrelated to colour: similarities as small as real ones
            out.append(_unit(v))
        return np.stack(out)

    def describe(self):
        return {"where": self.where, "provider": "cpu", "models": {}}


@pytest.fixture()
def indexed(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    runner = FakeSiglip()
    stats = search.index(con, runner, batch=3)
    return con, db, runner, stats, files


# ---- the sentence ----

@pytest.mark.parametrize("sentence,description,labels_", [
    ("niños en la playa al atardecer en verano de 2015", "niños en la playa al atardecer", ["Summer 2015"]),
    ("fotos de la nieve en 2009", "nieve", ["2009"]),
    ("Navidad 2010 en casa de los abuelos", "casa de los abuelos", ["Christmas 2010"]),
    ("cumpleaños con tarta entre 2010 y 2012", "cumpleaños con tarta", ["2010 to 2012"]),
    ("perro en el sofá", "perro en el sofá", []),
    ("vídeos de la playa", "playa", ["Videos"]),
    ("años 80 coches", "coches", ["The 1980s"]),
    ("en agosto", "", ["Aug, any year"]),
    ("beach at sunset in summer 2015", "beach at sunset", ["Summer 2015"]),
    ("hace 10 años en la montaña", "montaña", ["2016 (10 years ago)"]),
    ("semana santa 2012 procesión", "procesión", ["Easter week 2012"]),
    ("fin de semana en el campo", "campo", ["Weekends"]),
    ("el año pasado", "", ["2025 (last year)"]),
    ("2010-2012 boda", "boda", ["2010 to 2012"]),
    ("antes de 2005", "", ["Before 2005"]),
    ("desde 2015 conciertos", "conciertos", ["Since 2015"]),
    ("may 2014 wedding", "wedding", ["May 2014"]),
    ("la fiesta de los 90 en diciembre", "fiesta", ["The 1990s", "Dec, any year"]),
    ("un gato en los años 2010", "un gato", ["The 2010s"]),
    ("beach in the 1980s", "beach", ["The 1980s"]),
    ("3000 personas", "3000 personas", []),
])
def test_sentences(sentence, description, labels_):
    q = query.parse(sentence, today=TODAY)
    assert q.description == description
    assert [c.label for c in q.chips] == labels_


def test_chips_can_be_put_back_and_turn_into_sql():
    q = query.parse("niños en la playa en invierno de 2010", today=TODAY)
    assert [c.text for c in q.chips] == ["en invierno de 2010"]
    assert q.chips[0].ranges == [("2010-01-01", "2010-03-20"), ("2010-12-21", "2010-12-31")]
    back = query.parse("niños en la playa en invierno de 2010", today=TODAY, ignore=("c0",))
    assert back.chips == [] and back.description == "niños en la playa en invierno de 2010"
    cond, args = query.sql(query.parse("navidad", today=TODAY).chips)
    assert "substr(a.day, 6, 5) >= ?" in cond and args == ["12-20", "01-07"]
    cond, args = query.sql(query.parse("vídeos", today=TODAY).chips)
    assert cond == "a.kind = ?" and args == ["video"]
    assert query.sql([]) == ("1", [])
    assert query.easter(2024) == dt.date(2024, 3, 31) and query.easter(2025) == dt.date(2025, 4, 20)
    assert query.parse("x" * 500).sentence == "x" * 300


def test_tokens_and_chances():
    class Tok:
        def encode(self, s, add_special_tokens=False):
            class E:
                ids = [ord(ch) for ch in s]
            assert not add_special_tokens
            return E()

    ids = siglip.token_ids(np, Tok(), ["AbC", "x" * 100])
    assert ids.shape == (2, 64) and ids.dtype == np.int64
    assert list(ids[0, :4]) == [ord("a"), ord("b"), ord("c"), siglip.EOS] and not ids[0, 4:].any()
    assert ids[1, 62] == ord("x") and ids[1, 63] == siglip.EOS          # the end token stays when cut
    for p in (0.0003, 0.01, 0.5, 0.9):
        assert abs(float(siglip.probability(np, siglip.cosine_for(p))) - p) < 1e-6


# ---- index and search ----

def test_index_keeps_one_vector_per_asset_once(indexed, inventory):
    con, _, runner, stats, files = indexed
    photos = len(files) - 1                              # the icon is non-personal: left out by default
    assert stats["done"] == photos and stats["failed"] == 0 and runner.models == {search.MODEL}
    assert tuple(con.execute("SELECT COUNT(*), MIN(LENGTH(vec)) FROM main.vis_embeddings WHERE model = ?",
                             (search.MODEL,)).fetchone()) == (photos, DIM * 2)
    assert search.index(con, runner)["done"] == 0
    s = search.summary(con)
    assert s["indexed"] == photos and s["indexable"] == photos and s["model"] == siglip.MODEL


def test_search_ranks_by_the_picture_and_filters_by_the_words(indexed):
    con, _, runner, _, files = indexed
    searcher = search.Searcher(runner=runner)
    f = catalog.Filters()
    out = search.search(con, searcher, "algo rojo", f, today=TODAY)
    assert out["query"]["description"] == "algo rojo" and out["missing"] == 0
    assert out["items"][0]["hash"] == blake(files["dinner"]) and out["items"][0]["likely"]
    assert blake(files["old"]) not in [it["hash"] for it in out["items"]]          # green: under the floor
    assert out["likely"] == sum(it["likely"] for it in out["items"])

    # a date in the sentence narrows first; the same sentence is not read twice
    out = search.search(con, searcher, "algo rojo en 2019", f, today=TODAY)
    assert [c["label"] for c in out["query"]["chips"]] == ["2019"]
    assert [it["hash"] for it in out["items"]] == [blake(files["dinner"])]
    assert runner.texts == ["algo rojo"]

    # filters only: everything they let through, newest first, without the model
    out = search.search(con, searcher, "2007", f, today=TODAY)
    assert {it["hash"] for it in out["items"]} == {blake(files["old"]), blake(files["zipped"])}
    assert out["items"][0]["hash"] == blake(files["zipped"]) and runner.texts == ["algo rojo"]

    # the chip taken away: its words are read with the rest
    out = search.search(con, searcher, "algo rojo en 2019", f, ignore=("c0",), today=TODAY)
    assert out["query"]["chips"] == [] and runner.texts[-1] == "algo rojo en 2019"

    # by date: the same results, newest first
    rel = search.search(con, searcher, "azul", f, today=TODAY)
    by_date = search.search(con, searcher, "azul", f, order="date", today=TODAY)
    assert {i["hash"] for i in rel["items"]} == {i["hash"] for i in by_date["items"]}
    dates = [i["date"] for i in by_date["items"] if i["date"]]
    assert dates == sorted(dates, reverse=True)


def test_cutoffs_person_and_missing_vectors(indexed):
    con, _, runner, _, files = indexed
    searcher = search.Searcher(runner=runner)
    search.set_cutoffs(con, likely=0.5)
    out = search.search(con, searcher, "rojo", catalog.Filters(), today=TODAY)
    assert out["total"] > 0 and out["likely"] < out["total"]
    with pytest.raises(ValueError):
        search.set_cutoffs(con, floor=2)

    # a People group: only its photos
    dinner = blake(files["dinner"])
    con.execute("INSERT INTO main.faces(id, hash, job, x, y, w, h, points, embedding) "
                "VALUES (7, ?, 0, 0, 0, 1, 1, '[]', x'00')", (dinner,))
    con.execute("INSERT INTO main.ppl_faces(face, node, grp) VALUES (7, NULL, 3)")
    con.commit()
    out = search.search(con, searcher, "azul", catalog.Filters(), person=3, today=TODAY)
    assert out["total"] == 0
    out = search.search(con, searcher, "rojo", catalog.Filters(), person=3, today=TODAY)
    assert [i["hash"] for i in out["items"]] == [dinner]

    # assets without a vector are counted, not lost
    con.execute("DELETE FROM main.vis_embeddings WHERE hash = ? AND model = ?", (dinner, search.MODEL))
    con.commit()
    out = search.search(con, searcher, "rojo", catalog.Filters(), person=3, today=TODAY)
    assert out["total"] == 0 and out["missing"] == 1


def test_similar_pictures(indexed):
    con, _, runner, _, files = indexed
    searcher = search.Searcher(runner=runner)
    dinner = blake(files["dinner"])
    out = search.similar(con, searcher, dinner, catalog.Filters())
    hashes = [i["hash"] for i in out["items"]]
    assert dinner not in hashes and out["total"] == len(hashes)
    assert all(a["score"] >= b["score"] for a, b in zip(out["items"], out["items"][1:]))
    assert search.similar(con, searcher, blake(files["icon"]), catalog.Filters()) is None


def test_search_needs_a_way_to_read_sentences(indexed):
    con, _, _, _, _ = indexed
    searcher = search.Searcher()
    assert searcher.where() is None
    with pytest.raises(search.SearchUnavailable):
        search.search(con, searcher, "rojo", catalog.Filters())
    # filters only still work
    assert search.search(con, searcher, "2019", catalog.Filters())["total"] == 2


# ---- the API ----

def test_search_api(indexed):
    con, db, runner, _, files = indexed
    app = create_app(db, token=TOKEN, hosts=["testserver"], searcher=search.Searcher(runner=runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        s = c.get("/api/summary").json()["search"]
        assert s["indexed"] == len(files) - 1 and s["where"] == "the worker"
        r = c.get("/api/search", params={"q": "algo rojo en 2019"}).json()
        assert r["query"]["chips"][0]["label"] == "2019" and r["items"][0]["hash"] == blake(files["dinner"])
        assert "score" in r["items"][0] and r["items"][0]["kind"] == "image"
        r = c.get("/api/search", params={"q": "algo rojo en 2019", "ignore": "c0"}).json()
        assert r["query"]["chips"] == []
        assert c.get("/api/search", params={"q": " "}).status_code == 400
        assert c.get("/api/search", params={"q": "rojo", "order": "x"}).status_code == 422
        r = c.get("/api/assets/%s/similar" % blake(files["dinner"])).json()
        assert r["total"] >= 1
        assert c.get("/api/assets/%s/similar" % blake(files["icon"])).status_code == 404

    off = create_app(db, token=TOKEN, hosts=["testserver"], searcher=search.Searcher())
    with TestClient(off) as c:
        c.cookies.set("memento_token", TOKEN)
        assert c.get("/api/summary").json()["search"]["where"] is None
        r = c.get("/api/search", params={"q": "rojo"})
        assert r.status_code == 503 and "siglip2-b16" in r.json()["detail"]


# ---- the worker ----

def test_worker_embeds_for_search_or_for_clip(inventory):
    _, _, files = inventory
    fake = FakeSiglip()
    c = TestClient(create_worker_app(fake, WORKER_TOKEN))
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    r = c.post("/embed", params={"model": siglip.MODEL}, content=wire.pack_pictures([files["dinner"]]), headers=auth)
    assert r.status_code == 200 and r.json()["model"] == siglip.MODEL and fake.models == {siglip.MODEL}
    r = c.post("/embed-text", params={"model": siglip.MODEL}, json={"prompts": ["rojo"]}, headers=auth)
    assert r.json()["model"] == siglip.MODEL and wire.unpack_vectors(r.json()).shape == (1, DIM)
    r = c.post("/embed", content=wire.pack_pictures([files["dinner"]]), headers=auth)
    assert r.json()["model"] == labels.MODEL and None in fake.models        # CLIP: called as before
    assert c.post("/embed", params={"model": "other"}, content=wire.pack_pictures([b"x"]),
                  headers=auth).status_code == 400


def test_an_older_worker_is_refused():
    client = engine.WorkerClient("http://127.0.0.1:9", "t" * 20)
    with pytest.raises(engine.WorkerError, match="update memento on the worker"):
        client._check_model({"shape": [1, 8]}, siglip.MODEL)
    client._check_model({"shape": [1, 8]}, None)


# ---- the real code path: tiny ONNX models with SigLIP's inputs and outputs ----

def _tiny_siglip(folder):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    folder.mkdir(parents=True, exist_ok=True)
    w = numpy_helper.from_array(np.eye(3, DIM, dtype=np.float32), "w")
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["pixels"], ["m"], axes=[2, 3], keepdims=0),
         helper.make_node("ReduceMean", ["m"], ["mm"], axes=[1], keepdims=1),
         helper.make_node("Sub", ["m", "mm"], ["c"]),
         helper.make_node("MatMul", ["c", "w"], ["embedding"])], "visual",
        [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["N", 3, 224, 224])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", DIM])], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(folder / models.MODELS["siglip2-b16"].file))
    vocab = {"<pad>": 0, "<eos>": 1, "[UNK]": 2, "rojo": 3, "verde": 4, "azul": 5}
    table = np.zeros((6, DIM), np.float32)
    table[3, :3], table[4, :3], table[5, :3] = WORDS["rojo"], WORDS["verde"], WORDS["azul"]
    t = numpy_helper.from_array(table, "t")
    g = helper.make_graph(
        [helper.make_node("Gather", ["t", "ids"], ["e"]),
         helper.make_node("ReduceSum", ["e", "axis"], ["embedding"], keepdims=0)], "textual",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, ["N", 64])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", DIM])],
        [t, numpy_helper.from_array(np.array([1], np.int64), "axis")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(folder / models.MODELS["siglip2-b16-text"].file))
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(folder / models.MODELS["siglip2-b16-tokenizer"].file))
    checks = {models.MODELS[i].file: models.sha256_file(str(folder / models.MODELS[i].file))
              for i in ("siglip2-b16", "siglip2-b16-text", "siglip2-b16-tokenizer")}
    (folder / "local-checksums.json").write_text(json.dumps(checks))
    return folder


def test_siglip_on_onnx_runtime(tmp_path):
    folder = _tiny_siglip(tmp_path / "models")
    runner = engine.LocalRunner(engine.Restorer(models.ModelDir(str(folder)), engine.Backend("cpu")))
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (200, 30, 30)).save(buf, "WEBP")
    vecs, errors = runner.embed([buf.getvalue(), b"broken"], siglip.MODEL)
    assert vecs.shape == (2, DIM) and errors[0] is None and errors[1] and not vecs[1].any()
    t = runner.embed_text(["ROJO", "azul"], siglip.MODEL)
    assert float(t[0] @ vecs[0]) > 0.9 and float(t[1] @ vecs[0]) < 0
    with pytest.raises(ValueError):
        runner.embed([buf.getvalue()], "nope")


def test_search_command(inventory, tmp_path, capsys):
    folder = _tiny_siglip(tmp_path / "models")
    tree, inv, files = inventory
    before = snapshot(str(tree))
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    capsys.readouterr()
    main(["search", "--index", "--db", db, "--models", str(folder), "--batch", "4"])
    out = capsys.readouterr().out
    assert "Indexed now: %d (0 thumbnails unreadable)" % (len(files) - 1) in out
    main(["search", "rojo en 2019", "--db", db, "--models", str(folder), "--likely", "0.02"])
    out = capsys.readouterr().out
    assert "Filter: 2019 (from 'en 2019')" in out and "Described as: 'rojo'" in out
    assert "Results: 1, of which 1 likely" in out and "margin of 0.02" in out
    assert snapshot(str(tree)) == before


def test_search_command_without_models(inventory, tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    with pytest.raises(SystemExit, match="memento models get siglip2-b16"):
        main(["search", "--index", "--db", db, "--models", str(tmp_path / "empty")])
