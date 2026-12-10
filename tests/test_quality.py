"""Photos that need an improvement (ADR 0022): MUSIQ's patch input in numpy, the ratings, the queue, the marks,
the cut-off, the worker and the command line."""

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import catalog, quality
from memento.restore import models
from memento.restore.worker import create_worker_app
from memento.vision import musiq, wire

from conftest import blake

np = pytest.importorskip("numpy")
TOKEN = "test-token"
WORKER_TOKEN = "worker-token-0123456789"


class FakeMusiq:
    """Stands in for MUSIQ: the score is the preview's mean red level scaled to 0-100, so the red "dinner" photo
    scores high and the blue "beach" one low."""

    where = "fake"

    def __init__(self):
        self.sizes = []

    def quality(self, blobs):
        out, errors = [], []
        for data in blobs:
            try:
                with Image.open(io.BytesIO(data)) as im:
                    self.sizes.append(im.size)
                    out.append(float(np.asarray(im.convert("RGB"), np.float32)[..., 0].mean() / 2.55))
                    errors.append(None)
            except Exception as err:  # noqa: BLE001
                out.append(None)
                errors.append(str(err))
        return out, errors

    def describe(self):
        return {"where": self.where, "provider": "cpu", "models": {}}


@pytest.fixture()
def rated(inventory, tmp_path):
    _, inv, files = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    catalog.refresh(con, log=lambda *a: None)
    runner = FakeMusiq()
    stats = quality.analyze(con, runner, db, batch=3, jobs=2, log=lambda *a: None)
    return con, db, runner, stats, files


def test_bicubic_rows_sum_to_one_and_keep_size():
    m = musiq._bicubic_matrix(np, 50, 17)
    assert np.allclose(m.sum(1), 1.0)
    assert np.allclose(musiq._bicubic_matrix(np, 9, 9), np.eye(9))


def test_network_input_scales_patches_positions_and_mask():
    rgb = np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    x = musiq.network_input(np, rgb)
    # 224 and 384 on the longer side, padded to 7x7 and 12x12 patches, then the picture itself: 2 x 3 patches
    assert x.shape == (1, 49 + 144 + 6, 3 * 32 * 32 + 3) and x.dtype == np.float32
    mask, scale, pos = x[0, :, -1], x[0, :, -2], x[0, :, -3]
    # 224 px wide -> 149 px high: 5 x 7 real patches; 384 -> 256 high: 8 x 12
    assert mask[:49].sum() == 35 and mask[49:193].sum() == 96 and mask[193:].sum() == 6
    assert set(scale[193:]) == {2} and set(scale[:35]) == {0}
    # the picture at its own size: rows 0 and 5 of the 10 x 10 grid, columns 0, 3 and 6
    assert list(pos[193:]) == [0, 3, 6, 50, 53, 56]
    # pixel values in [-1, 1], the first native patch is the picture's top-left corner (no padding: 64 = 2 x 32)
    first = x[0, 193, :3072].reshape(3, 32, 32)
    assert np.allclose(first, (rgb[:32, :32].transpose(2, 0, 1) / 255.0 - 0.5) * 2, atol=1e-6)


def test_jpeg_quality_is_read_from_the_tables():
    for q in (30, 75, 95):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 80, 40)).save(buf, "JPEG", quality=q)
        assert abs(quality.jpeg_quality(Image.open(io.BytesIO(buf.getvalue()))) - q) <= 1
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    assert quality.jpeg_quality(Image.open(io.BytesIO(buf.getvalue()))) is None


def test_analyze_rates_each_photo_once(rated):
    con, db, runner, stats, files = rated
    photos = len(files) - 1                              # the icon is non-personal: left out by default
    assert stats["done"] == photos and stats["failed"] == 0
    assert all(max(s) <= quality.PREVIEW_PX for s in runner.sizes)
    row = con.execute("SELECT score, megapixels, jpeg_quality, brightness FROM main.vis_quality WHERE hash = ?",
                      (blake(files["dinner"]),)).fetchone()
    assert row[0] > 50 and row[1] > 0 and row[2] is not None and 0 < row[3] < 255
    again = quality.analyze(con, runner, db, log=lambda *a: None)
    assert again["done"] == 0
    more = quality.analyze(con, runner, db, everything=True, log=lambda *a: None)
    assert more["done"] == 1


def test_queue_cutoff_and_marks(rated):
    con, db, _, _, files = rated
    dinner, beach = blake(files["dinner"]), blake(files["beach"])
    low = {h for (h,) in con.execute("SELECT hash FROM main.vis_quality WHERE score < 50")} - {blake(files["icon"])}
    assert beach in low and dinner not in low
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        s = c.get("/api/summary").json()
        assert s["quality"]["cutoff"] == quality.DEFAULT_CUTOFF and s["inbox"]["needs_improvement"] == len(low)
        days = c.get("/api/days", params={"only": "needs_improvement"}).json()
        assert sum(d[1] for d in days["days"]) + days["undated"] == len(low)

        q = c.get("/api/assets/" + beach).json()["quality"]
        assert q["flagged"] and q["mark"] is None and q["reasons"] and q["score"] < 50
        assert c.get("/api/assets/" + dinner).json()["quality"]["flagged"] is False

        # the user's answer wins both ways and can be taken back
        r = c.put("/api/assets/%s/quality" % beach, json={"value": False}).json()["quality"]
        assert r["flagged"] is False and r["mark"] is False and not r["suggest_deblur"]
        r = c.put("/api/assets/%s/quality" % dinner, json={"value": True}).json()["quality"]
        assert r["flagged"] and r["mark"] is True
        assert c.get("/api/summary").json()["inbox"]["needs_improvement"] == len(low)
        c.put("/api/assets/%s/quality" % beach, json={"value": None})
        assert c.get("/api/summary").json()["inbox"]["needs_improvement"] == len(low) + 1
        assert c.put("/api/assets/%s/quality" % ("0" * 40), json={"value": True}).status_code == 404

        # a higher cut-off takes in more photos, without a restart
        quality.set_cutoff(con, 100)
        assert c.get("/api/summary").json()["inbox"]["needs_improvement"] == len(files) - 1
    with pytest.raises(ValueError):
        quality.set_cutoff(con, 150)


def test_reasons_from_the_measures():
    assert quality.reasons((0.3, 90, 120)) == ["small"]
    assert quality.reasons((4.0, 40, 30)) == ["compressed", "dark"]
    assert quality.reasons((4.0, 90, 120)) == ["blurred"]


def test_worker_rates_previews(inventory):
    _, _, files = inventory
    c = TestClient(create_worker_app(FakeMusiq(), WORKER_TOKEN))
    auth = {"Authorization": "Bearer " + WORKER_TOKEN}
    r = c.post("/quality", content=wire.pack_pictures([files["dinner"], b"garbage"]), headers=auth)
    assert r.status_code == 200
    out = r.json()
    assert out["scores"][0] > 50 and out["errors"][0] is None and out["scores"][1] is None and out["errors"][1]
    assert c.post("/quality", content=b"not a zip", headers=auth).status_code == 400


def test_cli_prints_numbers_and_keeps_the_cutoff(rated, capsys):
    con, db, _, _, files = rated
    main(["quality", "--db", db, "--counts-only", "--cutoff", "55"])
    out = capsys.readouterr().out
    assert "Needs improvement (under 55" in out and "burnt to white" in out and "rated" in out
    assert quality.cutoff(mdb.connect(db)) == 55
    for name in files:
        assert name not in out


def test_musiq_is_a_known_model():
    m = models.MODELS[models.MUSIQ_MODEL]
    assert m.kind == "quality" and m.licence == "Apache-2.0" and not m.accelerate


def test_burnt_highlights_are_measured_and_fill_the_queue(rated):
    con, db, runner, _, files = rated
    dinner = blake(files["dinner"])
    burnt = [b for (b,) in con.execute("SELECT burnt FROM main.vis_quality WHERE score IS NOT NULL")]
    assert burnt and all(b is not None and 0 <= b <= 1 for b in burnt)
    # a photo rated before the measure existed is measured again, not rated again
    con.execute("UPDATE main.vis_quality SET burnt = NULL")
    con.commit()
    calls = len(runner.sizes)
    again = quality.analyze(con, runner, db, log=lambda *a: None)
    assert again["done"] == len(burnt) and len(runner.sizes) == calls
    assert con.execute("SELECT COUNT(*) FROM main.vis_quality WHERE burnt IS NULL AND score IS NOT NULL"
                       ).fetchone()[0] == 0
    # a fifth of the picture burnt: in the queue even with a good score, with its reason; a "no" mark still wins
    con.execute("UPDATE main.vis_quality SET burnt = 0.3 WHERE hash = ?", (dinner,))
    con.commit()
    q = quality.asset_info(con, dinner)
    assert q["score"] >= quality.cutoff(con) and q["flagged"] and "burnt" in q["reasons"]
    assert con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE a.hash = ? AND %s" % quality.queue_sql(),
                       (dinner,)).fetchone()[0] == 1
    quality.mark(con, dinner, False)
    assert not quality.asset_info(con, dinner)["flagged"]


def test_prepare_measures_a_white_sky(tmp_path):
    from PIL import Image as Img
    im = Img.new("RGB", (200, 100), (40, 90, 30))
    im.paste((255, 255, 255), (0, 0, 200, 30))
    assert abs(sum(quality._min_channel(im).histogram()[250:]) / 20000 - 0.3) < 1e-9
    assert quality.reasons((4.0, 90, 120, 0.3)) == ["burnt"]
