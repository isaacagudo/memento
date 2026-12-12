"""The pass over each video and scene search in videos (ADR 0026), on small synthetic videos made with ffmpeg."""

import os
import shutil
import subprocess
import zipfile

import pytest
from fastapi.testclient import TestClient

from archivero import config
from archivero.archives import list_containers
from archivero.db import open_db
from archivero.media_index import build_media_index
from archivero.scanner import scan as archivero_scan

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines import search, videos

from conftest import snapshot
from test_search import FakeSiglip

np = pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
TOKEN = "test-token"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def make_videos(folder):
    """{name: path}: a phone-like H.264 clip that turns from red to blue halfway, an old-camera MJPEG clip, a clip
    stored sideways with a rotation flag, and one only inside a zip."""
    os.makedirs(folder, exist_ok=True)
    p = {k: os.path.join(folder, n) for k, n in (("scenes", "VID_0001.mp4"), ("mjpeg", "MOV00001.AVI"),
                                                  ("sideways", "VID_0002.mp4"), ("zipped", "VID_0003.mp4"))}
    ffmpeg("-f", "lavfi", "-i", "color=c=0xc81e1e:s=320x240:r=25:d=4", "-f", "lavfi",
           "-i", "color=c=0x1e1ec8:s=320x240:r=25:d=4", "-filter_complex", "[0][1]concat=n=2:v=1[v]", "-map", "[v]",
           "-c:v", "libx264", "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
           p["scenes"])
    ffmpeg("-f", "lavfi", "-i", "color=c=0x1ec81e:s=640x480:r=15:d=3", "-c:v", "mjpeg", "-q:v", "5", p["mjpeg"])
    tmp = os.path.join(folder, "_flat.mp4")
    ffmpeg("-f", "lavfi", "-i", "color=c=0xc8c81e:s=320x180:r=25:d=3", "-c:v", "libx264", "-g", "25",
           "-pix_fmt", "yuv420p", tmp)
    ffmpeg("-display_rotation", "90", "-i", tmp, "-c", "copy", p["sideways"])
    os.remove(tmp)
    ffmpeg("-f", "lavfi", "-i", "color=c=0x808080:s=160x120:r=10:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           p["zipped"])
    return p


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    base = tmp_path_factory.mktemp("vids")
    tree = base / "nas"
    p = make_videos(str(tree / "Videos"))
    with zipfile.ZipFile(str(tree / "old.zip"), "w") as z:
        z.write(p["zipped"], "Videos/VID_0003.mp4")
    os.remove(p["zipped"])
    inv = str(base / "inventory.db")
    cfg = config.load()
    con = open_db(inv)
    archivero_scan(con, str(tree), cfg)
    list_containers(con, cfg)
    build_media_index(con, cfg, archives=True)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    return tree, inv, p


@pytest.fixture()
def scanned(library, tmp_path):
    tree, inv, p = library
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    before = snapshot(str(tree))
    stats = videos.scan(con, jobs=2, log=lambda *_: None)
    assert snapshot(str(tree)) == before          # the videos were only read
    return con, db, stats, p


def hash_of(con, name):
    return con.execute("SELECT hash FROM inv.media_instances WHERE path LIKE ? OR inner_path LIKE ?",
                       ("%" + name, "%" + name)).fetchone()[0]


def test_plans_and_strips(scanned):
    con, db, stats, p = scanned
    assert stats["done"] == 3 and stats["failed"] == 1
    rows = {h: (plan, why, n, err) for h, plan, why, n, err in con.execute(
        "SELECT hash, plan, why, frames, error FROM main.vid_scans")}
    scenes, mjpeg, side, zipped = (hash_of(con, n) for n in ("VID_0001.mp4", "MOV00001.AVI", "VID_0002.mp4",
                                                             "VID_0003.mp4"))
    assert rows[scenes][:2] == ("keyframes", "keyframes") and 7 <= rows[scenes][2] <= 9
    assert rows[mjpeg][:2] == ("1fps", "all-intra") and rows[mjpeg][2] == 3
    assert "only inside an archive" in rows[zipped][3]
    times = [t for t, in con.execute("SELECT t FROM main.vid_frames WHERE hash = ? ORDER BY idx", (scenes,))]
    assert times == sorted(times) and times[0] == 0 and 6.5 <= times[-1] <= 7.5
    from PIL import Image
    with Image.open(videos.frame_path(db, side, 0)) as im:
        assert im.size[1] > im.size[0] and max(im.size) <= videos.STRIP_PX     # upright: the flag applied
    with Image.open(videos.frame_path(db, scenes, len(times) - 1)) as im:
        r, g, b = im.convert("RGB").getpixel((10, 10))
        assert b > 150 and r < 80                                              # the last frames are blue
    # running again reads nothing; a new pass version reads everything again
    assert videos.scan(con, log=lambda *_: None)["done"] == 0
    assert videos.scan(con, retry=True, log=lambda *_: None)["failed"] == 1
    s = videos.summary(con)
    assert s["scanned"] == 3 and s["failed"] == 1 and s["plans"] == {"keyframes": 2, "all-intra": 1}


def test_search_finds_the_moment(scanned):
    con, db, _, p = scanned
    runner = FakeSiglip()
    search.index(con, runner)
    fstats = search.index_frames(con, runner, batch=4)
    n = con.execute("SELECT COUNT(*) FROM main.vid_frames").fetchone()[0]
    assert fstats["done"] == n and fstats["failed"] == 0
    assert search.index_frames(con, runner)["done"] == 0                      # resumable
    searcher = search.Searcher(runner=runner)
    from memento.engines import catalog
    scenes = hash_of(con, "VID_0001.mp4")
    out = search.search(con, searcher, "azul", catalog.Filters())
    top = out["items"][0]
    assert top["hash"] == scenes and top["kind"] == "video"
    assert 4.0 <= top["at"] <= 7.5 and top["frame"] >= 4
    assert top["moments"][0]["start"] >= 3.5 and top["moments"][0]["end"] >= 6.5
    red = search.search(con, searcher, "rojo", catalog.Filters())["items"][0]
    assert red["hash"] == scenes and red["moments"][0]["start"] == 0 and red["moments"][0]["end"] <= 4.5
    # similar from a moment: the blue half finds nothing red, the video itself is left out
    like = search.similar(con, searcher, scenes, catalog.Filters(), t=6)
    assert scenes not in [it["hash"] for it in like["items"]]
    s = search.summary(con)
    assert s["frames"] == n and s["frames_total"] == n and s["videos"]["scanned"] == 3


def test_api_strip_and_search(scanned):
    con, db, _, p = scanned
    runner = FakeSiglip()
    search.index(con, runner)
    search.index_frames(con, runner)
    c = TestClient(create_app(db, token=TOKEN, hosts=["testserver"], searcher=search.Searcher(runner=runner)))
    c.get("/?token=" + TOKEN)
    scenes = hash_of(con, "VID_0001.mp4")
    r = c.get("/api/assets/%s/frames" % scenes).json()
    assert r["plan"] == "keyframes" and r["frames"][0] == {"idx": 0, "t": 0.0}
    img = c.get("/api/assets/%s/frames/1" % scenes)
    assert img.status_code == 200 and img.headers["content-type"] == "image/webp"
    assert c.get("/api/assets/%s/frames/999" % scenes).status_code == 404
    assert c.get("/api/assets/%s/frames" % ("0" * 40)).status_code == 404
    found = c.get("/api/search", params={"q": "vídeos azul"}).json()
    assert found["query"]["chips"][0]["label"] == "Videos" and found["items"][0]["moments"]
    assert c.get("/api/assets/%s/similar" % scenes, params={"t": 1}).status_code == 200
    assert c.get("/api/summary").json()["search"]["videos"]["scanned"] == 3


def test_cli_numbers_only(scanned, capsys):
    con, db, _, p = scanned
    capsys.readouterr()
    main(["videos", "--db", db])
    out = capsys.readouterr().out
    assert "3 of 4 have a strip" in out and "keyframes 2" in out and "VID_" not in out and "nas" not in out
