"""Rotations (ADR 0014) and the mark of restored pictures: stored in memento.db, drawn everywhere, files untouched."""

import io
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento import db as mdb
from memento.api.app import create_app
from memento.cli import main
from memento.engines.restorations import Restorations

from conftest import blake, snapshot
from test_restore import TOKEN, FakeRunner, _wait


@pytest.fixture()
def client(inventory, tmp_path):
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    runner = FakeRunner()
    app = create_app(db, token=TOKEN, hosts=["testserver"], restorations=Restorations(db, runner))
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c, runner, db


def _image(resp):
    assert resp.status_code == 200, resp.text
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def _is_blue(px):
    return px[2] > 150 and px[1] < 60      # the (10, 10, 200) block, not the background


def _item(c, h, day):
    items = c.get("/api/assets", params={"from": day, "to": day}).json()["items"]
    return next(i for i in items if i["hash"] == h)


def test_rotation_is_stored_and_drawn(inventory, client):
    tree, _, files = inventory
    c, _, _ = client
    before = snapshot(str(tree))
    h = blake(files["beach"])                     # 800 x 600, a blue block around (300, 225)
    assert c.get("/api/assets/%s" % h).json()["rotation"] == 0
    assert _image(c.get("/api/assets/%s/preview" % h)).size == (800, 600)

    assert c.put("/api/assets/%s/rotation" % h, json={"turns": 1}).json() == {"rotation": 1}
    assert c.get("/api/assets/%s" % h).json()["rotation"] == 1
    assert _item(c, h, "2019-08-12")["rotation"] == 1

    p = _image(c.get("/api/assets/%s/preview" % h))
    assert p.size == (600, 800)
    assert _is_blue(p.getpixel((599 - 225, 300))) and not _is_blue(p.getpixel((225, 300)))   # clockwise
    assert c.get("/api/assets/%s/preview" % h).headers["cache-control"] == "private, no-cache"
    named = c.get("/api/assets/%s/preview?r=1" % h)
    assert _image(named).size == (600, 800) and "max-age" in named.headers["cache-control"]
    assert _image(c.get("/api/assets/%s/preview?r=0" % h)).size == (800, 600)
    assert _image(c.get("/api/assets/%s/thumb" % h)).size == (240, 320)
    assert _image(c.get("/api/assets/%s/thumb?r=2" % h)).size == (320, 240)
    assert c.get("/api/assets/%s/thumb?r=5" % h).status_code == 400

    assert c.put("/api/assets/%s/rotation" % h, json={"turns": -1}).json() == {"rotation": 3}
    assert c.put("/api/assets/%s/rotation" % h, json={"turns": 4}).json() == {"rotation": 0}
    assert _item(c, h, "2019-08-12")["rotation"] == 0
    assert _image(c.get("/api/assets/%s/preview" % h)).size == (800, 600)

    assert c.put("/api/assets/%s/rotation" % ("0" * 40), json={"turns": 1}).status_code == 404
    assert c.put("/api/assets/not-a-hash/rotation", json={"turns": 1}).status_code == 400
    assert snapshot(str(tree)) == before          # only memento.db and its cache changed


def test_restoration_uses_the_rotation_and_marks_the_picture(inventory, client):
    tree, _, files = inventory
    c, _, _ = client
    before = snapshot(str(tree))
    h = blake(files["dinner"])
    assert _item(c, h, "2019-08-12")["restored"] == 0
    c.put("/api/assets/%s/rotation" % h, json={"turns": 1})
    c.post("/api/assets/%s/restorations" % h, json={"model": "general-x4v3", "scale": 2})
    job = _wait(c, h)[0]
    assert job["status"] == "done" and job["rotation"] == 1
    assert (job["width"], job["height"]) == (1200, 1600)
    plain = c.get("/api/restorations/%d/image" % job["id"])
    assert _image(plain).size == (1200, 1600) and plain.headers["cache-control"] == "private, no-cache"
    # ids start again in every memento.db: only the URL keyed by the run's creation time may be cached
    keyed = c.get("/api/restorations/%d/image?v=%d" % (job["id"], job["created"] * 1000))
    assert _image(keyed).size == (1200, 1600) and "max-age" in keyed.headers["cache-control"]

    # the run keeps the rotation it was made with, whatever the photo's rotation becomes
    c.put("/api/assets/%s/rotation" % h, json={"turns": 0})
    assert c.get("/api/assets/%s/restorations" % h).json()["items"][0]["rotation"] == 1

    assert _item(c, h, "2019-08-12")["restored"] == 1
    assert c.get("/api/summary").json()["inbox"]["restored"] == 1
    only = c.get("/api/assets", params={"from": "2019-08-12", "to": "2019-08-12", "only": "restored"}).json()
    assert [i["hash"] for i in only["items"]] == [h]
    c.delete("/api/restorations/%d" % job["id"])
    assert _item(c, h, "2019-08-12")["restored"] == 0
    assert snapshot(str(tree)) == before


def test_older_database_gets_the_new_column(inventory, tmp_path):
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    raw = sqlite3.connect(db)
    raw.execute("ALTER TABLE res_jobs DROP COLUMN rotation")
    raw.execute("DROP TABLE rotations")
    raw.execute("INSERT INTO res_jobs(hash, scale, faces, status, created) VALUES ('ab', 2, 0, 'done', ?)",
                (time.time(),))
    raw.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    raw.commit()
    raw.close()
    con = mdb.connect(db)
    assert con.execute("SELECT rotation FROM res_jobs").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM rotations").fetchone()[0] == 0
    assert mdb.get_meta(con, "schema_version") == str(mdb.SCHEMA_VERSION)
    con.close()
