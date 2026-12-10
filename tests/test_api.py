"""The local API: token, timeline queries, viewer, thumbnails, previews and originals."""

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from memento.api.app import create_app
from memento.cli import main

from conftest import blake, snapshot

TOKEN = "test-token"


@pytest.fixture(scope="module")
def client(inventory, tmp_path_factory):
    _, inv, _ = inventory
    db = str(tmp_path_factory.mktemp("memento") / "memento.db")
    main(["init", "--from", inv, "--db", db])
    app = create_app(db, token=TOKEN, hosts=["testserver"])
    with TestClient(app) as c:
        c.cookies.set("memento_token", TOKEN)
        yield c


def test_token_is_required(inventory, tmp_path):
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    c = TestClient(create_app(db, token=TOKEN, hosts=["testserver"]))
    assert c.get("/api/summary").status_code == 401
    c.cookies.set("memento_token", "wrong")
    assert c.get("/api/summary").status_code == 401
    c.cookies.clear()
    r = c.get("/?token=" + TOKEN, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert "HttpOnly" in r.headers["set-cookie"]
    c.cookies.set("memento_token", TOKEN)
    assert c.get("/api/summary").status_code == 200
    # Only local host names are served (DNS rebinding)
    assert c.get("/api/summary", headers={"host": "evil.example"}).status_code == 400


def test_summary_and_inbox(client, inventory):
    s = client.get("/api/summary").json()
    _, _, files = inventory
    assert s["total"] == len(files) - 1            # the icon is hidden
    assert s["hidden_nonpersonal"] == 1
    assert s["inbox"] == {"no_date": 1, "filename_date": 1, "approx_date": 0, "suspicious_date": 1,
                          "no_location": len(files) - 2, "unreadable": 0, "near_duplicates": 0, "restored": 0,
                          "needs_improvement": 0, "turned_by_faces": 0, "check_rotation": 0}
    assert s["vision"] == {"analyzed": 0, "failed": 0, "model": None, "threshold": 0.8}
    assert s["quality"] == {"rated": 0, "failed": 0, "cutoff": 50.0}
    assert {c["name"]: c["count"] for c in s["cameras"]} == {"SONY DSC-P72": 3, "Canon EOS 5D": 2, None: 2}
    assert len(s["sources"]) == 1 and s["sources"][0]["count"] == 1
    shown = client.get("/api/summary", params={"nonpersonal": True}).json()
    assert shown["total"] == len(files)


def test_days_and_assets(client, inventory):
    _, _, files = inventory
    d = client.get("/api/days").json()
    assert d["undated"] == 1
    assert [x[0] for x in d["days"]] == ["2000-01-01", "2005-07-04", "2007-06-14", "2007-06-15", "2019-08-12"]
    assert dict((x[0], x[2]) for x in d["days"])["2000-01-01"] == 1  # suspicious
    items = client.get("/api/assets", params={"from": "2019-08-01", "to": "2019-08-31"}).json()["items"]
    assert [i["hash"] for i in items] == [blake(files["beach"]), blake(files["dinner"])]
    und = client.get("/api/assets", params={"undated": True}).json()["items"]
    assert [i["hash"] for i in und] == [blake(files["nodate"])]
    # Filters
    vids = client.get("/api/days", params={"kind": "video"}).json()
    assert vids == {"days": [], "undated": 0}
    canon = client.get("/api/days", params={"camera": "Canon EOS 5D"}).json()
    assert [x[0] for x in canon["days"]] == ["2019-08-12"]
    nocam = client.get("/api/days", params={"camera": "-"}).json()
    assert [x[0] for x in nocam["days"]] == ["2005-07-04"] and nocam["undated"] == 1
    src = client.get("/api/summary").json()["sources"][0]["id"]
    assert [x[0] for x in client.get("/api/days", params={"source": src}).json()["days"]] == ["2007-06-14"]
    nogps = client.get("/api/days", params={"only": "no_location"}).json()
    assert "2019-08-12" in [x[0] for x in nogps["days"]]  # the dinner photo
    assert client.get("/api/days", params={"only": "nope"}).status_code == 400
    assert client.get("/api/assets").status_code == 400
    # Non-personal assets appear only when asked
    shown = client.get("/api/days", params={"nonpersonal": True}).json()
    assert shown["undated"] == 2


def test_asset_detail_and_neighbours(client, inventory):
    tree, _, files = inventory
    h = blake(files["beach"])
    a = client.get("/api/assets/" + h).json()
    assert a["date"] == "2019-08-12 10:10:10" and a["camera"] == "Canon EOS 5D" and a["has_gps"]
    assert a["media"]["gps_lat"] == pytest.approx(36.72)
    origins = sorted((i["origin"], os.path.relpath(i["path"], str(tree))) for i in a["instances"])
    assert origins == [("file", os.path.join("Photos backup", "IMG_0001.jpg")),
                       ("file", os.path.join("Photos", "2019", "IMG_0001.jpg")),
                       ("member", os.path.join("Backups", "old.zip") + "/Pictures/IMG_0001.jpg")]
    assert all(i["online"] for i in a["instances"])
    # Timeline order: ... 2019-08-12 10:10 (beach), 21:30 (dinner), then the undated one
    assert a["next"] == blake(files["dinner"])
    dinner = client.get("/api/assets/" + blake(files["dinner"])).json()
    assert dinner["prev"] == h and dinner["next"] == blake(files["nodate"])
    nodate = client.get("/api/assets/" + blake(files["nodate"])).json()
    assert nodate["prev"] == blake(files["dinner"]) and nodate["next"] is None
    first = client.get("/api/assets/" + blake(files["placeholder"])).json()
    assert first["prev"] is None and first["suspicious"]
    old = client.get("/api/assets/" + blake(files["old"])).json()
    assert "Windows" in old["instances"][0]["source"]["label"]
    named = client.get("/api/assets/" + blake(files["named"])).json()
    assert named["instances"][0]["filename_date"] == "2005-07-04 00:00:00"
    assert client.get("/api/assets/" + "0" * 40).status_code == 404
    assert client.get("/api/assets/not-a-hash").status_code == 400


def test_thumb_preview_and_original(client, inventory):
    tree, _, files = inventory
    before = snapshot(str(tree))
    h = blake(files["beach"])
    t = client.get("/api/assets/%s/thumb" % h)
    assert t.status_code == 200 and t.headers["content-type"] == "image/webp"
    assert max(Image.open(io.BytesIO(t.content)).size) == 320

    p = client.get("/api/assets/%s/preview" % h)
    assert p.status_code == 200 and p.headers["content-type"] == "image/webp"
    assert Image.open(io.BytesIO(p.content)).size == (800, 600)
    # A picture found only inside a zip is streamed out of it in memory
    z = client.get("/api/assets/%s/preview" % blake(files["zipped"]))
    assert z.status_code == 200 and Image.open(io.BytesIO(z.content)).size == (800, 600)

    o = client.get("/api/assets/%s/original" % h, headers={"range": "bytes=0-99"})
    assert o.status_code == 206 and len(o.content) == 100 and o.content == files["beach"][:100]
    assert client.get("/api/assets/%s/original" % blake(files["zipped"])).status_code == 404

    tags = client.get("/api/assets/%s/tags" % h).json()
    if tags["available"]:
        assert any("Canon" in str(v) for g in tags["groups"].values() for v in g.values())
    else:
        assert "ExifTool" in tags["reason"] or "pyexiftool" in tags["reason"]
    assert snapshot(str(tree)) == before  # nothing was written to the backups


def test_interface_or_build_hint(client):
    r = client.get("/")
    assert r.status_code == 200 and "memento" in r.text
