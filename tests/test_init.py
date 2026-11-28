"""memento init: the inventory link, the schema contract (ADR 0002) and read-only access (ADR 0007)."""

import hashlib
import os
import shutil
import sqlite3

import pytest

from memento import db as mdb
from memento.cli import main
from memento.engines import catalog

from conftest import blake, snapshot


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def copy_inventory(inv, dest):
    shutil.copy(inv, dest)
    shutil.copytree(inv + ".media", dest + ".media")
    return dest


def test_init_links_and_builds_the_catalog(inventory, tmp_path):
    tree, inv, files = inventory
    before_tree, before_inv = snapshot(str(tree)), sha(inv)
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])

    # Read-only: neither the backups nor the inventory changed
    assert snapshot(str(tree)) == before_tree
    assert sha(inv) == before_inv

    con = mdb.connect(db)
    assert mdb.get_meta(con, "inventory") == os.path.abspath(inv)
    assert not catalog.is_stale(con)
    rows = {r["hash"]: dict(r) for r in con.execute("SELECT * FROM cat_assets")}
    beach = rows[blake(files["beach"])]
    assert (beach["date"], beach["date_source"]) == ("2019-08-12 10:10:10", "exif_original")
    assert beach["camera"] == "Canon EOS 5D" and beach["has_gps"] == 1 and beach["copies"] == 3
    named = rows[blake(files["named"])]
    assert (named["date"], named["date_source"]) == ("2005-07-04 00:00:00", "filename")
    assert rows[blake(files["nodate"])]["date"] is None
    assert rows[blake(files["placeholder"])]["suspicious"] == 1
    assert rows[blake(files["icon"])]["nonpersonal"] == 1
    assert rows[blake(files["old"])]["camera"] == "SONY DSC-P72"
    zipped = rows[blake(files["zipped"])]
    assert zipped["date"] == "2007-06-15 09:00:00" and zipped["copies"] == 1

    # The XP drive is recognized as a source, for its picture only
    sources = con.execute("SELECT id, root, label FROM cat_sources").fetchall()
    assert len(sources) == 1 and sources[0]["root"].endswith("Old PC")
    assert "Windows" in sources[0]["label"]
    linked = {r[0] for r in con.execute("SELECT hash FROM cat_asset_sources")}
    assert linked == {blake(files["old"])}
    con.close()


def test_inventory_is_attached_read_only(inventory, tmp_path):
    _, inv, _ = inventory
    db = str(tmp_path / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute("UPDATE inv.media SET nonpersonal = 0")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute("CREATE TABLE inv.x (a)")
    con.close()


@pytest.mark.parametrize("version", ["1", "3", "garbage"])
def test_refuses_other_schema_versions(inventory, tmp_path, version):
    _, inv, _ = inventory
    other = copy_inventory(inv, str(tmp_path / "other.db"))
    c = sqlite3.connect(other)
    c.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (version,))
    c.commit()
    c.close()
    with pytest.raises(mdb.InventoryError, match="schema version"):
        mdb.check_inventory(other)
    with pytest.raises(SystemExit, match="memento reads only 2"):
        main(["init", "--from", other, "--db", str(tmp_path / "memento.db")])
    assert not os.path.exists(str(tmp_path / "memento.db"))


def test_serve_refuses_an_inventory_that_changed_schema(inventory, tmp_path):
    _, inv, _ = inventory
    other = copy_inventory(inv, str(tmp_path / "other.db"))
    db = str(tmp_path / "memento.db")
    main(["init", "--from", other, "--db", db])
    c = sqlite3.connect(other)
    c.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
    c.commit()
    c.close()
    with pytest.raises(mdb.InventoryError, match="schema version 3"):
        mdb.connect(db)


def test_refuses_what_is_not_an_inventory(tmp_path):
    with pytest.raises(mdb.InventoryError, match="No inventory"):
        mdb.check_inventory(str(tmp_path / "missing.db"))
    plain = str(tmp_path / "plain.db")
    sqlite3.connect(plain).execute("CREATE TABLE t (a)")
    with pytest.raises(mdb.InventoryError, match="not an archivero inventory"):
        mdb.check_inventory(plain)
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not sqlite at all" * 100)
    with pytest.raises(mdb.InventoryError, match="not a SQLite database"):
        mdb.check_inventory(str(junk))


def test_never_writes_inside_the_backups(inventory):
    tree, inv, _ = inventory
    with pytest.raises(SystemExit, match="never writes to the backups"):
        main(["init", "--from", inv, "--db", os.path.join(str(tree), "memento.db")])
    assert not os.path.exists(os.path.join(str(tree), "memento.db"))


def test_catalog_refreshes_when_the_inventory_changes(inventory, tmp_path):
    _, inv, files = inventory
    other = copy_inventory(inv, str(tmp_path / "other.db"))
    db = str(tmp_path / "memento.db")
    main(["init", "--from", other, "--db", db])
    con = mdb.connect(db)
    assert catalog.refresh(con) is None  # nothing changed
    c = sqlite3.connect(other)
    c.execute("UPDATE media SET nonpersonal = 1, nonpersonal_why = 'tiny' WHERE hash = ?", (blake(files["nodate"]),))
    c.commit()
    c.close()
    assert catalog.is_stale(con)
    assert catalog.refresh(con) == len(files)
    assert con.execute("SELECT nonpersonal FROM cat_assets WHERE hash = ?",
                       (blake(files["nodate"]),)).fetchone()[0] == 1
    con.close()


def test_init_from_a_folder(tmp_path):
    from conftest import photo, put
    pics = tmp_path / "Pictures"
    put(pics, "2010/IMG_0001.jpg", photo(date="2010:05:01 12:00:00", camera=("Canon", "Canon EOS 5D")))
    before = snapshot(str(pics))
    work = tmp_path / "work"
    work.mkdir()
    db = str(work / "memento.db")
    with pytest.raises(SystemExit, match="never writes to the backups"):
        main(["init", "--folder", str(pics), "--db", str(pics / "memento.db")])
    main(["init", "--folder", str(pics), "--db", db])
    assert snapshot(str(pics)) == before
    assert os.path.isfile(str(work / "inventory.db"))
    con = mdb.connect(db)
    assert con.execute("SELECT date FROM cat_assets").fetchall()[0][0] == "2010-05-01 12:00:00"
    con.close()
