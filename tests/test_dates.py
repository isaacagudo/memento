"""Timeline dates: the modification-date fallback and copy-day detection (ADR 0010)."""

import os
from datetime import datetime

import pytest

from archivero import config
from archivero.db import open_db
from archivero.media_index import build_media_index
from archivero.scanner import scan

from memento import db as mdb
from memento.cli import main
from memento.engines import catalog

from conftest import CANON, SONY, blake, photo, put


def at(path, when):
    ts = datetime.strptime(when, "%Y-%m-%d %H:%M:%S").timestamp()
    os.utime(path, (ts, ts))


# ------------------------------------------------------------------ rules


def test_copy_days_judged_by_dated_copies():
    stats = {
        "2014-05-10": [310, 260, 250],   # big, but the dated copies match: an event
        "2015-02-01": [700, 500, 10],    # a copy: dated copies were taken on other days
        "2013-01-12": [250, 0, 0],       # nothing to judge it by, but very many copies: treated as a copy
        "2013-03-03": [30, 0, 0],        # nothing to judge it by, few copies: trusted
        "2016-07-07": [12, 2, 0],        # too little evidence to call it a copy
    }
    assert catalog.copy_days(stats) == {"2015-02-01", "2013-01-12"}


def test_mtime_stats_and_earliest_usable_date():
    copies = {
        "a": ["2014-05-10 10:00:00", "2015-02-01 09:00:00"],
        "b": ["2014-05-11 23:00:00"],     # one day after its content date still matches
        "c": ["2015-02-01 09:01:00", None],
    }
    stats = catalog.mtime_stats(copies, {"a": "2014-05-10 09:59:00", "b": "2014-05-10 18:00:00"})
    assert stats["2014-05-10"] == [1, 1, 1]
    assert stats["2014-05-11"] == [1, 1, 1]
    assert stats["2015-02-01"] == [2, 1, 0]
    assert catalog.mtime_date(copies["a"], set()) == "2014-05-10 10:00:00"
    assert catalog.mtime_date(copies["a"], {"2014-05-10"}) == "2015-02-01 09:00:00"
    assert catalog.mtime_date(copies["c"], {"2015-02-01"}) is None
    assert catalog.mtime_date(["1970-01-01 01:00:00"], set()) is None   # not plausible


# ------------------------------------------------------------------ end to end


@pytest.fixture(scope="module")
def dated_library(tmp_path_factory):
    base = tmp_path_factory.mktemp("mtime")
    tree = base / "nas"
    pics = {}

    def add(name, rel, when, **kw):
        data = pics.setdefault(name, photo(**kw))
        at(put(tree, rel, data), when)

    # A trip: dated photos saved the day they were taken, and one picture without EXIF saved that day too
    for i in range(3):
        add("trip%d" % i, "Trip/DSC%04d.JPG" % i, "2014-05-10 20:00:00",
            color=(10 + 40 * i, 90, 160), date="2014:05:10 1%d:00:00" % i, camera=CANON)
    add("trip_web", "Trip/web/small.jpg", "2014-05-10 21:00:00", color=(220, 220, 30))
    # A copy day: older dated photos copied on 2015-02-01, with an undated one in the same copy
    for i in range(3):
        add("old%d" % i, "Backup/Old/P%04d.JPG" % i, "2015-02-01 09:00:00",
            color=(160, 10 + 40 * i, 60), date="2011:09:1%d 12:00:00" % i, camera=SONY)
    add("copied", "Backup/Old/scan.jpg", "2015-02-01 09:00:00", color=(70, 200, 200))
    # An undated picture with two copies: the older modification date wins
    add("two", "OldCam/PICT0026.jpg", "2012-04-01 18:00:00", color=(250, 120, 0))
    add("two", "Backup copy/PICT0026.jpg", "2016-01-01 10:00:00")

    inv = str(base / "inventory.db")
    cfg = config.load()
    con = open_db(inv)
    scan(con, str(tree), cfg)
    build_media_index(con, cfg)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    db = str(base / "memento.db")
    main(["init", "--from", inv, "--db", db])
    con = mdb.connect(db)
    rows = {r["hash"]: dict(r) for r in con.execute("SELECT * FROM cat_assets")}
    inbox = {q: con.execute("SELECT COUNT(*) FROM cat_assets a WHERE %s" % cond).fetchone()[0]
             for q, cond in catalog.QUEUES.items()}
    con.close()
    return pics, rows, inbox, db


def test_undated_picture_on_an_event_day_gets_an_approximate_date(dated_library):
    pics, rows, _, _ = dated_library
    r = rows[blake(pics["trip_web"])]
    assert (r["date"], r["day"], r["date_source"]) == ("2014-05-10 21:00:00", "2014-05-10", "mtime")


def test_copy_days_are_never_used(dated_library):
    pics, rows, _, _ = dated_library
    r = rows[blake(pics["copied"])]
    assert r["date"] is None and r["date_source"] is None


def test_earliest_copy_wins_and_content_dates_are_untouched(dated_library):
    pics, rows, inbox, _ = dated_library
    assert rows[blake(pics["two"])]["date"] == "2012-04-01 18:00:00"
    assert rows[blake(pics["two"])]["copies"] == 2
    old = rows[blake(pics["old0"])]
    assert (old["date"], old["date_source"]) == ("2011-09-10 12:00:00", "exif_original")
    assert inbox["approx_date"] == 2 and inbox["no_date"] == 1


def test_catalogs_built_by_older_rules_are_rebuilt(dated_library, monkeypatch):
    db = dated_library[3]
    con = mdb.connect(db)
    try:
        assert not catalog.is_stale(con)
        monkeypatch.setattr(catalog, "CATALOG_RULES", catalog.CATALOG_RULES + "-next")
        assert catalog.is_stale(con)
    finally:
        con.close()
