"""memento.db and the read-only link to archivero's inventory (ADR 0002, ADR 0007).

memento keeps its own state in memento.db. archivero's inventory is attached as ``inv`` through a
read-only SQLite URI (``mode=ro``), so no statement can write to it. archivero's schema version is a
public contract: memento accepts only the versions it was written for.
"""

import os
import sqlite3
import time
from pathlib import Path

SCHEMA_VERSION = 1                 # memento.db
INVENTORY_SCHEMAS = (2,)           # archivero meta.schema_version values memento can read

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- Catalog cache (engines/catalog.py): derived from the inventory, rebuilt whenever it changes.
-- Nothing here is a decision; candidates, edits and batches get their own tables (M3).
CREATE TABLE IF NOT EXISTS cat_assets (
    hash        TEXT PRIMARY KEY,  -- archivero media.hash (BLAKE2b-160)
    kind        TEXT,              -- image | raw | video
    status      TEXT,              -- ok | partial | error (archivero)
    date        TEXT,              -- timeline date 'YYYY-MM-DD HH:MM:SS' (ADR 0008), NULL: no date
    day         TEXT,              -- 'YYYY-MM-DD' of date
    date_source TEXT,              -- exif_original | ... | quicktime | video_utc | filename
    suspicious  INTEGER DEFAULT 0, -- content date looks like a placeholder or is impossible
    width       INTEGER,
    height      INTEGER,
    duration    REAL,
    camera      TEXT,              -- make + model, normalized
    has_gps     INTEGER DEFAULT 0,
    nonpersonal INTEGER DEFAULT 0, -- archivero ADR 0006 flag: hidden by default
    copies      INTEGER,
    thumb       INTEGER DEFAULT 0, -- archivero has a thumbnail for it
    sort_path   TEXT               -- first copy's path: orders undated assets by folder
);
CREATE INDEX IF NOT EXISTS idx_cat_assets_day ON cat_assets(day, date);
CREATE INDEX IF NOT EXISTS idx_cat_assets_camera ON cat_assets(camera);

-- Sources: the machines or profiles the copies came from (archivero's zones and analysis).
CREATE TABLE IF NOT EXISTS cat_sources (
    id    INTEGER PRIMARY KEY,
    root  TEXT,
    label TEXT
);
CREATE TABLE IF NOT EXISTS cat_asset_sources (
    hash      TEXT NOT NULL,
    source_id INTEGER NOT NULL,
    PRIMARY KEY (hash, source_id)
);
CREATE INDEX IF NOT EXISTS idx_cat_asset_sources ON cat_asset_sources(source_id);
CREATE TABLE IF NOT EXISTS cat_instance_sources (
    path      TEXT PRIMARY KEY,    -- media_instances.path
    source_id INTEGER NOT NULL
);

-- Restorations (engines/restorations.py, ADR 0013): one row per requested run. The result is a new JPEG in
-- <memento.db>.restored/; the original is only read.
CREATE TABLE IF NOT EXISTS res_jobs (
    id       INTEGER PRIMARY KEY,
    hash     TEXT NOT NULL,        -- the asset restored
    model    TEXT,                 -- super-resolution model id, NULL: faces only
    scale    INTEGER NOT NULL,     -- final size against the original: 1, 2 or 4
    faces    INTEGER NOT NULL,     -- 1: faces restored too
    status   TEXT NOT NULL,        -- queued | running | done | failed
    error    TEXT,
    created  REAL NOT NULL,
    finished REAL,
    seconds  REAL,                 -- model time reported by the runner
    n_faces  INTEGER,
    width    INTEGER,
    height   INTEGER,
    file     TEXT,                 -- relative to <memento.db>.restored/
    runner   TEXT                  -- where it ran: "this computer" or the worker address
);
CREATE INDEX IF NOT EXISTS idx_res_jobs_hash ON res_jobs(hash);
"""


class InventoryError(Exception):
    """The inventory cannot be used: missing, not archivero's, or an unsupported schema."""


def file_uri(path, readonly=False, immutable=False):
    uri = Path(os.path.abspath(path)).as_uri()
    params = []
    if readonly:
        params.append("mode=ro")
    if immutable:
        params.append("immutable=1")
    return uri + ("?" + "&".join(params) if params else "")


def open_inventory(path):
    """A read-only connection to an archivero inventory."""
    if not os.path.isfile(path):
        raise InventoryError("No inventory at %s." % path)
    try:
        con = sqlite3.connect(file_uri(path, readonly=True), uri=True, check_same_thread=False)
        con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        # A WAL database in a folder we cannot write to (a read-only share): nobody can be writing it
        # either, so it is opened as immutable.
        con = sqlite3.connect(file_uri(path, readonly=True, immutable=True), uri=True, check_same_thread=False)
    return con


def check_inventory(path):
    """Validate an archivero inventory and return what memento needs to know about it."""
    try:
        con = open_inventory(path)
    except sqlite3.DatabaseError as err:
        raise InventoryError("%s is not a SQLite database (%s)." % (path, err))
    try:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
        except sqlite3.DatabaseError as err:
            raise InventoryError("%s is not a SQLite database (%s)." % (path, err))
        if "meta" not in tables or "files" not in tables:
            raise InventoryError("%s is not an archivero inventory." % path)
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        try:
            version = int(meta.get("schema_version") or 0)
        except ValueError:
            version = 0
        if version not in INVENTORY_SCHEMAS:
            supported = ", ".join(str(v) for v in INVENTORY_SCHEMAS)
            if version and version < min(INVENTORY_SCHEMAS):
                hint = ("Upgrade it with a newer archivero (any command upgrades it, e.g. "
                        "'archivero media --db %s')." % path)
            else:
                hint = "This version of memento needs an inventory with schema %s; update memento." % supported
            raise InventoryError("%s has archivero schema version %s; memento reads only %s. %s"
                                 % (path, version or "unknown", supported, hint))
        if "media" not in tables or "media_instances" not in tables:
            raise InventoryError("%s has no media index." % path)
        n_media = con.execute("SELECT COUNT(*) FROM media").fetchone()[0]
        return {"path": os.path.abspath(path), "schema": version, "root": meta.get("root"), "media": n_media}
    finally:
        con.close()


def thumbs_dir(inventory):
    """archivero's thumbnail cache: <inventory>.media/ (archivero ADR 0005)."""
    return os.path.abspath(inventory) + ".media"


def cache_dir(db_path):
    """memento's own cache (large previews): <memento.db>.cache/"""
    return os.path.abspath(db_path) + ".cache"


def restored_dir(db_path):
    """Restored copies (ADR 0013): <memento.db>.restored/. Not a cache: each file is the result of a run."""
    return os.path.abspath(db_path) + ".restored"


def get_meta(con, key, default=None):
    row = con.execute("SELECT value FROM main.meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con, key, value):
    con.execute("INSERT INTO main.meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))


def _open_main(db_path):
    con = sqlite3.connect(file_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    v = get_meta(con, "schema_version")
    if v is None:
        set_meta(con, "schema_version", SCHEMA_VERSION)
        set_meta(con, "created_at", time.time())
        con.commit()
    elif int(v) > SCHEMA_VERSION:
        con.close()
        raise InventoryError("%s was created by a newer memento (schema %s)." % (db_path, v))
    return con


def create(db_path, inventory):
    """Create memento.db (or relink it) to an inventory that check_inventory() accepted."""
    con = _open_main(db_path)
    set_meta(con, "inventory", os.path.abspath(inventory))
    con.commit()
    return con


def connect(db_path):
    """memento.db with the inventory attached read-only as 'inv'."""
    if not os.path.isfile(db_path):
        raise InventoryError("No memento database at %s. Run 'memento init' first." % db_path)
    con = _open_main(db_path)
    inventory = get_meta(con, "inventory")
    if not inventory:
        con.close()
        raise InventoryError("%s is not linked to an inventory. Run 'memento init --from …'." % db_path)
    check_inventory(inventory)
    attach(con, inventory)
    return con


def attach(con, inventory):
    try:
        con.execute("ATTACH DATABASE ? AS inv", (file_uri(inventory, readonly=True),))
        con.execute("SELECT 1 FROM inv.sqlite_master LIMIT 1").fetchone()
    except sqlite3.OperationalError:
        try:
            con.execute("DETACH DATABASE inv")
        except sqlite3.OperationalError:
            pass
        con.execute("ATTACH DATABASE ? AS inv", (file_uri(inventory, readonly=True, immutable=True),))
