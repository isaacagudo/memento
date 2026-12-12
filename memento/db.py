"""memento.db and the read-only link to archivero's inventory (ADR 0002, ADR 0007).

memento keeps its own state in memento.db. archivero's inventory is attached as ``inv`` through a
read-only SQLite URI (``mode=ro``), so no statement can write to it. archivero's schema version is a
public contract: memento accepts only the versions it was written for.
"""

import os
import sqlite3
import time
from pathlib import Path

SCHEMA_VERSION = 14                # memento.db (2: near duplicates and their decisions; 3: rotations; 4: faces;
                                   # 5: references used by a restoration run; 6: motion deblur of a run;
                                   # 7: photo analysis with CLIP; 8: automatic rotation from faces;
                                   # 9: the tree of similar faces, People; 10: quality scores, ADR 0022;
                                   # 11: the provider a restoration run asked for, ADR 0023; 12: scene search, ADR 0024;
                                   # 13: steps of a restoration run, ADR 0025; 14: frames of videos, ADR 0026)
INVENTORY_SCHEMAS = (2,)           # archivero meta.schema_version values memento can read

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- Catalog cache (engines/catalog.py): derived from the inventory, rebuilt whenever it changes.
-- Nothing here is a decision; candidates, edits and batches get their own tables (M3).
CREATE TABLE IF NOT EXISTS cat_assets (
    hash        TEXT PRIMARY KEY,  -- archivero media.hash (BLAKE2b-160)
    kind        TEXT,              -- image | raw | video
    status      TEXT,              -- ok | partial | error (archivero)
    date        TEXT,              -- timeline date 'YYYY-MM-DD HH:MM:SS' (ADR 0008, 0010), NULL: no date
    day         TEXT,              -- 'YYYY-MM-DD' of date
    date_source TEXT,              -- exif_original | ... | quicktime | video_utc | filename | mtime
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

-- Near duplicates (engines/duplicates.py, ADR 0011). dup_candidates and dup_pairs are part of the catalog cache;
-- dup_groups and dup_members are recomputed from them and from dup_decisions, the user's choices, which are kept.
CREATE TABLE IF NOT EXISTS dup_candidates (
    hash     TEXT PRIMARY KEY,
    date     TEXT,                 -- content date, when plausible
    pixels   INTEGER,
    original INTEGER,              -- camera original: camera make/model and no editing software
    metadata INTEGER,              -- 0-3: content date, GPS, camera
    size     INTEGER,
    oldest   REAL,                 -- earliest modification time of its copies
    names    TEXT                  -- file names of its copies, without folder or extension, one per line
);
CREATE TABLE IF NOT EXISTS dup_pairs (
    a        TEXT NOT NULL,
    b        TEXT NOT NULL,
    distance INTEGER,              -- dHash bits that differ
    PRIMARY KEY (a, b)
);
CREATE TABLE IF NOT EXISTS dup_groups (
    id       INTEGER PRIMARY KEY,
    best     TEXT,                 -- the version kept
    members  INTEGER,
    saved    INTEGER,              -- bytes of the other versions
    day      TEXT,
    date     TEXT,                 -- timeline date of the kept version
    distance INTEGER,              -- largest dHash distance of a pair in the group
    same_name INTEGER              -- one file name is shared by a copy of every version
);
CREATE TABLE IF NOT EXISTS dup_members (
    hash     TEXT PRIMARY KEY,
    grp      INTEGER NOT NULL,
    rank     INTEGER,              -- 0 = best
    best     INTEGER,
    reason   TEXT                  -- on the best: why it was chosen
);
CREATE INDEX IF NOT EXISTS idx_dup_members_grp ON dup_members(grp);
CREATE TABLE IF NOT EXISTS dup_decisions (
    hash       TEXT PRIMARY KEY,
    action     TEXT NOT NULL CHECK (action IN ('keep', 'separate')),
    decided_at REAL
);
-- Restorations (engines/restorations.py, ADR 0013): one row per requested run. The result is a new JPEG in
-- <memento.db>.restored/; the original is only read.
CREATE TABLE IF NOT EXISTS res_jobs (
    id       INTEGER PRIMARY KEY,
    hash     TEXT NOT NULL,        -- the asset restored
    model    TEXT,                 -- super-resolution model id, NULL: faces only
    scale    INTEGER NOT NULL,     -- final size against the original: 1, 2 or 4
    faces    INTEGER NOT NULL,     -- 1: faces restored too
    status   TEXT NOT NULL,        -- queued | running | done | failed | stopped
    error    TEXT,
    created  REAL NOT NULL,
    finished REAL,
    seconds  REAL,                 -- model time reported by the runner
    n_faces  INTEGER,
    width    INTEGER,
    height   INTEGER,
    file     TEXT,                 -- relative to <memento.db>.restored/
    runner   TEXT,                 -- where it ran: "this computer" or the worker address
    rotation INTEGER DEFAULT 0,    -- quarter turns clockwise applied to the original before the run (ADR 0014)
    refs     TEXT,                 -- JSON {face id: [reference face ids]}: faces restored with references (ADR 0016)
    deblur   TEXT,                 -- motion-deblur model run first, NULL: none (ADR 0018)
    deblur_passes INTEGER DEFAULT 1, -- times the deblur model ran, each on the previous result
    provider TEXT                  -- cpu | coreml | cuda asked for this run; NULL: the worker's default (ADR 0023)
);
CREATE INDEX IF NOT EXISTS idx_res_jobs_hash ON res_jobs(hash);

-- Rotations (ADR 0014): the user's correction of a picture shown sideways, in quarter turns clockwise on top of
-- its own orientation. A decision, kept like dup_decisions; the files are never changed.
CREATE TABLE IF NOT EXISTS rotations (
    hash       TEXT PRIMARY KEY,
    turns      INTEGER NOT NULL CHECK (turns BETWEEN 1 AND 3),
    decided_at REAL
);

-- Automatic rotation from faces (engines/autorotate.py, ADR 0021). One row per photo looked at; a turn it applies
-- is written to rotations like the user's, and this row remembers it was automatic and what was there before, so
-- the user can undo it photo by photo or run by run. A photo the user turned or rejected is never turned again.
CREATE TABLE IF NOT EXISTS rot_auto (
    hash   TEXT PRIMARY KEY,
    state  TEXT NOT NULL,      -- applied | check | upright | none | rejected | undone | accepted | user | error
    turns  INTEGER NOT NULL DEFAULT 0,  -- quarter turns clockwise the faces ask for (on top of its own orientation)
    prev   INTEGER NOT NULL DEFAULT 0,  -- the rotation before it was applied (what undo restores)
    votes  TEXT,               -- JSON [[vote, faces] x 4], one per number of quarter turns
    run    INTEGER,            -- rot_runs.id
    at     REAL,               -- when it was looked at or decided last
    error  TEXT
);
CREATE INDEX IF NOT EXISTS idx_rot_auto_state ON rot_auto(state);
CREATE TABLE IF NOT EXISTS rot_runs (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    started  REAL NOT NULL,
    finished REAL,
    params   TEXT,             -- JSON: which photos, apply or only suggest
    looked   INTEGER DEFAULT 0,
    turned   INTEGER DEFAULT 0,
    to_check INTEGER DEFAULT 0,
    undone   REAL              -- when the whole run was undone
);

-- Faces (engines/faces.py, ADR 0015): found in a photo, or in a restored picture, when the user asks (the viewer,
-- or references wanted for a face). Boxes and landmarks are fractions (0-1) of the picture: for an original, as its
-- own orientation shows it, before the user's rotation; for a restored picture, as that file shows it. The identity
-- vector (SFace, 128 float32) only serves to compare faces here; it never leaves memento.db and its worker.
CREATE TABLE IF NOT EXISTS faces (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    hash      TEXT NOT NULL,           -- the photo
    job       INTEGER NOT NULL DEFAULT 0,  -- 0: the original; else the restoration run whose picture it is in
    x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
    points    TEXT NOT NULL,           -- JSON: eyes, nose tip and mouth corners (x, y) in the same frame
    px        INTEGER,                 -- face width in pixels of the full-size picture
    score     REAL,                    -- detector confidence
    sharpness REAL,                    -- Laplacian variance of the aligned 112 px face
    yaw       REAL,                    -- 0 frontal, about +-0.5 in profile
    roll      REAL,                    -- degrees of the eye line as the picture was analysed (+-90: sideways)
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_hash ON faces(hash, job);
CREATE TABLE IF NOT EXISTS face_scans (
    hash     TEXT NOT NULL,
    job      INTEGER NOT NULL DEFAULT 0,
    rotation INTEGER NOT NULL DEFAULT 0,   -- the user's rotation when it was analysed (another one: analyse again)
    scanned  REAL NOT NULL,
    faces    INTEGER,
    error    TEXT,
    PRIMARY KEY (hash, job)
);
-- Decisions: the faces that matter in a photo, and the references chosen for each.
CREATE TABLE IF NOT EXISTS face_marks (
    face       INTEGER PRIMARY KEY,
    decided_at REAL
);
CREATE TABLE IF NOT EXISTS face_refs (
    face     INTEGER NOT NULL,
    ref      INTEGER NOT NULL,
    added_at REAL,
    PRIMARY KEY (face, ref)
);

-- People (engines/people.py, ADR 0017): the tree that groups similar faces of the original photos. All three
-- tables are derived from faces and rebuilt as a whole ('memento people --build', or after a scan); nothing in
-- them is a decision. Each merge joins two branches and keeps the pair of faces that caused it: that pair, and
-- the chain of such pairs between any two faces of a group, is why the faces are together.
CREATE TABLE IF NOT EXISTS ppl_nodes (
    id       INTEGER PRIMARY KEY,  -- merge number, in the order made (1: the most similar pair)
    parent   INTEGER,              -- the merge that joined this branch to another; NULL: the top of its group
    grp      INTEGER NOT NULL,     -- ppl_groups.id
    a        INTEGER NOT NULL,     -- the pair of faces (faces.id), one on each side, whose similarity made it
    b        INTEGER NOT NULL,
    sim      REAL NOT NULL,        -- their cosine similarity (SFace)
    cohesion REAL NOT NULL,        -- mean similarity between the faces of the two sides
    size     INTEGER NOT NULL,     -- faces under it
    first    TEXT,                 -- timeline dates of its oldest and newest photo
    last     TEXT
);
CREATE INDEX IF NOT EXISTS idx_ppl_nodes_grp ON ppl_nodes(grp);
CREATE TABLE IF NOT EXISTS ppl_faces (
    face  INTEGER PRIMARY KEY,     -- every face the tree considered
    node  INTEGER,                 -- the merge that took it in; NULL: no other face is close enough
    grp   INTEGER                  -- NULL: not grouped
);
CREATE INDEX IF NOT EXISTS idx_ppl_faces_grp ON ppl_faces(grp);
CREATE TABLE IF NOT EXISTS ppl_groups (
    id       INTEGER PRIMARY KEY,  -- numbered by size at each build: 1 is the largest
    root     INTEGER NOT NULL,     -- its top ppl_nodes.id
    size     INTEGER NOT NULL,
    photos   INTEGER NOT NULL,
    first    TEXT,
    last     TEXT,
    cohesion REAL,                 -- mean similarity between its faces
    weakest  REAL,                 -- the lowest similarity of a pair that joined two of its branches
    faces    TEXT                  -- JSON: a few representative face ids, best first
);

-- How much real detail each face holds (engines/face_detail.py, ADR 0017), measured once on its thumbnail.
CREATE TABLE IF NOT EXISTS face_detail (
    face     INTEGER PRIMARY KEY,  -- faces.id
    detail   INTEGER,              -- effective width in px (8-60); NULL: the thumbnail could not be read
    light    REAL,                 -- mean brightness 0-255
    contrast REAL,                 -- standard deviation of the brightness, noise discounted
    error    TEXT
);

-- What each face is, by CLIP (engines/face_kinds.py, ADR 0017): its thumbnail's embedding; the scores (person or
-- statue, painting, toy, animal, object; covered or not) come from it and the prompts.
CREATE TABLE IF NOT EXISTS face_clip (
    face   INTEGER PRIMARY KEY,    -- faces.id
    model  TEXT NOT NULL,
    vec    BLOB,                   -- float16 unit vector; NULL: the thumbnail could not be read
    error  TEXT,
    at     REAL
);

-- Photo analysis (engines/vision.py, ADR 0012, ADR 0019). Embeddings and the prompts' embeddings take time to
-- compute and are kept; vis_scores is derived from them and the labels (vision/labels.py) and computed again when
-- the labels change; vis_marks are the user's own answers ("blurry: yes / no"), kept like every decision.
CREATE TABLE IF NOT EXISTS vis_embeddings (
    hash   TEXT NOT NULL,
    model  TEXT NOT NULL,          -- e.g. ViT-B-32__openai
    vec    BLOB,                   -- float16 unit vector of the 320 px thumbnail; NULL: it could not be read
    error  TEXT,
    at     REAL,
    PRIMARY KEY (hash, model)
);
CREATE TABLE IF NOT EXISTS vis_text (
    model  TEXT NOT NULL,
    prompt TEXT NOT NULL,
    vec    BLOB NOT NULL,          -- float32 unit vector
    PRIMARY KEY (model, prompt)
);
CREATE TABLE IF NOT EXISTS vis_scores (
    hash   TEXT NOT NULL,
    label  TEXT NOT NULL,          -- 'group.class', e.g. sharpness.blurry
    score  REAL NOT NULL,          -- share of the class in its group (0-1); below 0.01 not stored
    PRIMARY KEY (hash, label)
);
CREATE INDEX IF NOT EXISTS idx_vis_scores_label ON vis_scores(label, score);
CREATE TABLE IF NOT EXISTS vis_marks (
    hash       TEXT NOT NULL,
    label      TEXT NOT NULL,      -- needs_improvement (ADR 0022); blurry, bad_quality, dim_indoors (ADR 0019)
    value      INTEGER NOT NULL,   -- 1: yes, 0: no (wins over the score)
    decided_at REAL,
    PRIMARY KEY (hash, label)
);

-- Photos that need an improvement (engines/quality.py, ADR 0022): a MUSIQ score of a 1024 px preview of the original
-- and the plain measures that suggest the reason. Derived and kept; the user's answers are vis_marks rows labelled
-- needs_improvement, the cut-off is meta quality_cutoff.
CREATE TABLE IF NOT EXISTS vis_quality (
    hash          TEXT PRIMARY KEY,
    score         REAL,            -- MUSIQ (KonIQ-10k), about 0 (bad) to 100; NULL: could not be rated
    megapixels    REAL,
    jpeg_quality  INTEGER,         -- estimated from the quantization table; NULL if not a JPEG
    brightness    REAL,            -- mean of the preview, 0-255
    burnt         REAL,            -- share of the preview's pixels burnt to white (all channels 250 or more)
    error         TEXT,
    at            REAL
);
CREATE INDEX IF NOT EXISTS idx_vis_quality_score ON vis_quality(score);

-- Scene search (engines/search.py, ADR 0024). The photos' vectors are vis_embeddings rows of the search model
-- (SigLIP 2); this keeps the vector of each text searched once, so the same search needs no model again. Derived.
CREATE TABLE IF NOT EXISTS search_texts (
    model  TEXT NOT NULL,
    text   TEXT NOT NULL,
    vec    BLOB NOT NULL,          -- float32 unit vector
    at     REAL,
    PRIMARY KEY (model, text)
);

-- The pass over each video (engines/videos.py, ADR 0026): a strip of small frames read once from the original, in
-- <memento.db>.cache/strip/. Derived and kept; a new pass version reads the video again.
CREATE TABLE IF NOT EXISTS vid_scans (
    hash     TEXT PRIMARY KEY,
    version  INTEGER,              -- videos.PASS_VERSION that made the strip
    plan     TEXT,                 -- keyframes | 1fps: how the frames were chosen
    why      TEXT,                 -- why that plan: keyframes, all-intra, interlaced, sparse-keyframes
    frames   INTEGER,
    duration REAL,                 -- seconds, from ffprobe
    seconds  REAL,                 -- time the pass took
    error    TEXT,                 -- NULL: done
    at       REAL
);
CREATE TABLE IF NOT EXISTS vid_frames (
    hash  TEXT NOT NULL,
    idx   INTEGER NOT NULL,        -- strip/<hash>/<idx>.webp
    t     REAL NOT NULL,           -- seconds from the start
    PRIMARY KEY (hash, idx)
);
-- Search vectors of the frames (scene search in videos, ADR 0026), one per frame and model.
CREATE TABLE IF NOT EXISTS vid_frame_vecs (
    hash   TEXT NOT NULL,
    idx    INTEGER NOT NULL,
    model  TEXT NOT NULL,
    vec    BLOB,                   -- float16 unit vector; NULL: the frame could not be read (error)
    error  TEXT,
    at     REAL,
    PRIMARY KEY (hash, idx, model)
);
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


# Cache tables whose columns changed during development: dropped and recreated when a column is missing (they hold
# nothing but derived data; the catalog rules version makes the catalog rebuild them).
CACHE_TABLES = ("dup_candidates", "dup_pairs", "dup_groups", "dup_members")


def _columns(con, table, schema="main"):
    return [r[1] for r in con.execute("PRAGMA %s.table_info(%s)" % (schema, table))]


def _drop_stale_cache(con):
    """Cache tables with another layout than SCHEMA are dropped: the catalog rebuild fills them again."""
    ref = sqlite3.connect(":memory:")
    ref.executescript(SCHEMA)
    for table in CACHE_TABLES:
        cols = _columns(con, table)
        if cols and cols != _columns(ref, table):
            con.execute("DROP TABLE main.%s" % table)
    ref.close()


# Columns added to tables that hold decisions or results (not a cache), for databases made by an older memento.
ADDED_COLUMNS = (("res_jobs", "rotation", "INTEGER DEFAULT 0"), ("res_jobs", "refs", "TEXT"),
                 ("res_jobs", "deblur", "TEXT"), ("res_jobs", "deblur_passes", "INTEGER DEFAULT 1"),
                 ("vis_quality", "burnt", "REAL"), ("res_jobs", "provider", "TEXT"))


def _add_columns(con):
    for table, column, decl in ADDED_COLUMNS:
        if column not in _columns(con, table):
            try:
                con.execute("ALTER TABLE main.%s ADD COLUMN %s %s" % (table, column, decl))
            except sqlite3.OperationalError:
                if column not in _columns(con, table):   # not another connection adding it at the same time
                    raise


def _open_main(db_path):
    con = sqlite3.connect(file_uri(db_path), uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    _drop_stale_cache(con)
    con.executescript(SCHEMA)
    _add_columns(con)
    v = get_meta(con, "schema_version")
    if v is None:
        set_meta(con, "schema_version", SCHEMA_VERSION)
        set_meta(con, "created_at", time.time())
        con.commit()
    elif int(v) > SCHEMA_VERSION:
        con.close()
        raise InventoryError("%s was created by a newer memento (schema %s)." % (db_path, v))
    elif int(v) < SCHEMA_VERSION:
        # Every change so far only adds tables and columns (created above); the catalog rules version makes
        # the cache rebuild itself.
        set_meta(con, "schema_version", SCHEMA_VERSION)
        con.commit()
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
