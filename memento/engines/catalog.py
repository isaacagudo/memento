"""The catalog: what the timeline shows, derived from archivero's media index.

memento reads archivero's ``media`` table and ``media_instances`` view (read-only) and keeps a small cache
in its own database (``cat_*`` tables): one row per asset with its timeline date (ADR 0008, ADR 0010), camera
and flags, and the sources its copies came from, plus the near-duplicate candidates (``duplicates``, ADR 0011).
The cache is rebuilt whenever the inventory changes, and when the rules that place assets change (``CATALOG_RULES``).
"""

import os
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime

from ..db import get_meta, open_inventory, set_meta
from ..vision import labels as vision_labels
from . import autorotate, duplicates, rotations

PLACEHOLDER_DAYS = ("01-01",)  # a content date on 1 January at midnight is usually an unset clock

# Bumped whenever the rules that place assets change, so existing catalogs are rebuilt (ADR 0009).
CATALOG_RULES = "5"  # 3-5: near duplicates (ADR 0011)

# Modification dates (ADR 0010). A modification day is judged by the dated copies saved that day: if most of
# them were taken on another day, files were copied then, not shot. A day with too few dated copies to judge
# is trusted, unless very many copies share it.
COPY_DAY_MIN_EVIDENCE = 3   # dated copies needed to judge a day
COPY_DAY_MATCH = 0.5        # below this share of dated copies matching their own date, it is a copy day
MATCH_DAYS = 1              # a modification date this close to the content date "matches"
BULK_DAY_COPIES = 200       # an unjudged day with this many copies is treated as a copy day


def plausible(date):
    try:
        year = int(date[:4])
        datetime.strptime(date[:19], "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return False
    return 1980 <= year <= datetime.now().year + 1


def suspicious(date):
    """A content date that is present but looks like a placeholder or an impossible value."""
    if not date:
        return False
    if not plausible(date):
        return True
    return date[5:10] in PLACEHOLDER_DAYS and date[11:19] == "00:00:00"


def camera_name(make, model):
    make = (make or "").strip()
    model = (model or "").strip()
    if not model:
        return make or None
    if make and not model.lower().startswith(make.split()[0].lower()):
        return "%s %s" % (make, model)
    return model


def local_date(ts):
    """'YYYY-MM-DD HH:MM:SS' in local time for a modification timestamp, or None."""
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except (OverflowError, OSError, ValueError):
        return None


def _ordinal(day):
    return datetime.strptime(day, "%Y-%m-%d").toordinal()


def copy_days(stats):
    """Modification days that look like copy dates.

    ``stats`` maps a day ('YYYY-MM-DD') to ``[copies, dated, matching]``: how many copies were modified that
    day, how many of them belong to an asset with a content date, and how many of those were modified within
    ``MATCH_DAYS`` of that date.
    """
    out = set()
    for day, (copies, dated, matching) in stats.items():
        if dated >= COPY_DAY_MIN_EVIDENCE:
            if matching < COPY_DAY_MATCH * dated:
                out.add(day)
        elif copies >= BULK_DAY_COPIES:
            out.add(day)
    return out


def mtime_stats(copies_by_hash, content_dates):
    """Per-day counts for ``copy_days`` from every copy's modification time.

    ``copies_by_hash`` maps an asset to its copies' modification dates ('YYYY-MM-DD HH:MM:SS' or None);
    ``content_dates`` maps the assets that have a plausible content date to it.
    """
    stats = defaultdict(lambda: [0, 0, 0])
    for h, mdates in copies_by_hash.items():
        taken = content_dates.get(h)
        for md in mdates:
            if not md:
                continue
            st = stats[md[:10]]
            st[0] += 1
            if taken:
                st[1] += 1
                if abs(_ordinal(md[:10]) - _ordinal(taken[:10])) <= MATCH_DAYS:
                    st[2] += 1
    return stats


def mtime_date(mdates, skip_days):
    """Earliest plausible modification date of an asset's copies, ignoring copy days; None if there is none."""
    ok = sorted(md for md in mdates if md and plausible(md) and md[:10] not in skip_days)
    return ok[0] if ok else None


def filename_date(path):
    from archivero.dates import from_filename
    return from_filename(os.path.basename(path.rstrip("/")))


def fingerprint(con):
    """Changes whenever archivero adds, re-indexes or re-flags media, or rescans files."""
    parts = ["rules=" + CATALOG_RULES]
    for sql in ("SELECT COUNT(*), MAX(indexed_at), SUM(nonpersonal) FROM inv.media",
                "SELECT COUNT(*), MAX(scanned_at) FROM inv.files",
                "SELECT COUNT(*), COUNT(full_hash) FROM inv.members"):
        parts.append(",".join(str(v) for v in con.execute(sql).fetchone()))
    return "|".join(parts)


def is_stale(con):
    return get_meta(con, "catalog_fingerprint") != fingerprint(con)


def _sources(inventory, instances, log):
    """Source (machine or profile) of every instance path, from archivero's analysis."""
    try:
        from archivero import config
        from archivero.analysis import Analysis
    except ImportError:
        return {}, {}
    icon = open_inventory(inventory)
    try:
        root = icon.execute("SELECT value FROM meta WHERE key='root'").fetchone()
        if not root:
            return {}, {}
        log("Reading sources (machines and profiles) from the inventory…")
        try:
            an = Analysis(icon, config.load())
        except (Exception, SystemExit) as err:  # the catalog still works without sources
            log("  sources skipped: %s" % err)
            return {}, {}
    finally:
        icon.close()
    ids = {}
    labels = {}
    of_path = {}
    for origin, path, container in instances:
        disk_path = path if origin == "file" else container
        src = an.layout.source_of(an.segs(os.path.dirname(disk_path)))
        if src is None:
            continue
        key = id(src)
        if key not in ids:
            ids[key] = len(ids) + 1
            labels[ids[key]] = (an.source_name(src), src.describe())
        of_path[path] = ids[key]
    return labels, of_path


def build(con, log=None):
    """Rebuild the catalog cache from the attached inventory. Returns the number of assets."""
    log = log or (lambda msg: print(msg, file=sys.stderr))
    t0 = time.time()
    inventory = get_meta(con, "inventory")
    media = con.execute(
        "SELECT hash, kind, status, date_taken, date_source, width, height, duration, make, model, "
        "gps_lat, gps_lon, nonpersonal, thumb FROM inv.media").fetchall()
    inst = defaultdict(list)
    mdates = defaultdict(list)
    oldest = {}
    rows = con.execute("SELECT hash, origin, path, container, mtime FROM inv.media_instances").fetchall()
    for h, origin, path, container, mtime in rows:
        inst[h].append((origin, path, container))
        mdates[h].append(local_date(mtime))
        if mtime is not None and (oldest.get(h) is None or mtime < oldest[h]):
            oldest[h] = mtime
    labels, src_of = _sources(inventory, [(o, p, c) for h, o, p, c, _ in rows], log)
    content = {r[0]: r[3] for r in media if r[3] and plausible(r[3])}
    skip = copy_days(mtime_stats(mdates, content))

    out, links = [], set()
    approx = 0
    for (h, kind, status, taken, taken_src, w, hgt, dur, make, model, lat, lon, np_flag, thumb) in media:
        copies = inst.get(h, [])
        paths = sorted(p for _, p, _ in copies)
        if h in content:
            date, dsrc = taken, taken_src
        else:
            names = sorted(d for d in (filename_date(p) for p in paths) if d)
            date, dsrc = (names[0], "filename") if names else (None, None)
            if date is None:
                date = mtime_date(mdates.get(h, ()), skip)
                if date:
                    dsrc = "mtime"
                    approx += 1
        has_gps = lat is not None and lon is not None and not (lat == 0 and lon == 0)
        out.append((h, kind, status, date, date[:10] if date else None, dsrc, int(suspicious(taken)), w, hgt, dur,
                    camera_name(make, model), int(has_gps), int(np_flag or 0), len(copies), int(bool(thumb)),
                    paths[0] if paths else None))
        for p in paths:
            if p in src_of:
                links.add((h, src_of[p]))

    with con:
        for t in ("cat_assets", "cat_sources", "cat_asset_sources", "cat_instance_sources"):
            con.execute("DELETE FROM main.%s" % t)
        con.executemany("INSERT INTO main.cat_assets VALUES (%s)" % ",".join("?" * 16), out)
        con.executemany("INSERT INTO main.cat_sources VALUES (?, ?, ?)",
                        [(i, root, label) for i, (root, label) in labels.items()])
        con.executemany("INSERT INTO main.cat_asset_sources VALUES (?, ?)", sorted(links))
        con.executemany("INSERT INTO main.cat_instance_sources VALUES (?, ?)", sorted(src_of.items()))
        duplicates.build(con, oldest, plausible, log)
        set_meta(con, "catalog_fingerprint", fingerprint(con))
        set_meta(con, "catalog_built_at", time.time())
    log("Catalog: %d assets, %d sources, %d placed by a modification date (%d copy days skipped) (%.1f s)."
        % (len(out), len(labels), approx, len(skip), time.time() - t0))
    return len(out)


def refresh(con, force=False, log=None):
    if force or is_stale(con):
        return build(con, log)
    return None


# ---------------------------------------------------------------- queries

KINDS = {"photo": ("image", "raw"), "image": ("image",), "raw": ("raw",), "video": ("video",)}
QUEUES = {
    "no_date": "a.date IS NULL",
    "filename_date": "a.date_source = 'filename'",
    "approx_date": "a.date_source = 'mtime'",
    "suspicious_date": "a.suspicious = 1",
    "no_location": "a.has_gps = 0",
    "unreadable": "a.status <> 'ok'",
    "near_duplicates": "EXISTS (SELECT 1 FROM main.dup_members d WHERE d.hash = a.hash)",
    "restored": "EXISTS (SELECT 1 FROM main.res_jobs j WHERE j.hash = a.hash AND j.status = 'done')",
    # weak photos found by photo analysis (ADR 0012, ADR 0019): a CLIP score over the threshold, or the user's mark
    **{flag: vision_labels.flag_sql(flag) for flag in vision_labels.FLAGS},
    # photos turned by their faces, and those whose faces disagree (ADR 0021)
    **autorotate.QUEUE_SQL,
}
# Versions of a near-duplicate group other than the one kept (ADR 0011).
OTHER_VERSION = "EXISTS (SELECT 1 FROM main.dup_members d WHERE d.hash = a.hash AND d.best = 0)"


class Filters:
    """Timeline filters, shared by every query so counts and lists always agree."""

    def __init__(self, kind=None, camera=None, source=None, only=None, nonpersonal=False, hide_versions=False):
        self.hide_versions = bool(hide_versions)
        self.kind = kind or None
        self.camera = camera if camera not in (None, "") else None
        self.source = source
        self.only = only or None
        self.nonpersonal = bool(nonpersonal)

    def where(self):
        conds, args = [], []
        if not self.nonpersonal:
            conds.append("a.nonpersonal = 0")
        if self.hide_versions:
            conds.append("NOT " + OTHER_VERSION)
        if self.kind:
            kinds = []
            for k in self.kind.split(","):
                kinds += KINDS.get(k.strip(), ())
            if not kinds:
                raise ValueError("unknown kind %r" % self.kind)
            conds.append("a.kind IN (%s)" % ",".join("?" * len(kinds)))
            args += kinds
        if self.camera is not None:
            if self.camera == "-":
                conds.append("a.camera IS NULL")
            else:
                conds.append("a.camera = ?")
                args.append(self.camera)
        if self.source is not None:
            if int(self.source) == 0:
                conds.append("NOT EXISTS (SELECT 1 FROM main.cat_asset_sources s WHERE s.hash = a.hash)")
            else:
                conds.append("EXISTS (SELECT 1 FROM main.cat_asset_sources s WHERE s.hash = a.hash "
                             "AND s.source_id = ?)")
                args.append(int(self.source))
        if self.only:
            if self.only not in QUEUES:
                raise ValueError("unknown queue %r" % self.only)
            conds.append(QUEUES[self.only])
        return (" AND ".join(conds) or "1"), args


ASSET_COLS = ("a.hash, a.kind, a.date, a.date_source, a.width, a.height, a.duration, a.thumb, a.nonpersonal, "
              "(SELECT d.best FROM main.dup_members d WHERE d.hash = a.hash), "
              "(SELECT r.turns FROM main.rotations r WHERE r.hash = a.hash), "
              "(SELECT COUNT(*) FROM main.res_jobs j WHERE j.hash = a.hash AND j.status = 'done')")
DUP_STATE = {None: None, 1: "kept", 0: "version"}


def _item(r):
    return {"hash": r[0], "kind": r[1], "date": r[2], "date_source": r[3], "width": r[4], "height": r[5],
            "duration": r[6], "thumb": bool(r[7]), "nonpersonal": bool(r[8]), "dup": DUP_STATE[r[9]],
            "rotation": r[10] or 0, "restored": r[11]}


def days(con, f):
    where, args = f.where()
    rows = con.execute("SELECT a.day, COUNT(*), SUM(a.suspicious) FROM main.cat_assets a WHERE %s "
                       "GROUP BY a.day ORDER BY a.day IS NULL, a.day" % where, args).fetchall()
    out = {"days": [], "undated": 0}
    for day, n, sus in rows:
        if day is None:
            out["undated"] = n
        else:
            out["days"].append([day, n, sus or 0])
    return out


def assets_between(con, f, day_from, day_to):
    where, args = f.where()
    rows = con.execute("SELECT %s FROM main.cat_assets a WHERE a.day BETWEEN ? AND ? AND %s "
                       "ORDER BY a.date, a.hash" % (ASSET_COLS, where), [day_from, day_to] + args)
    return [_item(r) for r in rows]


def assets_undated(con, f, offset, limit):
    where, args = f.where()
    rows = con.execute("SELECT %s FROM main.cat_assets a WHERE a.day IS NULL AND %s "
                       "ORDER BY COALESCE(a.sort_path, ''), a.hash LIMIT ? OFFSET ?" % (ASSET_COLS, where),
                       args + [limit, offset])
    return [_item(r) for r in rows]


def summary(con, f):
    """Totals, problems inbox counts (M1: counts only) and the values the filters offer."""
    base = Filters(nonpersonal=f.nonpersonal)
    where, args = base.where()
    total = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE %s" % where, args).fetchone()[0]
    kinds = dict(con.execute("SELECT a.kind, COUNT(*) FROM main.cat_assets a WHERE %s GROUP BY a.kind"
                             % where, args).fetchall())
    inbox = {}
    for name, cond in QUEUES.items():
        inbox[name] = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE %s AND %s" % (where, cond),
                                  args).fetchone()[0]
    hidden = con.execute("SELECT COUNT(*) FROM main.cat_assets WHERE nonpersonal = 1").fetchone()[0]
    versions = con.execute("SELECT COUNT(*) FROM main.cat_assets a WHERE %s AND %s" % (where, OTHER_VERSION),
                           args).fetchone()[0]
    cameras = [{"name": c, "count": n} for c, n in con.execute(
        "SELECT a.camera, COUNT(*) FROM main.cat_assets a WHERE %s GROUP BY a.camera "
        "ORDER BY a.camera IS NULL, COUNT(*) DESC" % where, args)]
    sources = [{"id": i, "root": root, "label": label, "count": n} for i, root, label, n in con.execute(
        "SELECT s.id, s.root, s.label, COUNT(a.hash) FROM main.cat_sources s "
        "JOIN main.cat_asset_sources l ON l.source_id = s.id JOIN main.cat_assets a ON a.hash = l.hash "
        "WHERE %s GROUP BY s.id ORDER BY COUNT(a.hash) DESC" % where, args)]
    no_source = con.execute(
        "SELECT COUNT(*) FROM main.cat_assets a WHERE %s AND NOT EXISTS "
        "(SELECT 1 FROM main.cat_asset_sources s WHERE s.hash = a.hash)" % where, args).fetchone()[0]
    return {"total": total, "kinds": kinds, "inbox": inbox, "hidden_nonpersonal": hidden,
            "other_versions": versions, "dup_groups": con.execute("SELECT COUNT(*) FROM main.dup_groups").fetchone()[0],
            "cameras": cameras, "sources": sources, "no_source": no_source,
            "inventory": get_meta(con, "inventory"),
            "root": (con.execute("SELECT value FROM inv.meta WHERE key='root'").fetchone() or [None])[0]}


MEDIA_FIELDS = ("hash", "kind", "format", "size", "width", "height", "orientation", "duration", "video_codec",
                "audio_codec", "date_taken", "date_source", "date_offset", "gps_lat", "gps_lon", "gps_alt",
                "make", "model", "serial", "lens", "software", "dhash", "thumb", "nonpersonal",
                "nonpersonal_why", "status", "missing", "error", "indexed_at")


def asset(con, h):
    """Everything the viewer shows: archivero's metadata, the timeline date and every copy."""
    r = con.execute("SELECT %s FROM inv.media WHERE hash = ?" % ",".join(MEDIA_FIELDS), (h,)).fetchone()
    if r is None:
        return None
    media = dict(zip(MEDIA_FIELDS, r))
    cat = con.execute("SELECT date, date_source, suspicious, camera, has_gps FROM main.cat_assets "
                      "WHERE hash = ?", (h,)).fetchone()
    labels = {i: (root, label) for i, root, label in con.execute("SELECT id, root, label FROM main.cat_sources")}
    instances = []
    for origin, path, container, inner, size, mtime, date_best, date_src, sid in con.execute(
            "SELECT i.origin, i.path, i.container, i.inner_path, i.size, i.mtime, i.date_best, i.date_source, "
            "s.source_id FROM inv.media_instances i LEFT JOIN main.cat_instance_sources s ON s.path = i.path "
            "WHERE i.hash = ? ORDER BY i.origin, i.path", (h,)):
        root, label = labels.get(sid, (None, None))
        instances.append({"origin": origin, "path": path, "container": container, "inner_path": inner,
                          "size": size, "mtime": mtime, "date_best": date_best, "date_source": date_src,
                          "filename_date": filename_date(inner or path),
                          "source": {"id": sid, "root": root, "label": label} if sid else None})
    return {"media": media,
            "date": cat[0] if cat else None, "date_source": cat[1] if cat else None,
            "suspicious": bool(cat[2]) if cat else False, "camera": cat[3] if cat else None,
            "has_gps": bool(cat[4]) if cat else False,
            "rotation": rotations.get(con, h),
            "instances": instances}


SORT_KEY = ("a.day IS NULL", "CASE WHEN a.day IS NULL THEN COALESCE(a.sort_path, '') ELSE a.date END", "a.hash")


def neighbours(con, f, h):
    """Previous and next asset on the timeline (same filters and order), for the viewer's arrows."""
    row = con.execute("SELECT day IS NULL, CASE WHEN day IS NULL THEN COALESCE(sort_path, '') ELSE date END, hash "
                      "FROM main.cat_assets WHERE hash = ?", (h,)).fetchone()
    if row is None:
        return None, None
    where, args = f.where()
    key = "(%s)" % ", ".join(SORT_KEY)
    prev = con.execute("SELECT a.hash FROM main.cat_assets a WHERE %s AND %s < (?, ?, ?) ORDER BY %s LIMIT 1"
                       % (where, key, ", ".join(k + " DESC" for k in SORT_KEY)), args + list(row)).fetchone()
    nxt = con.execute("SELECT a.hash FROM main.cat_assets a WHERE %s AND %s > (?, ?, ?) ORDER BY %s LIMIT 1"
                      % (where, key, ", ".join(SORT_KEY)), args + list(row)).fetchone()
    return (prev[0] if prev else None), (nxt[0] if nxt else None)


def readable_instances(con, h):
    """Copies of an asset that can be read now, files on disk first: (origin, path, container, inner_path)."""
    rows = con.execute("SELECT origin, path, container, inner_path FROM inv.media_instances WHERE hash = ? "
                       "ORDER BY origin, path", (h,)).fetchall()
    out = []
    for origin, path, container, inner in rows:
        on_disk = path if origin == "file" else container
        try:
            if os.path.isfile(on_disk):
                out.append((origin, path, container, inner))
        except OSError:
            continue
    return out


def inventory_format(con, container):
    try:
        r = con.execute("SELECT format FROM inv.containers WHERE path = ?", (container,)).fetchone()
    except sqlite3.OperationalError:
        return None
    return r[0] if r else None
