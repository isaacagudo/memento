"""Near duplicates (M2, ADR 0011): the same picture resized, recompressed or stripped of its metadata.

Identical copies are already one asset (same content hash). Near duplicates are different assets that show the
same picture. They are found from archivero's 64-bit dHash, computed on each picture's thumbnail:

1. **Candidates.** Two photos whose dHashes differ in at most ``MAX_DISTANCE`` bits, found through an index of
   the hash's four 16-bit blocks (see ``near_pairs``) rather than by comparing every pair.
2. **Confirmation.** The aspect ratios agree (within ``ASPECT_TOLERANCE``); when both photos carry a date in
   their content, it is the same to the second (a resized copy keeps its EXIF date, a burst does not); and their
   thumbnails, reduced to 16 x 16 colour pixels, differ by at most ``PIXEL_TOLERANCE`` on average, or
   ``LOOKS_ONLY_TOLERANCE`` when the pair shares neither that date nor a file name (the dHash only sees brightness
   edges, so two different pictures with the same layout can share it). Flat pictures (almost all dHash bits
   equal) say little, so they also need that matching date. A file name shared by copies of both (``IMG_1234``
   in two folders) is recorded, and the view can show those groups apart.
3. **Groups.** Confirmed pairs are joined closest first; two groups are never joined when they hold different
   content dates, so an undated copy cannot chain two shots of a burst together.
4. **Best version.** RAW original, then highest resolution, then camera original over re-encoded, then the most
   complete metadata, then the larger file (less compressed), then the oldest copy.

Candidates and their ranking are part of the catalog cache (rebuilt with it). The user's decisions (keep another
version, or take a photo out of its group) live in ``dup_decisions`` and survive rebuilds; groups are recomputed
from the cached pairs whenever a decision changes.
"""

import os
import re
import time
from collections import defaultdict

MAX_DISTANCE = 6         # dHash bits that may differ between two versions of the same picture
ASPECT_TOLERANCE = 0.02  # relative difference allowed between aspect ratios
LOW_DETAIL_BITS = 8      # fewer than this many bits set (or unset): a flat picture, needs a matching date
PIXEL_TOLERANCE = 12     # mean difference (0-255) between two 16 x 16 colour reductions of the thumbnails
LOOKS_ONLY_TOLERANCE = 12  # the same, for pairs that share neither a content date nor a file name
SIGNATURE_PX = 16
KINDS = ("image", "raw")

# Software that re-encodes pictures. A photo whose Software tag names one of these is not a camera original.
EDITORS = re.compile(
    r"photoshop|lightroom|gimp|picasa|paint|acdsee|irfanview|xnview|photoscape|photofiltre|photo ?gallery|"
    r"windows photo|microsoft|iphoto|aperture|digikam|shotwell|darktable|rawtherapee|capture one|dxo|"
    r"affinity|luminar|snapseed|instagram|facebook|whatsapp|pixlr|fotor|preview|imagemagick|graphicconverter|"
    r"corel|paintshop|ulead|arcsoft|zoner|faststone|nero|google|photos? editor|ps express", re.I)

# The criteria of the best version, in order, as (key, reason shown to the user).
CRITERIA = (("raw", "RAW original"),
            ("pixels", "highest resolution"),
            ("original", "camera original, not re-encoded"),
            ("metadata", "most complete metadata"),
            ("size", "largest file at the same resolution (less compressed)"),
            ("oldest", "oldest copy"))
CHOSEN = "chosen by you"


# ---------------------------------------------------------------- pure functions

def parse_dhash(text):
    try:
        return int(text, 16) if text else None
    except (TypeError, ValueError):
        return None


def low_detail(h):
    n = h.bit_count()
    return n < LOW_DETAIL_BITS or n > 64 - LOW_DETAIL_BITS


def _flips(bits, n):
    """Every mask of ``bits`` bits with at most ``n`` bits set."""
    from itertools import combinations
    out = []
    for k in range(n + 1):
        for pos in combinations(range(bits), k):
            m = 0
            for p in pos:
                m |= 1 << p
            out.append(m)
    return out


def near_pairs(hashes, radius=MAX_DISTANCE):
    """{(i, j): distance} for every pair i < j of 64-bit ``hashes`` within ``radius`` bits.

    The hash is cut into four 16-bit blocks. Two hashes within ``radius`` bits differ in at most
    ``radius // 4`` bits in at least one block (pigeonhole), so each block value is looked up together with its
    neighbours that close, and only the hashes found that way are compared.
    """
    flips = _flips(16, radius // 4)
    found = {}

    def check(i, j):
        if i > j:
            i, j = j, i
        if (i, j) not in found:
            d = (hashes[i] ^ hashes[j]).bit_count()
            if d <= radius:
                found[(i, j)] = d

    for b in range(4):
        index = defaultdict(list)
        for i, h in enumerate(hashes):
            index[(h >> (16 * b)) & 0xFFFF].append(i)
        for key, members in index.items():
            for x, i in enumerate(members):
                for j in members[x + 1:]:
                    check(i, j)
            for m in flips[1:]:
                other = key ^ m
                if other > key and other in index:
                    for i in members:
                        for j in index[other]:
                            check(i, j)
    return found


def aspect(w, h):
    return (w / h) if w and h else None


def same_aspect(a, b, tolerance=ASPECT_TOLERANCE):
    if a is None or b is None:
        return True
    return abs(a - b) <= tolerance * max(a, b)


def why_not(a, b):
    """None when two candidates are the same picture, else the reason they are kept apart."""
    if not same_aspect(a["aspect"], b["aspect"]):
        return "aspect"
    if a["date"] and b["date"]:
        if a["date"] != b["date"]:
            return "date"
    elif a["low"] or b["low"]:
        return "low_detail"
    return None


def signature(path):
    """The thumbnail reduced to 16 x 16 RGB pixels (768 bytes), or None if it cannot be read."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.convert("RGB").resize((SIGNATURE_PX, SIGNATURE_PX), Image.BOX).tobytes()
    except Exception:
        return None


def pixel_difference(a, b):
    """Mean absolute difference (0-255) between two signatures."""
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def camera_original(kind, make, model, software):
    if kind == "raw":
        return True
    if not (make or model):
        return False
    return not (software and EDITORS.search(software))


def criteria(c):
    """The comparable values of a candidate, in CRITERIA order (higher is better)."""
    return (int(c["raw"]), c["pixels"], int(c["original"]), c["metadata"], c["size"], -c["oldest"])


def rank_order(cands):
    """Candidates sorted best first, deterministic."""
    return sorted(cands, key=lambda c: (tuple(-v for v in criteria(c)), c["hash"]))


def reason(best, runner_up):
    """Why ``best`` comes before ``runner_up``."""
    for (_, label), x, y in zip(CRITERIA, criteria(best), criteria(runner_up)):
        if x != y:
            return label
    return "same quality; first by content hash"


def group(cands, pairs, separated=()):
    """Groups (lists of hashes) from confirmed pairs [(a, b, distance)], closest pairs first.

    Two groups are joined only when they do not hold two different content dates.
    """
    parent = {}
    date = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    separated = set(separated)
    for a, b, _ in sorted(pairs, key=lambda p: (p[2], p[0], p[1])):
        if a in separated or b in separated:
            continue
        for x in (a, b):
            if x not in parent:
                parent[x] = x
                date[x] = cands[x]["date"]
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if date[ra] and date[rb] and date[ra] != date[rb]:
            continue
        if rb < ra:
            ra, rb = rb, ra
        parent[rb] = ra
        date[ra] = date[ra] or date[rb]
    comps = defaultdict(list)
    for x in parent:
        comps[find(x)].append(x)
    return [sorted(m) for m in comps.values() if len(m) > 1]


def choose(cands, members, kept=()):
    """(members best first, reason of the best). A version the user chose to keep comes first."""
    order = rank_order([cands[h] for h in members])
    chosen = [c for c in order if c["hash"] in kept]
    if chosen:
        best = chosen[0]
        order = [best] + [c for c in order if c is not best]
        return [c["hash"] for c in order], CHOSEN
    return [c["hash"] for c in order], reason(order[0], order[1])


# ---------------------------------------------------------------- catalog cache

def stem(path):
    """File name without folder or extension, lower case: what copies of one picture usually share."""
    name = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0].lower() if "." in name else name.lower()


def candidates(con, oldest, plausible, thumbs=None):
    """Photos that can have near duplicates, from the attached inventory.

    ``oldest`` maps an asset to its copies' earliest modification time; ``plausible`` tells a usable content date;
    ``thumbs`` is archivero's thumbnail folder.
    """
    out = {}
    names = defaultdict(set)
    for h, path, inner in con.execute("SELECT hash, path, inner_path FROM inv.media_instances"):
        names[h].add(stem(inner or path))
    rows = con.execute(
        "SELECT hash, kind, size, width, height, date_taken, gps_lat, gps_lon, make, model, software, dhash, "
        "thumb FROM inv.media WHERE kind IN ('image', 'raw') AND dhash IS NOT NULL "
        "AND COALESCE(nonpersonal, 0) = 0")
    for h, kind, size, w, hgt, taken, lat, lon, make, model, software, dh, thumb in rows:
        bits = parse_dhash(dh)
        if bits is None:
            continue
        date = taken[:19] if taken and plausible(taken) else None
        has_gps = lat is not None and lon is not None and not (lat == 0 and lon == 0)
        out[h] = {"hash": h, "bits": bits, "low": low_detail(bits), "aspect": aspect(w, hgt), "date": date,
                  "raw": kind == "raw", "pixels": (w or 0) * (hgt or 0),
                  "original": camera_original(kind, make, model, software),
                  "metadata": int(bool(date)) + int(has_gps) + int(bool(make or model)),
                  "size": size or 0, "oldest": oldest.get(h) if oldest.get(h) is not None else float("inf"),
                  "thumb": os.path.join(thumbs, thumb) if thumbs and thumb else None,
                  "names": frozenset(names.get(h, ()))}
    return out


def find(cands, radius=MAX_DISTANCE, pixel_tolerance=PIXEL_TOLERANCE, looks_only_tolerance=LOOKS_ONLY_TOLERANCE,
         measures=None):
    """Confirmed pairs [(a, b, distance)] and the count of candidate pairs rejected, by reason.

    ``measures``, when a list, receives (distance, pixel difference or None, reason or None, hash a, hash b) for
    every candidate pair, for ``memento duplicates --radius``.
    """
    keys = sorted(cands)
    near = near_pairs([cands[k]["bits"] for k in keys], radius)
    sigs = {}

    def sig(c):
        if c["hash"] not in sigs:
            sigs[c["hash"]] = signature(c["thumb"]) if c.get("thumb") else None
        return sigs[c["hash"]]

    pairs, rejected = [], defaultdict(int)
    for (i, j), d in sorted(near.items()):
        a, b = cands[keys[i]], cands[keys[j]]
        why = why_not(a, b)
        diff = None
        if why is None or measures is not None:
            sa, sb = sig(a), sig(b)
            if sa is not None and sb is not None and len(sa) == len(sb):
                diff = pixel_difference(sa, sb)
                confirmed = bool(a["date"] and b["date"]) or bool(a["names"] & b["names"])
                if why is None and diff > (pixel_tolerance if confirmed else looks_only_tolerance):
                    why = "pixels"
        if measures is not None:
            measures.append((d, diff, why, a["hash"], b["hash"]))
        if why:
            rejected[why] += 1
        else:
            pairs.append((a["hash"], b["hash"], d))
    return sorted(pairs), dict(rejected), near


def store(con, cands, pairs):
    """Write the cached candidates (only those in a pair) and pairs. Call inside the catalog transaction."""
    con.execute("DELETE FROM main.dup_pairs")
    con.execute("DELETE FROM main.dup_candidates")
    used = sorted({h for a, b, _ in pairs for h in (a, b)})
    con.executemany("INSERT INTO main.dup_candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(h, cands[h]["date"], int(cands[h]["raw"]), cands[h]["pixels"], int(cands[h]["original"]),
                      cands[h]["metadata"], cands[h]["size"],
                      None if cands[h]["oldest"] == float("inf") else cands[h]["oldest"],
                      "\n".join(sorted(cands[h].get("names", ())))) for h in used])
    con.executemany("INSERT INTO main.dup_pairs VALUES (?, ?, ?)", pairs)


def _load(con):
    cands = {}
    for h, date, raw, pixels, original, metadata, size, oldest, names in con.execute(
            "SELECT hash, date, raw, pixels, original, metadata, size, oldest, names FROM main.dup_candidates"):
        cands[h] = {"hash": h, "date": date, "raw": bool(raw), "pixels": pixels or 0, "original": bool(original),
                    "metadata": metadata or 0, "size": size or 0,
                    "oldest": oldest if oldest is not None else float("inf"),
                    "names": frozenset(n for n in (names or "").split("\n") if n)}
    pairs = con.execute("SELECT a, b, distance FROM main.dup_pairs").fetchall()
    return cands, pairs


def decisions(con):
    return dict(con.execute("SELECT hash, action FROM main.dup_decisions").fetchall())


def regroup(con):
    """Recompute groups from the cached pairs and the user's decisions. Call inside a transaction."""
    cands, pairs = _load(con)
    dec = decisions(con)
    separated = {h for h, a in dec.items() if a == "separate"}
    kept = {h for h, a in dec.items() if a == "keep"}
    day = dict(con.execute("SELECT hash, date FROM main.cat_assets WHERE hash IN "
                           "(SELECT hash FROM main.dup_candidates)").fetchall())
    found = sorted(group(cands, pairs, separated))
    gid_of = {h: gid for gid, hashes in enumerate(found, 1) for h in hashes}
    far = defaultdict(int)  # largest distance between two versions of a group
    for a, b, d in pairs:
        if gid_of.get(a) is not None and gid_of.get(a) == gid_of.get(b):
            far[gid_of[a]] = max(far[gid_of[a]], d)
    groups, members = [], []
    for gid, hashes in enumerate(found, 1):
        order, why = choose(cands, hashes, kept)
        best = order[0]
        saved = sum(cands[h]["size"] for h in order[1:])
        # The picture's date: the content date of any version (they agree), else the kept version's timeline date
        date = next((cands[h]["date"] for h in order if cands[h]["date"]), None) or day.get(best) \
            or min((day[h] for h in order if day.get(h)), default=None)
        common = frozenset.intersection(*(cands[h]["names"] for h in order))
        groups.append((gid, best, len(order), saved, date[:10] if date else None, date, far[gid], int(bool(common))))
        for r, h in enumerate(order):
            members.append((h, gid, r, int(r == 0), why if r == 0 else None))
    con.execute("DELETE FROM main.dup_members")
    con.execute("DELETE FROM main.dup_groups")
    con.executemany("INSERT INTO main.dup_groups VALUES (?, ?, ?, ?, ?, ?, ?, ?)", groups)
    con.executemany("INSERT INTO main.dup_members VALUES (?, ?, ?, ?, ?)", members)
    return len(groups)


def build(con, oldest, plausible, log):
    """Find near duplicates for the catalog cache. Call inside the catalog transaction."""
    from ..db import get_meta, thumbs_dir
    t0 = time.time()
    cands = candidates(con, oldest, plausible, thumbs_dir(get_meta(con, "inventory")))
    pairs, rejected, _ = find(cands)
    store(con, cands, pairs)
    n = regroup(con)
    extra = con.execute("SELECT COUNT(*) FROM main.dup_members WHERE best = 0").fetchone()[0]
    log("Near duplicates: %d groups, %d extra versions, from %d photos (%d pairs kept apart: %s) (%.1f s)."
        % (n, extra, len(cands), sum(rejected.values()),
           ", ".join("%s %d" % kv for kv in sorted(rejected.items())) or "none", time.time() - t0))
    return n


# ---------------------------------------------------------------- decisions

def decide(con, h, action):
    """Keep ``h`` as the best version of its group, take it out of its group ('separate'), or reset (None)."""
    if action not in ("keep", "separate", None):
        raise ValueError("unknown action %r" % action)
    with con:
        if action is None:
            con.execute("DELETE FROM main.dup_decisions WHERE hash = ?", (h,))
        else:
            con.execute("INSERT INTO main.dup_decisions VALUES (?, ?, ?) ON CONFLICT(hash) DO UPDATE SET "
                        "action = excluded.action, decided_at = excluded.decided_at", (h, action, time.time()))
        regroup(con)


# ---------------------------------------------------------------- queries

SORTS = {"date": "g.date IS NULL, g.date, g.id",
         "saved": "g.saved DESC, g.id",
         "versions": "g.members DESC, g.saved DESC, g.id",
         "distance": "g.distance DESC, g.members DESC, g.id"}
NAMES = {None: "1", "": "1", "same": "g.same_name = 1", "different": "g.same_name = 0"}
GROUP_COLS = "g.id, g.best, g.members, g.saved, g.date, g.distance, g.same_name"


def summary(con):
    g = con.execute("SELECT COUNT(*), COALESCE(SUM(members), 0), COALESCE(SUM(saved), 0) FROM main.dup_groups"
                    ).fetchone()
    sep = con.execute("SELECT COUNT(*) FROM main.dup_decisions WHERE action = 'separate'").fetchone()[0]
    kept = con.execute("SELECT COUNT(*) FROM main.dup_decisions WHERE action = 'keep'").fetchone()[0]
    # Exact duplicates: one asset, several copies (nothing to decide, only where they are).
    ex = con.execute("SELECT COUNT(*), COALESCE(SUM(n - 1), 0), COALESCE(SUM((n - 1) * size), 0) FROM "
                     "(SELECT COUNT(*) AS n, MAX(size) AS size FROM inv.media_instances GROUP BY hash) "
                     "WHERE n > 1").fetchone()
    same = con.execute("SELECT COUNT(*) FROM main.dup_groups WHERE same_name = 1").fetchone()[0]
    return {"groups": g[0], "assets": g[1], "extra": g[1] - g[0], "saved": g[2], "same_name": same,
            "decisions": {"keep": kept, "separate": sep},
            "exact": {"assets": ex[0], "copies": ex[1], "bytes": ex[2]},
            "max_distance": MAX_DISTANCE}


MEMBER_FIELDS = ("hash", "kind", "format", "size", "width", "height", "date_taken", "date_offset", "gps_lat",
                 "gps_lon", "make", "model", "software", "dhash", "thumb")


def _members(con, gid):
    from .catalog import camera_name
    rows = con.execute(
        "SELECT d.rank, d.best, d.reason, %s, a.date, a.date_source, a.camera, a.copies, a.sort_path, "
        "x.action FROM main.dup_members d JOIN inv.media m ON m.hash = d.hash "
        "LEFT JOIN main.cat_assets a ON a.hash = d.hash LEFT JOIN main.dup_decisions x ON x.hash = d.hash "
        "WHERE d.grp = ? ORDER BY d.rank" % ", ".join("m." + f for f in MEMBER_FIELDS), (gid,)).fetchall()
    out = []
    for r in rows:
        m = dict(zip(MEMBER_FIELDS, r[3:3 + len(MEMBER_FIELDS)]))
        date, dsrc, camera, copies, path, action = r[3 + len(MEMBER_FIELDS):]
        lat, lon = m["gps_lat"], m["gps_lon"]
        has_gps = lat is not None and lon is not None and not (lat == 0 and lon == 0)
        out.append({"hash": m["hash"], "rank": r[0], "best": bool(r[1]), "reason": r[2], "kind": m["kind"],
                    "format": m["format"], "size": m["size"], "width": m["width"], "height": m["height"],
                    "date_taken": m["date_taken"], "date": date, "date_source": dsrc,
                    "camera": camera or camera_name(m["make"], m["model"]), "software": m["software"],
                    "gps": [m["gps_lat"], m["gps_lon"]] if has_gps else None,
                    "dhash": m["dhash"], "thumb": bool(m["thumb"]), "copies": copies or 0, "path": path,
                    "decision": action})
    best = out[0] if out else None
    for x in out:
        x["distance"] = (parse_dhash(x["dhash"]) ^ parse_dhash(best["dhash"])).bit_count() \
            if best and x["dhash"] and best["dhash"] else None
    return out


def merged(members):
    """The metadata the kept version would end with: its own, completed from the other versions.

    Each field says which version it comes from (None: the kept version itself). Applied at export (M3).
    """
    out = {}
    for field, has in (("date", lambda x: x["date_taken"]), ("gps", lambda x: x["gps"]),
                       ("camera", lambda x: x["camera"])):
        src = next((x for x in members if has(x)), None)
        out[field] = {"value": has(src), "from": None if src is members[0] else src["hash"]} if src else None
    return out


def _group(con, row):
    gid, best, n, saved, date, far, same = row
    members = _members(con, gid)
    return {"id": gid, "best": best, "members": members, "count": n, "saved": saved, "date": date,
            "max_distance": far, "same_name": bool(same), "merged": merged(members) if members else None}


def groups(con, sort="date", offset=0, limit=50, names=None):
    """A page of groups. ``names``: 'same' (one file name shared by every version), 'different', or None."""
    if sort not in SORTS:
        raise ValueError("unknown sort %r" % sort)
    if names not in NAMES:
        raise ValueError("unknown names filter %r" % names)
    rows = con.execute("SELECT %s FROM main.dup_groups g WHERE %s ORDER BY %s LIMIT ? OFFSET ?"
                       % (GROUP_COLS, NAMES[names], SORTS[sort]), (limit, offset)).fetchall()
    return [_group(con, r) for r in rows]


def group_of(con, h):
    """The group an asset belongs to, or None."""
    row = con.execute("SELECT %s FROM main.dup_groups g JOIN main.dup_members d ON d.grp = g.id "
                      "WHERE d.hash = ?" % GROUP_COLS, (h,)).fetchone()
    return _group(con, row) if row else None


def membership(con, h):
    """Short form for the viewer: group size, whether this is the kept version, and the user's decision."""
    row = con.execute("SELECT d.grp, d.best, g.members, g.best FROM main.dup_members d "
                      "JOIN main.dup_groups g ON g.id = d.grp WHERE d.hash = ?", (h,)).fetchone()
    dec = con.execute("SELECT action FROM main.dup_decisions WHERE hash = ?", (h,)).fetchone()
    if row is None:
        return {"group": None, "decision": dec[0] if dec else None}
    return {"group": row[0], "best": bool(row[1]), "versions": row[2], "kept": row[3],
            "decision": dec[0] if dec else None}


def separated(con):
    """Photos the user took out of their group, newest decision first."""
    return [{"hash": h, "decided_at": t, "thumb": bool(th)} for h, t, th in con.execute(
        "SELECT x.hash, x.decided_at, m.thumb FROM main.dup_decisions x LEFT JOIN inv.media m ON m.hash = x.hash "
        "WHERE x.action = 'separate' ORDER BY x.decided_at DESC")]
