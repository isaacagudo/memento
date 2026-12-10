"""People, phase 1 (ADR 0017): the faces of every photo, and a tree that groups the faces that look alike.

A scan finds the faces of the photos (a range of dates first, from its middle outwards; photos without a date
last, folder by folder) with the same analysis the viewer uses (engines/faces.py), through the runner that
restores. It writes nothing but memento.db and memento's cache, it can stop and go on later (each photo analysed
is recorded in face_scans), and it waits while a restoration is queued or running.

The tree joins faces from the most similar pair to the least, like single linkage, with two rules that keep
different people apart: two branches join only when their faces are, on average, similar enough (``cohesion``:
the mean of every pair, exact and cheap from the sums of the unit vectors), and never when they hold two faces of
the same photo. Each merge keeps the pair of faces that made it, so the merges of a group form a chain of pairs
between any two of its faces: the reason they are together. Nothing here is a decision: the tree is rebuilt as a
whole from the faces, and its group numbers change at each build. Confirming, naming and undoing come in phase 2.
"""

import collections
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .. import db as mdb
from . import face_detail, face_kinds
from . import faces as fx
from . import rotations

log = logging.getLogger("memento.people")

LINK = 0.50             # a pair of faces less similar than this never joins two branches: solid groups first; the
                        # owner merges groups of one person by hand (a child growing up)
COHESION = 0.30         # two branches join only if their faces are, on average, at least this similar
SURE = 0.50             # a merge this similar is "sure"; from fx.SAME (0.363) "probable"; below, "doubtful"
K_NEAR = 10             # neighbours of each face: its most similar faces anywhere,
K_OTHER = 10            # and on other days (else a person's many faces of one party hide those of other years)
BLOCK = 512             # faces compared at once (BLOCK x every face, float32)
REPRESENTATIVES = 6
PREFETCH = 3            # photos read ahead while one is analysed
BUSY_SECONDS = 5        # while a restoration runs, the scan asks again this often
MAX_UNREACHABLE = 25    # photos in a row without a reachable copy stop the scan (the backups are not mounted)


def strength(sim):
    return "sure" if sim >= SURE else "probable" if sim >= fx.SAME else "doubtful"


# Faces the tree compares. A poor face's identity vector says little about who it is, and poor faces look alike
# to each other: false detections (a wheel, an animal), dark faces on black backgrounds and faces lying down end up
# in groups of their own. They are left out of the tree, counted by reason.
MIN_SCORE = 0.60        # detector confidence (faces are kept from 0.6): poorer faces are only leaves anyway
MIN_PX = 20             # face width in the analysed picture (at most 1,600 px on its longest side)
MIN_SHARPNESS = 15.0    # Laplacian variance of the aligned face: lower is a blurred or very dark face
MAX_ROLL = 30.0         # degrees of the eye line: more is a face lying down or upside down
MAX_YAW = 0.45          # nose offset along the eye line: more is a face in profile
MIN_DETAIL = 20         # effective width (face_detail): less is a face with too little real detail to compare
CORE_DETAIL = 24        # and the core needs at least this much
MIN_PERSON = 0.50       # CLIP: a face less likely a real person than this is a statue, a painting, an animal...
MAX_COVERED = 0.70      # CLIP: a face more likely covered (sunglasses, a mask, a hand) is never in the core
CORE_SCORE = 0.90       # the core of the tree: faces the detector is this sure of,
CORE_QUALITY = 0.50     # and this good (size in the analysed picture, sharpness, frontal: faces.quality)
ATTACH = 0.50           # any other face only joins a group of 2 core faces or more, at least this similar to one
CORE_VOTES = 2          # two branches of the core join only if this many pairs across them are at least fx.SAME
                        # similar (two single faces: their own pair): one pair alone does not carry a face in
ATTACH_VOTES = 2        # and only if this many of its nearest core faces (from fx.SAME) are of that group, twice as
                        # many as of any other group: one lucky pair is not enough
MAX_LOOKALIKES = 30     # faces of other photos that have it among their K_NEAR nearest, below SURE: more is a
                        # "face like everyone's" (an object, a statue, a blur) that would glue different people


GATE = {"min_score": MIN_SCORE, "min_px": MIN_PX, "min_sharpness": MIN_SHARPNESS, "max_roll": MAX_ROLL,
        "max_yaw": MAX_YAW, "max_lookalikes": MAX_LOOKALIKES, "core_score": CORE_SCORE, "core_quality": CORE_QUALITY,
        "attach": ATTACH, "attach_votes": ATTACH_VOTES, "core_votes": CORE_VOTES, "min_person": MIN_PERSON, "max_covered": MAX_COVERED,
        "min_detail": MIN_DETAIL, "core_detail": CORE_DETAIL}
LIKE_MANY = "like many faces"
NOT_PERSON = "not a person"
LOW_DETAIL = "low detail"
REASONS = (NOT_PERSON, "sideways", "tilted", "unsure", "small", LOW_DETAIL, "blurred or dark", "profile", LIKE_MANY)


def analysed_px(px, width, height):
    """Face width in the picture analysed (the preview, at most 1,600 px on its longest side)."""
    side = max(width or 0, height or 0)
    return None if px is None else px * (min(1.0, 1600 / side) if side else 1.0)


def left_out(score, px, width, height, sharpness, yaw, roll, gate=None, kind=None, detail=None):
    """Why a face is not compared (None: it is). gate: thresholds other than GATE's; kind: what CLIP sees in it
    (face_kinds.scores), if it looked; detail: its effective width (face_detail), if measured."""
    g = dict(GATE, **(gate or {}))
    if kind is not None and kind["person"] < g["min_person"]:
        return NOT_PERSON
    if roll is not None and 45 < abs(roll) < 135:
        return "sideways"            # its photo needs turning (memento autorotate)
    if roll is not None and abs(roll) > g["max_roll"]:
        return "tilted"
    if score is not None and score < g["min_score"]:
        return "unsure"
    apx = analysed_px(px, width, height)
    if apx is not None and apx < g["min_px"]:
        return "small"
    if detail is not None and detail < g["min_detail"]:
        return LOW_DETAIL
    if sharpness is not None and sharpness < g["min_sharpness"]:
        return "blurred or dark"
    if yaw is not None and abs(yaw) > g["max_yaw"]:
        return "profile"
    return None


def date_range(start=None, end=None):
    """('YYYY-MM-DD', 'YYYY-MM-DD') from years, months or days; either may be None."""
    def norm(s, last):
        if not s:
            return None
        s = str(s).strip()
        parts = s.split("-")
        if not all(p.isdigit() for p in parts) or len(parts[0]) != 4 or len(parts) > 3:
            raise ValueError("dates are YYYY, YYYY-MM or YYYY-MM-DD: %r" % s)
        if len(parts) == 1:
            return s + ("-12-31" if last else "-01-01")
        if len(parts) == 2:
            return "%s-%02d" % (s, 31 if last else 1)          # compared as text: no day is after "-31"
        return s
    lo, hi = norm(start, False), norm(end, True)
    if lo and hi and lo > hi:
        raise ValueError("the range ends before it starts")
    return lo, hi


# ---- the scan ----

def candidates(con, start=None, end=None, everything=False, retry=False):
    """Hashes of the photos whose faces are not known yet, in scan order: dated ones from the middle of the range
    (of every date, without one) outwards; then, without a range, the undated ones folder by folder. Photos
    analysed at another rotation count as not known; failed ones only with retry. Personal photos only unless
    everything."""
    lo, hi = date_range(start, end)
    cond, args = ["a.kind IN ('image', 'raw')"], []
    if not everything:
        cond.append("a.nonpersonal = 0")
    if lo or hi:
        cond.append("a.day IS NOT NULL")
    if lo:
        cond.append("a.day >= ?")
        args.append(lo)
    if hi:
        cond.append("a.day <= ?")
        args.append(hi)
    rows = con.execute(
        "SELECT a.hash, a.date, a.sort_path, s.rotation, s.error, COALESCE(t.turns, 0) FROM main.cat_assets a "
        "LEFT JOIN main.face_scans s ON s.hash = a.hash AND s.job = 0 "
        "LEFT JOIN main.rotations t ON t.hash = a.hash WHERE %s" % " AND ".join(cond), args).fetchall()
    todo = [r for r in rows if r[3] is None or (r[4] and retry) or (not r[4] and r[3] != r[5])]
    dated = [r for r in todo if r[1]]
    undated = [] if (lo or hi) else sorted((r for r in todo if not r[1]), key=lambda r: (r[2] or "", r[0]))
    if dated:
        if lo or hi:
            a = fx._date((lo or min(r[1] for r in dated))[:10] + " 00:00:00")
            b = fx._date((hi or max(r[1] for r in dated))[:10] + " 23:59:59")
        else:
            ds = sorted(r[1] for r in dated)
            a = b = fx._date(ds[len(ds) // 2])
        center = a + (b - a) / 2
        dated.sort(key=lambda r: (abs(((fx._date(r[1]) or center) - center).total_seconds()), r[0]))
    return [r[0] for r in dated + undated]


def counts(con, everything=False):
    """How far the scan is: photos, photos analysed (or failed), faces of the original photos."""
    cond = "a.kind IN ('image', 'raw')" + ("" if everything else " AND a.nonpersonal = 0")
    photos, scanned, failed = con.execute(
        "SELECT COUNT(*), COUNT(s.hash) - COUNT(s.error), COUNT(s.error) FROM main.cat_assets a "
        "LEFT JOIN main.face_scans s ON s.hash = a.hash AND s.job = 0 WHERE %s" % cond).fetchone()
    n_faces = con.execute("SELECT COUNT(*) FROM main.faces WHERE job = 0").fetchone()[0]
    return {"photos": photos, "scanned": scanned, "failed": failed, "faces": n_faces}


def _restoring(con):
    return con.execute("SELECT 1 FROM main.res_jobs WHERE status IN ('queued', 'running') LIMIT 1").fetchone() \
        is not None


def scan(con, index, todo, progress=None, stop=None, wait=None, log=print):
    """Analyse the photos of 'todo' (hashes) through the face index's runner. The next photos are read while one
    is analysed (previews are not cached: a scan of every photo would fill the cache). Waits, without counting,
    while a restoration is queued or running or the runner is not ready (wait(reason) is told). progress(stats)
    after each photo; stop() true ends early. Returns the numbers."""
    stop = stop or (lambda: False)
    stats = {"done": 0, "faces": 0, "failed": 0, "total": len(todo), "stopped": False, "started": time.time()}
    local = threading.local()

    def read(h):
        c = getattr(local, "con", None)
        if c is None:
            c = local.con = mdb.connect(index.db_path)
        return index.picture(c, h, keep=False)

    def pause():
        while not stop():
            why = "a restoration goes first" if _restoring(con) else None
            if why is None:
                ready = getattr(index.runner, "ready", None)
                why = ready() if ready else None
            if why is None:
                if wait:
                    wait(None)
                return
            if wait:
                wait(why)
            time.sleep(BUSY_SECONDS)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="people-read") as pool:
        ahead = collections.deque()
        nxt = unreachable = 0
        while nxt < len(todo) or ahead:
            while nxt < len(todo) and len(ahead) < PREFETCH:
                ahead.append((todo[nxt], pool.submit(read, todo[nxt])))
                nxt += 1
            h, fut = ahead.popleft()
            pause()
            if stop():
                stats["stopped"] = True
                for _, f in ahead:
                    f.cancel()
                break
            try:
                picture = fut.result()
            except Exception as err:  # noqa: BLE001  a picture that cannot be decoded: recorded, the scan goes on
                picture = None
                stats["failed"] += 1
                log("faces of %s…: %s: %s" % (h[:12], type(err).__name__, err))
                index._record(con, h, 0, rotations.get(con, h), None, "%s: %s" % (type(err).__name__, err))
            unreachable = unreachable + 1 if picture is not None and picture[0] is None else 0
            if unreachable >= MAX_UNREACHABLE:
                raise OSError("no copy of the last %d photos is reachable: are the backups mounted?" % unreachable)
            if picture is not None:
                try:
                    index.scan_photo(con, h, picture=picture)   # no copy reachable: recorded there
                    stats["faces"] += con.execute("SELECT faces FROM main.face_scans WHERE hash = ? AND job = 0",
                                                  (h,)).fetchone()[0] or 0
                except Exception as err:  # noqa: BLE001  the runner failed: not recorded, the next scan tries again
                    stats["failed"] += 1
                    log("faces of %s…: %s: %s" % (h[:12], type(err).__name__, err))
            stats["done"] += 1
            if progress:
                progress(dict(stats))
    stats["seconds"] = round(time.time() - stats.pop("started"), 1)
    return stats


# ---- the tree ----

def _load(con, gate=None):
    """Faces of the original photos that can be compared: ids, unit vectors, photo, day key, date, quality."""
    import numpy as np

    rows = con.execute(
        "SELECT f.id, f.hash, f.embedding, f.px, f.sharpness, f.yaw, f.roll, a.date, a.day, f.score, a.width, "
        "a.height FROM main.faces f JOIN main.cat_assets a ON a.hash = f.hash WHERE f.job = 0 ORDER BY f.id").fetchall()
    out = collections.Counter()
    kept = []
    kinds = face_kinds.scores(con)
    details = face_detail.values(con)
    for r in rows:
        why = left_out(r[9], r[3], r[10], r[11], r[4], r[5], r[6], gate, kinds.get(r[0]), details.get(r[0])) \
            if r[2] and len(r[2]) == 512 else "no vector"
        if why:
            out[why] += 1
        else:
            kept.append(r)
    rows = kept
    ids = [r[0] for r in rows]
    vecs = np.stack([np.frombuffer(r[2], np.float32) for r in rows]) if rows else np.zeros((0, 128), np.float32)
    photo = {h: i for i, h in enumerate(sorted({r[1] for r in rows}))}
    day = {}
    pid = np.array([photo[r[1]] for r in rows], np.int64)
    did = np.array([day.setdefault(r[8] or "?" + r[1], len(day)) for r in rows], np.int64)
    g = dict(GATE, **(gate or {}))
    meta = [{"hash": r[1], "date": r[7], "quality": fx.quality(r[3], r[4], r[5]),
             "core": (r[9] is None or r[9] >= g["core_score"])
             and (r[0] not in kinds or kinds[r[0]]["covered"] <= g["max_covered"])
             and details.get(r[0], 99) >= g["core_detail"]
             and fx.quality(analysed_px(r[3], r[10], r[11]), r[4], r[5]) >= g["core_quality"]} for r in rows]
    return ids, vecs, pid, did, meta, dict(out)


def _neighbours(vecs, pid, did, link):
    """Pairs (i, j, similarity) with i < j, most similar first: each face with its K_NEAR most similar faces and
    its K_OTHER most similar ones of other days, at least 'link' similar, never two faces of one photo."""
    import numpy as np

    n = len(vecs)
    if n < 2:
        return []
    keys, sims = [], []
    for s in range(0, n, BLOCK):
        e = min(n, s + BLOCK)
        S = vecs[s:e] @ vecs.T
        S[pid[s:e, None] == pid[None, :]] = -2            # itself, and the other faces of its photo
        for k, same_day in ((K_NEAR, False), (K_OTHER, True)):
            if same_day:
                S[did[s:e, None] == did[None, :]] = -2
            k = min(k, n - 1)
            if k <= 0:
                continue
            top = np.argpartition(S, n - k, axis=1)[:, n - k:]
            val = np.take_along_axis(S, top, axis=1)
            rows = np.repeat(np.arange(s, e), top.shape[1])
            cols, vals = top.reshape(-1), val.reshape(-1)
            ok = vals >= link
            i, j = np.minimum(rows[ok], cols[ok]), np.maximum(rows[ok], cols[ok])
            keys.append(i.astype(np.int64) * n + j)
            sims.append(vals[ok])
    keys, sims = np.concatenate(keys), np.concatenate(sims)
    keys, first = np.unique(keys, return_index=True)
    sims = sims[first]
    order = np.lexsort((keys, -sims))
    return [(int(k // n), int(k % n), float(v)) for k, v in zip(keys[order], sims[order])]


def _lookalikes(vecs, pid, link):
    """For each face, how many faces of other photos have it among their K_NEAR most similar faces while not
    surely the same person (link <= similarity < SURE). About K_NEAR on average; a face that looks a little like
    everyone (an object, a statue, a mask, a blur near the middle of every face) gathers many more. The most
    typical face of a person gathers many too, but surely similar ones, which are not counted."""
    import numpy as np

    n = len(vecs)
    counts = np.zeros(n, np.int64)
    k = min(K_NEAR, n - 1)
    if k <= 0:
        return counts
    for s in range(0, n, BLOCK):
        e = min(n, s + BLOCK)
        S = vecs[s:e] @ vecs.T
        S[pid[s:e, None] == pid[None, :]] = -2
        top = np.argpartition(S, n - k, axis=1)[:, n - k:]
        val = np.take_along_axis(S, top, axis=1)
        ok = (val >= link) & (val < SURE)
        counts += np.bincount(top[ok], minlength=n)
    return counts


def _attachments(vecs, pid, core, attach):
    """(face not in the core, core face, similarity) for each face outside the core and its K_NEAR most similar core
    faces of other photos, at least 'attach' similar (the candidates that vote); most similar first."""
    import numpy as np

    weak, good = np.flatnonzero(~core), np.flatnonzero(core)
    k = min(K_NEAR, len(good))
    out = []
    if not len(weak) or k <= 0:
        return out
    for s in range(0, len(weak), BLOCK):
        w = weak[s:s + BLOCK]
        S = vecs[w] @ vecs[good].T
        S[pid[w, None] == pid[None, good]] = -2
        top = np.argpartition(S, S.shape[1] - k, axis=1)[:, S.shape[1] - k:]
        val = np.take_along_axis(S, top, axis=1)
        for r, c in zip(*np.nonzero(val >= attach)):
            out.append((int(w[r]), int(good[top[r, c]]), float(val[r, c])))
    out.sort(key=lambda e: -e[2])
    return out


def settings(con):
    """The link, cohesion and gate of the last tree (the defaults without one): a scan builds the tree again with
    them, so thresholds tried by hand stay until changed."""
    info = tree_info(con) or {}
    return {"link": info.get("link", LINK), "cohesion": info.get("cohesion", COHESION),
            "gate": dict(GATE, **info.get("gate", {}))}


def build(con, link=LINK, cohesion=COHESION, gate=None, log=None):
    """Rebuild the tree from every face of the original photos (replacing the last one). Returns its numbers.
    gate: thresholds of the faces that can be compared, other than GATE's."""
    import numpy as np

    t0 = time.time()
    gate = dict(GATE, **(gate or {}))
    unknown = set(gate) - set(GATE)
    if unknown:
        raise ValueError("unknown thresholds: %s" % ", ".join(sorted(unknown)))
    ids, vecs, pid, did, meta, out = _load(con, gate)
    like = _lookalikes(vecs, pid, fx.POSSIBLE)
    many = {ids[i]: int(c) for i, c in enumerate(like) if c > gate["max_lookalikes"]}
    if many:
        keep = np.array([c <= gate["max_lookalikes"] for c in like])
        idx = np.flatnonzero(keep)
        ids, meta = [ids[i] for i in idx], [meta[i] for i in idx]
        vecs, pid, did = vecs[keep], pid[keep], did[keep]
        out[LIKE_MANY] = len(many)
    n = len(ids)
    core = np.array([m["core"] for m in meta], bool)
    cidx = np.flatnonzero(core)
    edges = [(int(cidx[i]), int(cidx[j]), s) for i, j, s in _neighbours(vecs[core], pid[core], did[core], link)]
    parent = list(range(n))
    size = [1] * n
    sums = vecs.astype(np.float64)
    csums = sums * core[:, None]     # of the core faces only: the other faces never steer a group
    csize = core.astype(np.int64)
    photos = [{int(p)} for p in pid]
    dates = [(m["date"], m["date"]) for m in meta]
    top = [None] * n             # root face -> its top merge (None: a single face)
    face_node = [None] * n
    nodes = []
    refused = collections.Counter()

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j, s, c):
        ri, rj = root(i), root(j)
        node = len(nodes) + 1
        ds = [d for d in (*dates[ri], *dates[rj]) if d]
        nodes.append({"id": node, "parent": None, "a": ids[i], "b": ids[j], "sim": round(s, 4),
                      "cohesion": round(c, 4), "size": size[ri] + size[rj], "first": min(ds) if ds else None,
                      "last": max(ds) if ds else None, "_face": i})
        for r in (ri, rj):
            if top[r] is None:
                face_node[r] = node
            else:
                nodes[top[r] - 1]["parent"] = node
        big, small = (ri, rj) if size[ri] >= size[rj] else (rj, ri)
        parent[small] = big
        size[big] += size[small]
        sums[big] += sums[small]
        pa, pb = sorted((photos[ri], photos[rj]), key=len)
        pb |= pa
        photos[small] = None
        photos[big] = pb
        csums[big] += csums[small]
        csize[big] += csize[small]
        dates[big] = (nodes[-1]["first"], nodes[-1]["last"])
        top[big] = node
        branch[big] += branch[small]
        branch[small] = None

    # 1. the core: good faces, from the most similar pair down
    branch = [[i] for i in range(n)]
    sure_near = collections.defaultdict(list)          # pairs at least fx.SAME similar: the votes between branches
    for i, j, s in edges:
        if s >= fx.SAME:
            sure_near[i].append(j)
            sure_near[j].append(i)

    def votes(ra, rb, need):
        small, big = (ra, rb) if size[ra] <= size[rb] else (rb, ra)
        k = 0
        for f in branch[small]:
            for g in sure_near[f]:
                if root(g) == big:
                    k += 1
                    if k >= need:
                        return True
        return False

    for i, j, s in edges:
        ri, rj = root(i), root(j)
        if ri == rj:
            continue
        a, b = (ri, rj) if len(photos[ri]) <= len(photos[rj]) else (rj, ri)
        if not photos[a].isdisjoint(photos[b]):
            refused["same photo"] += 1
            continue
        c = float(sums[ri] @ sums[rj]) / (size[ri] * size[rj])
        if c < cohesion:
            refused["cohesion"] += 1
            continue
        if size[ri] + size[rj] > 2 and not votes(ri, rj, gate["core_votes"]):
            refused["few votes"] += 1
            continue
        merge(i, j, s, c)

    # 2. every other face joins a group of 2 core faces or more as a leaf, or stays alone: it never joins another
    # such face, starts a group or bridges two. Its nearest core faces vote: the group needs attach_votes of them,
    # twice as many as any other group, and one at least 'attach' like it.
    attached = 0
    near = collections.defaultdict(list)
    for w, i, s in _attachments(vecs, pid, core, fx.SAME):
        near[w].append((i, s))
    for w in sorted(near, key=lambda w: -near[w][0][1]):
        votes = collections.Counter(root(i) for i, _ in near[w] if csize[root(i)] >= 2)
        if not votes:
            continue
        (ri, v1), *rest = votes.most_common()
        if v1 < gate["attach_votes"] or v1 < 2 * (rest[0][1] if rest else 0):
            refused["few votes"] += 1
            continue
        i, s = max((x for x in near[w] if root(x[0]) == ri), key=lambda x: x[1])
        if s < gate["attach"]:
            refused["few votes"] += 1
            continue
        if int(pid[w]) in photos[ri]:
            refused["same photo"] += 1
            continue
        c = float(csums[ri] @ vecs[w]) / csize[ri]
        if c < cohesion:
            refused["cohesion"] += 1
            continue
        merge(i, w, s, c)
        attached += 1

    # groups: every tree of two faces or more, numbered by size
    members = collections.defaultdict(list)
    for i in range(n):
        members[root(i)].append(i)
    roots = sorted((r for r in members if size[r] > 1), key=lambda r: (-size[r], dates[r][0] or "~", top[r]))
    gid = {r: k + 1 for k, r in enumerate(roots)}
    groups = []
    for r in roots:
        m = members[r]
        cen = sums[r] / max(float(np.linalg.norm(sums[r])), 1e-9)
        central = vecs[m] @ cen
        rank = sorted(range(len(m)), key=lambda k: -(float(central[k]) + 0.5 * meta[m[k]]["quality"]))
        nsz = size[r]
        groups.append({"id": gid[r], "root": top[r], "size": nsz, "photos": len({int(pid[i]) for i in m}),
                       "first": dates[r][0], "last": dates[r][1],
                       "cohesion": round((float(sums[r] @ sums[r]) - nsz) / (nsz * (nsz - 1)), 4),
                       "faces": [ids[m[k]] for k in rank[:REPRESENTATIVES]]})
    weakest = collections.defaultdict(lambda: 1.0)
    for nd in nodes:
        nd["grp"] = gid[root(nd.pop("_face"))]
        weakest[nd["grp"]] = min(weakest[nd["grp"]], nd["sim"])
    for g in groups:
        g["weakest"] = round(weakest[g["id"]], 4)

    con.execute("DELETE FROM main.ppl_nodes")
    con.execute("DELETE FROM main.ppl_faces")
    con.execute("DELETE FROM main.ppl_groups")
    con.executemany("INSERT INTO main.ppl_nodes(id, parent, grp, a, b, sim, cohesion, size, first, last) "
                    "VALUES (:id, :parent, :grp, :a, :b, :sim, :cohesion, :size, :first, :last)", nodes)
    con.executemany("INSERT INTO main.ppl_faces(face, node, grp) VALUES (?, ?, ?)",
                    [(ids[i], face_node[i], gid.get(root(i))) for i in range(n)])
    con.executemany("INSERT INTO main.ppl_groups(id, root, size, photos, first, last, cohesion, weakest, faces) "
                    "VALUES (:id, :root, :size, :photos, :first, :last, :cohesion, :weakest, :faces)",
                    [dict(g, faces=json.dumps(g["faces"])) for g in groups])
    info = {"built": time.time(), "faces": n, "groups": len(groups), "grouped": sum(g["size"] for g in groups),
            "pairs": len(edges), "refused": dict(refused), "link": link, "cohesion": cohesion, "gate": gate, "left_out": out,
            "lookalikes": many, "core": int(core.sum()), "attached": attached, "most_lookalikes": sorted((int(c) for c in like), reverse=True)[:5],
            "last_face": con.execute("SELECT MAX(id) FROM main.faces").fetchone()[0] or 0,
            "seconds": round(time.time() - t0, 2)}
    mdb.set_meta(con, "people_tree", json.dumps(info))
    con.commit()
    if log:
        log("tree of %d faces: %d groups in %.1f s" % (n, len(groups), info["seconds"]))
    return info


# ---- reading the tree ----

def tree_info(con):
    raw = mdb.get_meta(con, "people_tree")
    info = json.loads(raw) if raw else None
    if info:
        # faces found since the build: the tree is behind
        info["new_faces"] = con.execute("SELECT COUNT(*) FROM main.faces WHERE job = 0 AND id > ?",
                                        (info.get("last_face", 0),)).fetchone()[0]
        info.setdefault("left_out", {})
        info["gate"] = dict(GATE, **info.get("gate", {}))
        info.pop("lookalikes", None)          # the faces left out as like many (left_out_faces reads them)
    return info


def _group_row(r):
    return {"id": r[0], "root": r[1], "size": r[2], "photos": r[3], "first": r[4], "last": r[5], "cohesion": r[6],
            "weakest": r[7], "faces": json.loads(r[8] or "[]"), "strength": strength(r[7] if r[7] is not None else 0)}


GROUP_COLS = "id, root, size, photos, first, last, cohesion, weakest, faces"


def groups(con, offset=0, limit=60, min_size=3):
    rows = con.execute("SELECT %s FROM main.ppl_groups WHERE size >= ? ORDER BY id LIMIT ? OFFSET ?" % GROUP_COLS,
                       (min_size, limit, offset)).fetchall()
    total = con.execute("SELECT COUNT(*) FROM main.ppl_groups WHERE size >= ?", (min_size,)).fetchone()[0]
    pairs = con.execute("SELECT COUNT(*) FROM main.ppl_groups WHERE size < ?", (min_size,)).fetchone()[0]
    items = [_group_row(r) for r in rows]
    info = _faces_info(con, [f for g in items for f in g["faces"]])
    for g in items:
        g["faces"] = [info[f] for f in g["faces"] if f in info]
    return {"total": total, "smaller": pairs, "items": items}


def _faces_info(con, face_ids):
    out = {}
    for r in con.execute(
            "SELECT f.id, f.hash, a.date, f.px, f.sharpness, f.yaw, COALESCE(t.turns, 0) FROM main.faces f "
            "LEFT JOIN main.cat_assets a ON a.hash = f.hash LEFT JOIN main.rotations t ON t.hash = f.hash "
            "WHERE f.id IN (SELECT value FROM json_each(?))", (json.dumps(list(face_ids)),)):
        out[r[0]] = {"id": r[0], "hash": r[1], "date": r[2], "px": r[3], "quality": fx.quality(r[3], r[4], r[5]),
                     "rotation": r[6]}
    return out


def group(con, gid):
    """A group with every merge (nodes) and face, for the tree view. A node's two sides are the nodes whose
    parent it is and the faces it took in."""
    r = con.execute("SELECT %s FROM main.ppl_groups WHERE id = ?" % GROUP_COLS, (gid,)).fetchone()
    if r is None:
        raise LookupError("no group %s in the tree (it is numbered again at each build)" % gid)
    g = _group_row(r)
    nodes = [{"id": n[0], "parent": n[1], "a": n[2], "b": n[3], "sim": n[4], "cohesion": n[5], "size": n[6],
              "first": n[7], "last": n[8], "strength": strength(n[4])}
             for n in con.execute("SELECT id, parent, a, b, sim, cohesion, size, first, last FROM main.ppl_nodes "
                                  "WHERE grp = ? ORDER BY id", (gid,))]
    members = con.execute("SELECT face, node FROM main.ppl_faces WHERE grp = ?", (gid,)).fetchall()
    info = _faces_info(con, [m[0] for m in members])
    faces_out = [dict(info[f], node=nd) for f, nd in members if f in info]
    faces_out.sort(key=lambda f: (f["date"] or "~", f["id"]))
    return dict(g, nodes=nodes, faces=faces_out, representatives=g["faces"])


def path(con, face_id, to=None):
    """Why a face is in its group: the chain of pairs of faces, each pair a merge of the tree, from the face to
    'to' (default: the group's most representative face). [{face, hash, date, sim (with the next one)}]."""
    row = con.execute("SELECT grp FROM main.ppl_faces WHERE face = ?", (face_id,)).fetchone()
    if row is None:
        raise LookupError("this face is not in the tree: build it again")
    if row[0] is None:
        return {"group": None, "steps": []}
    gid = row[0]
    if to is None:
        to = json.loads(con.execute("SELECT faces FROM main.ppl_groups WHERE id = ?", (gid,)).fetchone()[0])[0]
    adj = collections.defaultdict(list)
    for a, b, s in con.execute("SELECT a, b, sim FROM main.ppl_nodes WHERE grp = ?", (gid,)):
        adj[a].append((b, s))
        adj[b].append((a, s))
    prev = {face_id: None}
    todo = collections.deque([face_id])
    while todo:
        x = todo.popleft()
        if x == to:
            break
        for y, s in adj[x]:
            if y not in prev:
                prev[y] = (x, s)
                todo.append(y)
    if to not in prev:
        raise LookupError("that face is in another group")
    chain = []
    x = to
    while x is not None:
        step = prev[x]
        chain.append((x, step[1] if step else None))
        x = step[0] if step else None
    chain.reverse()          # from face_id to 'to'; each similarity is with the step before it
    info = _faces_info(con, [c[0] for c in chain])
    steps = []
    for k, (f, _) in enumerate(chain):
        nxt = chain[k + 1][1] if k + 1 < len(chain) else None
        steps.append(dict(info[f], sim=nxt, strength=strength(nxt) if nxt is not None else None))
    return {"group": gid, "steps": steps}


def ungrouped(con, offset=0, limit=60):
    """Faces the tree left alone, best first (a good face alone is someone seen once, or a face to look at)."""
    ids = [r[0] for r in con.execute("SELECT face FROM main.ppl_faces WHERE grp IS NULL")]
    info = sorted(_faces_info(con, ids).values(), key=lambda f: (-f["quality"], f["id"]))
    return {"total": len(info), "items": info[offset:offset + limit]}


LEFT_OUT_VALUE = {      # what each reason is measured by, and which faces are nearest to coming in (first)
    "sideways": ("roll", lambda v: abs(abs(v) - 90)),
    "tilted": ("roll", lambda v: abs(v)),
    "unsure": ("score", lambda v: -v),
    "small": ("px", lambda v: -v),
    "blurred or dark": ("sharpness", lambda v: -v),
    "profile": ("yaw", lambda v: abs(v)),
    LIKE_MANY: ("lookalikes", lambda v: v),
    NOT_PERSON: ("person", lambda v: -v),
    LOW_DETAIL: ("detail", lambda v: -v),
}


def left_out_faces(con, reason, offset=0, limit=60, worst=False):
    """Faces the last tree left out for one reason, with the value that left them out: those nearest to the
    threshold first (worst=True: the poorest first), to judge whether the threshold is right."""
    if reason not in LEFT_OUT_VALUE:
        raise ValueError("reasons are: %s" % ", ".join(REASONS))
    gate = settings(con)["gate"]
    key, order = LEFT_OUT_VALUE[reason]
    found = []
    if reason == LIKE_MANY:
        raw = mdb.get_meta(con, "people_tree")
        many = json.loads(raw).get("lookalikes", {}) if raw else {}
        found = [(order(c), int(f), c) for f, c in many.items()]
    kinds = {} if reason == LIKE_MANY else face_kinds.scores(con)
    details = {} if reason == LIKE_MANY else face_detail.values(con)
    for r in () if reason == LIKE_MANY else con.execute(
            "SELECT f.id, f.score, f.px, a.width, a.height, f.sharpness, f.yaw, f.roll FROM main.faces f "
            "JOIN main.cat_assets a ON a.hash = f.hash WHERE f.job = 0 AND length(f.embedding) = 512"):
        if left_out(r[1], r[2], r[3], r[4], r[5], r[6], r[7], gate, kinds.get(r[0]), details.get(r[0])) == reason:
            value = {"roll": r[7], "score": r[1], "px": analysed_px(r[2], r[3], r[4]), "sharpness": r[5],
                     "yaw": r[6], "person": (kinds.get(r[0]) or {}).get("person"), "detail": details.get(r[0])}[key]
            found.append((order(value), r[0], value))
    found.sort(reverse=worst)
    page = found[offset:offset + limit]
    info = _faces_info(con, [f[1] for f in page])
    items = [dict(info[f[1]], value=round(f[2], 3), kind=(kinds.get(f[1]) or {}).get("kind"))
             for f in page if f[1] in info]
    threshold = {"sideways": None, "tilted": gate["max_roll"], "unsure": gate["min_score"], "small": gate["min_px"],
                 "blurred or dark": gate["min_sharpness"], "profile": gate["max_yaw"],
                 LIKE_MANY: gate["max_lookalikes"], NOT_PERSON: gate["min_person"],
                 LOW_DETAIL: gate["min_detail"]}[reason]
    return {"reason": reason, "measure": key, "threshold": threshold, "total": len(found), "items": items}


def summary(con):
    """Numbers only, for the command line and the view's header."""
    info = tree_info(con)
    sizes = [r[0] for r in con.execute("SELECT size FROM main.ppl_groups")]
    by_strength = collections.Counter(strength(r[0]) for r in con.execute("SELECT weakest FROM main.ppl_groups"))
    buckets = collections.Counter("2" if s == 2 else "3-9" if s < 10 else "10-99" if s < 100 else "100+"
                                  for s in sizes)
    top = [{"id": r[0], "size": r[1], "photos": r[2], "first": r[3], "last": r[4], "cohesion": r[5], "weakest": r[6]}
           for r in con.execute("SELECT id, size, photos, first, last, cohesion, weakest FROM main.ppl_groups "
                                "ORDER BY id LIMIT 5")]
    return {"tree": info, "groups": len(sizes), "sizes": dict(buckets), "strength": dict(by_strength),
            "largest": max(sizes) if sizes else 0, "top": top}


class Scanner:
    """One scan at a time in the background of ``memento serve``; the tree is built again when it ends."""

    def __init__(self, db_path, index, unavailable=""):
        self.db_path, self.index = db_path, index
        self.unavailable = unavailable or "no model runner: start memento serve with --worker or --models"
        self._lock = threading.Lock()
        self._thread = None
        self._stop = False
        self.current = None      # the scan's numbers while it goes on
        self.waiting = None      # why it waits (a restoration goes first, the worker does not answer)
        self.last = None
        self.building = False
        self.build_error = None

    def status(self):
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            return {"available": self.index.runner is not None,
                    "reason": None if self.index.runner else self.unavailable, "running": running,
                    "progress": dict(self.current) if running and self.current else None,
                    "waiting": self.waiting if running else None, "building": self.building,
                    "build_error": self.build_error, "last": self.last}

    def start(self, start=None, end=None, everything=False, retry=False):
        if self.index.runner is None:
            raise RuntimeError(self.unavailable)
        date_range(start, end)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("a scan is going on already")
            self._stop = False
            self.current = {"done": 0, "total": 0, "faces": 0, "failed": 0}
            params = {"start": start, "end": end, "everything": everything, "retry": retry}
            self._thread = threading.Thread(target=self._work, kwargs=params, name="people-scan", daemon=True)
            self._thread.start()

    def rebuild(self, **params):
        """Build the tree again in the background (some seconds for tens of thousands of faces)."""
        with self._lock:
            if self.building:
                raise RuntimeError("the tree is being built already")
            self.building = True

        def work():
            con = mdb.connect(self.db_path)
            try:
                face_detail.measure(con, self.index)
                build(con, **params)
                self.build_error = None
            except Exception as err:  # noqa: BLE001
                log.exception("people tree failed")
                self.build_error = "%s: %s" % (type(err).__name__, err)
            finally:
                con.close()
                self.building = False
        threading.Thread(target=work, name="people-tree", daemon=True).start()

    def _work(self, start, end, everything, retry):
        con = mdb.connect(self.db_path)
        try:
            mdb.set_meta(con, "people_scan", json.dumps({"start": start, "end": end, "everything": everything}))
            con.commit()
            todo = candidates(con, start, end, everything, retry)
            self.current = {"done": 0, "total": len(todo), "faces": 0, "failed": 0}

            def progress(s):
                self.current = {k: s[k] for k in ("done", "total", "faces", "failed")}

            def wait(why):
                self.waiting = why

            stats = scan(con, self.index, todo, progress=progress, stop=lambda: self._stop, wait=wait, log=log.info)
            self.last = dict(stats, start=start, end=end)
            if stats["done"]:
                self.building = True
                try:
                    face_detail.measure(con, self.index, stop=lambda: self._stop)
                    self.last["tree"] = build(con, **settings(con))
                finally:
                    self.building = False
        except Exception as err:  # noqa: BLE001  model or worker: shown in the interface
            log.exception("people scan failed")
            self.last = {"error": "%s: %s" % (type(err).__name__, err)}
        finally:
            self.current, self.waiting = None, None
            con.close()

    def stop(self, timeout=None):
        self._stop = True
        t = self._thread
        if t is not None:
            t.join(timeout)
