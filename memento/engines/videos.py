"""The pass over each video (ADR 0026): a strip of small frames, read once from the original.

Videos are read where they are (a file on disk; videos found only inside archives are left out), with ffmpeg, and
never written to. The quick pass of the faces-in-videos design is used for every video:

- the keyframes only (``ffmpeg -skip_frame nokey``, no other frame decoded) when they come at most every
  MAX_KEY_GAP seconds and the video is progressive: cheap, about one frame every 1-2 s on phones and cameras;
- otherwise one frame per second: all-intra codecs (MJPEG, DV) where every frame is a keyframe, interlaced video
  (deinterlaced with yadif first) and videos with sparse keyframes.

Each kept frame is saved as a STRIP_PX WebP in ``<memento.db>.cache/strip/<hash[:2]>/<hash>/<idx>.webp``, upright
(ffmpeg applies the rotation flag) and at the display aspect (anamorphic DV is widened). The strip is what scene
search embeds (engines/search.py) and what the viewer shows under a video; faces and speech will read the same
pass. Frames are numbered from 0 in time order; vid_frames keeps their times.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .. import db as mdb

PASS_VERSION = 1
STRIP_PX = 320
STRIP_QUALITY = 75
MAX_KEY_GAP = 3.0        # seconds: keyframes further apart than this, and the pass takes one frame per second
INTRA = {"mjpeg", "mjpegb", "dvvideo", "prores", "rawvideo", "ffv1", "huffyuv", "png", "jpeg2000", "utvideo",
         "cfhd", "dnxhd", "v210", "ljpeg", "cinepak"}
PTS = re.compile(rb"Parsed_showinfo.*?\bn:\s*(\d+).*?pts_time:\s*([-0-9.eE+]+)")
TIMEOUT = 6 * 3600       # one video's pass, at most


class VideoError(Exception):
    """A video that cannot be read: no copy on disk, no video stream, ffmpeg failed."""


def tools():
    """(ffmpeg, ffprobe) paths, or a VideoError that says how to install them."""
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ff or not fp:
        raise VideoError("the pass over videos needs ffmpeg and ffprobe: brew install ffmpeg, "
                         "or sudo apt install ffmpeg")
    return ff, fp


def strip_dir(db_path, h):
    return os.path.join(mdb.cache_dir(db_path), "strip", h[:2], h)


def frame_path(db_path, h, idx):
    return os.path.join(strip_dir(db_path, h), "%05d.webp" % idx)


def db_path_of(con):
    """The file of memento.db behind a connection."""
    for _, name, path in con.execute("PRAGMA database_list"):
        if name == "main":
            return path
    raise RuntimeError("no main database")


# ------------------------------------------------------------------ reading one video

def _run(cmd, timeout=600):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def _fraction(text, default=1.0):
    try:
        a, b = str(text).split(":") if ":" in str(text) else str(text).split("/")
        a, b = float(a), float(b)
        return a / b if a > 0 and b > 0 else default
    except (ValueError, ZeroDivisionError):
        return default


def probe(path):
    """What the pass needs to know about a video: codec, size at the display aspect, rotation, interlacing."""
    _, ffprobe = tools()
    out = _run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,width,height,sample_aspect_ratio,field_order:stream_side_data=rotation:"
                "stream_tags=rotate:format=duration", "-of", "json", path])
    try:
        data = json.loads(out.stdout or b"{}")
    except ValueError:
        data = {}
    streams = data.get("streams") or []
    if not streams:
        raise VideoError("no video stream")
    s, fmt = streams[0], data.get("format") or {}
    w, h = int(s.get("width") or 0), int(s.get("height") or 0)
    if not w or not h:
        raise VideoError("no frame size")
    rot = 0
    for sd in s.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if not rot and (s.get("tags") or {}).get("rotate"):
        rot = int(float(s["tags"]["rotate"]))
    sar = _fraction(s.get("sample_aspect_ratio") or "1:1")
    dw, dh = w * sar, h
    if abs(rot) % 180 == 90:
        dw, dh = dh, dw
    order = s.get("field_order") or "unknown"
    codec = s.get("codec_name") or "?"
    return {"codec": codec, "display": (int(round(dw)), int(round(dh))), "rotation": rot,
            "interlaced": order not in ("progressive", "unknown") or (codec == "dvvideo" and order == "unknown"),
            "duration": float(fmt.get("duration") or 0)}


def keyframes(path, seconds=60):
    """(keyframe share of the packets, median seconds between keyframes) over the first minute, from the packet
    flags: nothing is decoded."""
    _, ffprobe = tools()
    out = _run([ffprobe, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%%+%d" % seconds,
                "-show_entries", "packet=pts_time,dts_time,flags", "-of", "csv=p=0", path], timeout=300)
    times, n = [], 0
    for line in out.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split(",")
        if len(parts) < 3:
            continue
        n += 1
        if "K" in parts[2]:
            t = parts[0] if parts[0] not in ("", "N/A") else parts[1]
            try:
                times.append(float(t))
            except ValueError:
                pass
    times.sort()
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
    return (len(times) / n if n else 0.0), (gaps[len(gaps) // 2] if gaps else None)


def plan(info, share, gap):
    """(plan, why): keyframes when they are close enough and the video is progressive, else one frame a second."""
    if info["codec"] in INTRA or share > 0.5:
        return "1fps", "all-intra"
    if info["interlaced"]:
        return "1fps", "interlaced"
    if gap is None or gap > MAX_KEY_GAP:
        return "1fps", "sparse-keyframes"
    return "keyframes", "keyframes"


_fps_mode = None


def _has_fps_mode(ffmpeg):
    global _fps_mode
    if _fps_mode is None:
        r = _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "nullsrc=d=0.1",
                  "-fps_mode", "passthrough", "-f", "null", "-"])
        _fps_mode = r.returncode == 0
    return _fps_mode


def frames(path, info, how, max_side=STRIP_PX, hwaccel=None):
    """Yields (seconds, width, height, RGB bytes) of the frames the plan keeps, upright, at the display aspect,
    max_side on the longest side. Raises VideoError when ffmpeg fails before giving any frame."""
    ffmpeg, _ = tools()
    dw, dh = info["display"]
    k = min(1.0, max_side / max(dw, dh))
    W, H = max(2, int(round(dw * k / 2)) * 2), max(2, int(round(dh * k / 2)) * 2)
    vf = []
    if how == "1fps":
        if info["interlaced"]:
            vf.append("yadif=0:-1:0")
        vf.append("fps=1")
    vf += ["scale=%d:%d:flags=area" % (W, H), "setsar=1", "showinfo"]
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
    if hwaccel:
        cmd += ["-hwaccel", hwaccel]
    if how == "keyframes":
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", ",".join(vf)]
    if how == "keyframes":
        cmd += ["-fps_mode", "passthrough"] if _has_fps_mode(ffmpeg) else ["-vsync", "0"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=W * H * 3)
    times, errors = queue.Queue(), []

    def read_log():
        for line in proc.stderr:
            m = PTS.search(line)
            if m:
                times.put(float(m.group(2)))
            elif b"rror" in line and len(errors) < 5:
                errors.append(line.decode("utf-8", "replace").strip()[:200])
        times.put(None)

    threading.Thread(target=read_log, daemon=True).start()
    size, n = W * H * 3, 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            t = times.get(timeout=120)
            if t is None:
                break
            n += 1
            yield max(0.0, t), W, H, buf
    finally:
        proc.stdout.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    if n == 0 and proc.returncode not in (0, None):
        raise VideoError("ffmpeg could not read the video: %s" % ("; ".join(errors) or "exit %s" % proc.returncode))


def _webp(w, h, rgb):
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", (w, h), rgb).save(buf, "WEBP", quality=STRIP_QUALITY, method=4)
    return buf.getvalue()


def strip(path, dest, hwaccel=None):
    """The quick pass over one video file: writes the strip into dest (emptied first) and returns
    {"plan", "why", "duration", "times": [seconds of frame 0, 1, ...]}."""
    info = probe(path)
    share, gap = keyframes(path)
    how, why = plan(info, share, gap)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    times, last = [], None
    for t, w, h, rgb in frames(path, info, how, STRIP_PX, hwaccel):
        if last is not None and t <= last:      # repeated timestamps (broken files): keep the first frame
            continue
        last = t
        with open(os.path.join(dest, "%05d.webp" % len(times)), "wb") as f:
            f.write(_webp(w, h, rgb))
        times.append(round(t, 3))
    if not times:
        raise VideoError("no frame could be read")
    return {"plan": how, "why": why, "duration": info["duration"], "times": times}


# ------------------------------------------------------------------ the collection

def video_file(con, h):
    """The first copy of a video that is a file on disk, or None (only inside archives, or not reachable)."""
    from . import catalog
    for origin, path, _container, _inner in catalog.readable_instances(con, h):
        if origin == "file":
            return path
    return None


def pending(con, everything=False, retry=False, max_duration=0):
    """Hashes of the videos without a strip of this pass version (failed ones again only with retry)."""
    cond = "" if everything else "AND a.nonpersonal = 0 "
    if max_duration:
        cond += "AND (a.duration IS NULL OR a.duration <= %f) " % float(max_duration)
    done = ("s.version = ? AND s.error IS NULL" if retry else "s.version = ?")
    return [h for h, in con.execute(
        "SELECT a.hash FROM main.cat_assets a WHERE a.kind = 'video' %s"
        "AND NOT EXISTS (SELECT 1 FROM main.vid_scans s WHERE s.hash = a.hash AND %s) "
        "ORDER BY a.date IS NULL, a.date, a.hash" % (cond, done), (PASS_VERSION,))]


def _save(con, h, res, seconds):
    """Write one video's result: its frames (forgetting the old ones and their vectors) or its error."""
    now = time.time()
    con.execute("DELETE FROM main.vid_frames WHERE hash = ?", (h,))
    con.execute("DELETE FROM main.vid_frame_vecs WHERE hash = ?", (h,))
    if "error" in res:
        con.execute("INSERT OR REPLACE INTO main.vid_scans(hash, version, plan, why, frames, duration, seconds, "
                    "error, at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (h, PASS_VERSION, None, None, 0, None, seconds, res["error"], now))
    else:
        con.executemany("INSERT INTO main.vid_frames(hash, idx, t) VALUES (?,?,?)",
                        [(h, i, t) for i, t in enumerate(res["times"])])
        con.execute("INSERT OR REPLACE INTO main.vid_scans(hash, version, plan, why, frames, duration, seconds, "
                    "error, at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (h, PASS_VERSION, res["plan"], res["why"], len(res["times"]), res["duration"], seconds, None,
                     now))
    con.commit()


def scan(con, limit=0, everything=False, retry=False, jobs=2, hwaccel=None, max_duration=0, log=print):
    """The quick pass over every video still without a strip. Videos are read in parallel (jobs), results written
    as each one ends, so it can be stopped and run again. Returns {"done", "failed", "frames", "seconds",
    "video_seconds"}: numbers only."""
    tools()
    db_path = db_path_of(con)
    todo = pending(con, everything, retry, max_duration)
    if limit:
        todo = todo[:limit]
    t0 = time.time()
    stats = {"done": 0, "failed": 0, "frames": 0, "video_seconds": 0.0}
    if not todo:
        stats["seconds"] = 0.0
        return stats
    log("%d videos to read" % len(todo))
    paths = {h: video_file(con, h) for h in todo}

    def one(h):
        start = time.time()
        p = paths[h]
        try:
            if p is None:
                raise VideoError("no copy on disk (only inside an archive, or not reachable)")
            res = strip(p, strip_dir(db_path, h), hwaccel)
        except (VideoError, OSError, subprocess.SubprocessError) as err:
            shutil.rmtree(strip_dir(db_path, h), ignore_errors=True)
            res = {"error": "%s: %s" % (type(err).__name__, err)}
        return h, res, round(time.time() - start, 2)

    shown = -1
    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        for n, (h, res, secs) in enumerate(pool.map(one, todo), 1):
            _save(con, h, res, secs)
            if "error" in res:
                stats["failed"] += 1
            else:
                stats["done"] += 1
                stats["frames"] += len(res["times"])
                stats["video_seconds"] += res["duration"] or 0
            pct = int(100 * n / len(todo))
            if pct // 10 != shown // 10:
                shown = pct
                el = time.time() - t0
                left = ", about %.0f s left" % (el / n * (len(todo) - n)) if n < len(todo) else ""
                log("  %d/%d (%d%%), %.0f s%s" % (n, len(todo), pct, el, left))
    stats["seconds"] = round(time.time() - t0, 1)
    stats["video_seconds"] = round(stats["video_seconds"], 1)
    return stats


def summary(con):
    """How many videos have a strip, numbers only."""
    total = con.execute("SELECT COUNT(*) FROM main.cat_assets WHERE kind = 'video' AND nonpersonal = 0").fetchone()[0]
    done, failed, nframes = con.execute(
        "SELECT SUM(error IS NULL), SUM(error IS NOT NULL), SUM(frames) FROM main.vid_scans WHERE version = ?",
        (PASS_VERSION,)).fetchone()
    plans = dict(con.execute("SELECT why, COUNT(*) FROM main.vid_scans WHERE version = ? AND error IS NULL "
                             "GROUP BY why", (PASS_VERSION,)))
    return {"videos": total, "scanned": done or 0, "failed": failed or 0, "frames": nframes or 0, "plans": plans}


def asset_frames(con, h):
    """The strip of one video for the viewer: {"frames": [{"idx", "t"}], "plan", "why"} or None."""
    row = con.execute("SELECT plan, why, error FROM main.vid_scans WHERE hash = ?", (h,)).fetchone()
    if row is None:
        return None
    return {"plan": row[0], "why": row[1], "error": row[2],
            "frames": [{"idx": i, "t": t} for i, t in con.execute(
                "SELECT idx, t FROM main.vid_frames WHERE hash = ? ORDER BY idx", (h,))]}
