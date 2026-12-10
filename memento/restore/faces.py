"""Faces in a picture: where they are, how good they are, and who they look like (ADR 0015).

YuNet (MIT) finds each face and its five landmarks; SFace (Apache-2.0) turns the aligned face into a 128-number
identity vector, compared by cosine similarity. Both run through OpenCV, small enough for a CPU. Nothing is kept
here: the caller gets one entry per face and stores it (engines/faces.py).
"""

from __future__ import annotations

import base64
import io
import threading

MAX_SIDE = 1600          # larger pictures are reduced first (memento's previews are this size already)
SCORE = 0.6              # YuNet confidence to keep a face
MIN_FACE = 12            # px in the analysed picture: smaller boxes are noise


def yaw(points):
    """How far the face is turned: the nose's offset along the eye line, in eye distances (0 frontal, about
    0.5 in profile; the sign says which side). Same value in any rotation of the picture."""
    (rx, ry), (lx, ly), (nx, ny) = points[0], points[1], points[2]
    ex, ey = lx - rx, ly - ry
    d2 = ex * ex + ey * ey
    if d2 <= 0:
        return 0.0
    return ((nx - (rx + lx) / 2) * ex + (ny - (ry + ly) / 2) * ey) / d2


def roll(points):
    """Angle of the eye line in degrees (0: level; near +-90: the face is sideways, so the picture needs turning
    before the identity vector means anything)."""
    import math
    (rx, ry), (lx, ly) = points[0], points[1]
    return math.degrees(math.atan2(ly - ry, lx - rx))


def pack(vec):
    import numpy as np
    return base64.b64encode(np.asarray(vec, np.float32).tobytes()).decode("ascii")


def unpack(text):
    import numpy as np
    return np.frombuffer(base64.b64decode(text), np.float32)


class FaceAnalyzer:
    """Detects the faces of a picture and describes each one. One call at a time (OpenCV objects are not
    thread-safe), guarded by a lock."""

    def __init__(self, detector_path, recognizer_path):
        import cv2

        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), SCORE, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")
        self._lock = threading.Lock()

    def __call__(self, data):
        """Picture bytes (any format Pillow reads) in; {"width", "height", "faces": [...]} out. Boxes and
        landmarks are fractions (0-1) of the picture as sent; the identity vector is base64 float32, unit length."""
        import numpy as np
        from PIL import Image

        cv2 = self.cv2
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        faces = []
        with self._lock:
            self.detector.setInputSize((w, h))
            _, found = self.detector.detect(bgr)
            for row in [] if found is None else found:
                bx, by, bw, bh = (float(v) for v in row[:4])
                if min(bw, bh) < MIN_FACE:
                    continue
                points = [(float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5)]
                crop = self.recognizer.alignCrop(bgr, row)
                vec = self.recognizer.feature(crop).reshape(-1).astype(np.float32)
                vec /= max(float(np.linalg.norm(vec)), 1e-9)
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                faces.append({
                    "box": [round(max(0.0, bx) / w, 5), round(max(0.0, by) / h, 5),
                            round(min(bw, w - max(0.0, bx)) / w, 5), round(min(bh, h - max(0.0, by)) / h, 5)],
                    "points": [round(v, 5) for p in points for v in (p[0] / w, p[1] / h)],
                    "score": round(float(row[14]), 3),
                    "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
                    "yaw": round(yaw(points), 3),
                    "roll": round(roll(points), 1),
                    "embedding": pack(vec),
                })
        return {"width": w, "height": h, "faces": faces}


# ---- which way up (ADR 0021) ----

ORIENT_SCORE = 0.8       # a face counts when YuNet is at least this sure in its best turn
ORIENT_GAP = 0.05        # ...and this much surer than in any other turn; else it votes for both of its top turns
ORIENT_LEVEL = 30        # degrees: the eye line must be about level...
ORIENT_SIDE = 640        # pictures are reduced to this first (archivero's thumbnails are 320 px already)


def upright(points):
    """True when a face looks the right way up: the eye line about level, and the nose and mouth below the eyes."""
    (rx, ry), (lx, ly), (nx, ny), (mrx, mry), (mlx, mly) = points
    eyes = (ry + ly) / 2
    return abs(roll(points)) < ORIENT_LEVEL and ny > eyes and (mry + mly) / 2 > eyes


def unturn(u, v, turns):
    """A point (fractions of the picture) of the picture turned clockwise `turns` times, back in the picture."""
    return [(u, v), (v, 1 - u), (1 - u, 1 - v), (1 - v, u)][turns % 4]


class Orienter:
    """Which way up a picture goes, from its faces. YuNet looks for faces in the picture turned 0, 1, 2 and 3
    quarter turns clockwise. It seldom finds a face that is sideways or upside down, and when it does, it is less
    sure of it: so each face (the same place in the picture, whatever the turn) goes to the turn where YuNet is
    surest of it, and each turn gets the widths of its faces. Nothing is kept here: the caller decides
    (engines/autorotate.py)."""

    def __init__(self, detector_path):
        import cv2

        self.cv2 = cv2
        self.detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), SCORE, 0.3, 5000)
        self._lock = threading.Lock()

    def detections(self, bgr):
        """[(turns, centre x, centre y, size, score)] in pixels of the picture as given."""
        import numpy as np

        H, W = bgr.shape[:2]
        out = []
        with self._lock:
            for turns in range(4):
                im = np.ascontiguousarray(np.rot90(bgr, -turns))
                h, w = im.shape[:2]
                self.detector.setInputSize((w, h))
                _, found = self.detector.detect(im)
                for row in [] if found is None else found:
                    if min(row[2], row[3]) < MIN_FACE:
                        continue
                    points = [(float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5)]
                    if not upright(points):
                        continue
                    u, v = unturn((row[0] + row[2] / 2) / w, (row[1] + row[3] / 2) / h, turns)
                    out.append((turns, u * W, v * H, float(max(row[2], row[3])), float(row[14])))
        return out

    def votes(self, bgr):
        """[vote, faces] for each number of quarter turns clockwise, 0-3: vote is the sum of the widths of the
        faces (fractions of the picture's longer side) that look upright in that turn."""
        found = sorted(self.detections(bgr), key=lambda d: -d[4])
        faces = []            # [x, y, size, {turns: best score}]
        for t, x, y, size, score in found:
            for f in faces:
                if (f[0] - x) ** 2 + (f[1] - y) ** 2 < (0.5 * max(f[2], size)) ** 2:
                    f[3][t] = max(f[3].get(t, 0.0), score)
                    break
            else:
                faces.append([x, y, size, {t: score}])
        side = float(max(bgr.shape[:2]))
        out = [[0.0, 0] for _ in range(4)]
        for _, _, size, scores in faces:
            ranked = sorted(scores.items(), key=lambda kv: -kv[1]) + [(None, 0.0)]
            (t1, s1), (t2, s2) = ranked[0], ranked[1]
            if s1 < ORIENT_SCORE:
                continue
            for t in ([t1] if s1 - s2 >= ORIENT_GAP else [t1, t2]):
                out[t][0] += size / side
                out[t][1] += 1
        return [[round(v, 4), n] for v, n in out]

    def __call__(self, data):
        """Picture bytes in; {"votes": [[vote, faces] x 4]} out (ValueError if it cannot be read)."""
        import numpy as np
        from PIL import Image

        try:
            im = Image.open(io.BytesIO(data))
            im.draft("RGB", (ORIENT_SIDE, ORIENT_SIDE))
            im = im.convert("RGB")
        except Exception as err:  # noqa: BLE001  any unreadable picture
            raise ValueError("unreadable picture: %s" % err)
        im.thumbnail((ORIENT_SIDE, ORIENT_SIDE))
        bgr = self.cv2.cvtColor(np.asarray(im), self.cv2.COLOR_RGB2BGR)
        return {"votes": self.votes(bgr)}
