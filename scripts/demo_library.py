#!/usr/bin/env python3
"""Build a small demo photo collection, index it with archivero, and link memento to it.

The pictures are drawn landscapes (sky, sun, hills, sea, trees) with EXIF dates and cameras, spread over
several years and folders, with the mess real backups have: copies in a "backup" folder, an old Windows XP
laptop, a zip, pictures dated only by their file name, undated scans, icons that are not personal, and near
duplicates (copies reduced for the web, sent by WhatsApp or re-saved in an editor, and a burst).

    python scripts/demo_library.py /tmp/memento-demo
    cd /tmp/memento-demo && memento serve
"""

import io
import math
import os
import random
import sys
import zipfile
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFilter

random.seed(11)
W, H = 640, 480
CAMERAS = [("Canon", "Canon PowerShot A520"), ("SONY", "DSC-P72"), ("NIKON CORPORATION", "NIKON D70"),
           ("Apple", "iPhone 4")]
PALETTES = [  # sky top, sky bottom, hills (far → near), water
    ((40, 90, 170), (250, 200, 150), [(120, 110, 150), (80, 90, 110), (45, 60, 70)], (60, 110, 160)),
    ((30, 120, 200), (170, 215, 240), [(110, 150, 120), (70, 120, 80), (40, 85, 50)], (40, 120, 170)),
    ((250, 120, 80), (255, 210, 120), [(170, 90, 90), (120, 60, 70), (70, 40, 50)], (200, 110, 90)),
    ((20, 30, 70), (90, 80, 140), [(60, 60, 100), (40, 40, 70), (20, 20, 40)], (40, 50, 90)),
    ((120, 170, 210), (230, 235, 240), [(200, 205, 215), (150, 160, 175), (100, 110, 125)], (130, 160, 190)),
]


def landscape():
    sky_top, sky_bot, hills, water = random.choice(PALETTES)
    jitter = lambda c, j=18: tuple(max(0, min(255, v + random.randint(-j, j))) for v in c)  # noqa: E731
    sky_top, sky_bot = jitter(sky_top), jitter(sky_bot)
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    horizon = random.randint(int(H * 0.45), int(H * 0.7))
    for y in range(horizon + 40):
        t = min(1, y / max(1, horizon))
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(sky_top, sky_bot)))
    sx, sy, r = random.randint(60, W - 60), random.randint(40, horizon - 40), random.randint(18, 40)
    d.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(255, 240, 200))
    for _ in range(random.randint(0, 4)):  # clouds
        cx, cy = random.randint(0, W), random.randint(20, horizon // 2)
        for k in range(5):
            rr = random.randint(14, 30)
            d.ellipse((cx + k * 18 - rr, cy - rr // 2, cx + k * 18 + rr, cy + rr // 2), fill=(250, 250, 250))
    sea = random.random() < 0.4
    for i, col in enumerate(hills):
        base = horizon + i * 25 - (30 if not sea else 60)
        amp, freq, phase = random.randint(20, 70), random.uniform(0.005, 0.02), random.uniform(0, 6)
        pts = [(x, base - amp * (0.5 + 0.5 * math.sin(x * freq + phase)) - random.randint(0, 6))
               for x in range(0, W + 8, 8)]
        d.polygon(pts + [(W, H), (0, H)], fill=jitter(col, 10))
    if sea:
        d.rectangle((0, horizon, W, H), fill=jitter(water, 10))
        for _ in range(60):
            x, y = random.randint(0, W), random.randint(horizon + 4, H)
            d.line([(x, y), (x + random.randint(10, 40), y)], fill=jitter(sky_bot, 25))
    else:
        for _ in range(random.randint(3, 14)):  # trees
            x, y = random.randint(0, W), random.randint(horizon + 30, H)
            s = random.randint(12, 30)
            d.polygon([(x, y - 3 * s), (x - s, y), (x + s, y)], fill=(25, 60 + random.randint(0, 40), 35))
    return im.filter(ImageFilter.SMOOTH)


def jpeg(im, date=None, camera=None, gps=None, software=None, quality=85):
    ex = Image.Exif()
    if camera:
        ex[0x010F], ex[0x0110] = camera
    if software:
        ex[0x0131] = software
    if date:
        ex.get_ifd(0x8769)[0x9003] = date.strftime("%Y:%m:%d %H:%M:%S")
    if gps:
        lat, lon = gps
        dms = lambda v: (float(int(v)), float(int(v * 60 % 60)), round(v * 3600 % 60, 2))  # noqa: E731
        ex.get_ifd(0x8825).update({1: "N" if lat >= 0 else "S", 2: dms(abs(lat)),
                                   3: "E" if lon >= 0 else "W", 4: dms(abs(lon))})
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, exif=ex)
    return buf.getvalue()


def put(root, rel, data, mtime=None):
    p = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)
    if mtime:
        os.utime(p, (mtime, mtime))
    return p


TRIPS = [("2006-08 Asturias", datetime(2006, 8, 3), 1, (43.36, -5.85)),
         ("2007-06 Roma", datetime(2007, 6, 12), 1, (41.90, 12.49)),
         ("2008-04 Semana Santa", datetime(2008, 3, 20), 2, (37.39, -5.99)),
         ("2009-07 Verano", datetime(2009, 7, 15), 0, None),
         ("2011-12 Navidad", datetime(2011, 12, 24), 3, (36.72, -4.42)),
         ("2013-05 Lisboa", datetime(2013, 5, 2), 3, (38.72, -9.14))]


def build(dest):
    tree = os.path.join(dest, "nas")
    copy_day = datetime(2014, 2, 1).timestamp()
    n = 0
    shots = []  # (image, date, camera, gps, trip folder, name) for the near duplicates below
    for folder, start, cam, gps in TRIPS:
        t = start
        for i in range(random.randint(14, 30)):
            t += timedelta(minutes=random.randint(3, 400))
            g = (gps[0] + random.uniform(-0.03, 0.03), gps[1] + random.uniform(-0.03, 0.03)) if gps else None
            im = landscape()
            data = jpeg(im, t, CAMERAS[cam], g if cam == 3 else None)
            name = "IMG_%04d.JPG" % (100 + i) if cam != 1 else "DSC%05d.JPG" % (300 + i)
            put(tree, "Fotos/%d/%s/%s" % (start.year, folder, name), data, copy_day)
            if i % 4 == 0:  # an old copy in a backup folder
                put(tree, "Backup 2010/Fotos/%s/%s" % (folder, name), data, copy_day)
            if i % 5 == 1:
                shots.append((im, t, CAMERAS[cam], g if cam == 3 else None, folder, name))
            n += 1
    # Near duplicates of some trip photos: reduced for the web keeping the EXIF, sent by WhatsApp without any
    # metadata, or re-saved full size in an editor
    for k, (im, t, cam, g, folder, name) in enumerate(shots):
        if k % 3 == 0:
            put(tree, "Web/%s/%s" % (folder, name), jpeg(im.resize((W // 2, H // 2), Image.LANCZOS), t, cam, g))
            n += 1
        if k % 3 == 1 or k == 0:
            wa = io.BytesIO()
            im.resize((W * 3 // 4, H * 3 // 4), Image.LANCZOS).save(wa, "JPEG", quality=55)
            put(tree, "Movil/WhatsApp Images/IMG-%s-WA%04d.jpg" % ((t + timedelta(days=200)).strftime("%Y%m%d"),
                                                                   50 + k), wa.getvalue())
            n += 1
        if k % 3 == 2 or k == 0:
            put(tree, "Fotos/Editadas/%s" % name, jpeg(im, t, cam, g, software="Picasa 2.7", quality=95))
            n += 1
    # A burst: three frames one second apart, almost the same picture; kept apart from each other
    burst = landscape()
    t = datetime(2013, 5, 4, 18, 30, 12)
    for k in range(3):
        frame = burst.transform(burst.size, Image.AFFINE, (1, 0, k * 2, 0, 1, 0))
        put(tree, "Fotos/2013/2013-05 Lisboa/IMG_9%03d.JPG" % k,
            jpeg(frame, t + timedelta(seconds=k), CAMERAS[3]))
        n += 1
    # An old Windows XP laptop copied whole
    xp = "Backups/Portatil viejo"
    for rel in ("WINDOWS/system32/ntoskrnl.exe", "Program Files/Picasa2/Picasa2.exe", "boot.ini", "ntldr",
                "DELL/drivers/readme.txt"):
        put(tree, "%s/%s" % (xp, rel), os.urandom(256))
    t = datetime(2005, 9, 10, 11)
    for i in range(18):
        t += timedelta(hours=random.randint(2, 200))
        put(tree, "%s/Documents and Settings/Ana/Mis documentos/Mis imágenes/DSC%05d.JPG" % (xp, 40 + i),
            jpeg(landscape(), t, CAMERAS[1]), t.timestamp())
        n += 1
    # Phone pictures sent by WhatsApp: no EXIF, the date is only in the name
    for i in range(10):
        d = datetime(2012, 6, 1) + timedelta(days=random.randint(0, 40))
        put(tree, "Movil/WhatsApp Images/IMG-%s-WA%04d.jpg" % (d.strftime("%Y%m%d"), i), jpeg(landscape()))
        n += 1
    # Undated scans, a clock that was never set, and an icon nobody took
    for i in range(6):
        put(tree, "Fotos/Escaneadas/scan%02d.jpg" % i, jpeg(landscape()))
    put(tree, "Fotos/2009/sin fecha/DSC00001.JPG", jpeg(landscape(), datetime(2000, 1, 1), CAMERAS[1]))
    icon = Image.new("RGB", (48, 48), (60, 120, 200))
    put(tree, "Program/skin/icons/app.jpg", jpeg(icon))
    # A zip with pictures found nowhere else
    zp = os.path.join(tree, "Backups", "fotos_2010.zip")
    with zipfile.ZipFile(zp, "w") as z:
        t = datetime(2010, 10, 9, 10)
        for i in range(12):
            t += timedelta(minutes=random.randint(5, 90))
            z.writestr("Fotos/2010-10 Boda/IMG_%04d.JPG" % i, jpeg(landscape(), t, CAMERAS[2]))
    return tree, n + 7 + 12


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dest = os.path.abspath(sys.argv[1])
    if os.path.exists(os.path.join(dest, "nas")):
        sys.exit("%s/nas already exists." % dest)
    tree, n = build(dest)
    print("Demo collection: %d pictures in %s" % (n, tree))
    from archivero.cli import main as archivero
    inv = os.path.join(dest, "inventory.db")
    archivero(["scan", tree, "--db", inv])
    archivero(["archives", "list", "--db", inv])
    archivero(["media", "--db", inv, "--archives"])
    from memento.cli import main as memento
    memento(["init", "--from", inv, "--db", os.path.join(dest, "memento.db")])
    print("\nNow: cd %s && memento serve" % dest)


if __name__ == "__main__":
    main()
