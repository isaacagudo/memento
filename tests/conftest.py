"""A real archivero inventory, built from a small tree with archivero itself (scan + archives + media)."""

import hashlib
import io
import os
import zipfile

import pytest
from PIL import Image

from archivero import config
from archivero.archives import list_containers
from archivero.db import open_db
from archivero.media_index import build_media_index
from archivero.scanner import scan


def photo(w=800, h=600, color=(200, 80, 40), date=None, camera=None, gps=False):
    im = Image.new("RGB", (w, h), color)
    for x in range(0, w, 9):
        for y in range(0, h, 40):
            im.putpixel((x, y), (x % 256, y % 256, 0))
    im.paste((10, 10, 200), (w // 4, h // 4, w // 2, h // 2))
    ex = Image.Exif()
    if camera:
        ex[0x010F], ex[0x0110] = camera
    if date:
        ex.get_ifd(0x8769)[0x9003] = date
    if gps:
        ex.get_ifd(0x8825).update({1: "N", 2: (36.0, 43.0, 12.0), 3: "W", 4: (4.0, 25.0, 12.0)})
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=ex)
    return buf.getvalue()


def put(root, rel, data):
    p = os.path.join(str(root), *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)
    return p


def snapshot(root):
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                out.append((os.path.relpath(p, root), hashlib.sha1(fh.read()).hexdigest(), os.path.getmtime(p)))
    return sorted(out)


CANON = ("Canon", "Canon EOS 5D")
SONY = ("SONY", "DSC-P72")


@pytest.fixture(scope="session")
def inventory(tmp_path_factory):
    """(tree, inventory path, {name: bytes}) built once per test session."""
    base = tmp_path_factory.mktemp("arch")
    tree = base / "nas"
    files = {
        "beach": photo(color=(30, 120, 200), date="2019:08:12 10:10:10", camera=CANON, gps=True),
        "dinner": photo(color=(150, 40, 40), date="2019:08:12 21:30:00", camera=CANON),
        "old": photo(color=(40, 150, 40), date="2007:06:14 18:22:05", camera=SONY),
        "named": photo(color=(90, 90, 160)),                                   # no EXIF date
        "nodate": photo(color=(160, 160, 60)),
        "placeholder": photo(color=(10, 200, 160), date="2000:01:01 00:00:00", camera=SONY),
        "icon": photo(64, 64, color=(1, 2, 3)),
        "zipped": photo(color=(200, 0, 120), date="2007:06:15 09:00:00", camera=SONY),
    }
    put(tree, "Photos/2019/IMG_0001.jpg", files["beach"])
    put(tree, "Photos backup/IMG_0001.jpg", files["beach"])                    # identical copy
    put(tree, "Photos/2019/IMG_0002.jpg", files["dinner"])
    put(tree, "Photos/scans/IMG_20050704_1200.jpg", files["named"])
    put(tree, "Photos/misc/scan.jpg", files["nodate"])
    put(tree, "Photos/misc/DSC0001.jpg", files["placeholder"])
    put(tree, "Program/skin/icons/app.jpg", files["icon"])                      # non-personal
    # An old Windows XP drive: a source archivero recognizes
    xp = "Old PC"
    for rel in ("WINDOWS/system32/ntoskrnl.exe", "Program Files/App/app.exe", "boot.ini", "ntldr"):
        put(tree, "%s/%s" % (xp, rel), os.urandom(64))
    put(tree, xp + "/Documents and Settings/Ana/My Documents/My Pictures/DSC0412.JPG", files["old"])
    # A picture found only inside a zip, plus another copy of the beach photo
    zp = os.path.join(str(tree), "Backups", "old.zip")
    os.makedirs(os.path.dirname(zp))
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("Pictures/DSC0500.JPG", files["zipped"])
        z.writestr("Pictures/IMG_0001.jpg", files["beach"])

    inv = str(base / "inventory.db")
    cfg = config.load()
    con = open_db(inv)
    scan(con, str(tree), cfg)
    list_containers(con, cfg)
    build_media_index(con, cfg, archives=True)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    return tree, inv, files


def blake(data):
    from archivero.media_index import hash_bytes
    return hash_bytes(data)
