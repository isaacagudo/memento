"""``memento models``: list the models in a folder (restoration and photo analysis) and download the missing ones.

Each file comes from its source in models.py (the memento release, OpenCV Zoo, or Immich's CLIP export), is written as ``<file>.part``
and only takes its name once its SHA-256 matches the one memento records, so a cut or altered download is never
used. Files already present and correct are left alone.
"""

import os
import shutil
import sys
import urllib.request

from .models import MODELS, ModelDir, sha256_file

CHUNK = 1 << 20


def mb(n):
    return "%.0f MB" % (n / 1e6) if n >= 1e6 else "%.1f MB" % (n / 1e6)


def state(folder):
    """{model id: "ok" | "missing" | "wrong"} without hashing what is not there (hashing what is)."""
    d = ModelDir(folder)
    out = {}
    for m in MODELS.values():
        if not os.path.isfile(os.path.join(d.folder, m.file)):
            out[m.id] = "missing"
            continue
        try:
            d.path(m.id)
            out[m.id] = "ok"
        except Exception:  # noqa: BLE001  ModelError: present but not the expected bytes
            out[m.id] = "wrong"
    return out


def describe(folder, out=sys.stdout):
    st = state(folder)
    print("Models in %s:" % os.path.abspath(os.path.expanduser(folder)), file=out)
    for i, m in enumerate(MODELS.values(), 1):
        print("  %d. %-18s %-9s %8s  %s%s  [%s]" % (i, m.id, st[m.id], mb(m.size), m.label,
                                                   " (recommended)" if m.recommended else "", m.licence), file=out)
    return st


def choose(folder, ask=input, out=sys.stdout):
    """Ask which models to download (numbers, 'all', or Enter for the recommended missing ones)."""
    st = describe(folder, out)
    models = list(MODELS.values())
    default = [m.id for m in models if m.recommended and st[m.id] != "ok"]
    size = sum(MODELS[i].size for i in default)
    answer = ask("Download which? Numbers separated by spaces, 'all', or Enter for the recommended (%s%s): "
                 % (", ".join(default) or "none missing", ", " + mb(size) if size else "")).strip().lower()
    if not answer:
        return default
    if answer in ("all", "*"):
        return [m.id for m in models if st[m.id] != "ok"]
    picked = []
    for tok in answer.replace(",", " ").split():
        if tok.isdigit() and 1 <= int(tok) <= len(models):
            picked.append(models[int(tok) - 1].id)
        elif tok in MODELS:
            picked.append(tok)
        else:
            raise ValueError("not a model: %s" % tok)
    return list(dict.fromkeys(picked))


def fetch(model_id, folder, out=sys.stdout, opener=urllib.request.urlopen, on_bytes=None):
    """Download one model into folder, checked by SHA-256. Returns False when it was already there.
    on_bytes(done, total) follows the download (the worker's progress, ADR 0023)."""
    m = MODELS[model_id]
    folder = os.path.abspath(os.path.expanduser(folder))
    dest = os.path.join(folder, m.file)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest) and sha256_file(dest) == m.sha256:
        print("  %s: already there" % m.id, file=out)
        return False
    url = m.source()
    part = dest + ".part"
    print("  %s: %s from %s" % (m.id, mb(m.size), url), file=out, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "memento-models"})
    with opener(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or m.size or 0)
        done, shown = 0, -1
        while True:
            chunk = r.read(CHUNK)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if on_bytes:
                on_bytes(done, total)
            pct = int(100 * done / total) if total else 0
            if total and pct // 10 != shown // 10 and getattr(out, "isatty", lambda: False)():
                shown = pct
                print("    %3d%%  %s" % (pct, mb(done)), file=out, flush=True)
    got = sha256_file(part)
    if got != m.sha256:
        os.remove(part)
        raise ValueError("%s: the download does not match the expected SHA-256 (got %s); nothing was kept"
                         % (m.file, got[:12]))
    shutil.move(part, dest)
    print("    ok", file=out, flush=True)
    return True


def get(ids, folder, out=sys.stdout, opener=urllib.request.urlopen):
    """Download several models and the files they need; returns the ids that failed (each with its reason)."""
    failed = []
    for i in list(dict.fromkeys(j for i in ids for j in (i, *MODELS[i].needs))):   # with the files each needs
        try:
            fetch(i, folder, out, opener)
        except Exception as err:  # noqa: BLE001  network or checksum: go on with the others
            print("  %s: FAILED: %s" % (i, err), file=out, flush=True)
            failed.append(i)
    return failed
