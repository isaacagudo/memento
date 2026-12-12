"""memento command line.

  memento init --from inventory.db           # link memento.db to an existing archivero inventory
  memento init --folder ~/Pictures           # no inventory yet: run archivero's media scan first
  memento serve                              # start the local server and open the browser
  memento duplicates                         # near-duplicate counts (numbers only), for tuning
  memento serve --worker http://192.168.64.1:8766   # restoration on a model worker (ADR 0013)
  memento models get                         # choose and download the restoration models (~/memento-models)
  memento worker --listen 192.168.64.1 --provider coreml   # serve them to memento on another machine
  memento worker --provider coreml --follow main   # ... and update itself from the repository (ADR 0023)
  memento analyze --worker http://192.168.64.1:8766   # CLIP scores: what each photo shows (ADR 0012)
  memento quality --worker http://192.168.64.1:8766   # MUSIQ: photos that need an improvement (ADR 0022)
memento search --index --worker http://192.168.64.1:8766   # SigLIP 2: find scenes from a sentence (ADR 0024)
  memento autorotate                         # turn sideways photos by their faces, undoable (ADR 0021)
  memento people --scan --from 2004 --to 2006   # find every photo's faces, then group similar ones (ADR 0017)
"""

import argparse
import os
import secrets
import sys
import threading
import time
import webbrowser

from . import __version__
from . import db as mdb

DEFAULT_DB = "memento.db"
DEFAULT_PORT = 8765
DEFAULT_WORKER_PORT = 8766
DEFAULT_TOKEN_FILE = "~/.config/memento/worker-token"
DEFAULT_MODELS = "~/memento-models"
RESTORE_EXTRA = "pip install 'memento-photos[restore]'"
VISION_EXTRA = "pip install 'memento-photos[vision]'"


def _inside(path, root):
    """True when 'path' is 'root' or lies below it."""
    if not root:
        return False
    path, root = os.path.realpath(path), os.path.realpath(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # different drives
        return False


def _refuse_inside(paths, root, what):
    for label, p in paths:
        if _inside(p, root):
            sys.exit("Refusing to write %s (%s) inside %s (%s): memento never writes to the backups. "
                     "Choose a location outside it." % (label, p, what, root))


def cmd_init(args):
    db_path = os.path.abspath(args.db)
    if args.folder:
        folder = os.path.abspath(os.path.expanduser(args.folder))
        if not os.path.isdir(folder):
            sys.exit("No folder at %s." % folder)
        inventory = os.path.abspath(args.inventory or os.path.join(os.path.dirname(db_path), "inventory.db"))
        _refuse_inside([("memento.db", db_path), ("the inventory", inventory)], folder, "the folder")
        print("Building archivero's media index for %s into %s…" % (folder, inventory))
        from archivero.cli import main as archivero_main
        archivero_main(["scan", folder, "--db", inventory, "--media"])
    else:
        inventory = os.path.abspath(os.path.expanduser(args.source))
    try:
        info = mdb.check_inventory(inventory)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    _refuse_inside([("memento.db", db_path)], info["root"], "the inventoried tree")
    if not info["media"]:
        sys.exit("%s has no media index yet. Run: archivero media --db %s" % (inventory, inventory))
    previous = None
    if os.path.isfile(db_path):
        try:
            con = mdb._open_main(db_path)
            previous = mdb.get_meta(con, "inventory")
            con.close()
        except mdb.InventoryError as err:
            sys.exit(str(err))
    con = mdb.create(db_path, inventory)
    mdb.attach(con, inventory)
    from .engines import catalog
    catalog.build(con, log=print)
    con.close()
    if previous and previous != inventory:
        print("Relinked %s from %s to %s." % (db_path, previous, inventory))
    print("memento.db: %s\nInventory:  %s (archivero schema %d, %d assets)\nNext: memento serve%s"
          % (db_path, inventory, info["schema"], info["media"],
             "" if args.db == DEFAULT_DB else " --db %s" % args.db))


def _logging(args):
    """Progress of restorations (and anything else memento logs) on the terminal, with the time."""
    import logging
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")


def cmd_serve(args):
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog
    if catalog.refresh(con, force=args.refresh, log=print) is None:
        print("Catalog is up to date with the inventory.")
    con.close()

    import uvicorn
    from .api.app import create_app
    from .engines.restorations import Restorations
    from .engines.search import Searcher
    runner, reason = _restore_runner(args)
    print("Restoration: %s" % (runner.where if runner else reason))
    searcher = Searcher(models=args.models or DEFAULT_MODELS, runner=runner, provider=args.provider,
                        threads=args.threads)
    print("Scene search: %s" % ("sentences read on " + searcher.where() if searcher.where() else
                                "off: memento models get siglip2-b16, or --worker URL"))
    token = secrets.token_urlsafe(18)
    app = create_app(db_path, token=token, restorations=Restorations(db_path, runner, reason or ""),
                     searcher=searcher)
    url = "http://127.0.0.1:%d/?token=%s" % (args.port, token)
    print("memento %s at %s\n(press Ctrl+C to stop)" % (__version__, url), flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def cmd_duplicates(args):
    """Near-duplicate counts, and how candidate pairs spread by dHash distance and pixel difference."""
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from collections import Counter, defaultdict
    from .engines import catalog, duplicates as dup
    catalog.refresh(con, log=print)
    s = dup.summary(con)
    print("Near duplicates (dHash distance <= %d, pixel difference <= %d):"
          % (dup.MAX_DISTANCE, dup.PIXEL_TOLERANCE))
    print("  %d groups, %d photos, %d extra versions, %.1f MB in the extra versions"
          % (s["groups"], s["assets"], s["extra"], s["saved"] / 1e6))
    print("  decisions: %d kept by hand, %d taken out of a group" % (s["decisions"]["keep"],
                                                                     s["decisions"]["separate"]))
    print("Exact copies: %d assets with more than one copy, %d extra copies, %.1f MB"
          % (s["exact"]["assets"], s["exact"]["copies"], s["exact"]["bytes"] / 1e6))
    sizes = Counter(n for (n,) in con.execute("SELECT members FROM main.dup_groups"))
    print("Group sizes: " + (", ".join("%d: %d" % kv for kv in sorted(sizes.items())) or "none"))
    print("Groups whose versions all share a file name: %d" % s["same_name"])
    reasons = Counter(r for (r,) in con.execute("SELECT reason FROM main.dup_members WHERE best = 1"))
    print("Best version chosen by: " + (", ".join("%s %d" % kv for kv in reasons.most_common()) or "none"))
    ratios = Counter()
    for (gid,) in con.execute("SELECT id FROM main.dup_groups"):
        px = [p for (p,) in con.execute("SELECT c.pixels FROM main.dup_members d JOIN main.dup_candidates c "
                                        "ON c.hash = d.hash WHERE d.grp = ? ORDER BY d.rank", (gid,))]
        if px and px[-1]:
            r = max(px) / max(1, min(px))
            ratios["same size" if r < 1.05 else "up to 4x" if r <= 4 else "4x to 16x" if r <= 16 else "over 16x"] += 1
    print("Largest / smallest version, in pixels: " + (", ".join("%s %d" % kv for kv in ratios.items()) or "none"))
    if args.radius is not None:
        oldest = dict(con.execute("SELECT hash, MIN(mtime) FROM inv.media_instances GROUP BY hash").fetchall())
        cands = dup.candidates(con, oldest, catalog.plausible, mdb.thumbs_dir(mdb.get_meta(con, "inventory")))
        measures = []
        dup.find(cands, radius=args.radius, measures=measures)
        print("\nCandidate pairs among %d photos (%d flat), up to dHash distance %d:"
              % (len(cands), sum(c["low"] for c in cands.values()), args.radius))
        print("  dHash distance: pairs | kept | apart by date, aspect, flat, pixels | pixel difference <=4, <=8, "
              "<=12, <=20, >20")
        by = defaultdict(list)
        for d, diff, why, _, _ in measures:
            by[d].append((diff, why))
        for d in sorted(by):
            rows = by[d]
            why = Counter(w for _, w in rows)
            diffs = [x for x, _ in rows if x is not None]
            bins = [sum(1 for x in diffs if lo < x <= hi) for lo, hi in ((-1, 4), (4, 8), (8, 12), (12, 20))]
            bins.append(sum(1 for x in diffs if x > 20))
            print("  %2d: %6d | %6d | %5d %5d %5d %5d | %s" % (
                d, len(rows), why[None], why["date"], why["aspect"], why["low_detail"], why["pixels"],
                " ".join("%5d" % b for b in bins)))
        _stats_dates(cands, measures)
        _stats_confirmed(cands, measures)
    _stats_small(con)
    con.close()


def _seconds(date):
    from datetime import datetime
    return datetime.strptime(date[:19], "%Y-%m-%d %H:%M:%S").timestamp()


def _stats_dates(cands, measures):
    """Look-alike pairs (pixel difference <= 4) kept apart only by their content dates: how far apart they are.

    Seconds or minutes: bursts. Whole hours: probably the same photo with its clock or time zone fixed on one copy.
    """
    from collections import Counter
    gaps = Counter()
    for d, diff, why, a, b in measures:
        if why != "date" or diff is None or diff > 4:
            continue
        g = abs(_seconds(cands[a]["date"]) - _seconds(cands[b]["date"]))
        if g <= 2:
            gaps["<= 2 s"] += 1
        elif g <= 60:
            gaps["<= 1 min"] += 1
        elif g <= 3600 and abs(g - 3600) > 2:
            gaps["<= 1 h"] += 1
        elif g <= 86400 * 2 and min(g % 3600, 3600 - g % 3600) <= 2:
            gaps["whole hours (clock or time zone fixed?)"] += 1
        elif g <= 86400:
            gaps["1 h to 1 day"] += 1
        elif g <= 86400 * 366:
            gaps["1 day to 1 year"] += 1
        else:
            gaps["over 1 year"] += 1
    print("\nLook-alike pairs (pixel difference <= 4) kept apart by their dates, by time between them:")
    print("  " + (", ".join("%s: %d" % kv for kv in gaps.most_common()) or "none"))


def _stats_confirmed(cands, measures):
    """Pairs that pass every check, by distance: confirmed by the same content date, a shared file name, or looks."""
    from collections import defaultdict
    rows = defaultdict(lambda: [0, 0, 0, 0, 0])
    for d, diff, why, a, b in measures:
        if why is not None:
            continue
        r = rows[d]
        if cands[a]["date"] and cands[b]["date"]:
            r[0] += 1
        elif cands[a]["names"] & cands[b]["names"]:
            r[1] += 1
        elif diff is None or diff <= 4:
            r[2] += 1
        elif diff <= 8:
            r[3] += 1
        else:
            r[4] += 1
    from .engines.duplicates import MAX_DISTANCE
    print("\nPairs that pass every check (grouped only up to distance %d), by what confirms them:" % MAX_DISTANCE)
    print("  dHash distance: same content date | same file name | looks only, pixel difference <=4, <=8, <=12")
    for d in sorted(rows):
        print("  %2d: %6d | %6d | %6d %6d %6d" % ((d,) + tuple(rows[d])))


def _stats_small(con):
    """Photos under 0.5 megapixels with a camera in their EXIF (reduced copies that kept it), per camera."""
    rows = con.execute(
        "SELECT m.make, m.model, COUNT(*), SUM(d.best = 0), SUM(d.best = 1) FROM inv.media m "
        "LEFT JOIN main.dup_members d ON d.hash = m.hash WHERE m.kind = 'image' AND m.width * m.height < 500000 "
        "AND (m.make IS NOT NULL OR m.model IS NOT NULL) AND COALESCE(m.nonpersonal, 0) = 0 "
        "GROUP BY m.make, m.model ORDER BY COUNT(*) DESC LIMIT 8").fetchall()
    from .engines.catalog import camera_name
    print("\nPhotos under 0.5 MP with a camera in their EXIF, by camera: total | in a group, another version "
          "kept | in a group, kept")
    for make, model, n, other, kept in rows:
        print("  %-32s %6d | %6d | %6d" % (camera_name(make, model)[:32], n, other or 0, kept or 0))
    if not rows:
        print("  none")
def _missing_restore_modules():
    import importlib.util
    return [m for m in ("numpy", "onnxruntime", "cv2") if importlib.util.find_spec(m) is None]


def _restore_runner(args):
    """(runner, None) for restoration on a worker or in this process, or (None, why it is off)."""
    from .restore import engine
    if args.worker:
        return _worker_client(args.worker, args.worker_token_file), None
    if args.models:
        missing = _missing_restore_modules()
        if missing:
            return None, "local models need %s (%s)" % (", ".join(missing), RESTORE_EXTRA)
        from .restore.models import ModelDir
        restorer = engine.Restorer(ModelDir(args.models), engine.Backend(args.provider, args.threads))
        return engine.LocalRunner(restorer), None
    return None, ("off: start memento serve with --worker URL (a 'memento worker' on a faster machine) "
                  "or --models FOLDER (run the models here)")


def _offer_models(folder):
    """First use: no models yet. On a terminal, offer to download the recommended ones."""
    if not sys.stdin.isatty():
        return False
    from .restore import download
    print("No restoration models in %s yet." % os.path.expanduser(folder))
    try:
        ids = download.choose(folder)
    except (ValueError, EOFError, KeyboardInterrupt) as err:
        print(err or "")
        return False
    return bool(ids) and not download.get(ids, folder)


def cmd_models(args):
    """List the restoration models in a folder, or download them (ADR 0013)."""
    from .restore import download
    from .restore.models import MODELS
    folder = args.dir
    if args.action == "list":
        st = download.describe(folder)
        if any(v != "ok" for v in st.values()):
            print("Download the missing ones with: memento models get --dir %s" % folder)
        return
    if args.ids:
        unknown = [i for i in args.ids if i not in MODELS]
        if unknown:
            sys.exit("Unknown model: %s. Models: %s" % (", ".join(unknown), ", ".join(MODELS)))
        ids = args.ids
    elif args.all:
        ids = list(MODELS)
    elif args.yes or not sys.stdin.isatty():
        ids = [m.id for m in MODELS.values() if m.recommended]
    else:
        try:
            ids = download.choose(folder)
        except ValueError as err:
            sys.exit(str(err))
    if not ids:
        print("Nothing to download.")
        return
    print("Downloading %d model%s into %s" % (len(ids), "s" if len(ids) > 1 else "", os.path.expanduser(folder)))
    failed = download.get(ids, folder)
    if failed:
        sys.exit("Not downloaded: %s" % ", ".join(failed))
    print("Done. Start the worker with: memento worker --models %s" % folder)


def _worker_file(args, name):
    """A file of the worker's own next to its token: update state, live settings (ADR 0023)."""
    return os.path.join(os.path.dirname(os.path.abspath(os.path.expanduser(args.token_file))), name)


def cmd_worker(args):
    from .restore import update
    supervised = bool(args.follow) and os.environ.get(update.CHILD_ENV) == "1"
    if args.follow and not supervised:
        # The supervisor: starts the real worker as a child and starts it again after an update (ADR 0023).
        update.check_branch(args.follow)
        print("memento worker %s: following branch %s of %s; checking %s" % (
            __version__, args.follow, update.source(),
            "every %d min" % args.check_every if args.check_every else "only when memento asks"), flush=True)
        update.State(_worker_file(args, "worker-update.json")).update(branch=args.follow)
        sys.exit(update.supervise(args.argv, _worker_file(args, "worker-update.json")))
    _logging(args)
    missing = _missing_restore_modules()
    if missing:
        sys.exit("memento worker needs %s: %s" % (", ".join(missing), RESTORE_EXTRA))
    import uvicorn
    from .restore import engine
    from .restore.models import ModelDir
    from .restore.tuning import Tuning
    from .restore.worker import Control, create_worker_app, read_or_create_token
    models = ModelDir(args.models, download=not args.no_download)
    present = models.available()
    if not any(present.values()) and args.no_download:
        if not _offer_models(args.models):
            sys.exit("No model files in %s. Download them with: memento models get --dir %s"
                     % (models.folder, args.models))
        present = models.available()
    token, created = read_or_create_token(args.token_file)
    tuning = Tuning(_worker_file(args, "worker-tuning.json"))
    runner = engine.LocalRunner(engine.Restorer(models, engine.Backend(args.provider, args.threads), tuning),
                                where="worker on %s" % args.listen)
    updater = None
    if supervised:
        # Load now every module a run may import later: once a new commit is installed, this process must not
        # mix in its files while it finishes the run in progress.
        import importlib
        for m in ("memento.restore.faces", "memento.restore.tiling", "memento.restore.download",
                  "memento.vision.clip", "memento.vision.musiq", "memento.vision.wire", "starlette.concurrency"):
            try:
                importlib.import_module(m)
            except ImportError:
                pass
        updater = update.Updater(update.State(_worker_file(args, "worker-update.json")),
                                 every=args.check_every * 60)
    control = Control(updater, tuning, supervised)
    print("memento worker %s on http://%s:%d (provider %s; %s)" % (
        __version__, args.listen, args.port, args.provider, ", ".join(runner.restorer.backend.providers())))
    if updater is not None:
        print("Updates: branch %s, commit %s%s" % (updater.branch, (updater.commit or "unknown")[:12],
                                                     "" if updater.why_not is None else " (off: %s)" % updater.why_not))
    print("Models in %s: %s" % (models.folder, ", ".join("%s %s" % (k, "ok" if v else "missing")
                                                       for k, v in present.items())))
    if not args.no_download:
        print("A missing model is downloaded the first time a run needs it.")
    print("Token: %s%s. Copy this file to the machine that runs memento serve."
          % (os.path.expanduser(args.token_file), " (new)" if created else ""))
    import importlib.util
    if present.get("clip-b32") and importlib.util.find_spec("tokenizers") is None:
        print("Photo analysis: the CLIP text side needs 'tokenizers' (%s)." % VISION_EXTRA)
    if args.listen in ("0.0.0.0", "::"):
        print("Warning: listening on every interface. Prefer the private address the other machine uses.")
    print("Ctrl+C stops the run in progress and quits; press it twice to quit at once.")

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            if self.should_exit:      # second Ctrl+C: a model call or a CoreML compilation cannot be waited for
                os._exit(130)
            runner.cancel()
            super().handle_exit(sig, frame)

    server = Server(uvicorn.Config(create_worker_app(runner, token, control), host=args.listen, port=args.port,
                                   log_level="warning"))
    control.server = server
    server.run()
    if control.exit_code is not None:
        sys.exit(control.exit_code)


def _worker_client(url, token_file):
    from .restore import engine
    path = os.path.expanduser(token_file)
    try:
        with open(path) as f:
            token = f.read().strip()
    except OSError:
        sys.exit("No worker token at %s: copy the file that 'memento worker' created on the other machine, "
                 "or give its path with --worker-token-file." % path)
    return engine.WorkerClient(url, token)


def cmd_autorotate(args):
    """Turn the photos that show sideways or upside down, from their faces (ADR 0021); prints numbers only."""
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import autorotate, catalog
    catalog.refresh(con, log=print)
    if args.undo_run is not None:
        if con.execute("SELECT 1 FROM main.rot_runs WHERE id = ?", (args.undo_run,)).fetchone() is None:
            sys.exit("No automatic rotation run %d (memento autorotate --list shows them)." % args.undo_run)
        print("Run %d undone: %d photos back as they were." % (args.undo_run, autorotate.undo_run(con, args.undo_run)))
        return
    if args.list:
        s = autorotate.summary(con)
        print("Looked at: %d photos. %s" % (s["looked"], ", ".join("%s %d" % kv for kv in sorted(s["states"].items()))))
        for r in s["runs"]:
            print("Run %d: looked at %d, turned %d (%d still turned), to check %d%s"
                  % (r["id"], r["looked"], r["turned"], r["still_turned"], r["to_check"],
                     ", undone" if r["undone"] else ""))
        return
    from .restore import engine
    if args.worker:
        runner = _worker_client(args.worker, args.worker_token_file)
        reason = runner.ready()
        if reason:
            sys.exit(reason)
    else:
        import importlib.util
        if importlib.util.find_spec("cv2") is None:
            sys.exit("Finding faces here needs OpenCV (%s), or a worker: --worker URL." % RESTORE_EXTRA)
        from .restore.models import DETECTOR, ModelDir, ModelError
        models = ModelDir(args.models)
        try:
            models.path(DETECTOR)
        except ModelError as err:
            sys.exit("%s\nGet the face detector with: memento models get yunet --dir %s" % (err, args.models))
        runner = engine.LocalRunner(engine.Restorer(models, engine.Backend("cpu")))
    print("Faces looked for on %s" % runner.where)
    try:
        stats = autorotate.run(con, runner, all_cameras=args.all_cameras, everything=args.all, again=args.again,
                               suggest_only=args.suggest_only, limit=args.limit, batch=args.batch)
    except Exception as err:  # noqa: BLE001  model or worker: a clear message, no traceback
        if args.log_level == "debug":
            raise
        sys.exit("Automatic rotation stopped: %s: %s" % (type(err).__name__, err))
    print("Run %d: looked at %d photos in %.0f s (%d thumbnails unreadable)."
          % (stats["run"], stats["looked"], stats["seconds"], stats["failed"]))
    if args.suggest_only:
        print("Turned: 0 (--suggest-only). To check: %d (%d clear turns, only suggested; %d where the faces "
              "disagree). Already upright: %d. No clear face: %d."
              % (stats["to_check"], stats["clear_suggested"], stats["to_check"] - stats["clear_suggested"],
                 stats["upright"], stats["none"]))
    else:
        print("Turned: %d. To check (faces disagree): %d. Already upright: %d. No clear face: %d."
              % (stats["turned"], stats["to_check"], stats["upright"], stats["none"]))
    b = stats["by_turns"]
    if any(b.values()):
        print("Clear turns: %d right, %d upside down, %d left." % (b[1], b[2], b[3]))
    if stats["turned"]:
        print("Each one can be undone in the viewer; the whole run with: memento autorotate --undo-run %d"
              % stats["run"])


def cmd_people(args):
    """Find the faces of every photo and build the tree of similar faces (ADR 0017); prints numbers only."""
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog, people
    catalog.refresh(con, log=print)
    if args.scan:
        from .engines.faces import FaceIndex
        from .restore import engine
        try:
            people.date_range(args.date_from, args.date_to)
        except ValueError as err:
            sys.exit(str(err))
        if args.worker:
            runner = _worker_client(args.worker, args.worker_token_file)
            reason = runner.ready()
            if reason:
                sys.exit(reason)
        else:
            import importlib.util
            if importlib.util.find_spec("cv2") is None:
                sys.exit("Finding faces here needs OpenCV (%s), or a worker: --worker URL." % RESTORE_EXTRA)
            from .restore.models import DETECTOR, RECOGNIZER, ModelDir, ModelError
            models = ModelDir(args.models)
            try:
                models.path(DETECTOR)
                models.path(RECOGNIZER)
            except ModelError as err:
                sys.exit("%s\nGet the face models with: memento models get yunet sface --dir %s" % (err, args.models))
            runner = engine.LocalRunner(engine.Restorer(models, engine.Backend("cpu")))
        index = FaceIndex(db_path, runner)
        todo = people.candidates(con, args.date_from, args.date_to, args.all, args.retry)
        if args.limit:
            todo = todo[:args.limit]
        print("Faces looked for on %s: %d photos to analyse" % (runner.where, len(todo)))
        last = [0.0]

        def progress(s):
            if time.time() - last[0] >= 30 or s["done"] == s["total"]:
                last[0] = time.time()
                print("%d of %d photos, %d faces, %d failed" % (s["done"], s["total"], s["faces"], s["failed"]))

        try:
            stats = people.scan(con, index, todo, progress=progress,
                                log=lambda m: print(m) if args.log_level == "debug" else None)
        except KeyboardInterrupt:
            print("Stopped: what was found is kept; run it again to go on.")
            stats = None
        except OSError as err:
            sys.exit("Scan stopped: %s" % err)
        if stats:
            print("Analysed %d photos in %.0f s: %d faces, %d could not be read."
                  % (stats["done"], stats["seconds"], stats["faces"], stats["failed"]))
    if args.kinds:
        from .engines import face_kinds
        from .engines.faces import FaceIndex
        from .restore import engine
        if args.worker:
            runner = _worker_client(args.worker, args.worker_token_file)
            reason = runner.ready()
            if reason:
                sys.exit(reason)
        else:
            import importlib.util
            missing = [m for m in ("onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
            if missing:
                sys.exit("CLIP here needs %s (%s), or a worker: --worker URL." % (", ".join(missing), VISION_EXTRA))
            from .restore.models import CLIP_VISUAL, ModelDir, ModelError
            models = ModelDir(args.models)
            try:
                models.path(CLIP_VISUAL)
            except ModelError as err:
                sys.exit("%s\nGet the CLIP files with: memento models get clip-b32 --dir %s, or use a worker."
                         % (err, args.models))
            runner = engine.LocalRunner(engine.Restorer(models, engine.Backend("cpu")))
        index = FaceIndex(db_path, runner)
        print("What each face is (CLIP), on %s: %d faces to look at" % (runner.where, len(face_kinds.pending(con,
                                                                                                         args.retry))))
        last = [time.time()]

        def kinds_progress(s):
            if time.time() - last[0] >= 30 or s["done"] == s["total"]:
                last[0] = time.time()
                print("%d of %d faces, %d failed" % (s["done"], s["total"], s["failed"]))
        try:
            stats = face_kinds.classify(con, runner, index, retry=args.retry, limit=args.limit,
                                        progress=kinds_progress)
        except KeyboardInterrupt:
            print("Stopped: what was found is kept; run it again to go on.")
            stats = None
        except Exception as err:  # noqa: BLE001  model or worker: a clear message, no traceback
            if args.log_level == "debug":
                raise
            sys.exit("CLIP stopped: %s: %s" % (type(err).__name__, err))
        if stats:
            print("Looked at %d faces in %.0f s, %d could not be read." % (stats["done"], stats["seconds"],
                                                                          stats["failed"]))
    if args.scan or args.build or args.kinds:
        from .engines import face_detail
        from .engines.faces import FaceIndex
        n = len(face_detail.pending(con))
        if n:
            print("Measuring the real detail of %d faces (once, from their thumbnails)…" % n)
            d = face_detail.measure(con, FaceIndex(db_path, None))
            print("Measured %d faces in %.0f s, %d unreadable." % (d["done"], d["seconds"], d["failed"]))
        params = people.settings(con)
        for k in ("link", "cohesion"):
            if getattr(args, k) is not None:
                params[k] = getattr(args, k)
        for k in people.GATE:
            if getattr(args, k) is not None:
                params["gate"][k] = getattr(args, k)
        info = people.build(con, **params)
        print("Tree of %d faces built in %.1f s: %d groups (%d faces), %d alone. Merges refused: %s."
              % (info["faces"], info["seconds"], info["groups"], info["grouped"], info["faces"] - info["grouped"],
                 ", ".join("%s %d" % kv for kv in sorted(info["refused"].items())) or "none"))
    c = people.counts(con, args.all)
    s = people.summary(con)
    print("Photos: %d, analysed %d, failed %d. Faces: %d." % (c["photos"], c["scanned"], c["failed"], c["faces"]))
    if s["tree"]:
        print("Groups by size: %s; largest %d. By weakest merge: %s."
              % (", ".join("%s: %d" % (k, s["sizes"].get(k, 0)) for k in ("2", "3-9", "10-99", "100+")),
                 s["largest"], ", ".join("%s %d" % (k, s["strength"].get(k, 0)) for k in ("sure", "probable",
                                                                                       "doubtful"))))
        for g in s["top"]:
            print("  Group %d: %d faces in %d photos, %s-%s, mean similarity %.2f, weakest join %.2f"
                  % (g["id"], g["size"], g["photos"], (g["first"] or "?")[:4], (g["last"] or "?")[:4],
                     g["cohesion"], g["weakest"]))
        out = s["tree"]["left_out"]
        if out:
            print("Faces left out of the tree: %s." % ", ".join("%s %d" % kv for kv in sorted(out.items())))
        g = s["tree"]["gate"]
        print("Thresholds: link %.2f, cohesion %.2f; faces with detector score >= %.2f, >= %g px wide, real detail >= "
              "%g px, sharpness >= %g, tilt <= %g degrees, yaw <= %.2f, like at most %d faces (People tab: the faces "
              "left out, by reason)." % (s["tree"]["link"], s["tree"]["cohesion"], g["min_score"], g["min_px"],
                                         g["min_detail"], g["min_sharpness"], g["max_roll"], g["max_yaw"],
                                         g["max_lookalikes"]))
        if "core" in s["tree"]:
            print("Core of the tree: %d good faces (detector score >= %.2f, quality >= %.2f, real detail >= %g px). Of "
                  "the %d other faces, %d joined a group at >= %.2f; the rest are alone."
                  % (s["tree"]["core"], g["core_score"], g["core_quality"], g["core_detail"],
                     s["tree"]["faces"] - s["tree"]["core"], s["tree"]["attached"], g["attach"]))
            from .engines import face_detail
            dist = face_detail.distribution(con)
            if dist:
                print("Real detail of the faces (px): %s." % ", ".join("%s %d" % kv for kv in dist))
        from .engines import face_kinds
        k = face_kinds.counts(con, g["min_person"], g["max_covered"])
        if k["looked"] or k["failed"]:
            print("CLIP looked at %d of %d faces (%d unreadable): not a person %s; covered (sunglasses, a mask, a "
                  "hand) %d, kept out of the core." % (k["looked"], k["faces"], k["failed"],
                                                      ", ".join("%s %d" % kv for kv in sorted(k["not_person"].items()))
                                                      or "none", k["covered"]))
            print("  Covered, by CLIP's certainty: %s (--max-covered sets where the core stops)."
                  % ", ".join("over %.2f %d" % b for b in k["covered_over"]))
        if k["stale"]:
            print("CLIP's prompts changed: memento people --kinds --worker URL (only the prompts are sent again).")
        if s["tree"].get("most_lookalikes"):
            print("Faces that look like the most others: %s (about %d is usual)."
                  % (", ".join(str(c) for c in s["tree"]["most_lookalikes"]), people.K_NEAR))
        if out.get("sideways"):
            print("Sideways faces come in once their photos are turned (memento autorotate).")
        if s["tree"]["new_faces"]:
            print("%d faces found since the tree was built: memento people --build" % s["tree"]["new_faces"])
    else:
        print("No tree yet: memento people --build")


def cmd_analyze(args):
    """CLIP embeddings and scores of every photo (ADR 0012, ADR 0019); prints numbers only."""
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog, vision
    catalog.refresh(con, log=print)
    from .restore import engine
    if args.worker:
        runner = _worker_client(args.worker, args.worker_token_file)
        reason = runner.ready()
        if reason:
            sys.exit(reason)
    else:
        import importlib.util
        missing = [m for m in ("onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
        if missing:
            sys.exit("Photo analysis here needs %s (%s), or a worker: --worker URL." % (", ".join(missing),
                                                                                     VISION_EXTRA))
        from .restore.models import CLIP_VISUAL, ModelDir, ModelError
        models = ModelDir(args.models)
        try:
            models.path(CLIP_VISUAL)
        except ModelError as err:
            sys.exit("%s\nGet the CLIP files with: memento models get clip-b32 --dir %s" % (err, args.models))
        runner = engine.LocalRunner(engine.Restorer(models, engine.Backend(args.provider, args.threads)))
    print("Photo analysis on %s" % runner.where)
    try:
        stats = vision.analyze(con, runner, batch=args.batch, limit=args.limit, everything=args.all,
                               retry=args.retry, rescore_all=args.rescore)
    except Exception as err:  # noqa: BLE001  model or worker: a clear message, no traceback
        if args.log_level == "debug":
            raise
        sys.exit("Photo analysis stopped: %s: %s" % (type(err).__name__, err))
    s = vision.summary(con)
    print("Analysed now: %d (%d thumbnails unreadable) in %.0f s. In all: %d photos analysed, %d unreadable."
          % (stats["done"], stats["failed"], stats["seconds"], s["analyzed"], s["failed"]))
    print("Scores %s." % ("computed again for %d photos" % stats["scored"] if stats["scored"] is not None
                          else "already up to date"))
    c = vision.counts(con)
    print("Weak photos (score >= 0.70 | 0.80 | 0.90; in the queue at %.2f with your marks; marked yes / no):"
          % s["threshold"])
    for flag in vision.FLAG_LABELS:
        r = c[flag]
        print("  %-12s %6d | %6d | %6d   queue %6d   marks %d / %d" % (
            flag, r["0.70"], r["0.80"], r["0.90"], r["queue"], r["marked_yes"], r["marked_no"]))
    kinds = c["blurry_by_kind"]
    print("Blurry photos by kind of blur: camera shake %d, focus %d" % (kinds.get("camera shake", 0),
                                                                        kinds.get("focus", 0)))
    con.close()


def cmd_quality(args):
    """MUSIQ scores and measures of every photo, the queue of those that need an improvement (ADR 0022); prints
    numbers only."""
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog, quality
    if args.cutoff is not None:
        try:
            quality.set_cutoff(con, args.cutoff)
        except ValueError as err:
            sys.exit(str(err))
    if not args.counts_only:
        catalog.refresh(con, log=print)
        from .restore import engine
        if args.worker:
            runner = _worker_client(args.worker, args.worker_token_file)
            reason = runner.ready()
            if reason:
                sys.exit(reason)
        else:
            import importlib.util
            if importlib.util.find_spec("onnxruntime") is None:
                sys.exit("Rating photos here needs onnxruntime (%s), or a worker: --worker URL." % VISION_EXTRA)
            from .restore.models import MUSIQ_MODEL, ModelDir, ModelError
            models = ModelDir(args.models)
            try:
                models.path(MUSIQ_MODEL)
            except ModelError as err:
                sys.exit("%s\nGet it with: memento models get %s --dir %s" % (err, MUSIQ_MODEL, args.models))
            runner = engine.LocalRunner(engine.Restorer(models, engine.Backend("cpu", args.threads)))
        print("Rating photos with MUSIQ on %s" % runner.where)
        try:
            stats = quality.analyze(con, runner, db_path, batch=args.batch, jobs=args.jobs, limit=args.limit,
                                    everything=args.all, retry=args.retry)
        except Exception as err:  # noqa: BLE001  model or worker: a clear message, no traceback
            if args.log_level == "debug":
                raise
            sys.exit("Rating stopped: %s: %s" % (type(err).__name__, err))
        print("Rated now: %d (%d could not be read or rated) in %.0f s." % (stats["done"], stats["failed"],
                                                                            stats["seconds"]))
    s = quality.summary(con)
    c = quality.counts(con)
    print("In all: %d photos rated, %d could not be." % (s["rated"], s["failed"]))
    print("Photos under a MUSIQ score of %s: %s" % (
        " | ".join(c["under"]), " | ".join("%d" % v for v in c["under"].values())))
    print("A fifth or more burnt to white: %d (in the queue whatever the score)" % c["burnt"])
    print("Needs improvement (under %g, burnt, with your marks): %d; marked yes / no: %d / %d"
          % (s["cutoff"], c["queue"], c["marked_yes"], c["marked_no"]))


def cmd_search(args):
    """Index the collection for scene search, or try a search: numbers only (ADR 0024)."""
    _logging(args)
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog, search
    if args.likely is not None or args.floor is not None:
        try:
            search.set_cutoffs(con, args.likely, args.floor)
        except ValueError as err:
            sys.exit(str(err))
    runner = None
    if args.index or args.sentence:
        catalog.refresh(con, log=print)
        if args.worker:
            runner = _worker_client(args.worker, args.worker_token_file)
            reason = runner.ready()
            if reason:
                sys.exit(reason)
    if args.index:
        if runner is None:
            import importlib.util
            missing = [m for m in ("onnxruntime", "tokenizers") if importlib.util.find_spec(m) is None]
            if missing:
                sys.exit("Indexing here needs %s (%s), or a worker: --worker URL." % (", ".join(missing),
                                                                                    VISION_EXTRA))
            from .restore import engine
            from .restore.models import SEARCH_VISUAL, ModelDir, ModelError
            models = ModelDir(args.models)
            try:
                models.path(SEARCH_VISUAL)
            except ModelError as err:
                sys.exit("%s\nGet the SigLIP 2 files with: memento models get siglip2-b16 --dir %s"
                         % (err, args.models))
            index_runner = engine.LocalRunner(engine.Restorer(models, engine.Backend(args.provider, args.threads)))
        else:
            index_runner = runner
        print("Indexing for scene search on %s" % index_runner.where)
        try:
            stats = search.index(con, index_runner, batch=args.batch, limit=args.limit, everything=args.all,
                                 retry=args.retry)
        except Exception as err:  # noqa: BLE001  model or worker: a clear message, no traceback
            if args.log_level == "debug":
                raise
            sys.exit("Indexing stopped: %s: %s" % (type(err).__name__, err))
        print("Indexed now: %d (%d thumbnails unreadable) in %.0f s." % (stats["done"], stats["failed"],
                                                                         stats["seconds"]))
        try:
            fstats = search.index_frames(con, index_runner, batch=args.batch, limit=args.limit, everything=args.all,
                                         retry=args.retry)
        except Exception as err:  # noqa: BLE001
            if args.log_level == "debug":
                raise
            sys.exit("Indexing video frames stopped: %s: %s" % (type(err).__name__, err))
        if fstats["done"] or fstats["failed"]:
            print("Video frames indexed now: %d (%d unreadable) in %.0f s." % (fstats["done"], fstats["failed"],
                                                                               fstats["seconds"]))
    s = search.summary(con)
    likely, floor = search.cutoffs(con)
    print("Scene search: %d of %d photos and videos indexed (%d unreadable); matches from a margin of %g over "
          "the median similarity, less likely ones down to %g." % (s["indexed"], s["indexable"], s["failed"],
                                                                   likely, floor))
    if s["frames_total"]:
        print("Video frames: %d of %d indexed (strips of %d videos; memento videos --scan reads the others)."
              % (s["frames"], s["frames_total"], s["videos"]["scanned"]))
    if args.sentence:
        searcher = search.Searcher(models=args.models, runner=runner, provider=args.provider, threads=args.threads)
        try:
            out = search.search(con, searcher, args.sentence, catalog.Filters(hide_versions=True))
        except search.SearchUnavailable as err:
            sys.exit(str(err))
        q = out["query"]
        for c in q["chips"]:
            print("Filter: %s (from %r)" % (c["label"], c["text"]))
        print("Described as: %r" % q["description"] if q["description"] else "Described as: nothing (filters only)")
        print("Results: %d, of which %d likely matches; %d assets pass the filters but are not indexed yet."
              % (out["total"], out["likely"], out["missing"]))
        scores = [(it["score"], it["chance"]) for it in out["items"] if "score" in it]
        if scores:
            print("Best margins (chance): %s" % ", ".join("%.3f (%.3f)" % x for x in scores[:10]))
        vids = [it for it in out["items"] if it.get("kind") == "video"]
        if vids:
            by_frame = sum(1 for it in vids if "frame" in it)
            print("Videos among the results: %d (%d matched by a frame of their strip, %d moments in all)."
                  % (len(vids), by_frame, sum(len(it.get("moments", [])) for it in vids)))
    con.close()


def cmd_videos(args):
    """Read every video once into a strip of small frames (ADR 0026): numbers only."""
    db_path = os.path.abspath(args.db)
    try:
        con = mdb.connect(db_path)
    except mdb.InventoryError as err:
        sys.exit(str(err))
    from .engines import catalog, videos
    if args.scan:
        catalog.refresh(con, log=print)
        try:
            stats = videos.scan(con, limit=args.limit, everything=args.all, retry=args.retry, jobs=args.jobs,
                                hwaccel=args.hwaccel, max_duration=args.max_duration)
        except videos.VideoError as err:
            sys.exit(str(err))
        if stats["done"] or stats["failed"]:
            speed = stats["video_seconds"] / stats["seconds"] if stats["seconds"] else 0
            print("Read now: %d videos (%d could not be read), %d frames, %.1f h of video in %.0f s (%.0fx real "
                  "time)." % (stats["done"], stats["failed"], stats["frames"], stats["video_seconds"] / 3600,
                              stats["seconds"], speed))
    s = videos.summary(con)
    print("Videos: %d of %d have a strip (%d could not be read), %d frames. How the frames were chosen: %s."
          % (s["scanned"], s["videos"], s["failed"], s["frames"],
             ", ".join("%s %d" % kv for kv in sorted(s["plans"].items())) or "none yet"))
    if s["failed"]:
        reasons = con.execute("SELECT substr(error, 1, instr(error || ':', ':') - 1), COUNT(*) FROM main.vid_scans "
                              "WHERE error IS NOT NULL GROUP BY 1").fetchall()
        print("Not read: %s." % ", ".join("%s %d" % tuple(r) for r in reasons))
    if args.scan and s["scanned"]:
        print("Next: memento search --index adds their frames to scene search.")
    con.close()


def _add_restore_args(p, local=True):
    if local:
        p.add_argument("--models", metavar="FOLDER", help="folder with the restoration models (ONNX)")
    p.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default="cpu",
                   help="ONNX Runtime execution provider for the models (default: cpu)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for the models (0: all)")
    p.add_argument("--log-level", choices=("debug", "info", "warning"), default="info",
                   help="what restorations print: info shows each step and the progress every 10%%, debug every "
                        "tile (default: info)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="memento", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version="memento " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="link memento.db to an archivero inventory (read-only)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="source", metavar="INVENTORY", help="existing archivero inventory (.db)")
    src.add_argument("--folder", help="folder to index first with archivero (scan + media)")
    p.add_argument("--inventory", help="with --folder: where to write the inventory (default: beside memento.db)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("serve", help="start the local server and open the browser")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    p.add_argument("--refresh", action="store_true", help="rebuild the catalog cache even if nothing changed")
    p.add_argument("--worker", metavar="URL", help="restoration on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token, copied from the worker machine (default: %s)" % DEFAULT_TOKEN_FILE)
    _add_restore_args(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("worker", help="serve the restoration models to memento on another machine")
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="folder with the restoration models (default: %s; offered for download when empty)"
                        % DEFAULT_MODELS)
    p.add_argument("--listen", default="127.0.0.1",
                   help="address to listen on: the private address the memento machine reaches (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT)
    p.add_argument("--token-file", default=DEFAULT_TOKEN_FILE,
                   help="token file, created if missing (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--follow", metavar="BRANCH",
                   help="update automatically from this branch of memento's repository: install its new commits "
                        "and restart when idle (ADR 0023); memento can switch the branch from its Worker page")
    p.add_argument("--check-every", type=int, default=15, metavar="MINUTES",
                   help="with --follow: how often to look for a new commit (default: 15; 0: only when asked)")
    p.add_argument("--no-download", action="store_true",
                   help="never download a missing model (default: fetched, checked by SHA-256, when first needed)")
    _add_restore_args(p, local=False)
    p.set_defaults(func=cmd_worker)
    p = sub.add_parser("models", help="list or download the restoration models")
    p.add_argument("action", nargs="?", choices=("list", "get"), default="list",
                   help="list (default) or get: download the chosen models, checked by SHA-256")
    p.add_argument("ids", nargs="*", metavar="MODEL", help="models to get (default: ask, or the recommended ones)")
    p.add_argument("--dir", default=DEFAULT_MODELS, help="models folder (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--all", action="store_true", help="get every model")
    p.add_argument("--yes", action="store_true", help="get the recommended models without asking")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("analyze", help="score every photo with CLIP: what it shows (numbers only)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--worker", metavar="URL", help="run CLIP on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="without --worker: folder with the CLIP files (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--batch", type=int, default=64, help="thumbnails per request (default: 64)")
    p.add_argument("--limit", type=int, default=0, help="analyse at most this many new photos (a trial run)")
    p.add_argument("--all", action="store_true", help="also non-personal pictures (icons, wallpapers…)")
    p.add_argument("--retry", action="store_true", help="try again the thumbnails that could not be read")
    p.add_argument("--rescore", action="store_true", help="compute every score again")
    _add_restore_args(p, local=False)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("search", help="index every photo for scene search, or try a search (numbers only)")
    p.add_argument("sentence", nargs="?", help="a search to try, e.g. 'niños en la playa en verano de 2015'")
    p.add_argument("--index", action="store_true", help="embed the photos and videos not indexed yet")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--worker", metavar="URL", help="run SigLIP 2 on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="folder with the SigLIP 2 files (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--batch", type=int, default=64, help="thumbnails per request (default: 64)")
    p.add_argument("--limit", type=int, default=0, help="index at most this many new assets (a trial run)")
    p.add_argument("--all", action="store_true", help="also non-personal pictures (icons, wallpapers…)")
    p.add_argument("--retry", action="store_true", help="try again the thumbnails that could not be read")
    p.add_argument("--likely", type=float, metavar="MARGIN",
                   help="results this far above the median similarity are matches; kept in memento.db "
                        "(default: 0.06)")
    p.add_argument("--floor", type=float, metavar="MARGIN",
                   help="results less far above it are not shown; kept in memento.db (default: 0.035)")
    _add_restore_args(p, local=False)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("videos", help="read every video once into a strip of small frames (numbers only)")
    p.add_argument("--scan", action="store_true", help="read the videos without a strip yet (ffmpeg, read-only)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--limit", type=int, default=0, help="read at most this many videos (a trial run)")
    p.add_argument("--all", action="store_true", help="also non-personal videos")
    p.add_argument("--retry", action="store_true", help="try again the videos that could not be read")
    p.add_argument("--jobs", type=int, default=2, help="videos read at the same time (default: 2)")
    p.add_argument("--hwaccel", metavar="NAME", help="ffmpeg hardware decoding, e.g. videotoolbox on a Mac")
    p.add_argument("--max-duration", type=float, default=0, metavar="SECONDS",
                   help="leave out videos longer than this (default: no limit)")
    p.set_defaults(func=cmd_videos)

    p = sub.add_parser("quality", help="rate every photo with MUSIQ: the ones that need an improvement (numbers only)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--worker", metavar="URL", help="run MUSIQ on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="without --worker: folder with the MUSIQ file (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--batch", type=int, default=16, help="previews per request (default: 16)")
    p.add_argument("--jobs", type=int, default=4, help="originals read and measured at a time (default: 4)")
    p.add_argument("--limit", type=int, default=0, help="rate at most this many new photos (a trial run)")
    p.add_argument("--all", action="store_true", help="also non-personal pictures (icons, wallpapers…)")
    p.add_argument("--retry", action="store_true", help="try again the photos that could not be read or rated")
    p.add_argument("--cutoff", type=float, metavar="SCORE",
                   help="photos scoring below this are in the queue; kept in memento.db (default: 50)")
    p.add_argument("--counts-only", action="store_true", help="rate nothing: only print the counts")
    p.add_argument("--threads", type=int, default=0, help="without --worker: CPU threads for MUSIQ (0: all)")
    p.add_argument("--log-level", choices=("debug", "info", "warning"), default="info")
    p.set_defaults(func=cmd_quality)

    p = sub.add_parser("autorotate", help="turn sideways photos by their faces, undoable (numbers only)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--worker", metavar="URL", help="find the faces on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="without --worker: folder with the face detector, yunet (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--all-cameras", action="store_true",
                   help="also cameras with an orientation sensor (by default their photos are trusted as they are)")
    p.add_argument("--all", action="store_true", help="also non-personal pictures (icons, wallpapers…)")
    p.add_argument("--again", action="store_true",
                   help="look again at the photos with nothing decided (to check, upright, no face, undone runs)")
    p.add_argument("--suggest-only", action="store_true", help="turn nothing: clear cases go to 'Check rotation' too")
    p.add_argument("--limit", type=int, default=0, help="look at most at this many photos (a trial run)")
    p.add_argument("--batch", type=int, default=64, help="thumbnails per request (default: 64)")
    p.add_argument("--list", action="store_true", help="only show the counts and the latest runs")
    p.add_argument("--undo-run", type=int, metavar="RUN", help="undo the turns of one run (those not changed since)")
    p.add_argument("--log-level", default="info", choices=("info", "debug"), help="debug: tracebacks and timings")
    p.set_defaults(func=cmd_autorotate)

    p = sub.add_parser("people", help="find every photo's faces and group similar ones (numbers only)")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--scan", action="store_true", help="find the faces of the photos not analysed yet, then build")
    p.add_argument("--from", dest="date_from", metavar="DATE", help="scan from this date (YYYY, YYYY-MM or YYYY-MM-DD)")
    p.add_argument("--to", dest="date_to", metavar="DATE", help="scan up to this date; with a range, from its middle out")
    p.add_argument("--all", action="store_true", help="also non-personal pictures (icons, wallpapers…)")
    p.add_argument("--retry", action="store_true", help="try again the photos that could not be read")
    p.add_argument("--limit", type=int, default=0, help="analyse at most this many photos (a trial run)")
    p.add_argument("--build", action="store_true", help="only build the tree again from the faces found")
    p.add_argument("--kinds", action="store_true",
                   help="look at each face with CLIP (statue, painting, animal, object; sunglasses), then build")
    kept = " until changed (then as the last tree)"
    p.add_argument("--link", type=float, help="least similarity of a pair that joins: 0.50" + kept)
    p.add_argument("--cohesion", type=float,
                   help="least mean similarity between two branches that join: 0.30" + kept)
    p.add_argument("--min-score", type=float, help="faces in the tree: least detector score, 0.60" + kept)
    p.add_argument("--min-px", type=float, help="faces in the tree: least width in the analysed picture, 20" + kept)
    p.add_argument("--min-sharpness", type=float, help="faces in the tree: least sharpness, 15" + kept)
    p.add_argument("--max-roll", type=float, help="faces in the tree: most tilt of the eyes in degrees, 30" + kept)
    p.add_argument("--max-yaw", type=float, help="faces in the tree: most turn towards a profile, 0.45" + kept)
    p.add_argument("--max-lookalikes", type=int,
                   help="faces in the tree: like at most this many faces of other photos, 30" + kept)
    p.add_argument("--min-detail", type=int,
                   help="faces in the tree: least effective width, the real detail in px (8-60), 20" + kept)
    p.add_argument("--core-detail", type=int, help="core of the tree: least effective width in px, 24" + kept)
    p.add_argument("--min-person", type=float,
                   help="faces in the tree: least CLIP chance of a real person (with --kinds), 0.50" + kept)
    p.add_argument("--max-covered", type=float,
                   help="core of the tree: most CLIP chance of sunglasses, a mask or a hand, 0.70" + kept)
    p.add_argument("--core-score", type=float, help="core of the tree: least detector score, 0.90" + kept)
    p.add_argument("--core-quality", type=float,
                   help="core of the tree: least quality (size, sharpness, frontal; 0-1), 0.50" + kept)
    p.add_argument("--attach", type=float,
                   help="other faces join a group only this similar to one of its core faces, 0.50" + kept)
    p.add_argument("--core-votes", type=int,
                   help="core branches join only with this many pairs across them from 0.363, 2" + kept)
    p.add_argument("--attach-votes", type=int,
                   help="and only if this many of their nearest core faces are of that group, 2" + kept)
    p.add_argument("--worker", metavar="URL", help="find the faces on a model worker, e.g. http://192.168.64.1:8766")
    p.add_argument("--worker-token-file", default=DEFAULT_TOKEN_FILE,
                   help="the worker's token (default: %s)" % DEFAULT_TOKEN_FILE)
    p.add_argument("--models", metavar="FOLDER", default=DEFAULT_MODELS,
                   help="without --worker: folder with yunet and sface (default: %s)" % DEFAULT_MODELS)
    p.add_argument("--log-level", default="info", choices=("info", "debug"), help="debug: each photo that fails")
    p.set_defaults(func=cmd_people)

    p = sub.add_parser("duplicates", help="near-duplicate counts (numbers only, no paths), for tuning")
    p.add_argument("--db", default=DEFAULT_DB, help="memento database (default: ./memento.db)")
    p.add_argument("--radius", type=int, metavar="BITS",
                   help="also count candidate pairs up to this dHash distance, by distance (slower)")
    p.set_defaults(func=cmd_duplicates)

    args = ap.parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    args.func(args)


if __name__ == "__main__":
    main()
