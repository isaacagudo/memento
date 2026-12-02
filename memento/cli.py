"""memento command line.

  memento init --from inventory.db           # link memento.db to an existing archivero inventory
  memento init --folder ~/Pictures           # no inventory yet: run archivero's media scan first
  memento serve                              # start the local server and open the browser
  memento serve --worker http://192.168.64.1:8766   # restoration on a model worker (ADR 0013)
  memento worker --models ~/memento-models --listen 192.168.64.1 --provider coreml
"""

import argparse
import os
import secrets
import sys
import threading
import webbrowser

from . import __version__
from . import db as mdb

DEFAULT_DB = "memento.db"
DEFAULT_PORT = 8765
DEFAULT_WORKER_PORT = 8766
DEFAULT_TOKEN_FILE = "~/.config/memento/worker-token"
RESTORE_EXTRA = "pip install 'memento-photos[restore]'"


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


def cmd_serve(args):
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
    runner, reason = _restore_runner(args)
    print("Restoration: %s" % (runner.where if runner else reason))
    token = secrets.token_urlsafe(18)
    app = create_app(db_path, token=token, restorations=Restorations(db_path, runner, reason or ""))
    url = "http://127.0.0.1:%d/?token=%s" % (args.port, token)
    print("memento %s at %s\n(press Ctrl+C to stop)" % (__version__, url))
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def _missing_restore_modules():
    import importlib.util
    return [m for m in ("numpy", "onnxruntime", "cv2") if importlib.util.find_spec(m) is None]


def _restore_runner(args):
    """(runner, None) for restoration on a worker or in this process, or (None, why it is off)."""
    from .restore import engine
    if args.worker:
        path = os.path.expanduser(args.worker_token_file)
        try:
            with open(path) as f:
                token = f.read().strip()
        except OSError:
            sys.exit("No worker token at %s: copy the file that 'memento worker' created on the other machine, "
                     "or give its path with --worker-token-file." % path)
        return engine.WorkerClient(args.worker, token), None
    if args.models:
        missing = _missing_restore_modules()
        if missing:
            return None, "local models need %s (%s)" % (", ".join(missing), RESTORE_EXTRA)
        from .restore.models import ModelDir
        restorer = engine.Restorer(ModelDir(args.models), engine.Backend(args.provider, args.threads))
        return engine.LocalRunner(restorer), None
    return None, ("off: start memento serve with --worker URL (a 'memento worker' on a faster machine) "
                  "or --models FOLDER (run the models here)")


def cmd_worker(args):
    missing = _missing_restore_modules()
    if missing:
        sys.exit("memento worker needs %s: %s" % (", ".join(missing), RESTORE_EXTRA))
    import uvicorn
    from .restore import engine
    from .restore.models import ModelDir
    from .restore.worker import create_worker_app, read_or_create_token
    models = ModelDir(args.models)
    present = models.available()
    if not any(present.values()):
        sys.exit("No model files in %s. See docs/features/restore.md for the files and their SHA-256." % models.folder)
    token, created = read_or_create_token(args.token_file)
    runner = engine.LocalRunner(engine.Restorer(models, engine.Backend(args.provider, args.threads)),
                                where="worker on %s" % args.listen)
    print("memento worker %s on http://%s:%d (provider %s)" % (__version__, args.listen, args.port, args.provider))
    print("Models in %s: %s" % (models.folder, ", ".join("%s %s" % (k, "ok" if v else "missing")
                                                       for k, v in present.items())))
    print("Token: %s%s. Copy this file to the machine that runs memento serve."
          % (os.path.expanduser(args.token_file), " (new)" if created else ""))
    if args.listen in ("0.0.0.0", "::"):
        print("Warning: listening on every interface. Prefer the private address the other machine uses.")
    uvicorn.run(create_worker_app(runner, token), host=args.listen, port=args.port, log_level="warning")


def _add_restore_args(p, local=True):
    if local:
        p.add_argument("--models", metavar="FOLDER", help="folder with the restoration models (ONNX)")
    p.add_argument("--provider", choices=("cpu", "coreml", "cuda"), default="cpu",
                   help="ONNX Runtime execution provider for the models (default: cpu)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads for the models (0: all)")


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
    p.add_argument("--models", metavar="FOLDER", required=True, help="folder with the restoration models (ONNX)")
    p.add_argument("--listen", default="127.0.0.1",
                   help="address to listen on: the private address the memento machine reaches (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=DEFAULT_WORKER_PORT)
    p.add_argument("--token-file", default=DEFAULT_TOKEN_FILE,
                   help="token file, created if missing (default: %s)" % DEFAULT_TOKEN_FILE)
    _add_restore_args(p, local=False)
    p.set_defaults(func=cmd_worker)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
