"""memento command line.

  memento init --from inventory.db           # link memento.db to an existing archivero inventory
  memento init --folder ~/Pictures           # no inventory yet: run archivero's media scan first
  memento serve                              # start the local server and open the browser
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
    token = secrets.token_urlsafe(18)
    app = create_app(db_path, token=token)
    url = "http://127.0.0.1:%d/?token=%s" % (args.port, token)
    print("memento %s at %s\n(press Ctrl+C to stop)" % (__version__, url))
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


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
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
