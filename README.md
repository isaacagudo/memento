# memento

**Rebuild the story of a photo and video collection scattered across old backups.**

memento puts every picture on one timeline, shows where each copy lives, fixes wrong or missing dates in batches,
adds locations, and exports one clean, deduplicated library ready for Synology Photos, Immich or digiKam.
It works on top of [archivero](https://github.com/isaacagudo/archivero)'s inventory and **never modifies the backups**:
every correction is stored as data and written only into the exported copies.

> The name comes from the film *Memento*, whose hero orders his past from annotated Polaroids because he cannot
> trust his memory. memento does the same with photos whose dates cannot be trusted.

## Status

**M1, read-only timeline.** memento shows every photo and video from an archivero inventory on one timeline, with
a viewer that lists every copy of each picture, the machine it came from and all its metadata, and a problems inbox
that counts what needs fixing. Nothing can be changed yet: date fixes and export come in M3
([milestones](docs/DESIGN.md#milestones)).

## Install

Not on PyPI yet. From a checkout (Python 3.10+; Node.js 20.19+ only to build the interface):

```bash
git clone https://github.com/isaacagudo/memento && cd memento
python -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"           # also installs archivero from GitHub
npm --prefix web ci && npm --prefix web run build
```

Optional: [ExifTool](https://exiftool.org) for the raw tags in the viewer, `pillow-heif` for HEIC previews
(both in `[all]`), and ffmpeg for archivero's video thumbnails.

## Use

```bash
# You already have an archivero inventory with its media index (archivero scan … --media):
memento init --from /path/to/inventory.db

# Or let memento ask archivero to index a folder first (the inventory goes next to memento.db):
memento init --folder ~/Pictures

memento serve                      # opens http://127.0.0.1:8765 in the browser
```

`memento.db` is created in the current folder (`--db` to choose). memento refuses to write it inside the backups,
opens the inventory read-only, and accepts only archivero inventories with schema version 2. When archivero indexes
more pictures, the next `memento serve` picks them up. The server listens on 127.0.0.1 only and needs the token in
the URL it prints.

## Develop

```bash
pip install -e ".[dev,all]" && python -m pytest -q
npm --prefix web run dev           # interface with hot reload, against a running `memento serve`
```

For `npm run dev`, open the URL printed by `memento serve` once (it sets the session cookie for 127.0.0.1), then
the Vite URL on 127.0.0.1. CI runs the tests on Python 3.10 and 3.13 and checks that the wheel ships the interface.

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/DESIGN.md](docs/DESIGN.md) | Overview: goals, principles, data model, architecture, milestones |
| [docs/features/](docs/features/) | One file per feature: dates, places, duplicates, interface, export |
| [docs/adr/](docs/adr/) | Architecture decision records: what was decided and why |

## License

[MIT](LICENSE) © 2026 Isaac Agudo
