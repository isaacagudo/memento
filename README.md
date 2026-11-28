# memento

**Rebuild the story of a photo and video collection scattered across old backups.**

memento puts every picture on one timeline, shows where each copy lives, fixes wrong or missing dates in batches,
adds locations, and exports one clean, deduplicated library ready for Synology Photos, Immich or digiKam.
It works on top of [archivero](https://github.com/isaacagudo/archivero)'s inventory and **never modifies the backups**:
every correction is stored as data and written only into the exported copies.

> The name comes from the film *Memento*, whose hero orders his past from annotated Polaroids because he cannot
> trust his memory. memento does the same with photos whose dates cannot be trusted.

## Status

Design phase. Nothing to install yet. The first milestone (M0) is the media index inside archivero; memento's own
code starts at M1, a read-only timeline.

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/DESIGN.md](docs/DESIGN.md) | Overview: goals, principles, data model, architecture, milestones |
| [docs/features/](docs/features/) | One file per feature: dates, places, duplicates, interface, export |
| [docs/adr/](docs/adr/) | Architecture decision records: what was decided and why |

## License

[MIT](LICENSE) © 2026 Isaac Agudo
