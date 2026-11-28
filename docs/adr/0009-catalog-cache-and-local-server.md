# 0009. A catalog cache in memento.db, served by a local token-protected server

- Status: Accepted
- Date: 2026-11-28

## Context

The timeline needs fast queries by day, camera, source and problem over 100,000+ assets. Some of what it needs is
not a column in archivero's database: the timeline date ([ADR 0008](0008-timeline-date-before-date-fixes.md)), a
normalized camera name, and the machine each copy came from, which archivero works out in its analysis (zones and
sources) rather than storing. memento must not write to archivero's database
([ADR 0007](0007-never-modify-backups.md)). The interface runs in a browser, and any web page the user visits can
send requests to `localhost`.

## Decision

- memento keeps a **catalog cache** in its own database (`cat_*` tables in `memento.db`): one row per asset with its
  timeline date, camera and flags, the sources (archivero's `Analysis` on a read-only connection), and which source
  each copy belongs to. It holds no decision and can be dropped at any time.
- The cache is rebuilt by `memento init`, and by `memento serve` when a fingerprint of the inventory (counts and
  latest timestamps of `media`, `files` and `members`) has changed, or with `--refresh`.
- The inventory is attached with a read-only SQLite URI (`mode=ro`); if the folder cannot be written (a read-only
  share) it is opened as `immutable`. memento accepts only archivero schema version 2 and refuses anything else.
- `memento serve` listens on `127.0.0.1` only, accepts only `127.0.0.1` and `localhost` as host names (against DNS
  rebinding), and requires a random per-run token: the URL it opens carries it once and the server turns it into an
  HttpOnly, SameSite=Strict cookie.
- Large previews (1,600 px WebP) are rendered on first view from a copy on disk, or from an archive member streamed
  in memory, and cached in `<memento.db>.cache/`. Thumbnails are served straight from archivero's cache.

## Consequences

- The first `memento init` on a large inventory takes as long as archivero's analysis (seconds to a few minutes);
  later starts are instant unless the inventory changed.
- With the inventory in WAL mode, SQLite may leave its `-wal` and `-shm` companion files next to it after a read;
  the database file itself is never written.
- Other programs, and other users of the machine, cannot use the API without the token.
