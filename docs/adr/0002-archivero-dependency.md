# 0002. archivero is a dependency; its database is read-only to memento

- Status: Accepted
- Date: 2026-11-28

## Context

archivero already walks the backups, hashes files, inspects archives and knows where each copy came from.
Re-implementing that in memento would duplicate the slowest part of the work. Users without an archivero inventory
should still be able to point memento at a plain folder.

## Decision

- memento depends on the `archivero` package.
- `memento init --from inventory.db` attaches an existing inventory read-only (SQLite `ATTACH ... mode=ro`).
- `memento init --folder <path>` runs archivero's media-only scan first, so the index, thumbnails and non-personal
  flags are always built the same way.
- archivero's versioned schema (`meta.schema_version`) is a public contract: memento refuses an unknown major version.

## Consequences

- Every change to archivero's `media`, `files` or `members` tables is a breaking change for memento and needs a
  schema version bump.
- memento's own state lives only in `memento.db`.
