# 0007. memento never modifies the backups

- Status: Accepted
- Date: 2026-11-28

## Context

The backups are the only copy of many pictures. A bug or a wrong batch fix written into them could not be undone.

## Decision

- memento never writes to a source file or to archivero's database.
- Every correction is a row in `memento.db` (candidates, edits, batches) until export.
- Metadata is written only into exported copies (or `.xmp` sidecars), with ExifTool, and verified by reading back.

## Consequences

- Any batch can be undone until export, and an export can be redone from the same decisions.
- Discarded duplicates are not deleted; they are listed for archivero's cleanup proposals.
