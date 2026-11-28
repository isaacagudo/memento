# Duplicates

Milestone: M2.

Identical copies are already one asset (same content hash), so memento only has to find the **near** duplicates:
the same picture resized, recompressed or stripped of its metadata (WhatsApp, Facebook or e-mail exports, "web"
versions). For each group it proposes the best version and merges the best metadata from all of them.

- **Exact.** Same content hash: one asset with several instances. Nothing to decide, only to show where the copies are.
- **Near.** Perceptual hashes (from archivero's thumbnails) within a small distance, confirmed by aspect ratio and,
  when present, by capture date. Bursts and similar shots are kept apart unless the user groups them.
- **Best version.** Highest resolution, then original camera format over re-encoded, then the most complete metadata,
  then the oldest instance.
- **Merged metadata.** The kept version can take the date from one copy and the GPS from another; each such merge is
  an edit with its origin, so it can be undone.

The discarded versions are not deleted. They are left out of the export and listed for archivero's cleanup proposals.
