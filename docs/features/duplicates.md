# Duplicates

Milestone: M2 ([ADR 0011](../adr/0011-near-duplicates-from-dhash.md)).

Identical copies are already one asset (same content hash), so memento only has to find the **near** duplicates:
the same picture resized, recompressed or stripped of its metadata (WhatsApp, Facebook or e-mail exports, "web"
versions). For each group it proposes the best version and merges the best metadata from all of them.

- **Exact.** Same content hash: one asset with several instances. Nothing to decide, only to show where the copies
  are: the viewer lists every copy, and the Duplicates view counts them and the space they take.
- **Near.** archivero's perceptual hashes (dHash, from the thumbnails) within 6 bits, confirmed by aspect ratio, by
  the colours of the thumbnails (16 x 16 pixels), and, when both have one, by the same content date to the second.
  Bursts are kept apart by their dates, and an undated copy never joins two groups with different dates.
- **Best version.** The highest resolution, then a camera original over a re-encoded file
  (editing software in the Software tag), then the most complete metadata, then the larger file at the same
  resolution, then the oldest copy. Each group says why its version was kept.
- **Merged metadata.** The kept version can take the date from one version and the GPS from another; the
  comparison view shows where each comes from. It is written at export (M3) as an edit with its origin, so it can
  be undone.
- **Your choice.** "Keep this one" keeps another version; "Not the same" takes a photo out of its group (bursts
  without dates, look-alikes). Both are stored in `memento.db`, survive catalog rebuilds, and can be undone.
- **File names.** Copies of one picture often keep its file name (`IMG_1234` in two folders). Groups where a copy
  of every version shares a file name (folder, extension and case ignored) are marked "same file name", and the
  view can show them apart from the rest, which are the ones worth reviewing.
- **RAW files** are not compared: a RAW and its camera JPEG are one shot, paired as one asset
  ([ADR 0005](../adr/0005-raw-with-jpeg.md)), not two versions to choose between.

The discarded versions are not deleted. They are left out of the export and listed for archivero's cleanup proposals.

## What M2 ships

- **Duplicates view** (tab next to the timeline): every group side by side, ordered by the space in the other
  versions, by the number of versions, by date, or least alike first (largest dHash distance, to review the
  doubtful ones). One column per version: thumbnail (opens the viewer),
  resolution, file, the date in the file and the timeline date, camera, software, GPS, identical copies, path and
  dHash distance to the kept version; the better values stand out. Buttons: "Keep this one", "Not the same" and
  "Undo my choice"; after a choice the card stays in place and shows what is left of its group (or that it is no
  longer a group), with "Undo"; photos taken out of their group are also listed at the bottom. A filter shows the
  groups whose versions share a file name, or those that do not.
- **Timeline.** "Other version" badge on versions not kept, and the filter "Hide other versions" to see the
  collection as the export will have it.
- **Problems inbox.** "Near duplicates": the photos in a group.
- **Viewer.** Says whether the photo is the kept version or another version, with a link to compare them.
- **`memento duplicates`.** Counts only (groups, versions, megabytes, why the kept versions won, how much larger the
  largest version is) and, with `--radius N`, how candidate pairs spread by dHash distance and pixel difference.
  Nothing personal is printed, so the numbers can be shared to tune the thresholds.

Not in M2: joining groups by hand (bursts the user wants as one), RAW + JPEG pairs as one asset
([ADR 0005](../adr/0005-raw-with-jpeg.md)), and writing the merged metadata (export, M3).
