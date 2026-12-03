# 0011. Near duplicates from archivero's dHash, confirmed by date and pixels; best version by quality

- Status: Accepted
- Date: 2026-12-02

## Context

Identical copies are already one asset (same content hash). The other kind of duplicate is the same picture saved
again: resized for the web, sent by WhatsApp or e-mail, re-saved in an editor. Each is a different file and a
different asset, so the timeline shows the same moment two or more times, and an export would keep all of them.

Old backups often hold copies reduced for the web or for e-mail that kept their EXIF, so camera and date alone
cannot tell them from the original. Whatever is kept must be the full-resolution original when it exists.

archivero already computes a 64-bit difference hash (dHash) of every picture's thumbnail
([archivero ADR 0005](https://github.com/isaacagudo/archivero/blob/main/docs/adr/0005-media-index.md)). A dHash
records whether each of 8 x 8 cells is darker than its right neighbour, so it survives resizing and recompression,
but it sees only brightness edges: two different pictures with the same layout can share it, and so do the frames
of a burst.

## Decision

- **Candidates.** Photos (not RAW files, not videos, not non-personal images) whose dHashes differ in at most
  6 bits. They are found through an index of the hash's four 16-bit blocks: two hashes within 6 bits differ in at
  most one bit in at least one block, so each block value is looked up with its 16 one-bit neighbours.
- **Confirmation.** A candidate pair is the same picture only when:
  - the aspect ratios agree within 2 % (a crop is a different picture);
  - if both have a content date, it is the same to the second (a resized copy keeps its EXIF date; a burst does
    not);
  - the thumbnails, reduced to 16 x 16 colour pixels, differ by at most 12 levels (of 255) on average, which
    rejects different pictures with the same layout;
  - a flat picture (fewer than 8 dHash bits set, or unset) also needs that matching date.
- **Groups.** Confirmed pairs are joined closest first. Two groups are never joined if they hold different content
  dates, so an undated copy cannot chain the frames of a burst into one group.
- **RAW files are left out.** A RAW and the JPEG the camera saved with it are the same shot, not a copy saved
  again: their dHashes match and so would their dates. They are paired as one asset
  ([ADR 0005](0005-raw-with-jpeg.md)), so grouping them here would only rank a picture against its own
  development.
- **Best version**, in order: the highest resolution; a camera original (camera make or model, and no
  editing software in the Software tag) over a re-encoded file; the most complete metadata (content date, GPS,
  camera); the larger file at the same resolution (less compressed); the oldest copy by modification time.
- **Merged metadata.** The kept version takes the date, GPS and camera of the first version that has them, in that
  order. M2 only shows it; it is written at export (M3) as an edit with its origin.
- **The user decides.** "Keep this one" makes another version the kept one; "Not the same" takes a photo out of its
  group. Both are rows in `dup_decisions`, keyed by content hash, so they survive catalog rebuilds; either can be
  undone. Candidates and pairs are part of the catalog cache ([ADR 0009](0009-catalog-cache-and-local-server.md));
  groups are recomputed from them whenever a decision changes. Nothing is deleted, from the backups or elsewhere.
- **File names.** A group where a copy of every version has the same file name (without folder or extension, any
  case) is marked as such and can be filtered: such groups are almost always the same picture, so the review can
  focus on the others. A shared name does not override a different content date.
- The thresholds are constants in `memento/engines/duplicates.py`. `memento duplicates --radius N` prints how
  candidate pairs spread by distance and pixel difference (numbers only), to tune them on a real collection.

## Consequences

- The timeline can hide the other versions ("Hide other versions"), and marks them; the problems inbox counts the
  photos in a group; a Duplicates view compares each group side by side.
- A copy whose date was stripped is grouped with its original and, through the merged metadata, gets its date back
  at export, instead of being placed by a WhatsApp file name months later.
- Undated bursts (EXIF stripped from every frame) can still be grouped; "Not the same" splits them.
- A copy rotated without an EXIF orientation, a crop, or a heavy edit (filters, colour changes) is not found.
- `memento.db` moves to schema 2 (new tables only; older databases are upgraded in place) and the catalog is
  rebuilt once.
