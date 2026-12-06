# Writing metadata and exporting

Milestone: M3. Decision records: [ADR 0003](../adr/0003-library-by-date-tags-as-metadata.md),
[ADR 0004](../adr/0004-synology-photos-primary-target.md), [ADR 0005](../adr/0005-raw-with-jpeg.md),
[ADR 0007](../adr/0007-never-modify-backups.md).

Metadata is written only into the exported copies, with ExifTool, and checked by reading it back. The backups stay
as they were.

1. **Pick** the best version of each asset (duplicates resolved) and skip assets marked as excluded.
2. **Copy** it into the target library by date only: `YYYY/MM/YYYYMMDD_HHMMSS_<camera>.<ext>`. RAW files are
   exported with a JPEG beside them, with the same base name.
3. **Write** the effective values with ExifTool: `DateTimeOriginal`, `CreateDate` and `OffsetTime*` for photos;
   QuickTime `CreateDate` in UTC for videos; GPS tags for both; XMP for formats that cannot carry EXIF.
   A rotation chosen in the viewer ([ADR 0014](../adr/0014-rotation-stored-as-a-decision.md)) is applied to the
   copy (EXIF `Orientation`, or a lossless turn of the pixels: decided with M3).
4. **Tag** events and other groupings in the metadata instead of folders: XMP `dc:subject` and IPTC `Keywords` for
   flat tags, plus `lr:HierarchicalSubject` and `digiKam:TagsList` for hierarchical ones (`Event/2007 Rome trip`,
   `Source/Old laptop`).
5. **Verify** by reading the copy back and comparing it with what was intended; mismatches go to the export log.
6. **Log** every file written, so an export can be redone or extended later without copying everything again.

## Synology Photos

It [reads and writes XMP and IPTC metadata](https://www.synology.com/en-us/releaseNote/SynologyPhotos) and shows
them as tags, so every memento tag becomes a Synology Photos tag. Tags feed its automatic tag albums and
[conditional albums](https://kb.synology.com/en-id/DSM/help/SynologyPhotos/managing_albums?version=7), which replace
event folders: one conditional album per event tag. The year/month layout also matches how Synology Photos files its
own timeline uploads. Immich and digiKam read the hierarchical tags.

Open: whether Synology Photos reads tags inside videos, and Personal vs Shared Space (see
[DESIGN.md](../DESIGN.md#open-questions)).

## Sidecar mode

Optional: writes `.xmp` files next to the exported originals instead of touching them, for users who want
bit-identical files. Writing into the backups themselves is not offered.
