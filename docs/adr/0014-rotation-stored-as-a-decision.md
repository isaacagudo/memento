# 0014. Rotation chosen in the viewer, stored as a decision and drawn everywhere

- Status: Accepted
- Date: 2026-12-03

## Context

Many old photos show sideways: early cameras had no orientation sensor, scanners save what they were given, and
some programs rotated the pixels but kept, or dropped, the EXIF Orientation tag. memento already applies the tag
when it draws a preview, but when the tag is missing or wrong the picture stays sideways in
the timeline, in the viewer and in what restoration receives ([ADR 0013](0013-on-demand-restoration-on-the-model-worker.md)).

The originals must not change ([ADR 0007](0007-never-modify-backups.md)), and archivero's inventory and thumbnails
are read-only for memento.

## Decision

- The viewer offers **turn left**, **turn right** and **undo** for photos. The choice is stored in memento.db
  (`rotations`: hash, quarter turns clockwise 1–3, time) as a user decision, like the near-duplicate decisions
  ([ADR 0011](0011-near-duplicates-from-dhash.md)); it is kept when the catalog cache is rebuilt.
- The turn applies on top of the picture's own orientation. memento draws it wherever it shows the picture: the
  thumbnail is turned when it is served (archivero's file is not touched), the 1,600 px preview is cached once per
  rotation, and restoration receives the turned picture.
- A restoration run records the rotation it was made with (`res_jobs.rotation`), so its comparison with the
  original stays aligned if the photo is turned again later.
- Image URLs carry the rotation they show (`?r=`), which also keys the browser cache; without it the server uses
  the stored rotation and asks the browser to check again.

## Consequences

- Turning a photo is instant and reversible, and nothing outside memento.db and its cache changes.
- Only quarter turns: no mirroring and no free angles (straightening is editing, a non-goal).
- Videos are not turned for now.
- The export (M3) must apply the rotation to the exported copy (EXIF Orientation or a lossless turn); that choice
  is made with the export.
- Restorations made before a turn keep their old orientation; running the model again gives a turned result.
