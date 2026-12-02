# Date reconstruction

Milestone: M3. Concepts (asset, candidate, edit, batch) are defined in [DESIGN.md](../DESIGN.md#concepts-and-data-model).

Each asset gets every date candidate the evidence offers, each with a confidence. memento proposes the strongest,
and flags the cases where candidates disagree or look like copy dates.

## Evidence

| Evidence | Example | Confidence |
| --- | --- | --- |
| EXIF `DateTimeOriginal` (+ `OffsetTimeOriginal`) | `2007:06:14 18:22:05` | High, unless the camera clock was wrong (see offsets) |
| QuickTime / MP4 `CreationDate` | Often stored in UTC: shifted by the time zone of the place | High once the time zone is known |
| Date in the file name | `IMG_20070614_182205.jpg`, `IMG-20070614-WA0003.jpg`, `Screenshot_2019-03-02` | High for the day, medium for the time |
| Date in a folder name | `2007-06 Viaje a Roma`, `Verano 2009` | Medium: a range, not a moment |
| Neighbours in sequence | `DSC_0412` between dated `DSC_0411` and `DSC_0413` from the same camera | Medium: interpolated |
| Source machine | Personal files of that source span 2006–2008 (from archivero) | Low: a plausibility check |
| File modification date | `mtime` | Low; ignored on copy days (ADR 0010: most dated copies modified that day were taken on another day). Already used by the M1 timeline as an approximate fallback |

## Suspicious dates

They go to a review list:

- placeholder dates such as `2000-01-01`, `1970-01-01` or the camera's factory default;
- dates outside the source machine's span;
- large groups sharing one modification day (a copy, not a shoot).

## Camera clock offsets

A camera with a wrong clock shifts all its photos by the same amount. memento groups assets by camera (make + model
+ serial when present) and source, and compares them with a trusted reference taken at the same event: a phone photo
with GPS time, or a photo of a clock. The user confirms one pair, and memento proposes the same shift for that
camera's whole batch, with a before/after preview.

## Time zones

Once an asset has a location, memento derives the local time zone at that date offline, with `timezonefinder` and
the IANA database. That fixes videos stored in UTC and travel photos taken with the clock still on home time.
