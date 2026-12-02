# 0008. Timeline date before any date fix: content date, else file-name date

- Status: Accepted; amended by [0010](0010-approximate-date-from-modification-time.md) (modification dates)
- Date: 2026-11-28

## Context

M1 shows every asset on a timeline, but date candidates, edits and batches only arrive in M3
([features/dates.md](../features/dates.md)). Until then memento needs a simple, explainable rule for where each
asset goes. Many old pictures have no date inside the file, and copy dates (`mtime`) are often the day of a backup,
not of the picture.

## Decision

- An asset is placed by the **date stored in its content** (archivero `media.date_taken`: EXIF, QuickTime or the
  video's UTC creation time), when it is plausible (1980 to next year).
- Otherwise by the **earliest date found in the name of any of its copies** (`IMG_20070614_…`, `2007-06-14 …`),
  using archivero's file-name parser. It has no time of day, so it sorts at midnight.
- Otherwise it has **no date** and goes to a "No date" section after the dated ones, ordered by the path of its
  first copy, so pictures from the same folder stay together.
- Modification dates and folder names are shown in the viewer but never used to place an asset in M1.
- A content date that is impossible, or exactly 1 January at midnight, is counted as **suspicious**.
- The rule is shown to the user: every asset says which source placed it.

## Consequences

- The rule lives in `engines/catalog.py`. From M3 the timeline uses the effective value instead (latest edit, else
  best candidate, else this rule), so this decision is superseded then.
- Pictures dated only by their file name are counted in the problems inbox, so they can be checked once fixing
  exists.
