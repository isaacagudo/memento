# 0010. Approximate timeline date from the modification time, skipping copy days

- Status: Accepted
- Date: 2026-12-02
- Amends: [0008](0008-timeline-date-before-date-fixes.md) (its third rule)

## Context

[ADR 0008](0008-timeline-date-before-date-fixes.md) placed an asset by its content date, else by a date in a file
name, else under "No date", and never used modification dates (`mtime`), because a copy's `mtime` is often the day
of a backup.

On real backups many old pictures carry no date at all: early digital cameras that wrote no EXIF, copies resized
for the web or e-mail, scans. With only the rules of ADR 0008 they all end up under "No date". Yet in collections
that were copied with care, the earliest `mtime` among a picture's copies is often the day it was taken: for
pictures that do have a content date, it can be checked, and it often matches within a day. Days when very many
files share one `mtime` are of two kinds: copies (the dated pictures saved that day were taken on other days) and
real events with many pictures (the dated pictures saved that day were taken that day). A plain "too many files on
one day" threshold would throw away the events.

## Decision

- After the content date and the file-name date, an asset is placed by the **earliest modification date of its
  copies** (files and archive members), shown as **approximate**.
- A modification day is a **copy day**, and is never used, when at least 3 copies modified that day belong to
  assets with a content date and fewer than half of those were modified within one day of their content date.
  A day with less evidence than that is trusted, unless 200 or more copies share it, which is treated as a copy.
- The date must be plausible (1980 to next year), like content dates.
- These assets keep a place in the problems inbox ("Approximate date"), carry an "≈ modified" badge on the
  timeline, and the viewer says how they were placed.
- The thresholds live in `engines/catalog.py`. A change to the placing rules bumps `CATALOG_RULES`, which is part
  of the catalog fingerprint, so existing catalogs are rebuilt on the next `memento serve`
  ([ADR 0009](0009-catalog-cache-and-local-server.md)).

## Consequences

- In collections whose files kept their dates, most undated assets get an approximate date; the rest stay under
  "No date".
- A collection whose `mtime` values were all reset by a careless copy loses nothing: its dated pictures reveal the
  copy days, and those are skipped.
- An undated asset copied alone on a day with no dated neighbours is trusted; it can be wrong, which is why the
  date is labelled approximate and stays in the inbox.
- M3 still treats `mtime` as one low-confidence candidate among others ([features/dates.md](../features/dates.md));
  the copy-day detection is reused there.
