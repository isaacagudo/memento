# 0003. Library organized by date only; groupings as metadata tags

- Status: Accepted
- Date: 2026-11-28

## Context

Folder-per-event layouts break as soon as a photo belongs to two groupings, and other photo apps ignore them.
The target apps (Synology Photos, Immich, digiKam) read tags from the files.

## Decision

- The exported library is organized by date only: `YYYY/MM/YYYYMMDD_HHMMSS_<camera>.<ext>`.
- Events, sources and other groupings are written as tags: XMP `dc:subject` and IPTC `Keywords` (flat), plus
  `lr:HierarchicalSubject` and `digiKam:TagsList` (hierarchical, e.g. `Event/2007 Rome trip`).

## Consequences

- Albums are rebuilt in the target app from tags (conditional albums in Synology Photos).
- File names carry the corrected date, so the library is readable without any app.
