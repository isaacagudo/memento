# 0004. Synology Photos is the primary export target

- Status: Accepted
- Date: 2026-11-28

## Context

The clean library will live on a Synology NAS. Immich and digiKam are good alternatives and should keep working.

## Decision

- Exports are checked against a real Synology Photos library before the first release (M3).
- Tags use the fields Synology Photos reads (XMP `dc:subject`, IPTC `Keywords`); the hierarchical fields are written
  as well for Immich and digiKam.

## Consequences

- Open until M3: whether Synology Photos reads tags inside videos (XMP in MP4/MOV), and whether to export into the
  Personal Space (`/homes/<user>/Photos`) or the Shared Space (`/photo`).
