# 0005. RAW files are exported together with a JPEG

- Status: Accepted
- Date: 2026-11-28

## Context

Some backups hold RAW files. Most viewers and Synology Photos handle JPEG far better than RAW, but the RAW is the
original and must not be lost.

## Decision

- A RAW asset is exported as the RAW plus a JPEG beside it, with the same base name.
- The JPEG is the embedded preview when it is full size, otherwise a conversion.

## Consequences

- The library takes more space; the pair is treated as one asset in memento.
