# 0001. Python backend with a React interface shipped in the wheel

- Status: Accepted
- Date: 2026-11-28

## Context

memento needs reliable metadata reading and writing for photos and videos, heavy image work on 100,000+ files,
and a fluid interface (virtualized timeline, map, side-by-side comparisons). The author knows Python well and has not
built desktop UIs in Python. Users should install it with one command.

## Decision

- Backend: Python, **FastAPI + Uvicorn** (typed JSON API, OpenAPI types generated for the frontend, range requests
  for video).
- Metadata: **ExifTool** through `pyexiftool`, as one persistent process (`-stay_open`).
- Images: **Pillow + pillow-heif**; RAW through the embedded JPEG preview. Video: **ffmpeg / ffprobe**.
- Storage: **SQLite** (`memento.db`), with archivero's database attached read-only.
- Interface: **React + TypeScript + Vite**, TanStack Virtual for the grid, Leaflet + OpenStreetMap for the map.
- Packaging: the built interface ships inside the wheel as static files; `pip install memento-photos` and
  `memento serve` open the browser. A desktop wrapper (pywebview) may come at M5.

## Consequences

- Users need Python and ExifTool, not Node.js. Contributors need Node.js only to work on `web/`.
- Two languages in one repo; the API contract (OpenAPI) is the boundary between them.
- Desktop-only toolkits (Qt, Tk) are not used.
