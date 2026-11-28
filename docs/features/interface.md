# User interface

Milestones: M1 (timeline, viewer, inbox counts), then each feature adds its view.

The timeline is the home screen; every other view opens from a selection on it. memento runs in the browser at
`http://localhost:8765`. Stack: React + TypeScript + Vite, TanStack Virtual for the grid, Leaflet for the map
([ADR 0001](../adr/0001-stack.md)).

| View | What the user does there |
| --- | --- |
| Timeline | Scrolls years → months → days of thumbnails; a density strip shows where photos pile up (and where suspicious dates cluster); filters by source, camera, kind, "no date", "no GPS" |
| Viewer | Large preview (photo, or video with seeking); all instances with their path and source machine; metadata panel with normalized fields and the raw EXIF/QuickTime tags; date and place candidates with their evidence |
| Problems inbox | Works through queues: no date, suspicious date, conflicting candidates, no location, near duplicates to review |
| Date fixer | For a selection: set a date, shift by an offset, take it from the file or folder name, or align a camera with a reference photo; shows before → after and where the photos land on the timeline |
| Map | Shows located assets; a selection is dropped on the map or assigned a saved place; GPX import; location services run per event |
| Duplicates | Side-by-side comparison of each group, the proposed best version and the merged metadata |
| Events | Proposed groupings by time, place and source, to name them and fix them as a unit |
| Export | Chooses the target folder and layout, shows a dry run, writes, and logs the result |

Selections work everywhere: click, shift-click a range, or lasso a day or an event on the timeline. Every action on a
selection becomes one batch that can be undone from a history panel.
