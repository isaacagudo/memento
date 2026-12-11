# User interface

Milestones: M1 (timeline, viewer, inbox counts), then each feature adds its view.

The timeline is the home screen; every other view opens from a selection on it. memento runs in the browser at
`http://localhost:8765`. Stack: React + TypeScript + Vite, TanStack Virtual for the grid, Leaflet for the map
([ADR 0001](../adr/0001-stack.md)).

| View | What the user does there |
| --- | --- |
| Timeline | Scrolls years → months → days of thumbnails; a density strip shows where photos pile up (and where suspicious dates cluster); filters by source, camera, kind, "no date", "no GPS", "restored" |
| Search | The search box at the top: results for a sentence, its dates and kinds as chips that can be taken away, best match or newest first; "Find similar photos" from the viewer; the viewer's arrows follow the results (M6, [search.md](search.md)) |
| Restorations | The restoration runs of every photo: running and queued in run order (stop, cancel), and the latest finished; opens a photo in the viewer (M7, [restore.md](restore.md)) |
| Viewer | Large preview (photo, or video with seeking); all instances with their path and source machine; metadata panel with normalized fields and the raw EXIF/QuickTime tags; date and place candidates with their evidence; turning a sideways photo ([ADR 0014](../adr/0014-rotation-stored-as-a-decision.md)); restoration runs and their comparison with the original (M7, [restore.md](restore.md)); its faces drawn over it, the important ones marked, and references of the same person chosen for each, used to restore them and compared face by face ([faces.md](faces.md)) |
| Problems inbox | Works through queues: no date, suspicious date, conflicting candidates, no location, near duplicates to review |
| Date fixer | For a selection: set a date, shift by an offset, take it from the file or folder name, or align a camera with a reference photo; shows before → after and where the photos land on the timeline |
| Map | Shows located assets; a selection is dropped on the map or assigned a saved place; GPX import; location services run per event |
| Duplicates | Side-by-side comparison of each group, the proposed best version and the merged metadata |
| Events | Proposed groupings by time, place and source, to name them and fix them as a unit |
| Export | Chooses the target folder and layout, shows a dry run, writes, and logs the result |

## What M1 ships

The first version only reads ([ADR 0008](../adr/0008-timeline-date-before-date-fixes.md),
[ADR 0009](../adr/0009-catalog-cache-and-local-server.md),
[ADR 0010](../adr/0010-approximate-date-from-modification-time.md)).

- **Timeline.** Months, then days, then square thumbnails from archivero's cache. Only the visible rows exist in
  the page (TanStack Virtual) and assets are fetched one month at a time, so 100,000+ pictures scroll smoothly.
  Assets without a date come last under "No date", ordered by folder. Small badges mark videos (with their
  length), RAW files, dates taken from a file name, approximate dates taken from a modification date ("≈ modified"),
  and non-personal pictures when they are shown.
- **Density strip.** One row per year down the right side, one bar per month whose length grows with the number of
  assets; months with suspicious dates are red. Clicking a year or a month jumps to it.
- **Filters.** Kind (photos, RAW, videos), camera, source machine, "No date", "No GPS", and "Show non-personal"
  (archivero's flag, [ADR 0006](https://github.com/isaacagudo/archivero/blob/main/docs/adr/0006-non-personal-images.md));
  non-personal pictures are hidden by default. Every count follows the filters.
- **Problems inbox (counts).** No date, date from the file name only, approximate date (modification date), suspicious date (1 January at midnight or an
  impossible value), no location, not fully read by archivero. Clicking a queue filters the timeline to it; fixing
  comes with M3.
- **Sources.** The machines and profiles archivero recognized (for example "Windows system drive (probably Windows
  XP), probably a Dell laptop"), with how many assets have a copy there.
- **Viewer.** A 1,600 px preview (rendered on first view, from a copy on disk or from inside an archive, and
  cached), or the video with seeking. The side panel shows the timeline date and what placed it, every copy with
  its path, size, modification date, the date in its name, its source machine and whether it is reachable now,
  archivero's normalized metadata, and the raw tags read by ExifTool when it is installed. Arrow keys move along
  the timeline with the same filters; Esc closes. The open asset is in the URL (`#asset=<hash>`).

Not in M1: selections, batches and every view that changes something.

## What M2 adds

- **Duplicates view**, a tab next to the timeline: each group of near duplicates side by side, the version kept
  and why, the merged metadata, and the buttons to keep another version or take a photo out of its group
  ([features/duplicates.md](duplicates.md#what-m2-ships), [ADR 0011](../adr/0011-near-duplicates-from-dhash.md)).
  The view is in the URL too (`#view=duplicates`, `&group=<hash>` to show one group first).
- **Timeline:** an "other version" badge, and the filter "Hide other versions". **Inbox:** "Near duplicates".
  **Viewer:** whether this is the kept version, with a link to compare.

## Rotation and restoration marks

- **Rotation** ([ADR 0014](../adr/0014-rotation-stored-as-a-decision.md)). The viewer of a photo has turn left
  (↺), turn right (↻) and undo. The turn is stored in memento.db and shows at once in the preview, the timeline
  thumbnail and the duplicates view; the file is never changed.
- **Automatic rotation** ([ADR 0021](../adr/0021-automatic-rotation-from-faces.md)). The sidebar's *Rotation*
  section has "Turn sideways photos by their faces" (with options: also cameras with an orientation sensor; only
  suggest), the progress of the run, and "Undo its n turns" for the latest run. Its queues are *Turned by faces* and
  *Check rotation*. The viewer shows "Shown … automatically, from its faces · Undo", or for a suggestion "Turn it" /
  "Leave it as it is". A photo you undo, or turn yourself, is never turned automatically again. Command line:
  `memento autorotate [--worker URL | --models DIR] [--all-cameras] [--suggest-only] [--again] [--limit N]`,
  `--list` and `--undo-run N`; it prints numbers only. With "only suggest" (`--suggest-only`) the clear turns wait in
  *Check rotation* too: the command counts them apart, and the viewer says "Its faces show it should be …".
- **People** ([people.md](people.md), [ADR 0017](../adr/0017-people-tree-of-similar-faces.md)). The **People** tab
  finds the faces of every photo (optionally a range of dates first, from its middle outwards; *Stop* keeps what was
  found) and shows the groups of similar faces as cards. A group opens as a tree: its core face, the faces that
  joined one by one (weakest first) and the branches that joined, each with the pair of faces that made the join and
  their similarity. A click on a face shows the chain of faces that brought it into the group, and opens its photo.
  Read only for now: groups are numbered by size at each build.
- **Restored photos** ([restore.md](restore.md)). A "✦ n" badge on the timeline marks photos with finished
  restorations, and the "✦ Restored" filter (filter bar, or "Your work → Restored" in the sidebar) shows only them.
  The **Restorations** tab lists the runs of every photo: pending ones in run order, then the latest finished.
- **Weak photos** ([vision.md](vision.md), M6). Once `memento quality` has run, the sidebar shows the *Needs
  improvement* queue. The viewer shows the photo's score against the cut-off, the likely reason and **Needs it /
  It is fine** buttons, and for a photo whose reason is *blurred* opens the Restore panel with "Correct motion blur
  first" ticked.

Selections work everywhere: click, shift-click a range, or lasso a day or an event on the timeline. Every action on a
selection becomes one batch that can be undone from a history panel.
