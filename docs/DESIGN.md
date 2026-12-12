# memento — design overview

This is the short overview. Each feature has its own file in [features/](features/), and each decision its own
record in [adr/](adr/). Read only what the task at hand needs.

## Goals

- See every photo and video on one timeline, by date, with a preview and all its metadata.
- Know where each picture lives: every path and archive that holds the same content.
- Find duplicates: identical files, and resized or recompressed copies of the same picture.
- Fix dates in batches, from evidence (file names, folders, neighbouring photos, camera clock offsets),
  always previewed and undoable.
- Add locations to photos and videos that have none.
- Export a clean, deduplicated library with corrected metadata, ready for Synology Photos, Immich or digiKam.

**Non-goals**

- Not a photo editor: no crops, filters or manual retouching. The optional restoration (M7) only makes new,
  enlarged copies with local models, never changing the original.
- Not a long-term photo manager: once the library is clean, Synology Photos, Immich or digiKam take over.
- No accounts and no face recognition in the first versions. Cloud services are optional plugins, off by default.

## Principles

1. **Originals untouched.** memento opens archivero's database read-only and never writes to a source file.
   A date or location fix is a row in memento's own database until export. ([ADR 0007](adr/0007-never-modify-backups.md))
2. **Evidence, not guesses.** Every proposed value (a date, a place) keeps its candidates, their source and a
   confidence, so the user sees why memento suggests it.
3. **Preview before applying.** Every batch change shows before → after on the affected photos, with the timeline
   moving accordingly, before it is accepted.
4. **Everything undoable.** Accepted changes are grouped in batches; any batch can be undone until export, and the
   export itself can be redone from the same decisions.
5. **Local and private.** Runs on the user's machine. The only network calls are optional: map tiles, place names
   and the location plugins, each of which can be turned off.

## archivero and the media index

archivero does the slow, read-only work once, during its sweep of the backup; memento only reads its results.
The link between them is a **media index keyed by content hash** that archivero builds (`archivero media`): one
entry per unique picture with its metadata, a 320 px WebP thumbnail and a perceptual hash, linked to every path and
archive member that holds the same content. archivero also flags images nobody took (icons, wallpapers, stock,
web caches); memento hides them by default. The index is specified in archivero's
[ADR 0005](https://github.com/isaacagudo/archivero/blob/main/docs/adr/0005-media-index.md).

## Concepts and data model

memento works on **assets** (unique pictures), not on files: one asset can have many copies across backups, and
every decision is attached to the asset.

| Concept | What it is | Where it lives |
| --- | --- | --- |
| Asset | One unique picture or video, identified by its content hash | archivero `media` |
| Instance | One copy of an asset: a path on disk, or a member of an archive or disk image, with its source machine | archivero `files`, `members` |
| Candidate | A possible value for a field (date, time zone, place), with its origin and confidence | memento `candidates` |
| Edit | An accepted change to a field: old value, new value, origin, batch | memento `edits` |
| Batch | A group of edits accepted together; the unit of undo | memento `batches` |
| Event | Assets close in time and place, from the same source or camera | memento `events` |
| Scene | A part of an event with no long time gap and similar pictures; the unit for location services | memento `scenes` |
| Duplicate group | Assets that are the same picture resized or recompressed, with the chosen best version ([ADR 0011](adr/0011-near-duplicates-from-dhash.md)); identical files are already one asset | memento `dup_groups`, `dup_members` (cache), `dup_decisions` (the user's choices) |
| Place | A named location (bookmark), reusable for geotagging | memento `places` |
| Export | A run that wrote the clean library, with what went where | memento `exports` |
| Photo analysis | Per photo: a MUSIQ quality score with the measures behind its reason, and the user's answer on whether it needs an improvement ([ADR 0022](adr/0022-photos-that-need-improvement-from-musiq.md)); a CLIP embedding and its scores against the labels ([ADR 0019](adr/0019-weak-photo-flags-from-clip-scores.md)) | memento `vis_quality`, `vis_embeddings`, `vis_text`, `vis_scores` (derived), `vis_marks` (the user's answers), `meta.quality_cutoff` |
| Scene search | Per asset: a SigLIP 2 vector of its thumbnail; per sentence searched: its vector; the user's cut-offs ([ADR 0024](adr/0024-scene-search-with-siglip2.md)) | memento `vis_embeddings` (model `SigLIP2-B16-224`), `search_texts` (derived), `meta.search_likely`, `meta.search_floor` |
| Video strip | Per video: one pass that keeps small frames, how they were chosen, and a SigLIP 2 vector per frame for scene search ([ADR 0026](adr/0026-scenes-in-videos-from-a-strip-of-frames.md)) | memento `vid_scans`, `vid_frames`, `vid_frame_vecs` (derived), `<memento.db>.cache/strip/` |
| Catalog cache | Per asset: timeline date, camera, flags and source machines, rebuilt from the inventory | memento `cat_*` ([ADR 0009](adr/0009-catalog-cache-and-local-server.md)) |

memento keeps its tables in `memento.db` and attaches archivero's database read-only (SQLite `ATTACH ... mode=ro`).
archivero's versioned schema is a public contract: memento checks `meta.schema_version` on start and refuses an
unknown major version. ([ADR 0002](adr/0002-archivero-dependency.md))

The **effective value** of a field is the latest accepted edit, else the best candidate, else the value read from the
file. The timeline, the map and the export all use effective values. Until date candidates exist (M3), the timeline
places an asset by the date in its content, else by a date in a copy's file name, else by the earliest modification
date of its copies, skipping days when files were only copied (shown as approximate), else under "No date"
([ADR 0008](adr/0008-timeline-date-before-date-fixes.md), [ADR 0010](adr/0010-approximate-date-from-modification-time.md)).

## Architecture

```mermaid
flowchart LR
    B[(Backups<br/>NAS, disks, archives)] -->|read once| A[archivero<br/>scan + media index]
    A --> ADB[(inventory.db<br/>+ thumbnails)]
    ADB -->|ATTACH read-only| M[memento<br/>FastAPI + engines]
    M <--> MDB[(memento.db<br/>candidates, edits, batches)]
    M <--> UI[Browser UI<br/>React + TypeScript]
    M -.->|optional plugins| S[Location services]
    M -->|export: copy + ExifTool| L[(Clean library<br/>YYYY/MM/)]
```

The only writes go to `memento.db` and to the new library. The stack is recorded in
[ADR 0001](adr/0001-stack.md): FastAPI, ExifTool, Pillow + pillow-heif, ffmpeg, SQLite, and a React + TypeScript
interface shipped inside the wheel, so users install with one `pip install memento-photos`.

**Commands**

```
memento init --from inventory.db      # link memento.db to an existing archivero inventory (M1)
memento init --folder ~/Pictures      # no inventory yet: runs archivero's media scan first (M1)
memento serve                         # start the local server and open the browser (M1)
memento duplicates [--radius N]       # near-duplicate counts, numbers only, to tune the thresholds (M2)
memento serve --worker http://<mac>:8766   # restoration on a model worker (M7)
memento worker --models <folder> --listen <ip> --provider coreml   # on the faster machine (M7)
memento worker --listen <ip> --provider coreml --follow main   # ... updating itself from the repository (ADR 0023)
memento quality --worker http://<mac>:8766 [--cutoff 50]   # MUSIQ rating of every photo, numbers only (M6)
memento analyze --worker http://<mac>:8766   # CLIP scores of every photo, numbers only (M6)
memento search --index --worker http://<mac>:8766   # SigLIP 2 vector of every thumbnail, for scene search (M6)
memento search "niños en la playa en 2015"   # what memento read and how many results, numbers only (M6)
memento videos --scan                 # read every video once into a strip of small frames (ffmpeg, numbers only)
memento autorotate                    # turn sideways photos by their faces, undoable (numbers only)
memento people --scan [--from 2004 --to 2006]   # every photo's faces, then the tree of similar faces (numbers only)
memento people --kinds --worker http://<mac>:8766   # CLIP on each face: statues, paintings, animals out (numbers only)
memento export --to /volume1/homes/isaac/Photos [--dry-run]
memento undo <batch>                  # also available in the UI
```

**Local API** (M1, all `GET`, documented at `/docs` while the server runs): `/api/summary` (totals, inbox counts,
cameras, sources), `/api/days` (assets per day), `/api/assets?from=&to=` or `?undated=true` (one page of the
timeline), `/api/assets/<hash>` (viewer data and neighbours), and `/thumb`, `/preview`, `/original`, `/tags` under
it. Every list takes the same filters: `kind`, `camera`, `source`, `only` (an inbox queue), `nonpersonal` and
`hide_versions`. M2 adds `/api/duplicates` (groups, `sort=saved|versions|date`), `/api/duplicates/summary`,
`/api/duplicates/of/<hash>`, `/api/duplicates/separated`, and the first writes, to `memento.db` only:
`POST /api/duplicates/<hash>/keep`, `POST /api/duplicates/<hash>/separate`, `DELETE /api/duplicates/<hash>/decision`.
Restoration (M7) adds `/api/restore`, `/api/assets/<hash>/restorations` (`GET`, `POST`), `/api/restorations` (`GET`, every
photo's runs) and
`/api/restorations/<id>/image` (`GET`), `/api/restorations/<id>` (`DELETE`: cancels a queued run or deletes a
finished one), `/api/restorations/<id>/stop` (`POST`), and the `restored` queue. Rotation adds `PUT /api/assets/<hash>/rotation` (`{"turns": 0-3}`) and
`?r=` on `/thumb` and `/preview` ([ADR 0014](adr/0014-rotation-stored-as-a-decision.md)). Faces add
`/api/assets/<hash>/faces` (`GET`, and `/scan` `POST`) and `/api/faces/<id>` (`PUT` important), `/refs` (`PUT`),
`/suggestions` (`GET`), `/scan-nearby` (`POST`) and `/crop` (`GET`) ([ADR 0015](adr/0015-faces-and-references-for-restoration.md));
restoring with them adds `references` to a run and `/api/restorations/<id>/faces/<face>` (`GET`)
([ADR 0016](adr/0016-faces-restored-with-their-references.md)); motion deblur adds `deblur` to a run
([ADR 0018](adr/0018-motion-deblur-before-enlarging.md)). Photo analysis adds `vision` to `/api/summary` and
`/api/assets/<hash>` and `PUT /api/assets/<hash>/vision/<flag>` (`{"value": true | false | null}`)
([ADR 0019](adr/0019-weak-photo-flags-from-clip-scores.md)); rating adds `quality` to both,
`PUT /api/assets/<hash>/quality` (`{"value": true | false | null}`) and the `needs_improvement` queue
([ADR 0022](adr/0022-photos-that-need-improvement-from-musiq.md)). Automatic
rotation adds `autorotate` to `/api/summary` and `/api/assets/<hash>`, `PUT /api/assets/<hash>/autorotate`
(`{"action": "undo" | "accept"}`), `/api/autorotate` (`GET` status and runs, `POST` start a run),
`/api/autorotate/runs/<id>/undo` (`POST`), and the `turned_by_faces` and `check_rotation` queues
([ADR 0021](adr/0021-automatic-rotation-from-faces.md)). People adds `/api/people` (`GET`), `/api/people/scan`
(`POST`, and `/stop`), `/api/people/tree` (`POST`), `/api/people/groups` and `/groups/<id>`, `/api/people/ungrouped`, `/api/people/left-out`,
and `/api/faces/<id>/path` and `/thumb` (all `GET`) ([ADR 0017](adr/0017-people-tree-of-similar-faces.md)).
The model worker adds `/api/worker` (`GET`), `/api/worker/update` and `/restart` (`POST`) and `/api/worker/tuning`
(`PUT`), and `provider` to a run ([ADR 0023](adr/0023-worker-updates-itself.md)). Scene search adds `/api/search`
(`q`, `ignore`, `order`, `person`), `/api/assets/<hash>/similar` and `search` to `/api/summary`, and `model` to the
worker's `/embed` and `/embed-text` ([ADR 0024](adr/0024-scene-search-with-siglip2.md)). Videos add
`/api/assets/<hash>/frames` and `/frames/<idx>` (the strip), `t` to `similar`, and `at`, `frame` and `moments` to a
video's search result ([ADR 0026](adr/0026-scenes-in-videos-from-a-strip-of-frames.md)).

**Repository layout:** `memento/` (Python package: `api/` with the FastAPI app, `engines/` with the catalog,
near duplicates, previews, raw tags, restoration runs, faces, people, photo analysis, automatic rotation, scene search
and the rules that read its sentences, the pass over videos, `restore/` with the models,
engine, face analysis, worker, its updates and live settings, `vision/` with CLIP, its labels, MUSIQ's input, SigLIP 2 and what travels to the worker,
`plugins/` from M4, `db.py`, `cli.py`), `web/` (React app; `npm run build` writes it into
`memento/static/`, which the wheel ships), `tests/` (run against an inventory that archivero builds from a small
tree), `scripts/` (`demo_library.py`, a demo collection; `export_restore_models.py`, the restoration models;
`export_quality_model.py`, MUSIQ; `export_search_model.py`, SigLIP 2), `docs/`.

## Features

| Feature | File |
| --- | --- |
| Date reconstruction: candidates, suspicious dates, camera clock offsets, time zones | [features/dates.md](features/dates.md) |
| Places: GPS, event siblings, GPX, clues in the picture through plugins, manual | [features/places.md](features/places.md) |
| Near duplicates and best version | [features/duplicates.md](features/duplicates.md) |
| User interface: timeline, viewer, inbox, fixers, map | [features/interface.md](features/interface.md) |
| Writing metadata and exporting | [features/export.md](features/export.md) |
| Photo analysis: weak photos, subjects, similar pictures (optional, local CLIP) | [features/vision.md](features/vision.md) |
| Scene search: find photos from a sentence in any language, dates read exactly, similar photos (optional, local SigLIP 2) | [features/search.md](features/search.md) |
| Videos: one pass reads a strip of frames; scenes found inside videos, at the moment they happen | [features/videos.md](features/videos.md) |
| Photo restoration: enlarge old photos and restore faces from the viewer (optional, local models) | [features/restore.md](features/restore.md) |
| Faces of a photo, the important ones, and references of the same person to restore them | [features/faces.md](features/faces.md) |
| People: every photo's faces grouped in a tree of similar faces, with why each face is there | [features/people.md](features/people.md) |

## Privacy and performance

- The server listens on `127.0.0.1` only, with a random token in the URL it opens.
- No telemetry. Map tiles come from OpenStreetMap and can point at a self-hosted or offline source.
- Exports keep GPS only where the user decided to; a "strip GPS" option exists per export.
- Location services are off by default; when enabled, only a small copy without metadata is sent, with faces
  blurred locally first ([ADR 0006](adr/0006-location-plugins.md)).
- Photo analysis runs on local model files; the optional model worker listens only on a private interface with a
  token; thumbnails travel to it for CLIP ([ADR 0012](adr/0012-local-photo-analysis-with-clip.md)) and SigLIP 2, with
  the words of a search ([ADR 0024](adr/0024-scene-search-with-siglip2.md)), and previews of
  at most 1024 px for MUSIQ ([ADR 0022](adr/0022-photos-that-need-improvement-from-musiq.md)), and it keeps nothing.
- Restoration sends one decoded photo at a time to that worker, which keeps nothing; results are new files in
  `<memento.db>.restored/` ([ADR 0013](adr/0013-on-demand-restoration-on-the-model-worker.md)).
- With `--follow BRANCH` the worker updates itself: it installs only the head of a branch of memento's repository,
  restarts when idle and puts the previous commit back if the new one does not start; missing models are fetched
  from their recorded source and checked by SHA-256 ([ADR 0023](adr/0023-worker-updates-itself.md)).
- The interface stays responsive with 100,000+ pictures: the timeline is virtualized and the API pages by date range.
- Thumbnails come from archivero's cache; 1,600 px previews are rendered on first view and cached.
- Videos are streamed with HTTP range requests; ExifTool runs as one persistent process (`-stay_open`).
- HEIC through `pillow-heif`; RAW through the embedded JPEG preview.

## Milestones

The first useful version only reads: browsing the whole collection by date, with every copy located, is valuable
before any fix is possible.

1. **M0 — archivero media index** (in archivero): `archivero media`, the `media` table, thumbnail cache,
   perceptual hashes, non-personal flags. Resumable, tested on the demo tree. Done (archivero schema 2).
2. **M1 — Read-only timeline:** `memento init`, `memento serve`, timeline, viewer with instances and metadata,
   problems inbox (counts only). Done: see [features/interface.md](features/interface.md#what-m1-ships).
3. **M2 — Duplicates:** near-duplicate groups, best-version choice, comparison view. Done: see
   [features/duplicates.md](features/duplicates.md#what-m2-ships) and [ADR 0011](adr/0011-near-duplicates-from-dhash.md).
4. **M3 — Dates and export:** date candidates, date fixer with preview and undo, camera offsets, export by date with
   tags, ExifTool writing and verification. First end-to-end release, checked against a real Synology Photos library.
5. **M4 — Places:** events and scenes, geotagging from siblings, GPX import, map view, time zones from location;
   the plugin interface and the first location services, with face blurring.
6. **M5 — Polish:** desktop wrapper (pywebview), Windows support, translations.
7. **M6 — Photo analysis** (optional extra, independent of M2–M5): weak-photo queues, subject filters and similar
   pictures from CLIP embeddings, with an optional model worker on a faster machine
   ([features/vision.md](features/vision.md), [ADR 0012](adr/0012-local-photo-analysis-with-clip.md)). First part
   done: `memento analyze` and the CLIP flags with the user's marks ([ADR 0019](adr/0019-weak-photo-flags-from-clip-scores.md)),
   replaced as queues by `memento quality`: MUSIQ on a 1024 px preview, one *Needs improvement* queue below the user's
   cut-off, the likely reason from plain measures, and motion deblur ticked for blurred photos
   ([ADR 0022](adr/0022-photos-that-need-improvement-from-musiq.md)). Also done:
   sideways photos turned automatically from their faces, each turn undoable, with the *Turned by faces* and *Check
   rotation* queues ([ADR 0021](adr/0021-automatic-rotation-from-faces.md)). Also done: scene search, a search box
   that reads dates and kinds as chips and ranks the rest with SigLIP 2, and similar photos from the viewer
   ([features/search.md](features/search.md), [ADR 0024](adr/0024-scene-search-with-siglip2.md)). Also done: scenes
   inside videos, from a strip of frames read once per video, with the matching moments in the viewer
   ([features/videos.md](features/videos.md), [ADR 0026](adr/0026-scenes-in-videos-from-a-strip-of-frames.md)); next
   for videos: what is said (speech), the people in them and their ages.
8. **M7 — Photo restoration** (optional extra, independent of M2–M6): from the viewer, enlarge a photo with a choice
   of models and restore its faces, optionally removing motion blur first
   ([ADR 0018](adr/0018-motion-deblur-before-enlarging.md)), on the model worker or locally; results are compared side by side and kept as
   new copies ([features/restore.md](features/restore.md),
   [ADR 0013](adr/0013-on-demand-restoration-on-the-model-worker.md)). The important faces can be restored with
   references of the same person chosen from nearby photos ([features/faces.md](features/faces.md), ADRs
   [0015](adr/0015-faces-and-references-for-restoration.md) and [0016](adr/0016-faces-restored-with-their-references.md)).
9. **People** (optional extra, on the faces of M7): every photo's faces grouped by person in a tree that shows why
   each face is there, then confirming and naming, removing wrong faces with those they drew in, search by person
   and age, and references from the person ([features/people.md](features/people.md),
   [ADR 0017](adr/0017-people-tree-of-similar-faces.md)). Phase 1 done: the scan and the read-only tree.

## Open questions

- Does Synology Photos read tags written into videos (XMP inside MP4 and MOV)? Test on a real NAS before M3.
- Export into the Synology Personal Space (`/homes/<user>/Photos`) or the Shared Space (`/photo`)? Decide at M3.
