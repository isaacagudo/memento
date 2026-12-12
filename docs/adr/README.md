# Architecture decision records

One file per decision: the context, what was decided and what follows. A record is not rewritten when the decision
changes; a new record supersedes it and the old one's status points to the new one. Copy
[0000-template.md](0000-template.md) to start a new one.

| ADR | Decision | Status |
| --- | --- | --- |
| [0001](0001-stack.md) | Python backend with a React interface shipped in the wheel | Accepted |
| [0002](0002-archivero-dependency.md) | archivero is a dependency; its database is read-only to memento | Accepted |
| [0003](0003-library-by-date-tags-as-metadata.md) | Library organized by date only; groupings as metadata tags | Accepted |
| [0004](0004-synology-photos-primary-target.md) | Synology Photos is the primary export target | Accepted |
| [0005](0005-raw-with-jpeg.md) | RAW files are exported together with a JPEG | Accepted |
| [0006](0006-location-plugins.md) | Places from image content through optional plugins | Accepted |
| [0007](0007-never-modify-backups.md) | memento never modifies the backups | Accepted |
| [0008](0008-timeline-date-before-date-fixes.md) | Timeline date before any date fix: content date, else file-name date | Accepted, amended by 0010 |
| [0009](0009-catalog-cache-and-local-server.md) | A catalog cache in memento.db, served by a local token-protected server | Accepted |
| [0010](0010-approximate-date-from-modification-time.md) | Approximate timeline date from the modification time, skipping copy days | Accepted |
| [0011](0011-near-duplicates-from-dhash.md) | Near duplicates from archivero's dHash, confirmed by date and pixels; best version by quality | Accepted |
| [0012](0012-local-photo-analysis-with-clip.md) | Local photo analysis with CLIP, served by an optional model worker | Accepted |
| [0013](0013-on-demand-restoration-on-the-model-worker.md) | On-demand photo restoration from the viewer, run on the model worker | Accepted, amended by 0018 and 0023 |
| [0014](0014-rotation-stored-as-a-decision.md) | Rotation chosen in the viewer, stored as a decision and drawn everywhere | Accepted, extended by 0021 |
| [0015](0015-faces-and-references-for-restoration.md) | Faces found on request, and references chosen by the user for each important face | Accepted |
| [0016](0016-faces-restored-with-their-references.md) | Faces restored with the references the user chose, by DMDNet on the worker | Accepted |
| [0017](0017-people-tree-of-similar-faces.md) | People: every photo's faces, grouped in a tree that keeps the pair of faces behind each join | Accepted |
| [0018](0018-motion-deblur-before-enlarging.md) | Motion deblur as an optional first step of a restoration run | Accepted, amended by 0019 |
| [0019](0019-weak-photo-flags-from-clip-scores.md) | Weak-photo flags from CLIP scores, with the user's marks, and the deblur step suggested for blurry photos | Superseded in part by 0022 |
| [0021](0021-automatic-rotation-from-faces.md) | Sideways photos turned automatically from their faces, each turn undoable | Accepted |
| [0022](0022-photos-that-need-improvement-from-musiq.md) | Photos that need an improvement: a MUSIQ score of a 1024 px preview, a cut-off the user sets, plain measures for the reason | Accepted |
| [0023](0023-worker-updates-itself.md) | The model worker updates itself from a branch, fetches missing models, and changes while it runs | Accepted |
| [0024](0024-scene-search-with-siglip2.md) | Scene search from a sentence with SigLIP 2 B/16, dates and kinds read by rules as chips, results by margin over the median | Accepted |
| [0026](0026-scenes-in-videos-from-a-strip-of-frames.md) | Scenes in videos: one pass reads a strip of frames, every frame a search vector, results name the moment | Accepted |


Decisions about the media index and non-personal images live in
[archivero's ADRs](https://github.com/isaacagudo/archivero/tree/main/docs/adr).
