<p align="center">
  <img src="docs/img/banner.svg" alt="memento" width="820">
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3d6b8c">
  <img alt="Built on archivero" src="https://img.shields.io/badge/built%20on-archivero-4a78c2">
  <img alt="Read-only" src="https://img.shields.io/badge/backups-read--only-1f2937">
  <img alt="Local and private" src="https://img.shields.io/badge/runs-locally-3fa37a">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-e8a33d">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-6b7280">
</p>

<p align="center">
  <b>Twenty years of photos. Six old computers. Three backup drives. One "Fotos" folder copied four times.</b><br>
  memento puts every picture back on one timeline, shows where each copy lives, fixes wrong dates in batches,<br>
  and exports one clean library for Synology Photos, Immich or digiKam. <b>Your backups are never touched.</b>
</p>

<p align="center"><sub>The name comes from the film <i>Memento</i>, whose hero orders his past from annotated instant
photos because he cannot trust his memory. memento does the same with photos whose dates cannot be trusted.</sub></p>

---

## ✨ What it does

| | | |
|---|---|---|
| 🗓️ **One timeline** | Every photo and video from every backup, by year, month and day, with a density strip to jump around. Virtualized, so large collections scroll smoothly | ✅ M1 |
| 📍 **Every copy located** | Identical copies are one picture: the viewer lists every path and archive that holds it, and the **machine it came from** (*"Windows XP, probably a Dell laptop"*) | ✅ M1 |
| 🧹 **Only your photos** | Icons, wallpapers, sample pictures and web caches that [archivero](https://github.com/isaacagudo/archivero) flagged are hidden, one click away | ✅ M1 |
| 📥 **Problems inbox** | No date, date only in the file name, approximate date from the modification time, suspicious dates (cameras that were never set), no location, unreadable files | ✅ M1 (counts) |
| 🔍 **All the metadata** | Normalized fields side by side with the raw EXIF, QuickTime and XMP tags (ExifTool) | ✅ M1 |
| 👯 **Near duplicates** | The same picture resized or recompressed by WhatsApp, Facebook or e-mail, side by side: the full-resolution original is kept, the best metadata merged, and you can choose otherwise | ✅ M2 |
| 🕰️ **Dates fixed in batches** | From file names, folders, neighbouring photos and camera clock offsets, always previewed and undoable | M3 |
| 📦 **A clean library** | `YYYY/MM/` by date, deduplicated, tags written with ExifTool and verified, RAW kept with a JPEG | M3 |
| 🗺️ **Places** | GPS from photos of the same event, GPX tracks, a map, and optional plugins that read clues in the picture | M4 |
| 🔎 **Weak photos found** | MUSIQ, an open image-quality model run locally or on a faster machine, rates a preview of every original: one *Needs improvement* queue below a cut-off you choose, the likely reason (small, compressed, dark, burnt, blurred) and your own answer in the viewer; for blurred ones the Restore panel starts with motion deblur ticked | M6 |
| 🔍 **Scene search** | Describe a photo in Spanish, English or another language (*niños en la playa en verano de 2015*): dates and videos in the sentence become chips that filter exactly, SigLIP 2, an open multilingual model run locally or on a faster machine, ranks the rest, and the viewer finds similar photos. Inside videos too: a result starts at the moment that matches | M6 |
| 👪 **People** | Every photo's faces grouped by person in a tree: each join shows the pair of faces that made it and how similar they are, and any face shows the chain of faces that brought it into its group. Confirming, naming and removing wrong faces next | 🚧 phase 1 |
| 🪄 **Old photos restored** | Remove the smear of photos shaken during a long exposure, enlarge small, noisy photos and restore faces with local models, one click per model from the viewer, and compare the results side by side; the models can run on a faster machine. Turn sideways photos without touching the file, by hand or automatically from their faces, each turn undoable. Mark the faces that matter, pick better faces of the same person from nearby photos as references, and restore those faces with them | M7 |

## 🖼️ What it looks like

<p align="center">
  <img src="docs/img/timeline.png" alt="memento timeline: months, days and thumbnails, the problems inbox, sources and the density strip" width="820">
</p>

<p align="center">
  <img src="docs/img/viewer.png" alt="memento viewer: large preview, every copy and its metadata" width="820">
</p>

<p align="center">
  <img src="docs/img/duplicates.png" alt="memento duplicates: four versions of one picture side by side, the original kept" width="820">
</p>

<p align="center">
  <img src="docs/img/restore.png" alt="memento viewer comparing two restorations of the same photo with a dividing line" width="820">
</p>

<sub>Screenshots from the demo collection (`scripts/demo_library.py`): drawn landscapes with real EXIF dates, cameras
and GPS, spread over a NAS, an old laptop, a backup folder and a zip, with copies reduced for the web, sent by
WhatsApp or re-saved in an editor.</sub>

## 🚀 Quick start

Not on PyPI yet. From a checkout (Python 3.10+; Node.js 20.19+ only to build the interface):

```bash
git clone https://github.com/isaacagudo/memento.git
cd memento
pip install -e ".[all]"                          # also installs archivero from GitHub
npm --prefix web ci && npm --prefix web run build

# You already have an archivero inventory with its media index (archivero scan … --media):
memento init --from /path/to/nas.db
# …or let archivero index a folder first (the inventory goes next to memento.db):
memento init --folder ~/Pictures

memento serve                                    # opens http://127.0.0.1:8765
memento duplicates                               # near-duplicate counts (numbers only)
```

Want to try it without your own photos? `python scripts/demo_library.py /tmp/memento-demo` draws a small
collection, indexes it with archivero and links memento to it; then `cd /tmp/memento-demo && memento serve`.

Optional: [ExifTool](https://exiftool.org) for the raw tags (`[all]` brings `pyexiftool`), `pillow-heif` for HEIC,
and ffmpeg so archivero can index videos.

Optional restoration (M7): `memento models get` asks which models to download (Enter takes the recommended ones,
about 420 MB) into `~/memento-models` and checks each file's SHA-256. Then start `memento serve --models
~/memento-models`, or run `memento worker --listen <private ip> --provider coreml` on a faster machine (it offers the
download itself on first start) and `memento serve --worker http://<that ip>:8766`. With `--follow main` the worker
keeps itself up to date from this repository, downloads the models it lacks the first time a run needs them, and
memento's Restorations page can update or restart it and change its settings; each run can choose CPU or CoreML
([ADR 0023](docs/adr/0023-worker-updates-itself.md)). Restoring faces with references
needs `memento models get dmdnet` too (380 MB, non-commercial licence); removing motion blur, `memento models get
nafnet-reds` (137 MB, MIT). See [docs/features/restore.md](docs/features/restore.md).

Optional photo analysis (M6): `pip install 'memento-photos[vision]'`, `memento models get musiq-koniq` (MUSIQ,
110 MB, Apache-2.0), then `memento quality --worker http://<that ip>:8766` (or `--models ~/memento-models` to run it
here); the *Needs improvement* queue appears in the sidebar, and `memento quality --cutoff SCORE` sets how strict it
is. For subjects, `memento models get clip-b32` (CLIP ViT-B/32, 610 MB, MIT) and `memento analyze`. See
[docs/features/vision.md](docs/features/vision.md).

Optional scene search (M6): `memento models get siglip2-b16` (SigLIP 2 B/16: image and text encoders and tokenizer,
1.1 GB, Apache-2.0), then `memento search --index --worker http://<that ip>:8766` (or `--models ~/memento-models` to
run it here) once, and again after new scans; the search box at the top then finds photos from a sentence, and
"Find similar photos" in the viewer. `memento serve` reads sentences with the local text model when the models
folder has it, else on its worker. See [docs/features/search.md](docs/features/search.md).
To search inside videos too, `memento videos --scan` (needs ffmpeg) reads each video once into a strip of small
frames, and the next `memento search --index` adds them: a video result then starts at the moment that matches. See
[docs/features/videos.md](docs/features/videos.md).

Optional automatic rotation: with the face detector (`memento models get yunet`, 0.2 MB, MIT, and OpenCV from
`[restore]`, or a worker), "Turn sideways photos by their faces" in the sidebar, or `memento autorotate`, turns the
photos whose faces are sideways or upside down. Each turn can be undone in the viewer, and a whole run at once. See
[ADR 0021](docs/adr/0021-automatic-rotation-from-faces.md).

Optional People view: with the face models (`memento models get yunet sface`, or a worker), the **People** tab finds
the faces of every photo, in a range of dates first if you like (or `memento people --scan --from 2004 --to 2006`),
and groups similar faces in a tree you can browse; it only reads the photos and keeps small face crops in memento's
cache. Groups grow from the best faces and favour being solid over being whole; faces too poor to compare, and
statues, paintings or animals (`memento people --kinds`, with CLIP), are left out, each with its reason. See
[docs/features/people.md](docs/features/people.md).

## 🧭 How it works

```mermaid
flowchart LR
    B[(Backups<br/>NAS · drives · archives)] -->|read once| A[archivero<br/>scan + media index]
    A --> ADB[(inventory.db<br/>+ thumbnails)]
    ADB -->|attached read-only| M[memento<br/>local server]
    M <--> MDB[(memento.db<br/>catalog, later your fixes)]
    M <--> UI[Browser<br/>timeline · viewer]
    M -.->|M3| L[(Clean library<br/>YYYY/MM/)]
```

- **archivero does the slow part once.** It reads every picture during its sweep of the backup: hash, metadata,
  a 320 px thumbnail and a perceptual hash. memento only reads its results, so opening the timeline takes seconds.
- **Assets, not files.** One picture is one asset, however many copies the backups hold; every decision is attached
  to the asset.
- **Near duplicates by looks, confirmed by evidence.** Resized and recompressed versions are found from archivero's
  perceptual hash, then confirmed by aspect ratio, colours and the date inside the file, so the frames of a burst
  stay apart. The full-resolution camera original is kept; the others are only left out of the export
  ([ADR 0011](docs/adr/0011-near-duplicates-from-dhash.md)).
- **Evidence, not guesses.** Each date says where it came from: the photo itself, a date in a file name, or, marked
  as approximate, the oldest modification date of its copies, skipping days when files were only copied
  ([ADR 0008](docs/adr/0008-timeline-date-before-date-fixes.md), [ADR 0010](docs/adr/0010-approximate-date-from-modification-time.md)).

## 🛡️ Safety promise

- memento **never writes to a source file** or to archivero's database: the inventory is opened read-only, and
  `memento.db` cannot be created inside the backups.
- Every correction (from M3) is a row in `memento.db`, grouped in batches that can be undone until export. Choosing
  which version of a near duplicate to keep (M2) is a row too, and nothing is ever deleted.
- Metadata is written only into the **exported copies**, and checked by reading it back.
- The server listens on **127.0.0.1 only**, with a random token in the URL it opens. No telemetry; cloud services
  for places are optional plugins, off by default.

## 🗺️ Roadmap

| Milestone | What | |
|---|---|---|
| M0 | Media index inside archivero: metadata, thumbnails, perceptual hashes, non-personal flags | ✅ |
| M1 | Read-only timeline: `memento init`, `memento serve`, viewer, problems inbox (counts) | ✅ |
| M2 | Near duplicates, best version, comparison view | ✅ |
| M3 | Date fixer with preview and undo, camera offsets, export with tags, checked against Synology Photos | |
| M4 | Events, places, GPX, map, location plugins with face blurring | |
| M5 | Desktop wrapper, Windows, translations | |
| M6 | Optional photo analysis: photos that need an improvement (MUSIQ) and their marks, deblur suggested for blurred ones, CLIP embeddings (local models, optional model worker); scene search from a sentence and similar photos (SigLIP 2) | 🚧 |
| M7 | Optional photo restoration from the viewer: remove motion blur, enlarge, restore faces, compare models (local models, optional model worker) | |
| People | Faces of every photo grouped in a tree with the reason for each join; confirm, name, remove, search next | 🚧 |

Details in [`docs/DESIGN.md`](docs/DESIGN.md#milestones).

## 📚 Documentation

| Document | What it covers |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | Overview: goals, principles, data model, architecture, local API, milestones |
| [docs/features/](docs/features/) | One file per feature: dates, places, duplicates, interface, export, photo analysis, scene search, videos, restoration, faces, people |
| [docs/adr/](docs/adr/) | Architecture decision records: what was decided and why |

## 🤝 Contributing

```bash
pip install -e ".[dev,all]"
python -m pytest                     # builds a real archivero inventory from a small tree
npm --prefix web run dev             # interface with hot reload, against a running `memento serve`
```

For `npm run dev`, open the URL that `memento serve` prints once (it sets the session cookie for 127.0.0.1), then
the Vite URL on 127.0.0.1. CI runs the tests on Python 3.10 and 3.13 and checks that the wheel ships the interface.

## 📄 License

[MIT](LICENSE) © 2026 Isaac Agudo
