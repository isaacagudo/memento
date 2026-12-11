# Photo restoration

Milestone: M7 (optional extra, independent of M2–M6). Decisions: [ADR 0013](../adr/0013-on-demand-restoration-on-the-model-worker.md),
[ADR 0018](../adr/0018-motion-deblur-before-enlarging.md) (motion deblur), [ADR 0022](../adr/0022-photos-that-need-improvement-from-musiq.md)
(deblur ticked for photos that need an improvement because they look blurred; first in ADR 0019),
[ADR 0023](../adr/0023-worker-updates-itself.md) (the worker updates itself, fetches missing models, CPU or CoreML
per run, live settings), [ADR 0025](../adr/0025-enhancement-modules.md) (a run is an ordered list of enhancement
modules).

Old, small and noisy photos can be enlarged and their faces restored with local models, one photo at a time, from
the viewer; photos shaken during a long exposure can have the smear removed first. Each result is a new picture kept by memento; the original is never changed.

## What the user gets

- A **Restore** panel in the viewer of every photo: "correct motion blur first" (off by default, with the model:
  NAFNet REDS or GoPro, and 1 to 3 passes), a super-resolution model or "no enlarging", the final size (same, x2 or x4, showing the
  pixels), and "restore faces", optionally "with the references you chose" for the faces that have
  them ([faces.md](faces.md), [ADR 0016](../adr/0016-faces-restored-with-their-references.md)).
- The list of runs of that photo: model, size, time, faces found, where it ran, or the error. While a run is in
  progress it shows its stage, tiles done, seconds and an estimate of the time left, and a **Stop** button; a queued
  run can be cancelled.
- A "✦ n" badge on the timeline for photos with finished runs, and a "✦ Restored" filter (in the filter bar and in
  "Your work" in the sidebar) to list them.
- A **Restorations** tab with the runs of every photo: those running or queued, in the order memento will run them
  (with Stop and Cancel), and the latest finished ones; each photo opens in the viewer. It refreshes itself while
  something is pending, and the tab shows how many runs are pending.
- The photo as it is shown: if it was turned in the viewer ([ADR 0014](../adr/0014-rotation-stored-as-a-decision.md)),
  the model gets the turned picture, and the run keeps that rotation so its comparison stays aligned.
- **Compare**: the result fills the stage and the original (or another result) covers its left part; drag across
  the picture, or the slider, to move the dividing line. The photo's important faces are shown side by side below.
- **Download** a result as JPEG, or **Delete** it.

## Models

| Id | Model | Use | Licence |
| --- | --- | --- | --- |
| `nafnet-reds` | NAFNet width 64, REDS | Default motion deblur: trained with JPEG artefacts, safest on old photos | MIT |
| `nafnet-gopro` | NAFNet width 64, GoPro | Motion deblur: sharper on clean photos, can sharpen JPEG blocks | MIT |
| `general-x4v3` | Real-ESRGAN general v3, denoise 0.5 | Default: fast, natural, mild noise removal | BSD-3-Clause |
| `swinir-l` | SwinIR-L, real-world x4 GAN | Most detail; several times slower | Apache-2.0 |
| `esrgan-x4plus` | Real-ESRGAN x4plus | Strong; painterly on noisy photos | BSD-3-Clause |
| `codeformer` | CodeFormer, fidelity 0.7 | Faces; rebuilds features, may change the likeness | S-Lab 1.0, non-commercial only |
| `yunet` | YuNet face detector | Finds faces for `codeformer` and for the face index ([faces.md](faces.md)) | MIT |
| `sface` | SFace face recognizer | Tells whether two faces are the same person ([faces.md](faces.md)) | Apache-2.0 |
| `dmdnet` + `dmdnet-dict` | DMDNet, restoring and reading references | Faces with references of the same person ([faces.md](faces.md)) | CC BY-NC-SA 4.0, non-commercial only |

Files (in the models folder), each checked by SHA-256 before first use:

| File | SHA-256 |
| --- | --- |
| `realesr-general-x4v3-dn0.5_256.onnx` (5 MB) | `52b9ff12b7bfc9d35f6731abecd3e57464407dd05a8475fe3f96742cf09e3530` |
| `SwinIR-L_realx4_128.onnx` (130 MB) | `f3cfe132855eda3b8c57725564bf86ef53eb7dfff8d4f6ad8549d0dbb6f7d552` |
| `RealESRGAN_x4plus_128.onnx` (67 MB) | `7a0dbc57329d73e830c06e637c36968aa4bbfa3ee9e3f059f14535e4bd1fc234` |
| `CodeFormer_w0.7_512.onnx` (377 MB) | `452016fa794da6fc159dc2ffa9943dc385545b269dcd95bc84da1bd7f88763ad` |
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec.onnx` (37 MB) | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |
| `DMDNet_restore_512.onnx` (335 MB) | `ab358d0b9196bf3674c64ddfe12522b691c6b7ff80459d8b83cb524b31de0271` |
| `DMDNet_references_512.onnx` (45 MB) | `45dc2c824b6f2cb47cd80536eb2e2d3de6d9e8a6a5577847cd52c2d962eecef3` |
| `NAFNet-REDS-width64_384.onnx` (137 MB) | `6c49fc3b3f06b51879c9fd462d534bb9988c879dd2a29ab3635080f2d22018aa` |
| `NAFNet-GoPro-width64_384.onnx` (137 MB) | `43d83898bfa2444bb1ec80febee4edd1060fc1cf2e57242ab32101e03e137192` |

`scripts/export_restore_models.py` rebuilds the converted files from the official weights (PyTorch needed
once, only for the conversion) and copies YuNet and SFace from OpenCV Zoo. NAFNet's weights are on Google Drive
only: download its two `.pth` files by hand and pass their folder with `--nafnet`. A missing file only hides its model.

The "Correct motion blur first" tick is off by default, and on for a photo in the *Needs improvement* queue
whose likely reason is *blurred*: see [vision.md](vision.md).

## Enhancement modules (ADR 0025)

Every improvement of a photo is a module, and a run is an ordered list of its steps (a module and its parameters).
The modules live in `memento/restore/enhance.py`; each declares its stage, its parameters (with defaults, for the
panel and the checks), the models it needs, the largest picture it takes, when to suggest it for a photo, and how to
apply it. Steps run in chain order, whatever order they were asked in:

| Stage | Modules | Picture |
| --- | --- | --- |
| (memento) | rotation chosen in the viewer ([ADR 0014](../adr/0014-rotation-stored-as-a-decision.md)) | turned |
| `fix` | `deblur` (`model`, `passes`); later colour, burnt skies, … | original size |
| `enlarge` | `enlarge` (`model`, `scale`) | enlarged |
| `faces` | `faces` (`references`) | as enlarged |

Each module appears at most once in a run. The run keeps its steps with each module's version (`res_jobs.steps`),
so it can be explained and made again. A new improvement is a new module class and its models; the worker, the API
and memento.db need no new parameter or column.

The fields the viewer sends (`model`, `scale`, `faces`, `references`, `deblur`, `deblur_passes`) still spell the
three built-in modules, and memento keeps writing their columns: the two forms are the same run.

## How it works

1. The viewer posts `{model, scale, faces, references, deblur, deblur_passes}`, or the same run as
   `{steps: [{"id": "deblur", "params": {"model": "nafnet-reds", "passes": 1}}, {"id": "enlarge", …}]}`; memento
   records a queued run in `res_jobs`, with its steps and, when `references` is on, the references chosen at that
   moment.
2. One background thread takes runs in order. It reads a copy of the picture (a file on disk, or an archive member
   streamed in memory), decodes it upright (RAW files give their largest embedded JPEG) and sends it as PNG to the
   runner.
3. With `deblur`, the runner first removes motion blur at the original size, tile by tile (384 px tiles, 64 px
   overlap), `deblur_passes` times (each pass on the previous result), and keeps each pass in memory for the next
   runs on the same picture (the latest 6). Then it
   enlarges with the model tile by tile (tiles overlap by 32 px; each drops its outer half-overlap and
   blends the rest, so there are no seams), resizes to the chosen size (x4 then halve for x2, which also looks more
   natural), then restores faces: YuNet finds them, each is aligned to a 512 px crop, restored, and pasted back
   inside a soft oval that leaves hair and background alone. Faces under 24 px in the original are left alone.
   Faces sent with references are cut from the picture before enlarging and restored by DMDNet instead
   ([faces.md](faces.md)).
   Every tile's output is checked: a model's values should stay between 0 and 1, and where they go far outside
   (NAFNet REDS does on some thin dark lines, on any execution provider, and then paints bright coloured squares),
   those pixels and 16 px around them take the input picture instead, faded in over 8 px. The worker's log says how
   many pixels were kept that way.
4. The result comes back as JPEG (quality 95) and is written to `<memento.db>.restored/<ab>/<hash>-<run>.jpg`.

Limits: enlarging up to 2.5 MP input; motion deblur up to 16 MP; faces only, up to 40 MP.

**Stopping and waiting.** Stop is honoured between tiles and between faces, and interrupts the model call in progress
(ONNX Runtime's `RunOptions.terminate`); the run ends as "stopped" and keeps no file. Loading a model cannot be
interrupted (CoreML compiles it on first use, which can take minutes): the run stops as soon as the model is ready,
or the worker can be restarted. If the worker does not answer, queued runs wait, with the reason in the panel, and
start when it is back; memento asks again every 10 s. A run cut short because the worker died fails.

| Table (memento.db) | Holds |
| --- | --- |
| `res_jobs(id, hash, model, scale, faces, status, error, created, finished, seconds, n_faces, width, height, file, runner, rotation, refs, deblur, deblur_passes, provider, steps)` | One row per run (`refs`: `{face: [references]}` when restored with references; `deblur`: the motion-deblur model, or NULL, and its passes; `provider`: cpu or coreml asked for the run, NULL for the worker's default; `runner` ends with the provider really used; `steps`: JSON `[{"id", "v", "params"}]`, the run as enhancement modules in chain order, NULL on runs made before ADR 0025) |

## Where the models run

- **Model worker** (recommended when memento runs in a VM or on a NAS): `memento worker` on a faster machine, for
  example the Mac hosting the VM, with CoreML. It listens on the address given (default `127.0.0.1`; use the private
  address the memento machine reaches), requires the token in `~/.config/memento/worker-token` (created on first
  start, owner-only), and keeps nothing.
- **In memento's process**: `memento serve --models FOLDER [--provider cpu|coreml|cuda]`.

Either needs `pip install 'memento-photos[restore]'` (ONNX Runtime, OpenCV) on the machine that runs the
models. Both print each run on the terminal: the model loaded and the providers it really got (CoreML or CPU), how
long loading took, the progress every 10 % with the time left, the faces found and the total; `--log-level debug`
prints every tile. Ctrl+C on the worker stops the run in progress and quits; a second Ctrl+C quits at once.

**CPU or CoreML per run.** When the worker offers more than one provider, the Restore panel has *Run on*: the
worker's default, CPU or CoreML. The worker keeps a session per model and provider, so both stay loaded; models that
CoreML splits up (SwinIR-L, MUSIQ) always run on the CPU. Time estimates are kept apart for runs that asked for a
provider.

CoreML compiles each model on first use (minutes for the large ones) and caches it in `~/.cache/memento/coreml`; if CoreML refuses a model, the CPU runs it. SwinIR-L always runs on the CPU: CoreML
splits it into about 160 partitions, and a first run on an M1 Pro had not finished after 14 minutes, against about 7
minutes per input megapixel on its CPU. Both NAFNet models run whole on CoreML: 2–4 s per megapixel on an M1 Pro
(about 15 s on 4 cloud CPU cores).

Speed on 2–4 cloud CPU cores for a 640 × 480 photo: general v3 about 3 s, Real-ESRGAN x4plus about 60–75 s,
SwinIR-L about 3 minutes, CodeFormer about 4 s per face. On an Apple M1 Pro with CoreML, Real-ESRGAN x4plus took
about 20 s per input megapixel. The panel estimates the time of a run from the median seconds per input megapixel
of the last runs of that model without faces, plus those of the deblur model alone when the step is on
(`seconds_per_megapixel` in `GET /api/restore`).

## Updates and live settings (ADR 0023)

`memento worker --follow main` keeps the worker up to date by itself. A small supervisor runs the worker as a child
process; every 15 minutes (`--check-every MINUTES`, 0 for only on request) and when asked from memento, the worker
looks up the branch's latest commit in memento's repository. When it moved, the worker installs that commit into its
own Python environment (with uv when installed, else pip), checks that the new code loads, and restarts once no run
is in progress. Runs asked meanwhile wait for it (the worker answers `503 restarting`; memento tries again for up to
two minutes, and queued runs stay queued). If the new code does not start, the supervisor puts the previous commit
back; a failed commit is not tried again by the schedule.

The **Restorations** page shows a *Model worker* box: the version and commit it runs, the branch it follows, the
last check and updates, *Update now*, *Follow it* (another branch, to try a pull request; follow `main` again
afterwards), *Restart*, and the live settings. Only branch names of memento's repository are accepted.

The worker must have been installed once from the repository (`uv pip install "memento-photos[restore,vision] @
git+https://github.com/isaacagudo/memento@main"`), needs git, and keeps its state in `worker-update.json` next to the
token.

**Models on first use.** A model the worker does not have, or whose file no longer matches the checksum in the code
(a new release of it), is downloaded the first time a run needs it, with the progress in the panel, and checked by
SHA-256 like `memento models get`. The panel lists such models with "downloads N MB the first time". So a new model
is a commit that adds it to `restore/models.py` plus its file in a release. `memento worker --no-download` turns this
off. A model file replaced by hand is loaded again on its next use.

**Live settings** (`worker-tuning.json` next to the token, read at the start of every run):

| Setting | Default | What |
| --- | --- | --- |
| `sr_overlap` | 32 | pixels of overlap between enlarging tiles |
| `deblur_overlap` | 64 | pixels of overlap between motion-deblur tiles |
| `guard` | 1 | tile guard on (1) or off (0) |
| `guard_low`, `guard_high` | −0.1, 1.1 | model output accepted; outside it the picture is kept |
| `guard_margin`, `guard_fade` | 16, 8 | pixels kept around a bad one, and the fade back |
| `min_face` | 24 | smallest face restored without references, in original pixels |

## Commands

```
memento models get                                                                 # choose and download the models
memento models                                                                     # what is in the folder
memento worker --listen 192.168.64.1 --provider coreml                             # on the Mac
memento worker --listen 192.168.64.1 --provider coreml --follow main               # ... updating itself
memento serve --worker http://192.168.64.1:8766                                     # on the VM
memento serve --models ~/memento-models                                             # or: run them here
```

`memento models get` lists the models with their size, licence and whether they are present, and asks which to
download: numbers, `all`, or Enter for the recommended ones (general v3, CodeFormer, YuNet, SFace: about 420 MB).
`memento models get swinir-l` names them (`dmdnet` brings `dmdnet-dict` with it; `nafnet-reds` is the motion
deblur); `--yes` takes the recommended
ones without asking; `--dir` picks another folder than `~/memento-models`. Each file is written as `.part` and kept
only if its SHA-256 matches. YuNet and SFace come from OpenCV Zoo; the models converted to ONNX come from the
`models-v1` release of memento
(`MEMENTO_MODELS_URL` points every download at a mirror folder). `memento worker` uses `~/memento-models` by default
and, on a terminal, offers the download when the folder is empty.

Copy `~/.config/memento/worker-token` from the worker machine to the same path on the memento machine (or point
`--worker-token-file` at it).

**API:** `GET /api/restore` (available, where, models, `enhancements`: the modules with their parameters),
`GET|POST /api/assets/<hash>/restorations` (a run shows its `steps`; a new one takes the fields or `steps`),
`GET /api/restorations[?recent=20]` (every photo's runs: `active`, pending in run order, and `recent`, finished),
`GET /api/restorations/<id>/image[?v=<created ms>][&download=true]` (cached by the browser only with `v`, because
run ids start again in every memento.db), `DELETE /api/restorations/<id>` (cancels a queued run or
deletes a finished one), `POST /api/restorations/<id>/stop`, and `only=restored` on the timeline lists. The worker:
`GET /health` (with the modules and versions it knows), `GET /progress`, `POST /cancel`,
`POST /restore?model=&scale=&faces=&references=&deblur=&deblur_passes=&provider=&steps=` with the PNG
as the body (`steps`, JSON, wins over the other parameters when sent; the answer's `X-Memento-Info` echoes the
options and the steps run; memento refuses a deblurred run, one that asked for a provider, or one with a module
other than the built-in three, from a worker that does not), or with references a zip of the picture, the references and their points
(409 when stopped; 503 with `restarting` while it restarts), `GET|POST /update` (`{"branch": …}` to follow another
one), `POST /restart`, `GET|PUT /tuning` (`{"values": {name: value or null}}`), all with
`Authorization: Bearer <token>`. memento relays them as `GET /api/worker`, `POST /api/worker/update`,
`POST /api/worker/restart` and `PUT /api/worker/tuning`.

## Not in this feature

- Curved hand shake: none of the deblur models tried recovers it; JPEG artifact removal did not help either.
- Restormer, which CoreML runs slowly.
- Diffusion-based restoration (SUPIR and similar): far slower and invents more; to be tested separately.
- Using a restored copy in the export: decided with the export (M3).
