# Photo restoration

Milestone: M7 (optional extra, independent of M2–M6). Decisions: [ADR 0013](../adr/0013-on-demand-restoration-on-the-model-worker.md),
[ADR 0018](../adr/0018-motion-deblur-before-enlarging.md) (motion deblur), [ADR 0022](../adr/0022-photos-that-need-improvement-from-musiq.md)
(deblur ticked for photos that need an improvement because they look blurred; first in ADR 0019).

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

## How it works

1. The viewer posts `{model, scale, faces, references, deblur, deblur_passes}`; memento records a queued run in `res_jobs`, with
   the references chosen at that moment when `references` is on.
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
| `res_jobs(id, hash, model, scale, faces, status, error, created, finished, seconds, n_faces, width, height, file, runner, rotation, refs, deblur, deblur_passes)` | One row per run (`refs`: `{face: [references]}` when restored with references; `deblur`: the motion-deblur model, or NULL, and its passes) |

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

CoreML compiles each model on first use (minutes for the large ones) and caches it in `~/.cache/memento/coreml`; if CoreML refuses a model, the CPU runs it. SwinIR-L always runs on the CPU: CoreML
splits it into about 160 partitions, and a first run on an M1 Pro had not finished after 14 minutes, against about 7
minutes per input megapixel on its CPU. Both NAFNet models run whole on CoreML: 2–4 s per megapixel on an M1 Pro
(about 15 s on 4 cloud CPU cores).

Speed on 2–4 cloud CPU cores for a 640 × 480 photo: general v3 about 3 s, Real-ESRGAN x4plus about 60–75 s,
SwinIR-L about 3 minutes, CodeFormer about 4 s per face. On an Apple M1 Pro with CoreML, Real-ESRGAN x4plus took
about 20 s per input megapixel. The panel estimates the time of a run from the median seconds per input megapixel
of the last runs of that model without faces, plus those of the deblur model alone when the step is on
(`seconds_per_megapixel` in `GET /api/restore`).

## Commands

```
memento models get                                                                 # choose and download the models
memento models                                                                     # what is in the folder
memento worker --listen 192.168.64.1 --provider coreml                             # on the Mac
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

**API:** `GET /api/restore` (available, where, models), `GET|POST /api/assets/<hash>/restorations`,
`GET /api/restorations[?recent=20]` (every photo's runs: `active`, pending in run order, and `recent`, finished),
`GET /api/restorations/<id>/image[?v=<created ms>][&download=true]` (cached by the browser only with `v`, because
run ids start again in every memento.db), `DELETE /api/restorations/<id>` (cancels a queued run or
deletes a finished one), `POST /api/restorations/<id>/stop`, and `only=restored` on the timeline lists. The worker:
`GET /health`, `GET /progress`, `POST /cancel`, `POST /restore?model=&scale=&faces=&references=&deblur=&deblur_passes=` with the PNG
as the body (the answer's `X-Memento-Info` echoes the options; memento refuses a deblurred run from a worker that
does not), or with references a zip of the picture, the references and their points (409 when stopped), all with
`Authorization: Bearer <token>`.

## Not in this feature

- Curved hand shake: none of the deblur models tried recovers it; JPEG artifact removal did not help either.
- Restormer, which CoreML runs slowly.
- Diffusion-based restoration (SUPIR and similar): far slower and invents more; to be tested separately.
- Using a restored copy in the export: decided with the export (M3).
