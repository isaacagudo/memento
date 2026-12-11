# 0013. On-demand photo restoration from the viewer, run on the model worker

- Status: Accepted; amended by [0018](0018-motion-deblur-before-enlarging.md) (motion deblur for shaken photos) and
  [0023](0023-worker-updates-itself.md) (the worker updates itself and fetches missing models) and
  [0025](0025-enhancement-modules.md) (a run is an ordered list of enhancement modules)
- Date: 2026-12-02

## Context

Many pictures in old backups come from early digital cameras and phones: small (VGA to 1 MP), noisy, soft and
heavily compressed. [ADR 0012](0012-local-photo-analysis-with-clip.md) left restoration for later, with one rule: on
demand, one photo at a time, written as a new derived copy and never over the original.

A comparison of 13 models and combinations on a few such photos chosen by the owner found:

- **Super-resolution:** SwinIR-L (real-world x4 GAN, Apache-2.0) gives the most natural detail but is slow;
  Real-ESRGAN general v3 with a mild denoise (BSD-3-Clause, 1.2 M parameters) is almost as natural and about 15
  times faster; Real-ESRGAN x4plus turns sensor noise into an "oil painting" texture.
- **Faces:** CodeFormer (fidelity 0.7) restores blurred faces convincingly; it rebuilds features, so the result may
  look less like the person. Its licence (S-Lab 1.0) allows non-commercial use only. GFPGAN 1.4 (Apache-2.0) looked
  more artificial.
- **Not useful on these photos:** deblurring models (Restormer, NAFNet-type, trained on synthetic motion blur),
  JPEG artifact removal (FBCNN) and denoising before enlarging (SCUNet), which left a waxy look.

Doing this by hand meant copying each photo from the machine with the backups to a faster one and back. memento
already reads every copy of a picture, including members of archives, and the owner's Mac is much faster than the
VM that runs memento.

## Decision

- The viewer gets a **Restore** panel for photos: choose a super-resolution model, the final size (same, x2, x4)
  and whether to restore faces; each run is listed with its time, and any result can be compared with the original,
  or with another result, by dragging a dividing line. Results can be downloaded or deleted.
- Each run is a row in `res_jobs` (memento.db) and its result a new JPEG in `<memento.db>.restored/`. These files
  are memento's own data, not a cache, and are never written next to the backups.
  ([ADR 0007](0007-never-modify-backups.md))
- memento reads a copy of the picture (a file, or an archive member streamed in memory), decodes it upright and
  sends it as PNG to a **runner**: `memento worker` on another machine over HTTP with a token, or the same engine in
  the memento process (`memento serve --models FOLDER`). Without either, the panel says how to turn it on.
- The worker keeps nothing: it receives one picture, returns the result and forgets both. It listens on an address
  the owner chooses (default `127.0.0.1`) and refuses any request without its token, stored in an owner-only file.
- Models are ONNX files with a fixed input tile (CoreML-friendly), converted from the official weights, in one
  folder, each checked by SHA-256 before use. memento never downloads them; `scripts/export_restore_models.py`
  rebuilds them from the official weights.
- Limits: enlarging only up to 2.5 MP input (x4 of that is 40 MP); restoring faces only on faces at least 24 px wide
  in the original, since below that the model invents the face.

## Consequences

- One click per model on the photo at hand, and side-by-side results without moving files between machines.
- Pictures travel from memento to the worker over the owner's private network; the worker must not be exposed on a
  public interface.
- The panel lists only models whose files the runner has. CodeFormer's non-commercial licence is shown next to it;
  someone using memento commercially must leave its file out.
- Runs are processed one at a time in the order requested; a run cut short by a stop is queued again at the next
  start.
- Restored copies are not part of the export yet. Whether a restored copy can replace or join the original in the
  clean library is a decision for the export milestone.
