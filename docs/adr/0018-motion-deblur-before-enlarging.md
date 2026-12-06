# 0018. Motion deblur as an optional first step of a restoration run

- Status: Accepted
- Date: 2026-12-06

## Context

[ADR 0013](0013-on-demand-restoration-on-the-model-worker.md) left deblurring out: on old, small, noisy photos the
deblurring models tried (Restormer, NAFNet-type) did not help, because those photos were soft, not smeared. A
different defect is common too: a photo shaken during a long exposure (indoors, at night), where the whole picture
is smeared in one direction. Super-resolution enlarges the smear, and the face models rebuild the faces but leave
everything around them smeared.

Three motion-deblur models were compared, converted to ONNX with a fixed 384 px tile: NAFNet width 64 trained on
REDS (video frames with motion blur **and JPEG compression**), NAFNet width 64 trained on GoPro (clean synthetic
motion blur), and Restormer for motion deblurring (GoPro). All three are MIT. On three public-domain photos with
synthetic blur, noise and JPEG (quality 85), PSNR gain over the blurred picture:

| Blur | NAFNet REDS | NAFNet GoPro | Restormer |
| --- | --- | --- | --- |
| Straight, 21 px | +1.7 to +2.2 dB | -2.5 to +5.3 dB | +0.6 to +6.2 dB |
| Straight, 35 px at 30° | +2.2 to +2.4 dB | -1.0 to +2.5 dB | -0.8 to +5.0 dB |
| Curved hand shake, 25 and 41 px | -2.0 to +0.6 dB | -1.8 to -0.1 dB | -1.6 to +0.5 dB |
| Seconds per megapixel, 4 cloud CPU cores | about 15 | about 15 | about 80 |

On an Apple M1 Pro with CoreML, both NAFNet models took 2 to 4 s per megapixel; CoreML split Restormer into 92
partitions, which made it very slow. On a real shaken photo, the owner judged NAFNet REDS the clear winner over the
other two.

## Decision

- **An optional step, off by default:** "Correct motion blur first" in the Restore panel, with the model to use.
  On a photo that is not smeared these models only add halos, so the user turns it on per run.
- **First, at the original size.** The step runs before super-resolution and face restoration, on the picture as
  read (after the user's rotation), tile by tile with a 64 px overlap (long smears need more context than enlarging
  does). Faces are then found on the deblurred picture, and faces restored with references (ADR 0016) are cut from
  it. A run can deblur only, without enlarging or faces, to compare the step on its own.
- **NAFNet REDS by default, NAFNet GoPro as an alternative** (`nafnet-reds`, `nafnet-gopro`, 137 MB each, fixed 384
  px tiles: 384 beat 256 by up to 1 dB and leaves fewer seams, because NAFNet's channel attention pools over the
  whole tile). Weights are stored as float16 and cast back inside the graph, as for DMDNet (ADR 0016): half the
  download, and the same PSNR to 0.01 dB on every test case above (outputs within 4e-3 of float32, on a 0–1
  scale). Restormer is left out for now: no better on the owner's photo and much slower.
- **One to three passes**, one by default: each pass runs the model again on the previous result. On the owner's
  photo a second pass looked a little sharper and a third added little. On the synthetic test the mean PSNR gain
  of NAFNet REDS was +0.9 dB after one pass, +0.2 dB after two and -0.3 dB after three (later passes sharpen beyond
  the original), so more passes are a choice to judge on the photo, not a default.
- **The run records its deblur model and passes** (`res_jobs.deblur`, `res_jobs.deblur_passes`, schema 6), like
  its rotation and references, and the worker takes them as `deblur=` and `deblur_passes=` on `POST /restore`.
  memento refuses the result of a worker that does not echo them (one older than this decision), instead of keeping
  a result made without the step.
- **The worker keeps the latest deblurred pictures in memory** (6, one per pass), keyed by the picture, the model
  and the pass, so a second run on the same photo that changes only the enlarging or the faces does not deblur
  again, and asking for one more pass runs only that pass. Nothing is written.
- **Limits:** up to 16 MP for the step (about a minute on the Mac); the enlarging limit of 2.5 MP still applies when
  the run also enlarges.
- **Optional downloads** (`memento models get nafnet-reds`), not in the recommended set, published with the other
  converted models and their MIT notices. NAFNet's official weights are on Google Drive only, so
  `scripts/export_restore_models.py --nafnet FOLDER` converts them from the `.pth` files the user downloaded.

## Consequences

- Photos with a straight smear get visibly sharper edges before enlarging; curved hand shake is not recovered.
- One more step to choose: the panel shows the time estimate of the step from the earlier runs of that model alone.
- The comparison already in place shows the step's effect: a deblur-only run against the original, or the full
  chain against the same chain without the step.
- Future work: suggest the step on photos that look smeared (for example from the CLIP "blurry" score of ADR 0012),
  and a CoreML-friendly Restormer if a photo shows it is worth it.
