# 0022. Photos that need an improvement: a MUSIQ score of a 1024 px preview, a cut-off the user sets, and plain measures for the reason

- Status: Accepted
- Date: 2026-12-10

## Context

[ADR 0019](0019-weak-photo-flags-from-clip-scores.md) flagged weak photos from zero-shot CLIP scores of archivero's
320 px thumbnails: *blurry*, *bad quality* and *dim indoors* at 0.80 or more. Reviewed on a real collection, the
queues were wrong in both directions. CLIP is fed a 224 px picture, and at that size a large photo with motion blur
looks sharp, while a small sharp photo looks soft; the scores mixed the content of a picture with its defects.

Measures computed on the original at full size (sharpness of the most detailed tiles, noise, the direction of the
blur, a trial deblur of a crop) were tried next and judged not conclusive: distant landscapes and photos with a
shallow focus looked blurred at 100 %, and documents and scans looked sharpest.

So the owner marked a random sample of photos as *fine* or *needs an improvement* (and why), and several no-reference
image quality models were compared against those marks on previews of 1024 px on the longer side and on crops of
the originals. The learned quality models on the whole preview separated the two groups clearly better than CLIP or
any single measure; MUSIQ (Google Research, trained on KonIQ-10k) was the best of them and the only one whose code
and weights are under a licence that allows redistribution (Apache-2.0): TOPIQ, CLIP-IQA+, QualiCLIP and the
weights packaged by pyiqa are for non-commercial use only. None of the models told *why* a photo is weak: the
megapixels and the JPEG quality pointed at small or compressed photos, the brightness at dark ones. Previews did
better than full-size crops.

## Decision

- **`memento quality`** reads each photo's original (an image file or an archive member, read-only as always),
  makes a preview of at most **1024 px** on its longer side (never enlarged; pictures over 30 megapixels are halved
  first), measures its **megapixels**, **JPEG quality** (from the quantization table), **brightness** and the share
  of **burnt** pixels (all three channels at 250 or more), and sends
  the preview to the runner: this computer or `memento worker` (`POST /quality`, a zip of previews). It is resumable
  and prints numbers only. Non-personal pictures only with `--all`.
- **The score** is MUSIQ's (KonIQ-10k checkpoint), about 0 for a bad photo to 100 for a good one, computed on the
  preview with MUSIQ's own multi-scale input: the picture at 224 and 384 px and at its own size, cut into 32 px
  patches. memento builds that input in numpy (`memento/vision/musiq.py`) and runs the network as one ONNX file on
  the CPU with onnxruntime; no PyTorch. The file is converted from Google's published checkpoint by
  `scripts/export_quality_model.py`, published in memento's `models-v1` release and checked by SHA-256 like the
  restoration models.
- **One queue, *Needs improvement***: a photo is in it when its score is below the **cut-off**, when a fifth or more
  of the preview is burnt to white, or when the user marked it so; a "no" mark always keeps it out. Checked on the
  same marks, the burnt share alone told little, but most photos with a large blown-out area (a white sky or wall)
  had been marked as needing an improvement, including some MUSIQ scored above the cut-off. The cut-off is a setting in `memento.db` (`memento quality --cutoff
  SCORE`); it defaults to 50, the middle of the scale, and each owner sets their own after looking at the counts and
  the queue. Changing it needs no new rating.
- **The reason** shown in the viewer is a hint from the measures, not from the model: *small* under one megapixel,
  *compressed* under JPEG quality 60, *dark* under a mean brightness of 60, *burnt* from a tenth of the preview burnt
  to white; otherwise *blurred*. The Restore panel
  starts with motion deblur ticked (ADR 0018) only for a photo in the queue whose reason is *blurred*.
- **Marks**: the user answers *Needs it* or *It is fine* in the viewer; the answer wins over the score, can be taken
  back, and is kept in `vis_marks` under the label `needs_improvement`.
- The CLIP flags of ADR 0019 are no longer queues. `memento analyze`, the CLIP embeddings, scores and the old marks
  stay: subjects, "not a person" for faces and similar pictures are built on them.

## Consequences

- The queue follows what the owner judged, on their own photos, rather than a fixed threshold copied from a study.
  Choosing the cut-off is a trade-off the owner makes: a lower one gives a shorter queue that is nearly always right
  and misses more; a higher one catches more and includes some fine photos.
- Rating reads the originals, so it is slower than CLIP on thumbnails: about a third of a second per photo on four
  x86 cores, and the preview travels to the worker instead of a thumbnail (still nothing is kept there). Later runs
  only rate new photos.
- MUSIQ's sequence length depends on the picture's shape, so it runs one picture at a time and on the CPU (CoreML
  handles the dynamic shape poorly).
- Marks on *needs improvement* are labelled examples; with enough of them, a small classifier on the score and the
  measures can replace the single cut-off.
- memento.db schema 10 adds `vis_quality`; the cut-off is `meta.quality_cutoff`. A photo rated before a measure is
  added is measured again on the next run without being rated again.
