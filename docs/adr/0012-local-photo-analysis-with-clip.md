# 0012. Local photo analysis with CLIP, served by an optional model worker

- Status: Accepted
- Date: 2026-12-02

## Context

The first test on a real photo collection showed many blurry, dark or simply weak pictures. Finding them by hand
in a collection of this size is not practical. A classic check (variance of the Laplacian and brightness on the
320 px thumbnails) was tried and rejected: it called sky, fog and night scenes blurry, because it measures edges, not
what the picture shows.

A feasibility study tested CLIP, a model that scores a picture against short text prompts, fully offline:

- OpenAI CLIP ViT-B/32 (MIT weights), as an ONNX export run with ONNX Runtime, no PyTorch.
- Speed: 9 ms per thumbnail on an Apple M1 Pro with CoreML (about 2 minutes per 12,000 thumbnails, 2.2 GB peak RAM);
  31 ms on its CPU cores; about 50 ms on 2 virtual x86 cores (about 10 minutes, under 1 GB).
- Owner's review of the top-scored pictures per label: "blurry", "bad quality" and "dim indoors" pick out weak
  photos; "people" and "animal" are right; "too dark" mostly marks night scenes and flash pictures with a dark
  background, so it describes the scene, not a defect; groups of similar pictures by CLIP alone are only fair
  (same kind of place, not always the same place).
- Smaller models were not better on CPU, and Apple's MobileCLIP weights are licensed for research only.

memento usually runs where the backups are mounted (a Linux VM in the first test), while the owner's Mac has a much
faster GPU and Neural Engine.

## Decision

- memento gets an optional **photo analysis** feature (`pip install memento-photos[vision]`), built on CLIP
  ViT-B/32 through ONNX Runtime, reading archivero's thumbnails and writing only to `memento.db`.
- Its results are **flags with a score**, never deletions: a "Weak photos" queue (blurry, bad quality, dim indoors at
  a high score), subject filters (people, animal, document) and "similar pictures". "Too dark" is not a defect flag.
- Models are **local files** in a configurable folder, checked by SHA-256. The only download is an explicit
  `memento models fetch`; nothing is fetched at run time.
- Inference goes through one `Backend` interface whose execution provider is configuration (CPU, CoreML, CUDA).
  A **model worker** (`memento worker`) can run the same code on another machine, such as the Mac hosting the VM,
  and memento calls it over HTTP on a private interface with a token. Without a worker, analysis runs on the local
  CPU.
- Restoration (super-resolution, face restoration) is **not** part of this feature. If added later, it runs on demand
  for one photo and writes a new derived copy, never over the original.
- Face recognition stays a non-goal: memento only says whether people are present.

## Consequences

- One embedding per asset (512 floats, 1 KB in float16) serves several uses: quality flags, subject filters,
  "similar pictures", and later the scenes of M4 and near-duplicates that dHash misses.
- The owner's own marks ("blurry", "fine") are stored and can train a small classifier on the embeddings, which is
  the way to sharpen labels that zero-shot prompts get only roughly right.
- The worker adds a second process and a network hop to configure; the CPU fallback keeps memento usable without it.
- Model files add about 600 MB (fp32) or 300 MB (fp16) to the machine that runs them.
- Grouping by place needs more than CLIP; a second image model (DINOv2) combined with capture time is the next
  candidate, to be tested before it is specified.
