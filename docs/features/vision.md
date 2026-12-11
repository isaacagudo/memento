# Photo analysis

Milestone: M6 (optional extra, independent of M2–M5). Decisions: [ADR 0012](../adr/0012-local-photo-analysis-with-clip.md)
(CLIP, local or on the model worker), [ADR 0019](../adr/0019-weak-photo-flags-from-clip-scores.md) (CLIP flags and
marks, superseded in part), [ADR 0022](../adr/0022-photos-that-need-improvement-from-musiq.md) (photos that need an
improvement, from MUSIQ).

memento rates every photo locally, or on a faster machine of the user's, to find the ones that need an improvement:
MUSIQ on a 1024 px preview of the original, with a few plain measures for the reason. CLIP embeddings of archivero's
320 px thumbnails describe what a photo shows. Nothing is written to the backups and nothing is deleted.

## What the user gets

- **Needs improvement** under "Weak photos" in the sidebar: one queue, the photos whose MUSIQ score is below the
  user's cut-off or with a fifth or more burnt to white, plus the ones the user marked. It combines with every other filter, and the viewer's arrows follow
  it.
- **In the viewer**: the score and the cut-off, the likely reason (*small*, *compressed*, *dark*, *burnt*, otherwise
  *blurred*) and two buttons, **Needs it** and **It is fine**. The user's answer always wins over the score;
  pressing it again takes it back.
- **Motion deblur suggested**: for a photo in the queue whose likely reason is *blurred*, the Restore panel opens
  with "Correct motion blur first" ticked ([restore.md](restore.md), ADR 0018). Walking the queue with the viewer's
  arrows is walking the candidates for restoration; nothing runs until the user asks.

Planned, not built yet: a small classifier trained on the user's marks (score and measures) to replace the single
cut-off. Subjects and similar pictures are now scene search, with SigLIP 2 instead of CLIP: a sentence such as "a
dog" or "documentos" finds them ([search.md](search.md), ADR 0024).

## Photos that need an improvement (ADR 0022)

1. `memento quality` lists the photos (images and RAW previews; non-personal pictures only with `--all`) that have
   no rating yet and reads each original, read-only, four at a time (`--jobs`). Pictures over 30 megapixels are
   halved first. It keeps the megapixels, the JPEG quality estimated from the file's quantization table, the
   mean brightness and the share of pixels burnt to white (all channels at 250 or more), and makes a JPEG preview of at most 1024 px on the longer side (never enlarged).
2. The previews go in batches (16 by default) to the runner, this computer or `memento worker` with `--worker`,
   which rates each with MUSIQ: the picture at 224 and 384 px on its longer side and at its own size, cut into
   32 px patches with their position on a 10 × 10 grid and their scale, through the network trained on KonIQ-10k.
   The score runs from about 0 (bad) to 100. The input is built in numpy (`memento/vision/musiq.py`, checked against
   the reference implementation by the export script); the network is one ONNX file run on the CPU by onnxruntime.
3. Each batch is committed, so it can be stopped and run again; a photo that cannot be read or rated is recorded
   with its error and skipped until `--retry`.
4. The queue is an SQL condition: a "yes" mark, or a score below `meta.quality_cutoff` (50 when not set) or a fifth
   or more burnt, without a "no" mark. A photo rated before a measure was added is measured again on the next run,
   without rating it again. `memento quality --cutoff SCORE` changes it; the counts under 40, 50 and 60 help to choose it
   (`--counts-only` prints them without rating anything). Numbers only, never a file name.

Why MUSIQ and these measures: on a random sample of photos marked by hand, the learned quality models on the whole
preview separated *fine* from *needs an improvement* much better than CLIP's zero-shot scores or any single measure,
MUSIQ best of all, and previews did better than full-size crops. None of the models says *why*; the megapixels and
JPEG quality point at small or compressed photos, the brightness at dark ones, the burnt share at blown-out skies
(ADR 0022).

About a third of a second per photo on four virtual x86 cores; the worker answers `POST /quality` (a zip of at most
512 previews) with `{"scores": [...], "errors": [...]}` and keeps nothing.

Model file, in the models folder, checked by SHA-256 before first use:

| File | Size | SHA-256 |
| --- | --- | --- |
| `MUSIQ_koniq.onnx` | 110 MB | `d7518e529bfceb2003c26cca40452a0f8244c694fc092f6c0c49f13a1a01b1a9` |

It is Google Research's MUSIQ checkpoint trained on KonIQ-10k (Apache-2.0,
[google-research/musiq](https://github.com/google-research/google-research/tree/master/musiq)), converted to ONNX by
`scripts/export_quality_model.py` and downloaded from memento's `models-v1` release by
`memento models get musiq-koniq`.

## CLIP analysis (ADR 0012, 0019)

1. `memento analyze` lists the photos (images and RAW previews with a thumbnail; non-personal pictures only with
   `--all`) that have no embedding yet, reads their thumbnails and sends them in batches (64 by default) to the
   runner: this computer, or `memento worker` with `--worker`. Each thumbnail is resized to 224 px on its shortest
   side, centre-cropped and normalised as CLIP expects; the 512-number unit embedding is kept as float16. It commits
   every batch, so it can be stopped and run again. A thumbnail that cannot be read is recorded with its error and
   skipped until `--retry`.
2. The labels (`memento/vision/labels.py`) are groups of competing classes, each class a few prompts: sharpness
   (sharp, blurry), blur kind (camera shake, missed focus), exposure, quality, light and subject. The prompts'
   embeddings are computed once per model by the text encoder and kept in `memento.db`.
3. Scores: within each group, a softmax over the classes of 100 × cosine similarity between the photo and the mean
   of each class's prompts. Scores are computed again for every photo when there are new embeddings or the prompts
   changed (`--rescore` forces it); that takes seconds and needs no picture.
4. The scores of the *blurry*, *bad quality* and *dim indoors* flags (0.80 or more) are still shown in the viewer
   with their Yes / No marks, but they are no longer queues: at 224 px CLIP mixes a photo's content with its defects
   (ADR 0022). `memento analyze` prints how many photos pass 0.70, 0.80 and 0.90 for each flag and the marks:
   numbers only, never a file name.

| Table (memento.db) | Holds |
| --- | --- |
| `vis_embeddings(hash, model, vec, error, at)` | One float16 embedding per photo and model (NULL and the error when the thumbnail could not be read) |
| `vis_text(model, prompt, vec)` | The prompts' embeddings |
| `vis_scores(hash, label, score)` | Each class's share in its group, `group.class` (below 0.01 not stored); derived, computed again when the labels change |
| `vis_marks(hash, label, value, decided_at)` | The user's answers: `needs_improvement` (ADR 0022); `blurry`, `bad_quality`, `dim_indoors` (CLIP flags); 1 yes, 0 no |
| `vis_quality(hash, score, megapixels, jpeg_quality, brightness, burnt, error, at)` | One MUSIQ score per photo and the measures behind the reason (NULL score and the error when it could not be rated) |

## Where the models run

The same code runs in two places, through the runner that restoration uses ([restore.md](restore.md)):

- **This computer**: `memento analyze --models FOLDER [--provider cpu|coreml|cuda]`. About 50 ms per thumbnail on
  2 virtual x86 cores (about 10 minutes for 12,000 photos).
- **The model worker**: `memento analyze --worker URL`, with the same token file as `memento serve --worker`. The
  worker answers `POST /embed` (a zip of thumbnails, at most 512) and `POST /embed-text` (`{"prompts": […]}`), both
  with the embeddings as base64 float32, and keeps nothing. With CoreML on an Apple M1 Pro: about 9 ms per
  thumbnail (12,000 in about 2 minutes); the first load compiles the model for CoreML, which can take minutes once.

MUSIQ runs on the CPU in both places (its input length changes with the picture's shape, which CoreML handles
poorly). CLIP's model files, in the models folder (Immich's layout), each checked by SHA-256 before first use:

| File | Size | SHA-256 |
| --- | --- | --- |
| `ViT-B-32__openai/visual/model.onnx` | 352 MB | `33a3df41ceef21acdf371af00f6dd0456ec1f9eba24d03a7720f9c3734e40859` |
| `ViT-B-32__openai/textual/model.onnx` | 254 MB | `b80cf0af751533a6712d92247f0ddc0c95208748bc59a1a27f33e67be6864e3b` |
| `ViT-B-32__openai/textual/tokenizer.json` | 4 MB | `6d9109cc838977f3ca94a379eec36aecc7c807e1785cd729660ca2fc0171fb35` |

They are OpenAI's CLIP ViT-B/32 weights (MIT) as exported to ONNX by the Immich project, downloaded from
[Hugging Face](https://huggingface.co/immich-app/ViT-B-32__openai) by `memento models get clip-b32` (which brings
the text encoder and the tokenizer with it). The text side needs the `tokenizers` package:
`pip install 'memento-photos[vision]'` (with `[restore]` on the worker).

## Commands

```
memento models get musiq-koniq --dir ~/memento-models  # once, explicit download (110 MB)
memento quality --worker http://192.168.64.1:8766        # rate every photo on the worker
memento quality --models ~/memento-models --limit 200    # or here, a trial run on 200 photos
memento quality --counts-only --cutoff 45                # choose the cut-off: counts only, nothing rated
memento models get clip-b32 --dir ~/memento-models     # once, explicit download (about 610 MB)
memento analyze --worker http://192.168.64.1:8766        # on the worker's GPU
memento analyze --models ~/memento-models                # or here, on the CPU
memento analyze --limit 200                              # a trial run on 200 new photos
```

`memento quality` options: `--batch N`, `--jobs N`, `--limit N`, `--all`, `--retry`, `--cutoff SCORE`,
`--counts-only`, `--threads N`, `--log-level debug`. `memento analyze` options: `--batch N`, `--all` (non-personal pictures too), `--retry`, `--rescore`, `--threads N`,
`--log-level debug` (a full traceback when something fails).

**API:** `GET /api/summary` has `quality` (`rated`, `failed`, `cutoff`), the `needs_improvement` queue in `inbox`, and
`vision` (`analyzed`, `failed`, `model`, `threshold`); `GET /api/assets/<hash>` has `quality` (score, cut-off,
`flagged`, mark, reasons, megapixels, JPEG quality, `suggest_deblur`; null when not rated) and `vision` (CLIP scores,
flags, marks, best subject); `PUT /api/assets/<hash>/quality` with `{"value": true | false | null}` stores or
forgets the user's answer, `PUT /api/assets/<hash>/vision/<flag>` a CLIP flag's; `only=needs_improvement` filters
the timeline lists.

## Not in this feature

- Face recognition beyond what restoration needs ([faces.md](faces.md)).
- Restoration itself: [restore.md](restore.md) (M7).
- Grouping by place. CLIP groups the same *kind* of place; a second model (DINOv2) with capture time is to be tested
  first.
