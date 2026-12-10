# Photo analysis

Milestone: M6 (optional extra, independent of M2–M5). Decisions: [ADR 0012](../adr/0012-local-photo-analysis-with-clip.md)
(CLIP, local or on the model worker), [ADR 0019](../adr/0019-weak-photo-flags-from-clip-scores.md) (weak-photo flags,
marks, deblur suggested).

memento scores every photo with CLIP, locally, to find weak photos. It reads archivero's 320 px thumbnails; it never
opens a backup and never deletes anything.

## What the user gets

- **Weak photos** in the sidebar: three queues, *Blurry*, *Bad quality* and *Dim indoors*. A photo is in a queue when
  CLIP scores it 0.80 or more for that class, or when the user marked it so. Night and dark-background pictures are
  not flagged as defects ("too dark" describes the scene, not a fault).
- **In the viewer**: the scores of the flags that apply (or are near), for a blurry photo whether it looks like
  camera shake or missed focus, and **Yes / No** buttons for each flag. The user's answer always wins over the score;
  pressing it again takes it back.
- **Motion deblur suggested**: for a photo flagged blurry, the Restore panel opens with "Correct motion blur first"
  ticked ([restore.md](restore.md), ADR 0018). Walking the *Blurry* queue with the viewer's arrows is walking the
  candidates for deblurring; nothing runs until the user asks.

Planned on the same embeddings (ADR 0012), not built yet: subject filters (people, animal, document…), "similar
pictures" in the viewer, and a small classifier trained on the user's marks to replace a zero-shot score.

## How it works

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
4. The queues are SQL conditions on the scores and marks, so they combine with every other filter and the viewer's
   arrows follow them.

The thresholds come from the feasibility study on a real collection: classes with the highest score alone were not
meaningful (a pair of opposites always picks one side), scores of 0.80 or more for blurry, bad quality and dim
indoors were. `memento analyze` prints how many photos pass 0.70, 0.80 and 0.90 for each flag, the marks, and the
blurry ones by kind of blur: numbers only, never a file name.

| Table (memento.db) | Holds |
| --- | --- |
| `vis_embeddings(hash, model, vec, error, at)` | One float16 embedding per photo and model (NULL and the error when the thumbnail could not be read) |
| `vis_text(model, prompt, vec)` | The prompts' embeddings |
| `vis_scores(hash, label, score)` | Each class's share in its group, `group.class` (below 0.01 not stored); derived, computed again when the labels change |
| `vis_marks(hash, label, value, decided_at)` | The user's answers: `blurry`, `bad_quality`, `dim_indoors`; 1 yes, 0 no |

## Where the model runs

The same code runs in two places, through the runner that restoration uses ([restore.md](restore.md)):

- **This computer**: `memento analyze --models FOLDER [--provider cpu|coreml|cuda]`. About 50 ms per thumbnail on
  2 virtual x86 cores (about 10 minutes for 12,000 photos).
- **The model worker**: `memento analyze --worker URL`, with the same token file as `memento serve --worker`. The
  worker answers `POST /embed` (a zip of thumbnails, at most 512) and `POST /embed-text` (`{"prompts": […]}`), both
  with the embeddings as base64 float32, and keeps nothing. With CoreML on an Apple M1 Pro: about 9 ms per
  thumbnail (12,000 in about 2 minutes); the first load compiles the model for CoreML, which can take minutes once.

Model files, in the models folder (Immich's layout), each checked by SHA-256 before first use:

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
memento models get clip-b32 --dir ~/memento-models     # once, explicit download (about 610 MB)
memento analyze --worker http://192.168.64.1:8766        # on the worker's GPU
memento analyze --models ~/memento-models                # or here, on the CPU
memento analyze --limit 200                              # a trial run on 200 new photos
```

Options: `--batch N`, `--all` (non-personal pictures too), `--retry`, `--rescore`, `--threads N`,
`--log-level debug` (a full traceback when something fails).

**API:** `GET /api/summary` has `vision` (`analyzed`, `failed`, `model`, `threshold`) and the three queues in
`inbox`; `GET /api/assets/<hash>` has `vision` (scores, flags, marks, best subject, `suggest_deblur`; null when not
analysed); `PUT /api/assets/<hash>/vision/<flag>` with `{"value": true | false | null}` stores or forgets a mark;
`only=blurry|bad_quality|dim_indoors` filters the timeline lists.

## Not in this feature

- Face recognition beyond what restoration needs ([faces.md](faces.md)).
- Restoration itself: [restore.md](restore.md) (M7).
- Grouping by place. CLIP groups the same *kind* of place; a second model (DINOv2) with capture time is to be tested
  first.
