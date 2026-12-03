# Photo analysis

Milestone: M6 (optional extra, independent of M2–M5). Decision: [ADR 0012](../adr/0012-local-photo-analysis-with-clip.md).

memento scores every picture with CLIP, locally, to find weak photos and to filter by what a picture shows. It reads
archivero's 320 px thumbnails; it never opens a backup and never deletes anything.

## What the user gets

- **Weak photos** inbox queue: blurry, bad quality or dim indoor pictures, each with its score, sorted from the most
  certain. Night and dark-background pictures are not flagged as defects.
- **Subject filters** on every list: people, animal, document or screenshot, landscape, city, indoor room, food.
- **Similar pictures** in the viewer: the nearest neighbours by embedding, across dates and folders.
- **Marks**: one tap in the viewer to say "this is blurry" or "this is fine". Marks are kept and, once there are
  enough, a small classifier trained on them replaces the zero-shot score for that label.

## How it works

1. `memento analyze` walks the media index in batches, encodes each thumbnail (224 px centre crop) and stores one
   512-float embedding per asset. It is resumable and rebuilds only when the model changes.
2. Labels come from groups of competing prompts (for example "a sharp photo" against "a blurry photo"), each class
   averaging a few prompts. Text embeddings are computed once per model and cached.
3. A label is shown only above a high score (0.80 in the study). Shares of the top class alone are not meaningful,
   because a pair of opposites always picks one side.
4. Similar pictures come from cosine similarity between embeddings. In the study, 0.95 grouped bursts and near
   duplicates, 0.90 grouped scenes, and 0.85 was too loose.

| Table (memento.db) | Holds |
| --- | --- |
| `vis_embeddings(hash, model, vec)` | One float16 embedding per asset and model |
| `vis_scores(hash, model, label, score)` | Zero-shot or example-based scores |
| `vis_marks(hash, label, value, at)` | The user's own marks |

## Where the model runs

The inference code sits behind one `Backend` whose execution provider is configuration. It runs in three ways:

- **Local CPU** (default): about 10 minutes for 12,000 thumbnails on 2 virtual cores.
- **Local GPU**: CoreML on a Mac, CUDA on a PC.
- **Model worker**: `memento worker` on another machine (for example the Mac that hosts a Linux VM) offers
  `POST /embed`; memento sends thumbnails to it when `vision.backend` points at its address. It listens only on a
  private interface and requires a token. With CoreML on an M1 Pro: 9 ms per thumbnail.

Models live in a folder (`<models>/<id>/visual/model.onnx`, `textual/model.onnx`, `textual/tokenizer.json`) and are
checked by SHA-256. `memento models fetch ViT-B-32__openai` is the only network step, and it is explicit.

## Commands

```
memento models fetch ViT-B-32__openai     # once, explicit download
memento analyze [--threads N]             # embeddings and scores, resumable
memento worker --listen <ip> --port 8766  # optional, on the machine with the GPU
```

## Not in this feature

- Face recognition (a non-goal). memento only says whether people are present.
- Restoration (super-resolution, faces). If added later: on demand, one photo, written as a new derived copy.
- Grouping by place. CLIP groups the same *kind* of place; a second model (DINOv2) with capture time is to be tested
  first.
