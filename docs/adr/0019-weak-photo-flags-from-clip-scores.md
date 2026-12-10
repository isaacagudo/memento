# 0019. Weak-photo flags from CLIP scores, with the user's marks, and the deblur step suggested for blurry photos

- Status: Superseded in part by [0022](0022-photos-that-need-improvement-from-musiq.md) (the flags are no longer queues)
- Date: 2026-12-06

## Context

[ADR 0012](0012-local-photo-analysis-with-clip.md) chose CLIP ViT-B/32, run locally or on the model worker, to find
weak photos. In the feasibility study on a real collection, the owner judged the "blurry", "bad quality" and "dim
indoors" classes good signals at a score of 0.80 or more; the class with the highest score alone was not
meaningful, because a pair of opposites always picks one side.

Since then, motion deblur became an optional first step of a restoration run
([ADR 0018](0018-motion-deblur-before-enlarging.md)), off by default because it can add halos to sharp photos. The
photos that need it are exactly the blurry ones, and finding them by hand in a large collection is the problem M6
was meant to solve.

Zero-shot scores are rough: some sharp photos of fog or night scenes will score blurry, and some shaken photos will
not. Only the owner can say which is which, one photo at a time.

## Decision

- **`memento analyze`** computes one CLIP embedding per photo from archivero's 320 px thumbnail (images and RAW
  previews; non-personal pictures only with `--all`), on this computer or on `memento worker` (`POST /embed`,
  `POST /embed-text`, thumbnails only), and keeps it in `memento.db` as float16. It is resumable and prints numbers
  only. Thumbnails that cannot be read are recorded and skipped until `--retry`.
- **Scores** are computed from the embeddings and the labels' prompts: classes compete within their group (softmax
  with CLIP's scale of 100), each class averaging its prompts. The study's groups and prompts are kept word for word,
  since the threshold was judged on them. A new group, **blur kind**, tells camera shake from missed focus among
  blurry photos; it is shown, not used to flag. Scores are computed again whenever the prompts change, without
  embedding again.
- **Flags**: a photo is *blurry*, *bad quality* or *dim indoors* when its class scores **0.80** or more, or when the
  user marked it so. The user's mark (yes or no, from the viewer) always wins over the score and is kept like every
  other decision; it can be taken back. Each flag is a queue under "Weak photos" in the sidebar.
- **Deblur suggested**: for a photo flagged blurry, the Restore panel opens with "Correct motion blur first" ticked
  (NAFNet REDS, one pass, ADR 0018). It is a default, not a run: nothing is restored until the user asks.
- The CLIP files are Immich's ONNX export of OpenAI's weights (MIT), downloaded from Hugging Face by
  `memento models get clip-b32` and checked by SHA-256; they need `tokenizers` for the prompts
  (`pip install 'memento-photos[vision]'`).

## Consequences

- One `memento analyze` on the worker's GPU covers a whole collection in minutes; later runs only add new photos.
- The queue of blurry photos is also the queue of candidates for motion deblur, so the owner can walk it with the
  viewer's arrows, mark the wrong ones and restore the right ones.
- Marks give labelled examples. Once there are enough, a small classifier on the embeddings can replace the zero-shot
  score for a flag (ADR 0012); until then the threshold stays at 0.80.
- Subject filters and similar pictures, also planned in ADR 0012, can be built on the same embeddings without
  running CLIP again; they are left for later.
- memento.db schema 7 adds `vis_embeddings`, `vis_text`, `vis_scores` and `vis_marks`.
