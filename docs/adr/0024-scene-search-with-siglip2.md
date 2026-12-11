# 0024. Scene search from a sentence with SigLIP 2, dates read by rules

- Status: Accepted
- Date: 2026-12-11

## Context

memento had no search box. Finding "the children on the beach at sunset" or "la boda de 2009" meant scrolling the
timeline. Photo services answer such sentences with a model that puts pictures and sentences in the same vector
space, so the sentence is compared with every picture without any tags.

memento already keeps CLIP ViT-B/32 vectors of every thumbnail ([ADR 0012](0012-local-photo-analysis-with-clip.md)),
but that CLIP was trained on English only: on the public multilingual retrieval benchmark Immich publishes
(Crossmodal-3600 and XTD-10), OpenAI's B/32 finds the right picture for 32.6 % of Spanish sentences. Models trained on
many languages do much better: SigLIP 2 B/16 at 224 px reaches 83.6 % in Spanish (and 84.9 % in English, against
69.9 % for CLIP B/32), within a point of models three to six times larger (L/16 at 256 px 84.2 %, So400m 84.6–85.5 %).
Several multilingual alternatives cannot be shipped: MetaCLIP 2, jina-clip-v2 and NLLB-CLIP carry non-commercial
licences and MobileCLIP a research-only one. SigLIP 2's weights are published by Google with its big_vision code
(Apache-2.0 model card).

A sentence also holds exact filters a model handles poorly ("en 2015", "en verano", "vídeos"), and memento already
knows each asset's date and kind.

## Decision

1. **Model**: SigLIP 2 B/16 at 224 px, converted to ONNX by `scripts/export_search_model.py` from Google's
   checkpoint (image encoder, text encoder with its vocabulary table in float16, Gemma tokenizer), published in the
   `models-v1` release and checked by SHA-256 like the other models. The conversion is checked against a second
   implementation (Hugging Face transformers' SiglipModel) and against sentences in Spanish and English. The model
   id is stored with every vector, so another model can be added later and the collection indexed again; swapping
   the default model is a new ADR.
2. **Index**: `memento search --index` embeds archivero's 320 px thumbnails (photos, the preview of RAW files, the
   frame archivero keeps for each video) on this computer or on the model worker
   ([ADR 0013](0013-on-demand-restoration-on-the-model-worker.md)), which gains a `model` parameter on `/embed` and
   `/embed-text`. One float16 vector per asset goes into `vis_embeddings`, next to CLIP's. Non-personal pictures are
   left out unless `--all` is given.
3. **Search**: rules read the dates and kinds in the sentence, in Spanish and English (years, ranges, decades,
   seasons, months, Christmas, Easter week, New Year's Eve, "hace N años", weekends, videos). Each becomes a chip that
   narrows the candidates in SQL; the user can take a chip away, and its words go back into what the model reads.
   The rest of the sentence is encoded by the text model (on this computer if its files are there, else on the
   worker) and its vector cached in `search_texts`. Every vector of the model is held in memory and compared with
   the sentence at once (about 1.5 KB per asset, milliseconds for tens of thousands): no approximate index.
4. **Ranking**: a sentence leans towards some pictures whatever they show, so a picture's similarity is judged by its
   *margin* over the median similarity of the whole collection to that sentence. From a margin of 0.06 a result is a
   likely match; down to 0.035 it is shown after them as less likely; below that it is not shown. Both cut-offs are
   the user's settings (`memento search --likely --floor`, kept in `memento.db`). The model's own sigmoid chance is
   shown as is but does not decide. "Newest first" re-sorts the same results by date. "Find similar photos" in the
   viewer ranks the collection by similarity to one photo, with the same idea: at least 0.10 above the photo's median
   similarity to the collection.
5. **Schema 12**: the `search_texts` table; nothing else changes. Like every index in memento, it is derived and
   nothing is written to the backups ([ADR 0007](0007-never-modify-backups.md)).

## Consequences

- Searches work in Spanish, English and the other languages SigLIP 2 was trained on, with no tags to maintain; the
  dates and kinds in a sentence are exact rather than guessed by the model.
- The models add 1.1 GB to download (372 MB image encoder, 736 MB text encoder, 34 MB tokenizer). The text encoder
  takes about 1 GB of memory and 40 ms per new sentence on four CPU cores; indexing is about 0.1 s per thumbnail
  there, faster on the worker. Without the text model or a worker, only searches already made and dates still work.
- Thumbnails are 320 px, so small details ("a ring", "a clock on the wall") are found less well than whole scenes.
  Re-indexing from larger previews is possible later with the same model id.
- The cut-offs were set on public test pictures; each collection should tune them with real searches.
- People, places and names are not read from the sentence yet. The API already combines a search with a group of
  the People view (`person`); names become chips when People has them.
