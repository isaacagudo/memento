# Scene search

Find photos and videos by describing them, in Spanish, English or another language: *niños en la playa al
atardecer*, *la nieve en Navidad de 2010*, *a birthday cake*, *vídeos de la boda*. memento reads the dates and kinds
in the sentence exactly and lets a model compare the rest with every picture
([ADR 0024](../adr/0024-scene-search-with-siglip2.md)). It only reads archivero's thumbnails; nothing is written to the
backups.

## What the user gets

- **A search box** at the top of every page. Pressing Enter opens the results; the address keeps the search
  (`#view=search&q=…`), so the browser's back button and bookmarks work.
- **Chips** for what memento understood: *2015*, *Summer 2015*, *The 1990s*, *Christmas*, *Weekends*, *Videos*… Each
  narrows the results exactly. The × on a chip takes it away, and its words are read with the rest of the sentence
  (for a sentence where "2015" is part of what the picture shows, or a rule read too much); **Read the dates again**
  puts them all back.
- **Results** by best match: the likely matches first, then the less likely ones after a line, then nothing. The
  counts say how many of each and how many photos are not indexed yet. **Newest first** shows the same results by
  date. The filters of the top bar (kind, camera, source, non-personal, other versions) combine with a search.
- **The viewer** opens from a result, and its arrows go through the results instead of the timeline.
- **Find similar photos** in the viewer lists the photos and videos that look like the one open.
- With only dates in the sentence (*fotos de 2015 en verano*), every photo of those dates, newest first.

## How it works

1. `memento search --index` embeds every thumbnail with SigLIP 2 B/16 (photos, the preview of RAW files and the
   frame archivero keeps for each video), on this computer or on the model worker, and keeps one vector per asset in
   `memento.db`. It only does the ones not done yet, so it can run again after each scan; `--limit N` does a trial
   run, `--retry` tries again the thumbnails that could not be read, `--all` adds non-personal pictures.
2. A sentence is read by rules first ([`engines/query.py`](../../memento/engines/query.py)). Understood, in Spanish and
   English: years ("en 2015", "in 2015"), ranges ("entre 2010 y 2012", "2010-2012", "from 2010 to 2012"), before /
   after / since / until a year, decades ("años 90", "los años 2010", "the 1980s"), seasons with or without a year
   (northern hemisphere; winter of a year is its January to March 20 and December 21 to 31), months ("en agosto",
   "agosto de 2012"; in English "May" only with a year), Christmas (December 20 to January 7), New Year's Eve, Easter
   week (Palm Sunday to Easter Monday), "hace 10 años", "el año pasado", "este año", weekends and videos. Words like
   "fotos de" at the start are dropped. Everything else is the description.
3. The description is encoded by the text model, on this computer if its files are in the models folder, else on
   the worker; each sentence's vector is kept, so asking again is instant.
4. Every indexed asset that passes the chips and filters is compared with the description. A result's **margin** is
   how far its similarity stands above the median similarity of the whole collection to that sentence: from 0.06 it
   is a likely match, from 0.035 a less likely one. The model's own chance that the sentence describes the picture is
   shown in each result's tooltip.

Settings, kept in `memento.db`:

```
memento search --likely 0.06 --floor 0.035
memento search "niños en la playa en verano de 2015"
```

The second prints what memento understood and how many results there are, with the best margins: numbers only, to
tune the cut-offs on a real collection.

## Where the models run

The three files are in the `models-v1` release: `memento models get siglip2-b16` downloads the image encoder, the
text encoder and the tokenizer (1.1 GB in all, Apache-2.0). A worker started with downloads on (the default,
[ADR 0023](../adr/0023-worker-updates-itself.md)) fetches them the first time it is asked.

- **Indexing** is about 0.1 s per thumbnail on four CPU cores, faster on a worker with CoreML or a GPU:
  `memento search --index --worker http://<mac>:8766`.
- **Searching** needs the text encoder: about 1 GB of memory, 3 s to load once and 40 ms per new sentence on four CPU
  cores. `memento serve` uses the local files when the models folder has them (`--models`), else its worker
  (`--worker`); the search box's tooltip says which. Without either, searches already made and dates still work.

## API

- `GET /api/search?q=…&ignore=c0,c1&order=relevance|date&person=&offset=&limit=` plus the timeline filters: the chips
  and description memento read, `total`, `likely`, `indexed`, `missing`, and one page of items with `score` (the
  margin), `chance` and `likely`. 503 when no text model can be reached, 502 when the worker fails.
- `GET /api/assets/<hash>/similar?t=&offset=&limit=` plus the timeline filters (`t`: a video's moment, ADR 0026): the assets that look like this one, with
  their similarity; 404 when the asset is not indexed yet.
- `/api/summary` gains `search`: the model, how many assets are indexed and indexable, the likely cut-off and where
  sentences are read.

## Videos

With the strips of `memento videos --scan`, `--index` also embeds every frame, and a video counts with its best
frame: the result shows that frame and its time, and the viewer starts there and marks the other moments that match.
See [videos.md](videos.md) and [ADR 0026](../adr/0026-scenes-in-videos-from-a-strip-of-frames.md).

## Not in this feature yet

- Names of people and places as chips (People has no names yet; places are M4). The API takes a People group
  (`person`) already.
- Tuning the cut-offs on the user's own searches, and indexing from larger previews for small details.
- Hiding the other versions of a near duplicate is the top bar's *Hide other versions*, as in the timeline.
