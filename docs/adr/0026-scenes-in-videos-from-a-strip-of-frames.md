# 0026. Scenes in videos: one pass reads a strip of frames, scene search finds the moment

- Status: Accepted
- Date: 2026-12-12

## Context

Scene search ([ADR 0024](0024-scene-search-with-siglip2.md)) embeds one picture per asset. For a video that picture
is the single frame archivero keeps as its thumbnail, so a sentence finds a video only when that one frame shows
it, and the result cannot say where in the video the scene is. Family videos are long and mixed: a birthday, then
the garden, then the beach. The owner also wants to search videos by what is said in them, by the people in them
and by their ages; those need the same frames (faces, [ADR 0020](README.md) reserved for them) or the same read of
each file (speech), so the way videos are read is decided once here.

The design of faces in videos (approved 2026-12-07) already chose how to read a video cheaply: a quick pass that
decodes only the keyframes when they come at most every few seconds and the video is progressive, and one frame per
second otherwise (all-intra MJPEG and DV, interlaced video, sparse keyframes). Measured on public videos it runs at
about 25 times real time on four cores.

## Decision

1. **One pass per video, where the file is.** `memento videos --scan` reads each video that has a copy on disk
   (videos found only inside archives are left out and reported) once with ffmpeg, read-only, using the quick pass
   of the faces design: keyframes when they are at most 3 s apart and the video is progressive, else one frame a
   second (deinterlaced first). Each kept frame is saved upright, at the display aspect, as a 320 px WebP: the
   video's **strip**, in `<memento.db>.cache/strip/`. `vid_scans` keeps, per video, the pass version, how the
   frames were chosen and why, the number of frames, the time taken and any error; `vid_frames` keeps the time of
   each frame. A new pass version reads a video again; `--retry` tries the failed ones again; it is resumable.
2. **Every frame is a search vector.** `memento search --index` embeds the strip frames with the same SigLIP 2 B/16
   model as the photos (`vid_frame_vecs`, float16, one row per frame and model), after the thumbnails.
3. **A video scores with its best frame.** For a sentence, every frame is compared like a photo; a video's score is
   its best frame's, or its own thumbnail's when that is better, measured by the same margin over the median
   similarity of the collection's assets. The result names the best moment (`at`, `frame`) and the **moments**: runs
   of consecutive frames whose margin reaches the floor, best first (at most 8).
4. **The interface shows the moment.** A video result shows its best frame and the time; opening it starts the
   video there (`#asset=…&t=…`). Under the video the viewer shows the strip, the moments as marks on a bar, and a
   click on a frame or a mark jumps there. "Find photos and videos like this moment" uses that frame as the example
   (`/api/assets/<hash>/similar?t=`).
5. **Later passes read the same strip.** Faces in videos (ADR 0020) and speech reuse this pass and its state table;
   the finer pass of the faces design (1 s windows, the sharpest of four candidates) stays an option per video.

## Consequences

- Between 0.5 frames per second of video (keyframes every ~2 s, phones) and 1 (old cameras: MJPEG, DV): 16 h of
  video give 30,000 to 60,000 frames, 45-90 MB of vectors, 250-500 MB of strip, and 1-2 hours of indexing on four
  CPU cores (much less on a worker with CoreML).
- A long video gets many chances to match a sentence by accident; if that shows on a real collection, the cut-offs
  for frames can be raised separately.
- The strip is derived data: deleting `<memento.db>.cache/strip/` and the `vid_*` rows only means reading the
  videos again.
- Videos inside archives keep only their thumbnail in search until they can be streamed to ffmpeg.
