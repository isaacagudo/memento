# Videos

memento reads each video once into a **strip** of small frames, and searches inside it: *el cumpleaños con la
tarta* finds the video and starts it at the moment the cake appears
([ADR 0026](../adr/0026-scenes-in-videos-from-a-strip-of-frames.md)). The videos are only read, never written.
What is said in them (speech), the people in them and their ages will read the same pass.

## What the user gets

- **Search results inside videos.** A video found by a sentence shows the frame that matches and its time
  (*▶ 1:42 / 6:10*, and how many moments match when there are several). Opening it starts the video there.
- **The strip in the viewer.** Under a video, a row of its frames (click one to jump there) and, after a search, a
  bar with the moments that match marked in yellow, with the playhead on it.
- **Photos and videos like this moment.** The link under the strip looks for pictures like the frame on screen.

## How it works

1. `memento videos --scan` takes every video that has a copy on disk and reads it with ffmpeg (from the
   [quick pass of the faces-in-videos design](people.md)):
   - the **keyframes** only, when they come at most every 3 s and the video is progressive (phones and most
     cameras: about one frame every 1-2 s, and nothing else is decoded);
   - otherwise **one frame a second**: all-intra codecs such as MJPEG and DV, interlaced video (deinterlaced
     first), and videos whose keyframes are far apart.

   Each frame is saved upright, at the display aspect, 320 px on its longest side, in
   `<memento.db>.cache/strip/`. It runs two videos at a time (`--jobs`), writes each result as it ends and can be
   stopped and started again. `--hwaccel videotoolbox` uses the Mac's hardware decoder. Videos found only inside
   archives are left out and counted.
2. `memento search --index` embeds the frames with SigLIP 2 after the thumbnails (about 0.1 s per frame on four CPU
   cores, less on a worker).
3. A sentence is compared with every frame like with every photo. A video scores with its best frame (or its
   thumbnail, if that is better), by the same margin over the median that photos use
   ([search.md](search.md)). Its **moments** are the runs of consecutive frames above the floor.

```
memento videos --scan [--limit 20] [--jobs 2] [--hwaccel videotoolbox] [--max-duration 1800]
memento videos                       # how many videos have a strip, how their frames were chosen
memento search --index               # adds the new frames to scene search
```

Both print numbers only: no paths or names.

## Cost

Between half a frame per second of video (keyframes every ~2 s, phones) and one (old cameras). 16 hours of video
give 30,000 to 60,000 frames: 250-500 MB of strip, 45-90 MB of vectors in `memento.db`, and 1-2 hours of indexing on
four CPU cores, much less on a worker. Reading keyframes is fast (tens of times real time); one frame a second of DV
or MJPEG decodes every frame, so those take longer.

## API

- `GET /api/assets/<hash>/frames`: the strip's frames (`idx`, `t` in seconds), how they were chosen (`plan`: keyframes
  or 1fps, and `why`); 404 before the video was read.
- `GET /api/assets/<hash>/frames/<idx>`: one frame, WebP.
- Search results of videos carry `at` and `frame` (the best moment) and `moments` (`start`, `end`, `at`, `frame`,
  `score`); `/api/assets/<hash>/similar?t=` looks for a moment of a video.

## Not in this feature yet

- Speech: what is said, transcribed locally by swappable models (Parakeet and Whisper side by side at first).
- Faces in videos into People ([people.md](people.md)), and ages.
- The finer pass (the sharpest of four frames each second), and videos inside archives.
