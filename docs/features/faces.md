# Faces and references for restoration

Status: M7: faces found, references chosen, and faces restored with them.
Decisions: [ADR 0015](../adr/0015-faces-and-references-for-restoration.md) (faces and references),
[ADR 0016](../adr/0016-faces-restored-with-their-references.md) (restoring with them). Every photo's faces, grouped
by person, are in [people.md](people.md).

## What the user gets

- **Faces of a photo.** When a photo opens, memento finds its faces (a fraction of a second on the worker). The
  viewer can draw a box over each one; a click on a box, or the ☆ under its crop in the side panel, marks it as
  important. Faces under 12 px are ignored; a face whose eye line is vertical asks for the photo to be turned first.
- **References for a face.** "References" opens the picker at the top of the side panel:
  - **Chosen**: the references so far (up to 8, in order); × removes one.
  - **Suggested**: faces of the same person in the photos around: ±3 days, ±1 month (default), ±1 year or ±5
    years; for a photo without a date, the photos of its folder. memento offers to look for faces in the photos of
    that window not analysed yet, nearest first, in the background; the suggestions grow while it works.
    Suggestions are grouped by presumed person, the most similar first, labelled *likely*, *possible*, *best guess*
    (a weak match clearly ahead of anyone else, typical of a small blurred face) or *weak* (hidden unless "weaker
    matches" is on). Within a person, the best references come first: large, sharp, frontal, close in time, posed
    like the face, and originals before restored pictures (✦, whose details may be invented).
  - A click on a suggestion chooses it; ↗ opens its photo.
- **Any face of any photo as a reference.** While the picker is open, moving to another photo (arrows, ↗, or the
  timeline: a bar at the bottom keeps the choice going) shows "+ Add" under each of its faces.
- **Restoring with them.** In the Restore panel, "Restore faces" offers "with the references you chose for n faces":
  those faces are restored by DMDNet copying from their references, the others by CodeFormer. The run keeps the
  references chosen at that moment. Running the photo with and without the option and opening **Compare** shows
  each important face side by side (the original at full size, or another run, on the left), under the pictures.

The faces, marks and references are stored in memento.db; photos and restored pictures are only read. Comparing
faces runs in memento itself (NumPy, a base dependency), so `memento serve` needs no model extras for it.

## How it works

1. `POST /api/assets/<hash>/faces/scan` renders (or reuses) the photo's 1,600 px preview, turned by the user's
   rotation, and sends it to the runner's face analysis: `POST /faces` on the worker, or this process with
   `--models`.
2. The runner finds faces with YuNet (score ≥ 0.6) and, for each one, aligns it to 112 px and computes SFace's
   identity vector (unit length), the Laplacian variance of the aligned face (sharpness), the yaw (nose offset along
   the eye line) and the roll (angle of the eye line). It keeps nothing.
3. memento stores each face in `faces` in the photo's own orientation (before the user's rotation), with the face
   width in full-size pixels. Analysing a photo again (another rotation, or "Look for faces again") keeps the id of
   a face found at the same place (IoU > 0.4), so its decisions survive; a face no longer found is deleted unless
   it carries a decision. A 112 px crop of each face, in the same orientation, is kept in
   `<memento.db>.cache/faces/` for the People view (`GET /api/faces/<id>/thumb` turns it as the photo is shown).
4. Suggestions for a face: the faces of the window except its own photo (a restored picture of the same photo is
   left out too: it is made from the same pixels). They are grouped by person (single link at cosine similarity
   0.363, SFace's same-person threshold); each person is compared with the face by the mean of its three best
   similarities. People at 0.363 or more are *likely*, at 0.25 or more *possible*; the first person is a *best
   guess* if it leads the second by 0.05 or more. Within a person, faces are ordered by
   `0.25 quality + 0.1 pose + 0.1 nearness + 0.1 similarity − 0.08 if restored`, where quality is
   `0.5 size + 0.3 sharpness + 0.2 frontal` (size: 24 → 128 px; sharpness: log of the Laplacian variance).

5. A run with references ([ADR 0016](../adr/0016-faces-restored-with-their-references.md)): memento cuts each
   reference out of its full-size picture (2.5 face widths, the face reduced to 400 px if larger) and sends the
   pictures, their five points and those of the photo's faces with the photo, in one zip. The worker aligns each
   reference to the 512 px template and turns it into DMDNet's dictionary entries; each face is aligned on the
   picture before enlarging (DMDNet was trained on degraded faces), restored from the entries of its references, and
   pasted into the enlarged picture inside the same soft oval as CodeFormer's. Faces with references are restored
   at any size; other faces keep CodeFormer and its 24 px minimum.

**API:** `GET /api/assets/<hash>/faces`, `POST /api/assets/<hash>/faces/scan[?force=true]`,
`PUT /api/faces/<id>` (`{"important": bool}`), `PUT /api/faces/<id>/refs` (`{"refs": [ids]}`),
`GET /api/faces/<id>/suggestions?days=30&weak=false`, `POST /api/faces/<id>/scan-nearby?days=30`,
`GET /api/faces/<id>/crop` (WebP, upright), `GET /api/faces/status`; `references: true` in
`POST /api/assets/<hash>/restorations`, and `GET /api/restorations/<run>/faces/<face>` (the face in a run's
picture, or with run 0 in the full-size original, `?r=` quarter turns): WebP, 256 px. The worker: `POST /faces` with
the picture as the body; `POST /restore?...&references=1` with the zip.

## What to expect

- Between good faces SFace is reliable: on public-domain test pictures, the same face resized, mirrored or darkened
  scores 0.92 to 0.96, another person below 0.2.
- On the faces that need restoring it is weak: the same face reduced to about 25 px and blurred scored about 0.2
  against its sharp versions, and 0.1 against another person. Suggestions then rank people correctly but with a
  small margin; relatives can come first. The user confirms.
- A sideways face is found but not recognized: turn the photo first.
- Restoring with 4 references, on public research faces reduced to 64 px in a small photo and enlarged x4: identity
  0.84 against the original, 0.78 with CodeFormer; better on 8 of 9 faces. About 1 s per face and 0.2 s per
  reference on 4 cloud CPU cores. A reference of the wrong person pulls the face towards that person.

## Not in this feature (yet)

- People: naming and grouping faces across the whole collection.
- A pass over the whole collection; faces in videos.
