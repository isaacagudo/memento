# 0021. Sideways photos turned automatically from their faces, each turn undoable

- Status: Accepted
- Date: 2026-12-08

## Context

Old cameras had no orientation sensor, so many photos taken in portrait show sideways, and scans can show upside
down. [ADR 0014](0014-rotation-stored-as-a-decision.md) lets the user turn a photo in the viewer, one by one; on a
collection of tens of thousands of photos that is slow. People in personal photos usually face the camera upright,
so the faces say which way is up.

memento already finds faces with YuNet ([ADR 0015](0015-faces-and-references-for-restoration.md)), and stores the
angle of the eye line (`faces.roll`). That is not enough here: on a public test (298 upright 320 px frames of CC BY
videos, each turned 90°, 180° and 270°), YuNet found a face in only 7 of the 894 turned pictures. It is trained on
upright faces. When it does find a turned face, it is less sure of it and still places the landmarks as if the face
were upright, so the eye line cannot tell sideways from upright.

## Decision

- **Four looks per photo.** YuNet looks for faces in archivero's 320 px thumbnail turned 0, 1, 2 and 3 quarter
  turns clockwise. A detection counts when its landmarks look upright (eye line within 30° of level, nose and
  mouth below the eyes). Detections of the same place in the picture are one face, which goes to the turn where
  YuNet is surest of it: at least 0.8, and 0.05 more than in any other turn, else the face counts for both of its
  top turns. Each turn gets the widths of its faces.
- **A clear answer is applied; an unclear one is suggested.** A turn wins clearly when no other turn has half its
  vote. A clear turn other than 0 is written to `rotations` like the user's own turn, so every view draws it at
  once, and `rot_auto` remembers that it was automatic and what was there before. An unclear vote goes to the
  "Check rotation" queue as a suggestion. No confident upright face: nothing happens.
- **Which photos.** Photos with a thumbnail and no EXIF orientation of their own (a camera that wrote one knew), not
  turned by the user, not looked at before, and personal ones only. Cameras with an orientation sensor are left out by
  default: a camera model that wrote an orientation other than "normal" at least once has one, so its "normal" is
  trusted. People lying down (babies, naps) in a correctly oriented photo are the known risk, and these cameras
  are where most of those photos come from. `--all-cameras` includes them.
- **Undo, always.** In the viewer, an automatic turn shows "Shown … automatically, from its faces · Undo". Undo
  restores the rotation from before and marks the photo `rejected`, so no later run turns it again. A suggestion
  offers "Turn it" or "Leave it as it is". A turn the user makes by hand wins, and the automatic one is forgotten
  (`user`). A whole run can be undone (sidebar, or `memento autorotate --undo-run N`). That undo skips the photos
  the user changed since, and marks the rest `undone`, which a later run with `--again` may look at again.
- **Where it runs.** Detection runs through the runner: this process (OpenCV and the `yunet` file) or
  `memento worker` (`POST /orient`, a zip of thumbnails in, four `[vote, faces]` pairs per picture out, nothing
  kept). A run is `memento autorotate`, or the sidebar button of `memento serve`, which runs in the background with
  its progress. At about 12 ms per photo on two CPU threads, it does not need the faster machine.
- Results go only to memento.db (`rot_auto`, `rot_runs`, `rotations`; schema 8). The files, archivero's inventory
  and its thumbnails are never changed.

## Consequences

- On the public test, with the rules above: 884 of 885 turned pictures got the right turn, 1 got none, none got a
  wrong one, and the 221 frames without a confident face were left alone. Real old photos (small faces, groups,
  profiles) will do worse. The "Turned by faces" queue is there to review them, and `--suggest-only` turns
  nothing.
- Photos without faces (landscapes, things) are not turned. CLIP embeddings ([ADR 0019](0019-weak-photo-flags-from-clip-scores.md))
  could cover them later.
- Faces found before a turn are analysed again on the next scan, as for any rotation (ADR 0015).
- Videos are not turned, as in ADR 0014.
