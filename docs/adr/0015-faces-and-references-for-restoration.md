# 0015. Faces found on request, and references chosen by the user for each important face

- Status: Accepted
- Date: 2026-12-05

## Context

Face restoration without references (CodeFormer, [ADR 0013](0013-on-demand-restoration-on-the-model-worker.md))
does not know who the person is: on a small or damaged face it draws a plausible, average face, and may change
the likeness. Reference-based face restoration (ASFFNet, DMDNet, InstantRestore, RestorerID…) takes, besides the
damaged face, one or more good pictures of the same person and copies that person's features instead. A family
collection usually holds such pictures: the same people, in photos taken days or weeks apart.

Using them needs three things memento does not have: where the faces are in each photo, which faces belong to the
same person, and the user's choice of the faces that matter and of their references. Whether two faces are the
same person can be estimated with an identity model, but on exactly the faces that need restoring (small, blurred)
its similarity is low and unreliable, and relatives look alike. The choice must stay the user's.

## Decision

- **A face index, filled on request.** When a photo opens in the viewer, the runner that restores (the model
  worker or this process) finds its faces with YuNet (MIT) and describes each with SFace (Apache-2.0, a 128-number
  identity vector), on the preview memento already caches, turned the way the user shows the photo. The photos
  around a face (within ±N days, or its folder for a photo without a date) are analysed in the background, nearest
  first, only when the user asks for references. There is no global pass over the collection.
- **Stored in memento.db** (`faces`, `face_scans`): boxes and landmarks as fractions of the picture in the
  photo's own orientation (so a rotation does not invalidate them; a photo turned since is analysed again, and a
  face found again at the same place keeps its id and its decisions). Faces in restored pictures are indexed too,
  in that file's frame.
- **The user decides** (`face_marks`, `face_refs`): which faces are important, and up to 8 references for each,
  in order: suggestions or any face of any photo, original or restored.
- **Suggestions group the faces around by person** (single link at SFace's same-person threshold, 0.363) and rank
  the people by their best matches with the face, then each person's faces by quality (size, sharpness, frontal),
  closeness in time and pose, with originals before restored pictures. A weak match that is clearly ahead of every
  other person is shown as a "best guess" rather than hidden.
- **The identity vectors never leave memento.db and its worker**, like the photos themselves.

Restoring a face with its references (a reference-based model on the worker) is the next step and gets its own
decision.

## Consequences

- The viewer shows the faces of a photo at once (a fraction of a second on the worker); suggestions for one face
  cost the analysis of the photos around it (one preview each), once.
- SFace is reliable between good faces (the same person scores 0.9 and more) and weak on a 25 px blurred face (about
  0.2, against about 0.1 for another person): suggestions for such a face are a ranking for the user to confirm,
  not an identification. Faces in a sideways photo are not recognized; the photo must be turned first.
- No people, names or clusters are kept: grouping is recomputed per request, within the window. A "People" view
  could build on the same index later.
- Deleting a restoration deletes the faces of its picture and their use as references.
- The worker gains `POST /faces`; the models folder gains the SFace file (37 MB).
