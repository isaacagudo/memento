# 0016. Faces restored with the references the user chose, by DMDNet on the worker

- Status: Accepted
- Date: 2026-12-06

## Context

[ADR 0015](0015-faces-and-references-for-restoration.md) lets the user mark the faces that matter in a photo and
choose, for each, up to 8 good pictures of the same person (originals or restored pictures). Restoring a face with
them needs a reference-based face model. The candidates in 2026: DMDNet (dual dictionaries, CC BY-NC-SA 4.0),
ASFFNet (its predecessor), InstantRestore (licence not stated) and RestorerID (Stable Diffusion 1.5 based, far
slower and larger).

DMDNet was measured on its own test identities (public research pictures, used only locally): faces degraded x8,
4 references each, identity compared with the held-out original by SFace. Fed the degraded face directly, DMDNet
with references scored 0.78 against 0.755 for CodeFormer and beat it on 6 of 9 faces; its generic mode, without
references, scored 0.73. Its official code needs 68 facial landmarks to cut eyes, nose and mouth; memento only has
YuNet's five points.

## Decision

- **DMDNet, as two ONNX models on the worker**, converted by `scripts/export_restore_models.py` from the official
  weights: one turns a reference into dictionary entries (45 MB), the other restores an aligned face from the
  entries of 1 to 8 references (335 MB). Their weights are stored as float16 and cast back to float32 inside the
  graph: half the download, the same computation (outputs within 1e-3 of float32, the same identity scores). Faces are aligned by five points to the same 512 px template as
  CodeFormer, so DMDNet's eye, nose and mouth boxes are the same for every face and are fixed in the model (the same
  identity score as boxes fitted per face; no 68-point detector). The number of references is an input of the graph,
  not a constant (DMDNet scales its attention by it), so the model takes any number; in float32 it matches PyTorch
  to 1e-5.
- **A choice per run.** "Restore faces" gains "with the references you chose": the faces of the photo that have
  references are restored by DMDNet with them, in the user's order; every other face by CodeFormer, as before. A
  run without that option is unchanged, so the same photo can be run both ways and compared.
- **The run keeps the references chosen when it was requested** (`res_jobs.refs`, `{face: [references]}`), like its
  rotation. memento reads each reference from its full-size picture (the original, or the restored file), cuts a
  square of 2.5 face widths around it (reduced to a 400 px face if larger) and sends it as JPEG with the face's five
  points; the photo's faces are sent with their five points. All of it goes in one zip with the picture
  (`POST /restore` on the worker, `Content-Type: application/zip`); the worker keeps nothing.
- **The face is cut from the picture before enlarging.** With super-resolution, the worker aligns each face sent
  with references on the picture as it was received, restores it, and pastes it into the enlarged picture. DMDNet
  was trained on degraded faces: given the enlarged face, it did worse than CodeFormer; given the face before
  enlarging, better (below). A face with references is restored at any size (the user chose it); other faces keep
  CodeFormer's 24 px minimum.
- **Compare face by face.** The comparison shows, under the pictures, each important face of the photo in the left
  picture (the full-size original, or another run) and in the run compared, at the same place.
- **The models are optional downloads** (`memento models get dmdnet`, 380 MB, not in the recommended set), published
  with the other converted models and their licence. CC BY-NC-SA 4.0 allows non-commercial use and redistribution
  with attribution under the same licence; memento itself stays MIT and does not include the weights.

## Consequences

- Measured end to end through memento's restorer on the same 9 test faces, a 64 px face in a 240 × 180 photo,
  enlarged x4 by Real-ESRGAN general v3, then faces: identity 0.84 with 4 references, 0.78 with CodeFormer, 0.78
  enlarged only; better than CodeFormer on 8 of 9 faces. With the face taken from the enlarged picture instead, DMDNet
  scored 0.75: hence the decision above.
- About 0.2 s per reference and 1 s per face on 4 cloud CPU cores, on top of the run.
- References are as good as the user's choice: a reference of another person makes the face look like that person.
  The suggestions of ADR 0015 rank people but do not decide; the comparison is there to check.
- The worker needs the two DMDNet files besides CodeFormer and YuNet; without them the option is shown disabled with
  the command that downloads them.
- A reference deleted or unreadable when the run starts is left out (logged); a face left without any is restored by
  CodeFormer like the others, and a run with no readable reference at all fails with the reason instead of
  silently becoming a CodeFormer run.
