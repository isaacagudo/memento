# 0017. People: every photo's faces, grouped in a tree that keeps why

- Status: Accepted
- Date: 2026-12-09

## Context

Faces are found only when the viewer asks, and references for restoration are suggested among photos taken around
the same time ([ADR 0015](0015-faces-and-references-for-restoration.md)). The owner wants a People view: every
photo's faces grouped by person, with the reason each face is in its group visible, and wrong faces easy to remove.
Picasa paired faces quickly, but it never showed why a face was in a person, removing a wrong face did not remove
the faces it had drawn in, and rejected faces came back. Phase 1 has to show whether automatic groups make sense on
a real collection before anything is built on them.

Face vectors (SFace, unit length) of good faces of one person are usually 0.5 or more similar; OpenCV counts 0.363
as the same person. Small or blurred faces score about 0.2 even with the same person, and relatives can score like
one person. Single linkage (join on the best pair) explains every join with one pair of faces, but it chains: A
looks like B and B like C, so A and C end up together.

## Decision

1. **A scan of every photo's faces**, in the background of `memento serve` (People → "Find the faces…") or with
   `memento people --scan`, with the same analysis as the viewer, through the runner that restores. A range of dates
   goes first, from its middle outwards; without one, every photo, undated ones last by folder. Personal photos
   only, unless asked. Each photo analysed is recorded in `face_scans`, so a scan stops and goes on later. Previews
   are rendered in memory and not cached (a scan of every photo would fill the cache); a small crop of each face
   (112 px WebP) is kept in `<memento.db>.cache/faces/` so the view never reads a photo. A queued or running
   restoration goes first.
2. **A tree of similar faces**, rebuilt as a whole after each scan or on demand (some seconds for tens of thousands
   of faces). Each face's neighbours are its 10 most similar faces and its 10 most similar faces of other days (or
   a person's many faces of one party would hide the other years). Pairs of at least 0.50 join their branches from
   the most similar down, like single linkage. **Solid groups first** (the owner's choice): a person split in
   several groups is fine, because the owner merges them by hand (a child growing up); two people in one group is
   not. So no pair under 0.50 ever joins, with these rules:
   - **Cohesion:** two branches join only if their faces are, on average, at least 0.30 similar. The mean of every
     pair is exact and cheap from the sums of the unit vectors. This stops chains between different people.
     At 0.20 the large groups still chained (small children of different families in one group); 0.30 keeps them
     tight while leaving most people in one or a few groups.
   - **Never two faces of one photo** in one branch.
   - **Two pairs, not one:** two branches join only if at least two pairs across them are 0.363 or more similar
     (two single faces: their own pair), so one lucky pair (sunglasses, a face looking down) does not carry a face
     into a group, nor the faces like it.
   - **Groups grow from the best faces.** Only the core (detector score 0.90 or more and quality 0.50 or more:
     size in the analysed picture, sharpness, frontal) joins by the two rules above. Every other face that can be
     compared then joins, as a leaf, a group of two core faces or more if it is at least 0.50 like one of them, its
     mean similarity to the group's core faces passes the cohesion, and its nearest core faces vote for that group:
     at least 2 of its 10 nearest (from 0.363) are in it, twice as many as in any other group, so one lucky pair
     with a blurred or disguised face is not enough; otherwise it stays alone. A poorer face
     never joins another one, starts a group or bridges two, so a dark or occluded face can no longer carry a
     stranger into a group. The tree is built again from every face each time, so the order of a scan does not
     change it.
   **Only faces that can be compared** go in: poor faces look alike to each other whoever they are, so false
   detections, dark faces on black backgrounds and faces lying down would make groups of their own. Left out,
   counted by reason: sideways (the photo needs turning), tilted or upside down (eye line over 30°), detector score
   under 0.6, under 20 px wide in the analysed picture, sharpness under 15 (blurred or dark), and profiles (yaw
   over 0.45). Faces **like many faces** are left out too: a face that is among the 10 nearest of more than 30
   faces of other photos without being surely like them (under 0.50) sits near the middle of every face (an
   object, a statue, a blur) and would glue different people with joins of 0.40-0.45 that each look probable. A
   person's most typical face is near many of its own faces, but surely, so it is not counted. These thresholds
   are first guesses: the view shows the faces left out for each reason, nearest to the threshold first, and can
   build the tree again with another threshold, which then stays.
   **Real detail.** The box width says how large a face is, not how much of it is really there: an enlarged,
   blurred, dark or noisy face holds the detail of a much smaller one. Each face's thumbnail is measured once
   (`face_detail`): its effective width is the smallest width it can be reduced to and enlarged back losing little
   of its contrast, noise discounted (Immerkaer's estimate). Under 20 px a face is left out (*low detail*); the core
   needs 24. Brightness is kept but not used: a threshold on it would also hit dark skin.
   **What a face is, by CLIP** (`memento people --kinds`, on a worker or locally with the CLIP files): the
   detector also finds faces in statues, paintings, toys, animals and some objects, and no threshold of quality
   tells them from people. CLIP (the photo-analysis model, ADR 0019) looks at each face's 112 px thumbnail once
   (`face_clip`); zero-shot scores against two groups of prompts leave out faces less than 0.50 likely a real
   person ("not a person", with the likeliest kind) and keep faces more than 0.70 likely covered (sunglasses, a
   mask, a hand) out of the core. Faces CLIP has not looked at are kept.
   **Next: votes for the faces left over.** The faces left out or alone are a minority in recent photos and videos.
   Once the groups are firm (named, phase 2), each leftover face will be compared with every face of every group:
   its votes for a group are the group's faces among its 20 nearest that are at least 0.363 like it. A face is
   *suggested* (never merged) for the group with most votes when it has at least 3 and twice as many as the next
   group, for the owner to confirm; the votes are shown with it.
3. **Why a face is there.** Each merge keeps the pair of faces that made it, their similarity, the cohesion of the
   two sides, the size and the dates (`ppl_nodes`). The merges of a group link all its faces with pairs, so between
   any two faces there is one chain of pairs: the **path** of a face to the group's most typical face. A merge is
   *sure* from 0.50, *probable* from 0.363 and *doubtful* below.
4. **Read only in phase 1.** `ppl_nodes`, `ppl_faces` and `ppl_groups` (schema 9) hold nothing but the tree: groups
   are numbered by size at each build. Confirming, naming, undoing by batch, removing a face with those that came
   through it, and "not this person" come in later phases as decisions in their own tables, which the tree will
   respect as rules.

## Consequences

- The owner can judge the groups on the real collection (counts from `memento people`, numbers only) and tune the
  two thresholds (`--link`, `--cohesion`) before decisions are stored.
- A person who changed a lot (a child growing) joins through the photos of the years between, and the path shows
  that chain. A person may also stay split into a few groups, and two relatives may share one: nothing counts until
  the owner confirms it (phase 2).
- A full scan of about 25,000 photos takes hours on the worker; it can run in ranges of dates and be stopped.
- The tree is not incremental: new faces need a rebuild (the view says how many there are). Group numbers change
  at each build, so nothing may point at them.
