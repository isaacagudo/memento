# People

Status: phase 1 of 4 done: every photo's faces, and a tree of similar faces to look at (read only).
Decision: [ADR 0017](../adr/0017-people-tree-of-similar-faces.md). Builds on [faces.md](faces.md).

## What the user gets (phase 1)

- **People tab.** Next to Timeline and Duplicates. At the top, how many photos have their faces found, and the
  scan: optional dates *From* / *to* (`YYYY`, `YYYY-MM` or `YYYY-MM-DD`), "also non-personal pictures", and
  "Find the faces…". While it works: photos done of the total, faces found, time left, and *Stop*. It waits while a
  restoration is queued or running, and says so. When it ends, the tree is built again.
- **Groups.** Cards with six typical faces, the number of faces and photos, the years, and how sure the weakest
  join is (*sure*, *probable*, *doubtful*). Groups of three faces or more first; pairs on request. Groups are
  numbered by size and change when the tree is built again ("Build it again with the n new faces").
- **A group's tree.** Its most typical faces, then its trunk: the core face, the faces that joined one by one
  (weakest first, each with its similarity), and the branches that joined, largest first. Each branch shows its
  size, years, best faces and the pair of faces that joined it with their similarity; it opens into its own trunk
  and branches.
- **Why a face is there.** A click on any face opens a panel with "Open its photo" and the path: the chain of pairs
  of similar faces from it to the group's most typical face, each with its year and similarity. A child growing up
  shows as a chain through the years between.
- **Faces alone.** The faces no other face is close enough to, best first: someone seen once, or a small or blurred
  face that is better alone than in the wrong group.
- **Faces left out.** Each reason in the tree's line (unsure, small, blurred or dark, profile, tilted, sideways)
  opens its faces, those nearest to coming in first (or the poorest first), each with the value that left it out.
  A field there sets that threshold and builds the tree again, so the owner judges each threshold by eye.

Command line, numbers only: `memento people --scan [--from DATE] [--to DATE] [--all] [--retry] [--limit N]
[--worker URL | --models DIR]`, `memento people --build [--link 0.5] [--cohesion 0.30] [--min-score 0.6] [--min-px 20] [--min-sharpness 15]
[--max-roll 30] [--max-yaw 0.45] [--max-lookalikes 30] [--core-score 0.9] [--core-quality 0.5]
[--attach 0.5] [--attach-votes 2] [--core-votes 2] [--min-person 0.5] [--max-covered 0.7] [--min-detail 20] [--core-detail 24]`, `memento people --kinds [--worker URL | --models DIR]`
(CLIP on each face, then the tree), and `memento people`
for the counts (photos analysed, faces, groups by size and by their weakest join, the five largest groups with
their mean similarity, the faces left out of the tree by reason, and the thresholds). Thresholds stay as the last
tree had them until changed, from the command line or the view, and a scan builds the tree with them.

## How it works

1. **Scan.** `people.candidates` picks the photos (image or RAW, personal unless asked) not analysed yet, or
   analysed at another rotation; failed ones only with `--retry`. With a range, dated photos inside it from its
   middle outwards; without, every photo from the middle of all dates outwards, then the undated ones by folder.
   `people.scan` reads the next three photos while one is analysed (`FaceIndex.picture(keep=False)`: the preview is
   rendered in memory, or read from the cache when it is there) and calls `FaceIndex.scan_photo`, which stores the
   faces as the viewer does and a 112 px crop of each one in `<memento.db>.cache/faces/`, in the photo's own
   orientation. Each photo is committed with its `face_scans` row; a failure is recorded and the scan goes on.
2. **Neighbours.** Faces of the original photos (not restored pictures) that can be compared are compared in
   blocks of 512 by matrix products. A face is left out when its photo needs turning, its eye line tilts over 30°,
   the detector is under 0.6 sure, it is under 20 px wide in the analysed picture (scaled to a 1600 px side),
   its sharpness is under 15 (blurred or dark) or it is a profile (yaw over 0.45). Then a face that is among the
   10 nearest of more than 30 faces of other photos, each under 0.50 (not surely the same person), is left out as
   *like many faces*: an object or a statue near the middle of every face, which would glue different people.
   Each face's real detail (`face_detail.measure`, once, from its thumbnail, before each build) is its effective
   width: the smallest width the face can be reduced to and enlarged back losing at most 10 % of its contrast,
   noise discounted. Under `min_detail` (20) it is left out as *low detail*; the core needs `core_detail` (24).
   With `--kinds`, CLIP embeds each face's thumbnail once (`face_kinds.classify`, kept in `face_clip`, the
   prompts' vectors in `vis_text`); `face_kinds.scores` gives P(person) among person, statue, painting, toy,
   animal and object, and P(covered) against clear. Under `min_person` (0.50) a face is left out as *not a
   person*; over `max_covered` (0.70; a zero-shot choice between two classes is overconfident) it is not in the core.
   `tree_info` counts them by reason, so the owner sees what the tree does not show. Each face keeps its 10 most similar faces and its 10 most similar faces of other days,
   never of its own photo, from `link` (0.50) up.
3. **Merges.** The pairs are taken from the most similar down. A pair joins its two branches unless they are
   already one, they hold faces of the same photo, or their cohesion (mean similarity of every pair across them,
   `sum_a · sum_b / (n_a n_b)`) is below 0.30, or fewer than `core_votes` (2) pairs across them are >= 0.363
(*few votes*; two single faces need only their own pair). Each merge is a row of `ppl_nodes`: its parent merge, its group, the
   pair `a`, `b` and their similarity, the cohesion, the size and the dates. Only the **core** merges like this:
   faces with detector score >= 0.90 and `faces.quality` (with the analysed width) >= 0.50. Then each other face,
   its K_NEAR most similar core faces from the most similar pair down (`_attachments`), joins as a leaf a group of
   two core faces or more when the pair is >= 0.50 and its mean similarity to the group's core faces (`csums`)
   passes the cohesion, and its nearest core faces (from 0.363) vote for the group: `attach_votes` (2) or more,
   and twice as many as for any other group (refused as *few votes* otherwise); otherwise it stays alone.
   `--core-score`, `--core-quality`, `--attach`, `--attach-votes`, or `gate`.
4. **Groups.** Every tree of two faces or more is a row of `ppl_groups`, numbered by size, with its photos, dates,
   cohesion (mean similarity of every pair inside), its weakest join, and six representative faces (close to its
   centre, and good). `ppl_faces` says for each face the merge that took it in and its group (none: alone).
5. **Path.** The pairs of a group's merges link all its faces; `GET /api/faces/<id>/path` walks them from the face
   to the most typical face (or `?to=`).

API: `GET /api/people` (scan status and progress, counts, tree numbers), `POST /api/people/scan`
(`{"start", "end", "everything", "retry"}`), `POST /api/people/scan/stop`, `POST /api/people/tree`
(`{"link", "cohesion", "gate": {"min_score", "min_px", "min_sharpness", "max_roll", "max_yaw", "max_lookalikes", "core_score", "core_quality", "attach", "attach_votes", "core_votes", "min_person", "max_covered", "min_detail", "core_detail"}}`, what is not
given as in the last tree, in the background), `GET /api/people/left-out?reason=&offset=&limit=&worst=`,
`GET /api/people/groups?offset=&limit=&min_size=`,
`GET /api/people/groups/<id>` (every merge and face), `GET /api/people/ungrouped`, `GET /api/faces/<id>/path`,
`GET /api/faces/<id>/thumb`.

Measured on synthetic faces (people as random directions, relatives sharing a component, faces from sharp to very
noisy): 30,000 faces build in about 11 s on 4 cloud cores; with cohesion 0.20, 98 % of grouped faces were in their
person's group. Real photos chained more than synthetic faces, hence 0.30. Real collections will be tuned with the owner's counts.

## Next phases

2. **Confirm and name.** Accept or reject a branch, name a group (or keep its ID), a person's page by year, undo by
   batch. Review both ways: person by person (that person's unassigned faces, until done) or photo by photo (name
   the faces in the viewer).
3. **Remove with dependents.** Remove a wrong face together with the faces that reached the person only through it,
   and remember "not this person" as a rule of the tree.
4. **Search and references.** Photos by person and by age or dates; the reference picker suggests the confirmed
   person's best faces, of the closest age.

Later: faces in videos. For each second (a parameter, 1 s by default), a few frames are read and the sharpest is
kept; faces are looked for only in those frames, so someone on screen for less than about a second is not counted.
The same frames serve as the video's preview strip.
