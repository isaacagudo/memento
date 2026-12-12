// Typed client for memento's local API (memento/api/app.py).

export type Kind = "image" | "raw" | "video";

export interface Item {
  hash: string;
  kind: Kind;
  date: string | null;
  date_source: string | null;
  width: number | null;
  height: number | null;
  duration: number | null;
  thumb: boolean;
  nonpersonal: boolean;
  dup: "kept" | "version" | null; // near duplicates (ADR 0011)
  rotation: number; // quarter turns clockwise chosen by the user (ADR 0014)
  restored: number; // finished restorations (ADR 0013)
}

export interface Source {
  id: number;
  root: string;
  label: string;
  count: number;
}

export interface Summary {
  total: number;
  kinds: Partial<Record<Kind, number>>;
  inbox: Record<Queue, number>;
  hidden_nonpersonal: number;
  other_versions: number;
  dup_groups: number;
  cameras: { name: string | null; count: number }[];
  sources: Source[];
  no_source: number;
  inventory: string;
  root: string | null;
  version: string;
  exiftool: string | null;
  vision: VisionSummary;
  quality: QualitySummary;
  autorotate: AutoRotateSummary;
  search: SearchSummary;
}

// Scene search with SigLIP 2 (ADR 0024).
export interface SearchSummary {
  model: string;
  indexed: number;
  failed: number;
  indexable: number;
  likely: number;
  where: string | null; // where sentences are read; null: search is off
  frames: number; // video frames indexed (ADR 0026)
  frames_total: number;
  videos: { videos: number; scanned: number; failed: number; frames: number; plans: Record<string, number> };
}

// Scenes in videos (ADR 0026): the strip of small frames read once from each video, and the runs that match.
export interface Moment {
  start: number; // seconds
  end: number;
  at: number; // its best frame
  frame: number;
  score: number;
}

export interface Strip {
  plan: "keyframes" | "1fps" | null;
  why: string | null;
  error: string | null;
  frames: { idx: number; t: number }[];
}

export interface SearchChip {
  id: string;
  kind: "date" | "kind";
  text: string; // the words of the sentence it came from
  label: string; // what memento understood
  from?: string;
  to?: string;
}

export interface Found extends Item {
  score?: number; // margin over the median similarity (search) or similarity (similar photos)
  chance?: number; // the model's own chance that the sentence describes the picture
  likely?: boolean;
  at?: number; // a video: seconds of its best frame (ADR 0026)
  frame?: number; // that frame of its strip
  moments?: Moment[];
}

export interface SearchResult {
  query: { sentence: string; description: string; chips: SearchChip[] };
  model: string;
  indexed: number;
  missing: number; // assets that pass the filters but are not indexed yet
  total: number;
  likely: number;
  items: Found[];
}

export interface SimilarResult {
  model: string;
  total: number;
  items: Found[];
}

export type Queue =
  | "no_date"
  | "filename_date"
  | "approx_date"
  | "suspicious_date"
  | "no_location"
  | "unreadable"
  | "near_duplicates"
  | "restored"
  | "turned_by_faces"
  | "check_rotation"
  | "needs_improvement";

// Weak photos found by photo analysis with CLIP (ADR 0012, ADR 0019).
export type WeakFlag = "blurry" | "bad_quality" | "dim_indoors";

// Photos that need an improvement: MUSIQ scores of a 1024 px preview, plain measures for the reason (ADR 0022).
export interface QualitySummary {
  rated: number;
  failed: number;
  cutoff: number; // photos scoring below it are in the queue
}

export type QualityReason = "small" | "compressed" | "dark" | "burnt" | "blurred";

export interface QualityInfo {
  rated: boolean;
  error: string | null;
  score: number | null; // MUSIQ, about 0 (bad) to 100
  cutoff: number;
  flagged: boolean; // under the cut-off or a fifth burnt to white, or marked yes (a "no" mark wins)
  mark: boolean | null;
  reasons: QualityReason[]; // a hint from the measures, only when flagged
  megapixels: number | null;
  jpeg_quality: number | null;
  burnt: number | null; // share of the preview burnt to white
  suggest_deblur: boolean; // the Restore panel ticks "Correct motion blur first"
}

export interface VisionSummary {
  analyzed: number;
  failed: number;
  model: string | null;
  threshold: number;
}

export interface VisionInfo {
  analyzed: boolean;
  error: string | null;
  scores: Record<WeakFlag | "motion", number>; // 0-1; motion: share of camera shake against missed focus
  flags: WeakFlag[]; // over the threshold, or marked yes by the user (a "no" mark wins)
  marks: Partial<Record<WeakFlag, boolean>>;
  threshold: number;
  subject: { label: string; score: number } | null;
  suggest_deblur: boolean; // the Restore panel ticks "Correct motion blur first"
}

export interface Days {
  days: [string, number, number][]; // day, count, suspicious
  undated: number;
}

export interface Instance {
  origin: "file" | "member";
  path: string;
  container: string | null;
  inner_path: string | null;
  size: number | null;
  mtime: number | null;
  date_best: string | null;
  date_source: string | null;
  filename_date: string | null;
  source: { id: number; root: string; label: string } | null;
  online: boolean;
}

export interface AssetDetail {
  media: Record<string, string | number | null>;
  date: string | null;
  date_source: string | null;
  suspicious: boolean;
  camera: string | null;
  has_gps: boolean;
  rotation: number;
  instances: Instance[];
  duplicates: Membership;
  vision: VisionInfo | null; // null: not analysed
  quality: QualityInfo | null; // null: not rated
  autorotate: AutoRotateInfo | null; // null: automatic rotation never looked at it
  prev: string | null;
  next: string | null;
}

// Automatic rotation from faces (ADR 0021).
export type AutoRotateState =
  | "applied" // turned automatically: can be undone
  | "check" // the faces disagree: turns is a suggestion
  | "upright"
  | "none"
  | "rejected"
  | "undone"
  | "accepted"
  | "user"
  | "error";

export interface AutoRotateInfo {
  state: AutoRotateState;
  turns: number;
  prev: number;
  run: number | null;
  at: number | null;
  clear: boolean; // the faces agree: a suggestion only because the run was told to turn nothing
}

export interface AutoRotateRun {
  id: number;
  started: number;
  finished: number | null;
  looked: number;
  turned: number;
  to_check: number;
  still_turned: number;
  undone: number | null;
  params: { all_cameras?: boolean; again?: boolean; suggest_only?: boolean };
}

export interface AutoRotateSummary {
  states: Partial<Record<AutoRotateState, number>>;
  looked: number;
  runs: AutoRotateRun[];
}

export interface AutoRotateStatus extends AutoRotateSummary {
  available: boolean;
  reason: string | null;
  running: boolean;
  progress: { done: number; total: number } | null;
  last: { run?: number; looked?: number; turned?: number; to_check?: number; error?: string } | null;
}

export interface Membership {
  group: number | null;
  best?: boolean;
  versions?: number;
  kept?: string;
  decision: "keep" | "separate" | null;
}

export interface Version {
  hash: string;
  rank: number;
  best: boolean;
  reason: string | null;
  kind: Kind;
  format: string | null;
  size: number | null;
  width: number | null;
  height: number | null;
  date_taken: string | null;
  date: string | null;
  date_source: string | null;
  camera: string | null;
  software: string | null;
  gps: [number, number] | null;
  dhash: string | null;
  thumb: boolean;
  copies: number;
  path: string | null;
  decision: "keep" | "separate" | null;
  distance: number | null;
}

export interface Merged {
  value: unknown;
  from: string | null;
}

export interface DupGroup {
  id: number;
  best: string;
  members: Version[];
  count: number;
  saved: number;
  date: string | null;
  max_distance: number | null;
  same_name: boolean;
  merged: Record<"date" | "gps" | "camera", Merged | null> | null;
}

export interface DupSummary {
  groups: number;
  assets: number;
  extra: number;
  saved: number;
  same_name: number;
  decisions: { keep: number; separate: number };
  exact: { assets: number; copies: number; bytes: number };
  max_distance: number;
}

export type DupSort = "date" | "saved" | "versions" | "distance";

export interface RawTags {
  available: boolean;
  reason?: string;
  path?: string;
  groups?: Record<string, Record<string, unknown>>;
}

export interface RestoreModel {
  id: string;
  kind: "deblur" | "sr" | "face" | "face-refs";
  label: string;
  licence: string;
  scale: number;
  note: string;
  available: boolean; // on the worker, or downloaded by it the first time a run needs it (ADR 0023)
  present?: boolean; // the file is already there
  size?: number; // bytes, for the first download
}

export interface RestoreStatus {
  seconds_per_megapixel?: Record<string, number>; // from earlier runs without faces
  available: boolean;
  reason?: string;
  where?: string;
  provider?: string; // the worker's default
  providers?: string[]; // those a run can ask for (ADR 0023)
  downloads?: boolean; // the worker fetches a missing model on first use
  restarting?: string | null; // why the worker is restarting (an update)
  models: RestoreModel[];
  max_megapixels: number;
  max_deblur_megapixels?: number; // motion deblur works on the original size (ADR 0018)
  max_deblur_passes?: number;
}

export interface RestoreJob {
  id: number;
  hash: string;
  model: string | null;
  scale: number;
  faces: boolean;
  status: "queued" | "running" | "done" | "failed" | "stopped";
  error: string | null;
  created: number;
  finished: number | null;
  seconds: number | null;
  n_faces: number | null;
  width: number | null;
  height: number | null;
  runner: string | null;
  rotation: number; // quarter turns the original was given before the run (ADR 0014)
  refs: Record<string, number[]> | null; // faces restored with references: face id -> reference face ids (ADR 0016)
  references: boolean;
  deblur: string | null; // motion-deblur model run first (ADR 0018)
  deblur_passes: number | null; // times it ran, each on the previous result
  provider: string | null; // cpu or coreml asked for this run; null: the worker's default (ADR 0023)
  progress?: RestoreProgress | null; // while running
  note?: string; // queued: why it has not started
}

// A run in the list of every photo's runs: with the photo's file name and timeline date.
export interface QueuedJob extends RestoreJob {
  name: string | null;
  date: string | null;
}

// The model worker's updates and live settings (ADR 0023).
export interface WorkerUpdate {
  available: boolean;
  reason?: string | null;
  branch?: string;
  commit?: string | null;
  source?: string;
  every_minutes?: number;
  phase?: string; // idle | checking | up to date | installing | checking the new code | waiting for the run in progress | failed
  target?: string | null;
  error?: string | null;
  log?: string | null;
  last_check?: number | null;
  latest?: string | null;
  history?: { from: string | null; to: string; branch: string; at: number }[];
  rolled_back?: { from: string | null; to: string | null; at: number } | null;
  restarting?: string | null;
}

export interface WorkerSetting {
  name: string;
  value: number;
  default: number;
  low: number;
  high: number;
  integer: boolean;
  changed: boolean;
  help: string;
}

export interface WorkerInfo {
  available: boolean;
  reason?: string;
  health?: RestoreStatus & { version?: string; commit?: string; branch?: string; supervised?: boolean; error?: string };
  update?: WorkerUpdate;
  tuning?: { settings?: WorkerSetting[]; available?: boolean; reason?: string };
}

export interface RestoreOverview {
  active: QueuedJob[]; // queued and running, in the order they will run
  recent: QueuedJob[]; // done, failed or stopped, newest first
}

export interface RestoreProgress {
  stage: string;
  done?: number;
  total?: number;
  percent?: number | null;
  elapsed?: number;
  eta?: number | null;
  stopping?: boolean;
  unreachable?: boolean;
  note?: string;
}

export interface Filters {
  kind: string;
  camera: string; // "" = any, "-" = no camera
  source: string; // "" = any, "0" = unknown source
  only: Queue | "";
  nonpersonal: boolean;
  hideVersions: boolean; // hide the versions of a near-duplicate group other than the one kept
}

export const NO_FILTERS: Filters = {
  kind: "",
  camera: "",
  source: "",
  only: "",
  nonpersonal: false,
  hideVersions: false,
};

export function filterParams(f: Filters): URLSearchParams {
  const p = new URLSearchParams();
  if (f.kind) p.set("kind", f.kind);
  if (f.camera) p.set("camera", f.camera);
  if (f.source) p.set("source", f.source);
  if (f.only) p.set("only", f.only);
  if (f.nonpersonal) p.set("nonpersonal", "true");
  if (f.hideVersions) p.set("hide_versions", "true");
  return p;
}

// ---- faces and their references (ADR 0015) ----

export interface FacesStatus {
  available: boolean;
  reason?: string;
  queued?: number; // photos being analysed in the background
  done?: number;
  failed?: number;
  waiting?: string | null; // the worker does not answer
}

export interface Face {
  id: number;
  box: [number, number, number, number]; // x, y, w, h: fractions of the photo as it is shown
  px: number | null; // face width in pixels of the full-size picture
  quality: number; // 0-1, as a reference
  yaw: number | null;
  sideways: boolean; // the eye line is vertical: turn the photo first
  important: boolean;
  refs: number[];
}

export interface PhotoFaces {
  scanned: boolean;
  stale: boolean; // analysed with another rotation
  error: string | null;
  rotation: number;
  faces: Face[];
  status: FacesStatus;
}

export interface FaceSuggestion {
  id: number;
  hash: string;
  job: number; // 0: the original photo; else the restoration run whose picture it is in
  date: string | null;
  days: number | null; // from the face's photo
  similarity: number;
  person: number; // faces around are grouped by presumed person, the most similar person first
  person_similarity: number;
  match: "likely" | "possible" | "best guess" | "weak"; // of its person
  quality: number;
  px: number | null;
  yaw: number | null;
  restored: boolean;
  better: boolean; // better quality than the face it would help
  chosen: boolean;
  outside: boolean; // chosen by hand, outside the window
  score: number;
}

export interface FaceSuggestions {
  face: { id: number; hash: string; quality: number; px: number | null; yaw: number | null };
  chosen: FaceSuggestion[];
  suggestions: FaceSuggestion[];
  window: { days: number; dated: boolean; photos: number; unscanned: number };
  status: FacesStatus;
}

export interface Picking {
  face: number; // the face whose references are being chosen
  hash: string; // its photo
}

async function get<T>(path: string, params?: URLSearchParams, init?: RequestInit): Promise<T> {
  const q = params && [...params].length ? "?" + params.toString() : "";
  const r = await fetch(path + q, { credentials: "same-origin", ...init });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      detail = (await r.json()).detail ?? detail;
    } catch {
      /* not JSON */
    }
    throw new Error(`${r.status} ${detail}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  search: (q: string, ignore: string[], order: "relevance" | "date", f: Filters, offset: number, limit: number) => {
    const p = filterParams(f);
    p.set("q", q);
    if (ignore.length) p.set("ignore", ignore.join(","));
    if (order !== "relevance") p.set("order", order);
    p.set("offset", String(offset));
    p.set("limit", String(limit));
    return get<SearchResult>("/api/search", p);
  },
  similar: (h: string, f: Filters, offset: number, limit: number, t?: number | null) => {
    const p = filterParams(f);
    if (t !== undefined && t !== null) p.set("t", String(t));
    p.set("offset", String(offset));
    p.set("limit", String(limit));
    return get<SimilarResult>(`/api/assets/${h}/similar`, p);
  },
  strip: (h: string) => get<Strip>(`/api/assets/${h}/frames`),
  summary: (nonpersonal: boolean) =>
    get<Summary>("/api/summary", new URLSearchParams(nonpersonal ? { nonpersonal: "true" } : {})),
  days: (f: Filters) => get<Days>("/api/days", filterParams(f)),
  range: (f: Filters, from: string, to: string) => {
    const p = filterParams(f);
    p.set("from", from);
    p.set("to", to);
    return get<{ items: Item[] }>("/api/assets", p).then((r) => r.items);
  },
  undated: (f: Filters, offset: number, limit: number) => {
    const p = filterParams(f);
    p.set("undated", "true");
    p.set("offset", String(offset));
    p.set("limit", String(limit));
    return get<{ items: Item[] }>("/api/assets", p).then((r) => r.items);
  },
  asset: (h: string, f: Filters) => get<AssetDetail>(`/api/assets/${h}`, filterParams(f)),
  tags: (h: string) => get<RawTags>(`/api/assets/${h}/tags`),
  dupSummary: () => get<DupSummary>("/api/duplicates/summary"),
  dupGroups: (sort: DupSort, names: string, offset: number, limit: number) =>
    get<{ items: DupGroup[] }>(
      "/api/duplicates",
      new URLSearchParams({ sort, offset: String(offset), limit: String(limit), ...(names ? { names } : {}) }),
    ).then((r) => r.items),
  dupGroupOf: (h: string) => get<DupGroup>(`/api/duplicates/of/${h}`),
  dupSeparated: () =>
    get<{ items: { hash: string; thumb: boolean }[] }>("/api/duplicates/separated").then((r) => r.items),
  dupDecide: (h: string, action: "keep" | "separate" | null) =>
    get<{ duplicates: Membership; group: DupGroup | null }>(
      action ? `/api/duplicates/${h}/${action}` : `/api/duplicates/${h}/decision`,
      undefined,
      { method: action ? "POST" : "DELETE" },
    ),
  restoreStatus: () => get<RestoreStatus>("/api/restore"),
  restoreOverview: () => get<RestoreOverview>("/api/restorations"),
  restorations: (h: string) => get<{ items: RestoreJob[] }>(`/api/assets/${h}/restorations`).then((r) => r.items),
  restore: (
    h: string,
    model: string | null,
    scale: number,
    faces: boolean,
    references = false,
    deblur: string | null = null,
    deblur_passes = 1,
    provider: string | null = null,
  ) =>
    get<RestoreJob>(`/api/assets/${h}/restorations`, undefined, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, scale, faces, references, deblur, deblur_passes, provider }),
    }),
  worker: () => get<WorkerInfo>("/api/worker"),
  workerUpdate: (branch: string | null) =>
    get<WorkerUpdate>("/api/worker/update", undefined, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ branch }),
    }),
  workerRestart: () => get<{ restarting: string | null }>("/api/worker/restart", undefined, { method: "POST" }),
  workerTuning: (values: Record<string, number | null>) =>
    get<{ settings: WorkerSetting[] }>("/api/worker/tuning", undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ values }),
    }),
  faces: (h: string) => get<PhotoFaces>(`/api/assets/${h}/faces`),
  scanFaces: (h: string, force = false) =>
    get<PhotoFaces>(`/api/assets/${h}/faces/scan`, new URLSearchParams(force ? { force: "true" } : {}), {
      method: "POST",
    }),
  markFace: (id: number, important: boolean) =>
    get<{ important: boolean }>(`/api/faces/${id}`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ important }),
    }),
  setRefs: (id: number, refs: number[]) =>
    get<{ refs: number[] }>(`/api/faces/${id}/refs`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refs }),
    }),
  faceSuggestions: (id: number, days: number, weak: boolean) =>
    get<FaceSuggestions>(
      `/api/faces/${id}/suggestions`,
      new URLSearchParams({ days: String(days), weak: String(weak) }),
    ),
  scanNearby: (id: number, days: number) =>
    get<{ queued: number; status: FacesStatus }>(`/api/faces/${id}/scan-nearby`, new URLSearchParams({ days: String(days) }), {
      method: "POST",
    }),
  rotate: (h: string, turns: number) =>
    get<{ rotation: number }>(`/api/assets/${h}/rotation`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ turns }),
    }).then((r) => r.rotation),
  autorotate: (h: string, action: "undo" | "accept") =>
    get<{ rotation: number; autorotate: AutoRotateInfo }>(`/api/assets/${h}/autorotate`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action }),
    }),
  autorotateStatus: () => get<AutoRotateStatus>("/api/autorotate"),
  autorotateStart: (opts: { all_cameras?: boolean; again?: boolean; suggest_only?: boolean }) =>
    get<AutoRotateStatus>("/api/autorotate", undefined, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    }),
  autorotateUndoRun: (id: number) =>
    get<{ undone: number }>(`/api/autorotate/runs/${id}/undo`, undefined, { method: "POST" }),
  markVision: (h: string, flag: WeakFlag, value: boolean | null) =>
    get<{ vision: VisionInfo }>(`/api/assets/${h}/vision/${flag}`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ value }),
    }).then((r) => r.vision),
  markQuality: (h: string, value: boolean | null) =>
    get<{ quality: QualityInfo }>(`/api/assets/${h}/quality`, undefined, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ value }),
    }).then((r) => r.quality),
  stopRestoration: (id: number) =>
    get<{ progress: RestoreProgress }>(`/api/restorations/${id}/stop`, undefined, { method: "POST" }),
  deleteRestoration: (id: number) => get<{ deleted: number }>(`/api/restorations/${id}`, undefined, { method: "DELETE" }),
};

// r: the rotation to draw (ADR 0014); it also keys the browser cache. Without it the server uses the stored one.
export const thumbUrl = (h: string, r?: number) => `/api/assets/${h}/thumb${r === undefined ? "" : `?r=${r}`}`;
export const previewUrl = (h: string, r?: number) => `/api/assets/${h}/preview${r === undefined ? "" : `?r=${r}`}`;
export const originalUrl = (h: string) => `/api/assets/${h}/original`;
export const frameUrl = (h: string, idx: number) => `/api/assets/${h}/frames/${idx}`;
// v: when the run was created. Run ids start again at 1 in every memento.db, so the id alone would let the
// browser show a picture cached from another database served on the same address.
export const restoredUrl = (j: { id: number; created: number }, download = false) =>
  `/api/restorations/${j.id}/image?v=${Math.round(j.created * 1000)}${download ? "&download=true" : ""}`;
// A face, upright as its photo is shown (the server reads the stored rotation; no browser cache).
export const faceUrl = (id: number) => `/api/faces/${id}/crop`;
// A face of a photo in one of its restored pictures, or (job null) in the full-size original turned r times.
export const runFaceUrl = (j: { id: number; created: number } | null, face: number, r = 0) =>
  j
    ? `/api/restorations/${j.id}/faces/${face}?v=${Math.round(j.created * 1000)}`
    : `/api/restorations/0/faces/${face}?r=${r}&v=1`;

// ---- People (ADR 0017), phase 1: the scan of every photo's faces and the tree of similar faces (read only)

export type Strength = "sure" | "probable" | "doubtful";

export interface PersonFace {
  id: number;
  hash: string;
  date: string | null;
  px: number | null;
  quality: number;
  rotation: number;
  node?: number | null; // in a group: the merge that took it in
}

export interface PeopleGroup {
  id: number; // numbered by size at each build: 1 is the largest
  root: number;
  size: number;
  photos: number;
  first: string | null;
  last: string | null;
  cohesion: number;
  weakest: number;
  strength: Strength;
  faces: PersonFace[]; // a few representative faces, best first
}

export interface PeopleNode {
  id: number;
  parent: number | null;
  a: number; // the pair of faces, one on each side, whose similarity made the merge
  b: number;
  sim: number;
  cohesion: number; // mean similarity between the faces of the two sides
  size: number;
  first: string | null;
  last: string | null;
  strength: Strength;
}

export interface PeopleGroupDetail extends Omit<PeopleGroup, "faces"> {
  nodes: PeopleNode[];
  faces: PersonFace[];
  representatives: number[];
}

export interface ScanProgress {
  done: number;
  total: number;
  faces: number;
  failed: number;
}

export interface PeopleStatus {
  scan: {
    available: boolean;
    reason: string | null;
    running: boolean;
    progress: ScanProgress | null;
    waiting: string | null;
    building: boolean;
    build_error: string | null;
    last: (Partial<ScanProgress> & { error?: string; stopped?: boolean; seconds?: number }) | null;
  };
  counts: { photos: number; scanned: number; failed: number; faces: number };
  tree: {
    built: number;
    faces: number;
    groups: number;
    grouped: number;
    new_faces: number;
    left_out: Record<string, number>; // faces too poor to compare, by reason
    gate: PeopleGate; // the thresholds of the faces compared
    core?: number; // good faces the groups grow from
    attached?: number; // other faces that joined a group as leaves
    link: number;
    cohesion: number;
    seconds: number;
  } | null;
  groups: number;
  sizes: Record<string, number>;
  strength: Partial<Record<Strength, number>>;
  largest: number;
  last_scan: { start: string | null; end: string | null; everything: boolean } | null;
}

export interface PeopleGate {
  min_score: number;
  min_px: number;
  min_sharpness: number;
  max_roll: number;
  max_yaw: number;
  max_lookalikes: number;
  core_score: number;
  core_quality: number;
  attach: number;
  min_person: number;
  max_covered: number;
  min_detail: number;
  core_detail: number;
}

export interface LeftOutFace extends PersonFace {
  value: number; // what left it out: its score, width, sharpness, yaw, roll, look-alikes or chance of a person
  kind?: string | null; // what CLIP sees in it (statue, painting, toy, animal, object), if it looked
}

export interface LeftOut {
  reason: string;
  measure: string;
  threshold: number | null;
  total: number;
  items: LeftOutFace[];
}

export interface PathStep extends PersonFace {
  sim: number | null; // with the next step
  strength: Strength | null;
}

const post = <T>(path: string, body: object) =>
  get<T>(path, undefined, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const peopleApi = {
  status: () => get<PeopleStatus>("/api/people"),
  scan: (start: string, end: string, everything: boolean, retry: boolean) =>
    post<PeopleStatus>("/api/people/scan", { start: start || null, end: end || null, everything, retry }),
  stop: () => post<PeopleStatus>("/api/people/scan/stop", {}),
  rebuild: (gate?: Partial<PeopleGate>) => post<PeopleStatus>("/api/people/tree", gate ? { gate } : {}),
  leftOut: (reason: string, offset: number, limit: number, worst: boolean) =>
    get<LeftOut>(
      "/api/people/left-out",
      new URLSearchParams({ reason, offset: String(offset), limit: String(limit), worst: String(worst) }),
    ),
  groups: (offset: number, limit: number, minSize: number) =>
    get<{ total: number; smaller: number; items: PeopleGroup[] }>(
      "/api/people/groups",
      new URLSearchParams({ offset: String(offset), limit: String(limit), min_size: String(minSize) }),
    ),
  group: (id: number) => get<PeopleGroupDetail>(`/api/people/groups/${id}`),
  ungrouped: (offset: number, limit: number) =>
    get<{ total: number; items: PersonFace[] }>(
      "/api/people/ungrouped",
      new URLSearchParams({ offset: String(offset), limit: String(limit) }),
    ),
  path: (face: number, to?: number) =>
    get<{ group: number | null; steps: PathStep[] }>(
      `/api/faces/${face}/path`,
      new URLSearchParams(to === undefined ? {} : { to: String(to) }),
    ),
};

// A small crop of a face kept when it was found; r (its photo's rotation) keys the browser cache.
export const faceThumbUrl = (f: { id: number; rotation: number }) => `/api/faces/${f.id}/thumb?r=${f.rotation}`;
