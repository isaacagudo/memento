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
  cameras: { name: string | null; count: number }[];
  sources: Source[];
  no_source: number;
  inventory: string;
  root: string | null;
  version: string;
  exiftool: string | null;
}

export type Queue = "no_date" | "filename_date" | "suspicious_date" | "no_location" | "unreadable";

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
  instances: Instance[];
  prev: string | null;
  next: string | null;
}

export interface RawTags {
  available: boolean;
  reason?: string;
  path?: string;
  groups?: Record<string, Record<string, unknown>>;
}

export interface RestoreModel {
  id: string;
  kind: "sr" | "face";
  label: string;
  licence: string;
  scale: number;
  note: string;
  available: boolean;
}

export interface RestoreStatus {
  available: boolean;
  reason?: string;
  where?: string;
  provider?: string;
  models: RestoreModel[];
  max_megapixels: number;
}

export interface RestoreJob {
  id: number;
  hash: string;
  model: string | null;
  scale: number;
  faces: boolean;
  status: "queued" | "running" | "done" | "failed";
  error: string | null;
  created: number;
  finished: number | null;
  seconds: number | null;
  n_faces: number | null;
  width: number | null;
  height: number | null;
  runner: string | null;
}

export interface Filters {
  kind: string;
  camera: string; // "" = any, "-" = no camera
  source: string; // "" = any, "0" = unknown source
  only: Queue | "";
  nonpersonal: boolean;
}

export const NO_FILTERS: Filters = { kind: "", camera: "", source: "", only: "", nonpersonal: false };

export function filterParams(f: Filters): URLSearchParams {
  const p = new URLSearchParams();
  if (f.kind) p.set("kind", f.kind);
  if (f.camera) p.set("camera", f.camera);
  if (f.source) p.set("source", f.source);
  if (f.only) p.set("only", f.only);
  if (f.nonpersonal) p.set("nonpersonal", "true");
  return p;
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
  restoreStatus: () => get<RestoreStatus>("/api/restore"),
  restorations: (h: string) => get<{ items: RestoreJob[] }>(`/api/assets/${h}/restorations`).then((r) => r.items),
  restore: (h: string, model: string | null, scale: number, faces: boolean) =>
    get<RestoreJob>(`/api/assets/${h}/restorations`, undefined, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, scale, faces }),
    }),
  deleteRestoration: (id: number) => get<{ deleted: number }>(`/api/restorations/${id}`, undefined, { method: "DELETE" }),
};

export const thumbUrl = (h: string) => `/api/assets/${h}/thumb`;
export const previewUrl = (h: string) => `/api/assets/${h}/preview`;
export const originalUrl = (h: string) => `/api/assets/${h}/original`;
export const restoredUrl = (id: number, download = false) =>
  `/api/restorations/${id}/image${download ? "?download=true" : ""}`;
