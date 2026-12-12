// The viewer: a large preview (or the video), every copy with its path and source machine, the normalized
// metadata from archivero and, when ExifTool is installed, the raw tags. Photos can be restored with local
// models and each result compared with the original (Restore.tsx).

import { ReactNode, useCallback, useEffect, useState } from "react";
import {
  api,
  AssetDetail,
  Face,
  Filters,
  Item,
  Moment,
  Picking,
  previewUrl,
  RawTags,
  RestoreJob,
  RestoreModel,
  QualityInfo,
} from "./api";
import { FaceOverlay, FacesPanel, RefPicker, useFaces } from "./Faces";
import { bytes, DATE_SOURCES, dateLabel, duration, PLACED_BY, QUALITY_QUEUE, QUALITY_REASONS, timestamp } from "./format";
import { Compare, jobLabel, RestorePanel, Side } from "./Restore";
import { VideoStage } from "./VideoStrip";

interface Props {
  hash: string;
  filters: Filters;
  onClose: () => void;
  onGo: (hash: string) => void;
  onCompare: (hash: string) => void;
  onSimilar?: (hash: string, t?: number) => void; // scene search: photos that look like this one (ADR 0024)
  sequence?: string[] | null; // search results: the arrows follow them instead of the timeline
  start?: number | null; // a video starts here (seconds): a search result's moment (ADR 0026)
  moments?: Moment[]; // a video's moments that match the search, marked on its strip
  onPatch: (hash: string, patch: Partial<Item>) => void; // the timeline shows a rotation or restoration at once
  onChanged?: () => void; // a quality mark changed the queues' counts
  picking: Picking | null; // choosing references for a face (kept while moving between photos)
  onPicking: (p: Picking | null) => void;
}

function storedBoxes() {
  try {
    return localStorage.getItem("memento.faceboxes") !== "0";
  } catch {
    return true;
  }
}

export function Viewer({
  hash,
  filters,
  onClose,
  onGo,
  onCompare,
  onSimilar,
  sequence,
  start,
  moments,
  onPatch,
  onChanged,
  picking,
  onPicking,
}: Props) {
  const [a, setA] = useState<AssetDetail | null>(null);
  const [error, setError] = useState("");
  const [showBoxes, setShowBoxes] = useState(storedBoxes);
  const [refStamp, setRefStamp] = useState(0);
  const [chosen, setChosen] = useState<number[]>([]);
  const [cmp, setCmp] = useState<{ job: RestoreJob; label: string; others: Side[] } | null>(null);
  useEffect(() => setCmp(null), [hash]);
  const count = useCallback((n: number) => onPatch(hash, { restored: n }), [hash, onPatch]);
  const at = sequence ? sequence.indexOf(hash) : -1;
  const prev = sequence ? (at > 0 ? sequence[at - 1] : null) : (a?.prev ?? null);
  const next = sequence ? (at >= 0 && at + 1 < sequence.length ? sequence[at + 1] : null) : (a?.next ?? null);
  useEffect(() => {
    let live = true;
    setError("");
    api.asset(hash, filters).then(
      (d) => live && setA(d),
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, [hash, filters]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && prev) onGo(prev);
      else if (e.key === "ArrowRight" && next) onGo(next);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [prev, next, onClose, onGo]);

  const m = a && a.media.hash === hash ? a.media : null;
  const isPhoto = m?.kind === "image" || m?.kind === "raw";
  const faces = useFaces(hash, m ? a?.rotation : undefined, isPhoto);
  const boxes = (on: boolean) => {
    setShowBoxes(on);
    try {
      localStorage.setItem("memento.faceboxes", on ? "1" : "0");
    } catch {
      /* not kept */
    }
  };
  const toggleFace = (f: Face) =>
    api.markFace(f.id, !f.important).then(
      (r) => faces.patch(f.id, { important: r.important }),
      (e) => setError(String(e)),
    );
  const addRef = (f: Face) => {
    if (!picking) return;
    api
      .faceSuggestions(picking.face, 3, false)
      .then((s) => {
        const ids = s.chosen.map((c) => c.id);
        return ids.includes(f.id) ? null : api.setRefs(picking.face, [...ids, f.id]);
      })
      .then(
        () => setRefStamp((n) => n + 1),
        (e) => setError(String(e)),
      );
  };
  // the picker's choice, also on the face's own entry (the Restore panel offers references from it)
  const patchFace = faces.patch;
  const chosenRefs = useCallback(
    (ids: number[]) => {
      setChosen(ids);
      if (picking) patchFace(picking.face, ids.length ? { refs: ids, important: true } : { refs: [] });
    },
    [picking, patchFace],
  );
  const facesShown = isPhoto && showBoxes && !cmp && faces.data && !faces.data.stale ? faces.data.faces : [];
  return (
    <div className="viewer" role="dialog" aria-modal="true" aria-label="Viewer">
      <div className="stage">
        {m?.kind === "video" ? (
          <VideoStage key={hash} hash={hash} length={typeof m.duration === "number" ? m.duration : null} start={start} moments={moments} onSimilar={onSimilar} />
        ) : cmp && cmp.job.hash === hash ? (
          <Compare
            hash={hash}
            job={cmp.job}
            label={cmp.label}
            others={cmp.others}
            faces={(faces.data?.faces ?? []).filter((f) => f.important || f.refs.length > 0)}
          />
        ) : (
          <div className="photo">
            <img key={hash} src={previewUrl(hash, m?.hash === hash ? a?.rotation : undefined)} alt="" />
            {facesShown.length > 0 && <FaceOverlay faces={facesShown} picking={picking} onToggle={toggleFace} />}
          </div>
        )}
        <button className="nav prev" disabled={!prev} onClick={() => prev && onGo(prev)} aria-label="Previous">
          ‹
        </button>
        <button className="nav next" disabled={!next} onClick={() => next && onGo(next)} aria-label="Next">
          ›
        </button>
        <button className="close" onClick={onClose} aria-label="Close">
          ✕
        </button>
      </div>
      <aside className="panel">
        {error && <p className="error">{error}</p>}
        {picking && <RefPicker
            picking={picking}
            hash={hash}
            stamp={refStamp}
            onGo={onGo}
            onDone={() => onPicking(null)}
            onChosen={chosenRefs}
          />}
        {a && m && (
          <Details
            a={a}
            facesPanel={
              isPhoto && (
                <FacesPanel
                  hash={hash}
                  faces={faces}
                  showBoxes={showBoxes}
                  onShowBoxes={boxes}
                  picking={picking}
                  onPick={onPicking}
                  onAddRef={addRef}
                  chosen={picking ? chosen : []}
                />
              )
            }
            onCompare={onCompare}
            onSimilar={onSimilar}
            onRotate={(turns) =>
              api.rotate(hash, turns).then(
                (r) => {
                  // the user's own turn wins over an automatic one (ADR 0021)
                  setA((d) =>
                    d && d.media.hash === hash
                      ? {
                          ...d,
                          rotation: r,
                          autorotate:
                            d.autorotate && (d.autorotate.state === "applied" || d.autorotate.state === "check")
                              ? { ...d.autorotate, state: "user" }
                              : d.autorotate,
                        }
                      : d,
                  );
                  onPatch(hash, { rotation: r });
                  if (a?.autorotate?.state === "applied" || a?.autorotate?.state === "check") onChanged?.();
                },
                (e) => setError(String(e)),
              )
            }
            onAuto={(action) =>
              api.autorotate(hash, action).then(
                (r) => {
                  setA((d) => (d && d.media.hash === hash ? { ...d, rotation: r.rotation, autorotate: r.autorotate } : d));
                  onPatch(hash, { rotation: r.rotation });
                  onChanged?.();
                },
                (e) => setError(String(e)),
              )
            }
            onMark={(value) =>
              api.markQuality(hash, value).then(
                (q) => {
                  setA((d) => (d && d.media.hash === hash ? { ...d, quality: q } : d));
                  onChanged?.();
                },
                (e) => setError(String(e)),
              )
            }
            onCount={count}
            refFaces={(faces.data?.faces ?? []).filter((f) => f.refs.length > 0).length}
            selected={cmp?.job ?? null}
            onSelect={(j: RestoreJob | null, models: RestoreModel[], jobs: RestoreJob[]) =>
              setCmp(
                j
                  ? {
                      job: j,
                      label: jobLabel(j, models),
                      others: jobs
                        .filter((o) => o.status === "done" && o.id !== j.id)
                        .map((o) => ({ id: o.id, created: o.created, label: jobLabel(o, models) })),
                    }
                  : null,
              )
            }
          />
        )}
      </aside>
    </div>
  );
}

interface DetailsProps {
  a: AssetDetail;
  facesPanel: ReactNode;
  onCompare: (hash: string) => void;
  onSimilar?: (hash: string) => void;
  onRotate: (turns: number) => void;
  onAuto: (action: "undo" | "accept") => void;
  onMark: (value: boolean | null) => void;
  onCount: (done: number) => void;
  refFaces: number;
  selected: RestoreJob | null;
  onSelect: (j: RestoreJob | null, models: RestoreModel[], jobs: RestoreJob[]) => void;
}

const TURNED = ["", "turned right", "upside down", "turned left"];

// What the quality rating says about this photo (ADR 0022), and the user's answer: does it need an improvement?
function QualityNote({ q, onMark }: { q: QualityInfo; onMark: (value: boolean | null) => void }) {
  if (!q.rated && q.mark === null)
    return <p className="muted small">This photo could not be rated{q.error ? `: ${q.error}` : ""}.</p>;
  return (
    <div className="vision">
      <div className={"weak" + (q.flagged ? " on" : "")}>
        <span title={QUALITY_QUEUE[1]}>
          {q.flagged ? "Needs improvement" : "Quality"}
          {q.score !== null && (
            <span className="muted small">
              {" "}
              · MUSIQ {Math.round(q.score)} (cut-off {Math.round(q.cutoff)})
            </span>
          )}
          {q.reasons.length > 0 && (
            <span className="muted small"> · {q.reasons.map((r) => QUALITY_REASONS[r] ?? r).join(", ")}</span>
          )}
        </span>
        <span className="marks" title="Your answer wins over the score; press it again to take it back">
          <button className={q.mark === true ? "on" : ""} onClick={() => onMark(q.mark === true ? null : true)}>
            Needs it
          </button>
          <button className={q.mark === false ? "on" : ""} onClick={() => onMark(q.mark === false ? null : false)}>
            It is fine
          </button>
        </span>
      </div>
      {q.suggest_deblur && (
        <p className="muted small">“Correct motion blur first” is ticked in Restore for this photo.</p>
      )}
    </div>
  );
}

function Details({
  a,
  facesPanel,
  onCompare,
  onSimilar,
  onRotate,
  onAuto,
  onMark,
  onCount,
  refFaces,
  selected,
  onSelect,
}: DetailsProps) {
  const m = a.media;
  const flags: string[] = [];
  if (m.nonpersonal) flags.push(`Not personal (${String(m.nonpersonal_why ?? "").replace(/,/g, ", ")})`);
  if (m.status !== "ok")
    flags.push(
      `Not fully read: ${m.status}${m.missing ? ` (missing ${m.missing})` : ""}${m.error ? `: ${m.error}` : ""}`,
    );
  if (a.suspicious) flags.push("Suspicious date in the content");

  const rows: [string, string][] = [];
  const add = (k: string, v: unknown) => {
    if (v !== null && v !== undefined && v !== "") rows.push([k, String(v)]);
  };
  add("Kind", m.kind);
  add("Format", m.format);
  add(
    "Size",
    m.width && m.height ? `${m.width} × ${m.height} px, ${bytes(m.size as number)}` : bytes(m.size as number),
  );
  if (m.duration) add("Duration", duration(m.duration as number));
  add("Codecs", [m.video_codec, m.audio_codec].filter(Boolean).join(" / "));
  add("Camera", a.camera);
  add("Serial", m.serial);
  add("Lens", m.lens);
  add("Software", m.software);
  if (m.date_taken)
    add(
      "Date in the file",
      `${m.date_taken}${m.date_offset ? ` ${m.date_offset}` : ""} (${DATE_SOURCES[m.date_source as string] ?? m.date_source})`,
    );
  if (a.has_gps)
    add(
      "GPS",
      `${(m.gps_lat as number).toFixed(5)}, ${(m.gps_lon as number).toFixed(5)}${m.gps_alt != null ? `, ${Math.round(m.gps_alt as number)} m` : ""}`,
    );
  add("Orientation", m.orientation && m.orientation !== 1 ? m.orientation : null);
  add("dHash", m.dhash);
  add("Content hash", m.hash);

  return (
    <>
      <h2 className="vdate">{dateLabel(a.date, a.date_source)}</h2>
      <p className="muted small">
        {a.date
          ? `Placed by ${PLACED_BY[a.date_source ?? ""] ?? DATE_SOURCES[a.date_source ?? ""] ?? a.date_source}`
          : "No date in the content, in any file name or in a usable modification date"}
      </p>
      {flags.map((f) => (
        <p key={f} className="flag">
          {f}
        </p>
      ))}
      {a.duplicates.group && (
        <p className="dupnote">
          {a.duplicates.best
            ? `Near duplicate: the version kept out of ${a.duplicates.versions}.`
            : `Near duplicate: another version of this picture is kept (${a.duplicates.versions} versions).`}{" "}
          <button className="link" onClick={() => onCompare(m.hash as string)}>
            Compare versions
          </button>
        </p>
      )}
      {!a.duplicates.group && a.duplicates.decision === "separate" && (
        <p className="dupnote">
          You took this photo out of its group of near duplicates.{" "}
          <button className="link" onClick={() => onCompare(m.hash as string)}>
            See it in Duplicates
          </button>
        </p>
      )}
      {onSimilar && (
        <p className="similar-link">
          <button className="link" onClick={() => onSimilar(m.hash as string)} title="Scene search (ADR 0024)">
            Find similar photos
          </button>
        </p>
      )}
      {(m.kind === "image" || m.kind === "raw") && (
        <div className="rotate">
          <span className="muted small">{a.rotation ? `Shown ${TURNED[a.rotation]}` : "Rotate"}</span>
          <button onClick={() => onRotate(a.rotation + 3)} title="Turn left (stored in memento; the file is not changed)">
            ↺
          </button>
          <button onClick={() => onRotate(a.rotation + 1)} title="Turn right (stored in memento; the file is not changed)">
            ↻
          </button>
          {a.rotation > 0 && a.autorotate?.state !== "applied" && (
            <button className="link" onClick={() => onRotate(0)}>
              Undo
            </button>
          )}
        </div>
      )}
      {a.autorotate?.state === "applied" && (
        <p className="dupnote">
          Shown {TURNED[a.autorotate.turns]} automatically, from its faces.{" "}
          <button className="link" onClick={() => onAuto("undo")}>
            Undo
          </button>
        </p>
      )}
      {a.autorotate?.state === "check" && (
        <p className="dupnote">
          {a.autorotate.clear
            ? `Its faces show it should be ${TURNED[a.autorotate.turns]}.`
            : a.autorotate.turns
              ? `Its faces suggest showing it ${TURNED[a.autorotate.turns]}, but they disagree.`
              : "Its faces disagree on which way is up; it may be right as it is."}{" "}
          {a.autorotate.turns > 0 && (
            <button className="link" onClick={() => onAuto("accept")}>
              Turn it
            </button>
          )}{" "}
          <button className="link" onClick={() => onAuto("undo")}>
            {a.autorotate.turns ? "Leave it as it is" : "It is right"}
          </button>
        </p>
      )}
      {a.quality && <QualityNote q={a.quality} onMark={onMark} />}
      {facesPanel}
      {(m.kind === "image" || m.kind === "raw") && (
        <RestorePanel
          suggestDeblur={!!a.quality?.suggest_deblur}
          hash={m.hash as string}
          width={((a.rotation % 2 ? m.height : m.width) as number) ?? null}
          height={((a.rotation % 2 ? m.width : m.height) as number) ?? null}
          selected={selected}
          onSelect={onSelect}
          onCount={onCount}
          refFaces={refFaces}
        />
      )}
      <h3>{a.instances.length === 1 ? "1 copy" : `${a.instances.length} copies`}</h3>
      <ul className="instances">
        {a.instances.map((i) => (
          <li key={i.path} className={i.online ? "" : "offline"}>
            <code className="path">{i.path}</code>
            <div className="small muted">
              {i.origin === "member" ? "inside an archive · " : ""}
              {bytes(i.size)}
              {i.mtime ? ` · modified ${timestamp(i.mtime)}` : ""}
              {i.filename_date ? ` · name says ${i.filename_date.slice(0, 10)}` : ""}
              {i.online ? "" : " · not reachable now"}
            </div>
            {i.source && (
              <div className="small source" title={i.source.root}>
                {i.source.label}
              </div>
            )}
          </li>
        ))}
      </ul>
      <h3>Metadata</h3>
      <dl className="meta">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <RawTagsPanel hash={m.hash as string} />
    </>
  );
}

function RawTagsPanel({ hash }: { hash: string }) {
  const [open, setOpen] = useState(false);
  const [tags, setTags] = useState<RawTags | null>(null);
  useEffect(() => {
    setTags(null);
  }, [hash]);
  useEffect(() => {
    if (!open || tags) return;
    let live = true;
    api.tags(hash).then(
      (t) => live && setTags(t),
      (e) => live && setTags({ available: false, reason: String(e) }),
    );
    return () => {
      live = false;
    };
  }, [open, tags, hash]);

  return (
    <details className="rawtags" open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>Raw tags (ExifTool)</summary>
      {!tags && open && <p className="muted small">Reading…</p>}
      {tags && !tags.available && <p className="muted small">{tags.reason}</p>}
      {tags?.groups &&
        Object.entries(tags.groups).map(([g, kv]) => (
          <div key={g}>
            <h4>{g}</h4>
            <dl className="meta tags">
              {Object.entries(kv).map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
    </details>
  );
}
