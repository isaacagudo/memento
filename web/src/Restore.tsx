// Restoration in the viewer (ADR 0013): run a model on this photo, list the runs, and compare a result with the
// original. Results are new pictures kept by memento; the original is never changed.

import { useEffect, useRef, useState } from "react";
import {
  api,
  Face,
  previewUrl,
  RestoreJob,
  RestoreModel,
  RestoreProgress,
  RestoreStatus,
  restoredUrl,
  runFaceUrl,
} from "./api";

// Asked once per page while restoration is available; asked again on each photo while it is not (worker down).
let statusCache: Promise<RestoreStatus> | null = null;
export function restoreStatus() {
  if (!statusCache)
    statusCache = api.restoreStatus().then(
      (s) => {
        if (!s.available) statusCache = null;
        return s;
      },
      (e) => {
        statusCache = null;
        throw e;
      },
    );
  return statusCache;
}

export function progressLabel(p: RestoreProgress | null | undefined): string {
  if (!p) return "";
  if (p.stopping) {
    return p.stage === "loading model" || p.stage === "loading face model" || p.stage === "loading deblur model"
      ? "Stopping when the model is ready (CoreML compiles it the first time); to stop now, restart the worker"
      : `Stopping…${p.note ? ` ${p.note}` : ""}`;
  }
  const parts = [p.stage];
  if (p.total) parts.push(`${p.done}/${p.total}${p.percent != null ? ` (${p.percent}%)` : ""}`);
  if (p.elapsed != null) parts.push(`${Math.round(p.elapsed)} s`);
  if (p.eta != null) parts.push(`about ${p.eta} s left`);
  return parts.join(" · ");
}

export function jobLabel(j: RestoreJob, models: RestoreModel[]): string {
  const m = models.find((x) => x.id === j.model);
  const passes = j.deblur_passes && j.deblur_passes > 1 ? `, ${j.deblur_passes} passes` : "";
  const d = j.deblur ? `${models.find((x) => x.id === j.deblur)?.label ?? j.deblur}${passes}` : "";
  const parts = [m ? m.label : j.model ? j.model : j.faces ? "Faces only" : ""];
  if (j.model) parts[0] += ` x${j.scale}`;
  if (j.faces && j.model) parts.push(j.references ? "faces with references" : "faces");
  else if (j.references) parts[0] = "Faces with references";
  if (d) {
    if (parts[0] === "") return `Motion blur removed (${d})`;
    if (!j.model) parts[0] = parts[0].toLowerCase();
    parts.unshift(`Motion fix (${d})`);
  }
  return parts.join(" + ");
}

interface PanelProps {
  hash: string;
  width: number | null; // as shown, after the user's rotation
  height: number | null;
  selected: RestoreJob | null;
  onSelect: (j: RestoreJob | null, models: RestoreModel[], jobs: RestoreJob[]) => void;
  onCount: (done: number) => void; // finished runs, for the mark on the timeline
  refFaces: number; // faces of this photo with references chosen (ADR 0016)
  suggestDeblur?: boolean; // the quality rating suggests blur: motion deblur ticked by default (ADR 0022)
}

export function RestorePanel({ hash, width, height, selected, onSelect, onCount, refFaces, suggestDeblur = false }: PanelProps) {
  const [status, setStatus] = useState<RestoreStatus | null>(null);
  const [jobs, setJobs] = useState<RestoreJob[]>([]);
  const [error, setError] = useState("");
  const [model, setModel] = useState("general-x4v3");
  const [scale, setScale] = useState(2);
  const [faces, setFaces] = useState(false);
  const [useRefs, setUseRefs] = useState(true);
  // off by default: on sharp photos it can add halos (ADR 0018); on for photos whose low score points to blur (ADR 0022)
  const [deblurOn, setDeblurOn] = useState(suggestDeblur);
  const [deblur, setDeblur] = useState("nafnet-reds");
  const [passes, setPasses] = useState(1); // a second pass can sharpen more; judge it on the photo
  const [provider, setProvider] = useState(""); // "": the worker's default; else cpu or coreml for this run (ADR 0023)
  const [busy, setBusy] = useState(false);
  const loaded = useRef(""); // the photo whose runs are in 'jobs'

  useEffect(() => {
    restoreStatus().then(setStatus, (e) => setError(String(e)));
  }, []);

  useEffect(() => setDeblurOn(suggestDeblur), [hash, suggestDeblur]);

  useEffect(() => {
    let live = true;
    let timer = 0;
    setJobs([]);
    const load = () =>
      api.restorations(hash).then(
        (items) => {
          if (!live) return;
          loaded.current = hash;
          setJobs(items);
          if (items.some((j) => j.status === "queued" || j.status === "running")) timer = window.setTimeout(load, 2000);
        },
        (e) => live && setError(String(e)),
      );
    load();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [hash, busy]);

  const done = jobs.filter((j) => j.status === "done").length;
  const finished = useRef(-1);
  useEffect(() => {
    // a run that finishes changes the time estimates: ask again (not on the first load)
    if (loaded.current === hash && finished.current >= 0 && done > finished.current) {
      statusCache = null;
      restoreStatus().then(setStatus, () => undefined);
    }
    if (loaded.current === hash) finished.current = done;
  }, [hash, done]);
  useEffect(() => {
    finished.current = -1;
  }, [hash]);
  useEffect(() => {
    if (loaded.current === hash) onCount(done);
  }, [hash, done, onCount]);

  const models = status?.models ?? [];
  const sr = models.filter((m) => m.kind === "sr" && m.available);
  const deblurModels = models.filter((m) => m.kind === "deblur");
  const deblurReady = deblurModels.filter((m) => m.available);
  const useDeblur = deblurOn && deblurReady.some((m) => m.id === deblur);
  const faceModel = models.find((m) => m.kind === "face");
  const refModel = models.find((m) => m.kind === "face-refs");
  const withRefs = faces && useRefs && refFaces > 0 && !!refModel?.available;
  const mp = width && height ? (width * height) / 1e6 : 0;
  const tooLarge =
    !!status &&
    ((model !== "" && mp > status.max_megapixels) ||
      (useDeblur && mp > (status.max_deblur_megapixels ?? status.max_megapixels)));
  const maxScale = model === "" ? 1 : (models.find((m) => m.id === model)?.scale ?? 4);
  const allSpeeds = status?.seconds_per_megapixel ?? {};
  // runs that asked for a provider are timed apart from the others (ADR 0023)
  const speed = (id: string): number | undefined => {
    if (!provider) return allSpeeds[id];
    return allSpeeds[`${id}@${provider}`] ?? (provider === status?.provider ? allSpeeds[id] : undefined);
  };
  const providers = status?.providers ?? [];
  const deblurSpeed = speed(deblur);
  const steps = [model ? speed(model) : 0, useDeblur && deblurSpeed != null ? deblurSpeed * passes : useDeblur ? undefined : 0];
  const estimate = mp && steps.every((x) => x != null) && steps.some((x) => x) ? steps.reduce((a, b) => a + b, 0) * mp : null;

  useEffect(() => {
    if (model === "") {
      setScale(1);
      if (!useDeblur) setFaces(true);
    } else if (scale > maxScale) setScale(maxScale);
  }, [model, maxScale, scale, useDeblur]);

  useEffect(() => {
    if (deblurReady.length && !deblurReady.some((m) => m.id === deblur)) setDeblur(deblurReady[0].id);
  }, [deblurReady, deblur]);

  const run = () => {
    setBusy(true);
    setError("");
    api
      .restore(hash, model || null, scale, faces, withRefs, useDeblur ? deblur : null, useDeblur ? passes : 1, provider || null)
      .then(
        () => undefined,
        (e) => setError(String(e)),
      )
      .finally(() => setBusy(false));
  };

  const stop = (j: RestoreJob) => {
    api.stopRestoration(j.id).then(
      (r) => setJobs((js) => js.map((x) => (x.id === j.id ? { ...x, progress: r.progress } : x))),
      (e) => setError(String(e)),
    );
  };

  const remove = (j: RestoreJob) => {
    if (selected?.id === j.id) onSelect(null, models, jobs);
    api.deleteRestoration(j.id).then(
      () => setJobs((js) => js.filter((x) => x.id !== j.id)),
      (e) => setError(String(e)),
    );
  };

  return (
    <details className="restore" open={jobs.length > 0 || suggestDeblur || undefined}>
      <summary>Restore{jobs.length ? ` (${jobs.length})` : ""}</summary>
      {!status && !error && <p className="muted small">Checking…</p>}
      {status && !status.available && <p className="muted small">Restoration is off: {status.reason}</p>}
      {status?.available && (
        <>
          <p className="muted small">
            Runs on {status.where}
            {status.provider ? ` (${status.provider})` : ""}. The result is a new picture; the original is not changed.
            {status.restarting ? ` The worker is restarting (${status.restarting}); runs wait for it.` : ""}
          </p>
          <div className="restore-form">
            {deblurModels.length > 0 && (
              <label className="check" title="Run before enlarging, at the original size">
                <input
                  type="checkbox"
                  checked={useDeblur}
                  disabled={deblurReady.length === 0}
                  onChange={(e) => setDeblurOn(e.target.checked)}
                />
                Correct motion blur first
                {deblurReady.length > 1 ? (
                  <select value={deblur} onChange={(e) => setDeblur(e.target.value)} disabled={!useDeblur}>
                    {deblurReady.map((m) => (
                      <option key={m.id} value={m.id} title={m.licence}>
                        {m.label}: {m.note}
                        {firstDownload(m)}
                      </option>
                    ))}
                  </select>
                ) : deblurReady.length === 1 ? (
                  <span className="muted"> ({deblurReady[0].label})</span>
                ) : (
                  <span className="muted"> · needs a motion-deblur model on the worker: memento models get nafnet-reds</span>
                )}
              </label>
            )}
            {useDeblur && (
              <label className="sub" title="Each pass runs on the result of the previous one: sharper, but it can overdo it">
                Passes
                <select value={passes} onChange={(e) => setPasses(Number(e.target.value))}>
                  {Array.from({ length: status.max_deblur_passes ?? 3 }, (_, i) => i + 1).map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <label>
              Model
              <select value={model} onChange={(e) => setModel(e.target.value)}>
                {sr.map((m) => (
                  <option key={m.id} value={m.id} title={m.licence}>
                    {m.label}: {m.note}
                    {firstDownload(m)}
                  </option>
                ))}
                {(faceModel?.available || useDeblur) && (
                  <option value="">{useDeblur ? "No enlarging" : "No enlarging (faces only)"}</option>
                )}
              </select>
            </label>
            <label>
              Size
              <select value={scale} onChange={(e) => setScale(Number(e.target.value))} disabled={model === ""}>
                {[1, 2, 4]
                  .filter((s) => s <= maxScale)
                  .map((s) => (
                    <option key={s} value={s}>
                      {s === 1 ? "Same size" : `x${s}`}
                      {width && height ? ` (${width * s} × ${height * s})` : ""}
                    </option>
                  ))}
              </select>
            </label>
            {faceModel && (
              <label className="check" title={`${faceModel.label}: ${faceModel.licence}`}>
                <input
                  type="checkbox"
                  checked={faces}
                  disabled={!faceModel.available || (model === "" && !useDeblur)}
                  onChange={(e) => setFaces(e.target.checked)}
                />
                Restore faces ({faceModel.note})
              </label>
            )}
            {faceModel && faces && refFaces > 0 && (
              <label className="check sub" title={refModel ? `${refModel.label}: ${refModel.licence}` : ""}>
                <input
                  type="checkbox"
                  checked={withRefs}
                  disabled={!refModel?.available}
                  onChange={(e) => setUseRefs(e.target.checked)}
                />
                With the references you chose for {refFaces === 1 ? "1 face" : `${refFaces} faces`} (DMDNet; the
                other faces, CodeFormer)
                {!refModel?.available && (
                  <span className="muted"> · needs the DMDNet model on the worker: memento models get dmdnet</span>
                )}
              </label>
            )}
            {providers.length > 1 && (
              <label title="Where the models run for this photo: CoreML is faster on a Mac, the CPU is the safe choice when CoreML gives odd results">
                Run on
                <select value={provider} onChange={(e) => setProvider(e.target.value)}>
                  <option value="">Worker default ({providerLabel(status.provider ?? "cpu")})</option>
                  {providers.map((p) => (
                    <option key={p} value={p}>
                      {providerLabel(p)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <button
              className="run"
              onClick={run}
              disabled={busy || tooLarge || (model === "" && !faces && !useDeblur) || (sr.length === 0 && !faceModel?.available && !useDeblur)}
            >
              Run
            </button>
            {estimate != null && !tooLarge && (
              <p className="muted small">
                {useDeblur && model ? "Deblurring and enlarging" : useDeblur ? "Deblurring" : "Enlarging"} this photo: about{" "}
                {estimate < 90 ? `${Math.max(1, Math.round(estimate))} s` : `${Math.round(estimate / 60)} min`}, from your
                earlier runs{faces ? ", plus the faces" : ""}.
              </p>
            )}
            {tooLarge && (
              <p className="muted small">
                {model !== "" && mp > status.max_megapixels
                  ? `${mp.toFixed(1)} MP is above ${status.max_megapixels} MP: large photos do not need enlarging.`
                  : `${mp.toFixed(1)} MP is above ${status.max_deblur_megapixels} MP for motion deblur.`}
              </p>
            )}
          </div>
        </>
      )}
      {error && <p className="error small">{error}</p>}
      {jobs.length > 0 && (
        <ul className="jobs">
          {jobs.map((j) => (
            <li key={j.id} className={selected?.id === j.id ? "on" : ""}>
              <div className="job-head">
                <strong>{jobLabel(j, models)}</strong>
                <span className={`state ${j.status}`}>{j.status}</span>
              </div>
              <div className="small muted">
                {j.status === "done" &&
                  `${j.width} × ${j.height}${j.seconds != null ? ` · ${j.seconds.toFixed(1)} s` : ""}${
                    j.faces ? ` · ${j.n_faces ?? 0} face${j.n_faces === 1 ? "" : "s"}` : ""
                  }${j.refs ? `, ${Object.keys(j.refs).length} with references` : ""}${
                    j.runner ? ` · ${j.runner}` : ""
                  }`}
                {j.status === "failed" && j.error}
                {j.status === "running" && progressLabel(j.progress)}
                {j.status === "stopped" && "Stopped before the end"}
                {j.status === "queued" && j.note}
              </div>
              <div className="job-actions">
                {j.status === "done" && (
                  <>
                    <button className="link" onClick={() => onSelect(selected?.id === j.id ? null : j, models, jobs)}>
                      {selected?.id === j.id ? "Hide comparison" : "Compare"}
                    </button>
                    <a className="link" href={restoredUrl(j, true)}>
                      Download
                    </a>
                  </>
                )}
                {j.status === "running" && !j.progress?.stopping && (
                  <button className="link" onClick={() => stop(j)}>
                    Stop
                  </button>
                )}
                {j.status !== "running" && (
                  <button className="link" onClick={() => remove(j)}>
                    {j.status === "queued" ? "Cancel" : "Delete"}
                  </button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}

const providerLabel = (p: string) => ({ cpu: "CPU", coreml: "CoreML", cuda: "CUDA" })[p] ?? p;

// A model the worker does not have yet: it downloads it the first time a run needs it (ADR 0023).
const firstDownload = (m: RestoreModel) =>
  m.present === false && m.size ? ` (downloads ${Math.round(m.size / 1e6)} MB the first time)` : "";

// What the run compared did with a face: the references it used then, not those chosen now.
const usedRefs = (n: number) => (n ? `with ${n} reference${n === 1 ? "" : "s"}` : "without references");

export interface Side {
  id: number; // 0: the original
  created: number;
  label: string;
}

interface CompareProps {
  hash: string;
  job: RestoreJob;
  label: string;
  others: Side[];
  faces: Face[]; // the photo's important faces, compared one by one
}

// The left side (the original, or another result) over the chosen result, which sets the size of the box;
// drag across to move the dividing line. Below, the important faces side by side.
export function Compare({ hash, job, label, others, faces }: CompareProps) {
  const [at, setAt] = useState(50);
  const [left, setLeft] = useState(0);
  const [showFaces, setShowFaces] = useState(true);
  const other = others.find((o) => o.id === left);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => setLeft(0), [job.id]);
  const skip = (t: EventTarget) => !!(t as HTMLElement).closest("select, input, .face-strip, .faces-toggle");
  const move = (clientX: number) => {
    const r = box.current?.getBoundingClientRect();
    if (r && r.width) setAt(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  };
  return (
    <div
      className="compare"
      ref={box}
      onPointerDown={(e) => {
        if (skip(e.target)) return;
        (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => e.buttons && !skip(e.target) && move(e.clientX)}
    >
      <img src={restoredUrl(job)} alt="Restored" draggable={false} />
      <img
        src={other ? restoredUrl(other) : previewUrl(hash, job.rotation)}
        alt="Left side"
        draggable={false}
        className="before"
        style={{ clipPath: `inset(0 ${100 - at}% 0 0)` }}
      />
      <div className="divider" style={{ left: `${at}%` }} />
      {others.length ? (
        <select className="tag left" value={left} onChange={(e) => setLeft(Number(e.target.value))} aria-label="Left side">
          <option value={0}>Original</option>
          {others.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      ) : (
        <span className="tag left">Original</span>
      )}
      <span className="tag right">{label}</span>
      <input
        className="slider"
        type="range"
        min={0}
        max={100}
        step={0.5}
        value={at}
        onChange={(e) => setAt(Number(e.target.value))}
        aria-label="Divide the two sides"
      />
      {faces.length > 0 && (
        <button className="faces-toggle" onClick={() => setShowFaces((v) => !v)}>
          {showFaces ? "Hide faces" : `Faces (${faces.length})`}
        </button>
      )}
      {showFaces && faces.length > 0 && (
        <div className="face-strip" aria-label="Faces side by side">
          {faces.map((f) => (
            <figure key={f.id}>
              <div className="pair">
                <img src={other ? runFaceUrl(other, f.id) : runFaceUrl(null, f.id, job.rotation)} alt="Left side" />
                <img src={runFaceUrl(job, f.id)} alt={label} />
              </div>
              <figcaption>{usedRefs(job.refs?.[String(f.id)]?.length ?? 0)}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}
