// Sidebar section for automatic rotation from faces (ADR 0021): its two queues, the button that starts a run in
// the background, its progress, and undo for the latest run.

import { useEffect, useState } from "react";
import { api, AutoRotateStatus, Queue, Summary } from "./api";
import { count, ROTATION_LABELS } from "./format";

interface Props {
  summary: Summary;
  only: string;
  onQueue: (q: Queue) => void;
  onChanged: () => void; // rotations changed: counts and thumbnails are read again
}

export function AutoRotate({ summary, only, onQueue, onChanged }: Props) {
  const [st, setSt] = useState<AutoRotateStatus | null>(null);
  const [stamp, setStamp] = useState(0);
  const [allCameras, setAllCameras] = useState(false);
  const [suggestOnly, setSuggestOnly] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let live = true;
    api.autorotateStatus().then(
      (s) => live && setSt(s),
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, [stamp]);
  // While a run goes on: read its progress every second, and the counts once it ends.
  const running = !!st?.running;
  useEffect(() => {
    if (!running) return;
    const t = window.setTimeout(() => setStamp((n) => n + 1), 1000);
    return () => window.clearTimeout(t);
  }, [st, running]);
  const [wasRunning, setWasRunning] = useState(false);
  useEffect(() => {
    if (wasRunning && !running) onChanged();
    setWasRunning(running);
  }, [running, wasRunning, onChanged]);

  const start = (again: boolean) => {
    setError("");
    api.autorotateStart({ all_cameras: allCameras, suggest_only: suggestOnly, again }).then(setSt, (e) =>
      setError(String(e)),
    );
  };
  const undoRun = (id: number) => {
    api.autorotateUndoRun(id).then(
      () => {
        setStamp((n) => n + 1);
        onChanged();
      },
      (e) => setError(String(e)),
    );
  };

  const last = st?.runs?.[0];
  return (
    <section>
      <h3>Rotation</h3>
      {(summary.autorotate?.looked ?? 0) > 0 && (
        <ul className="inbox">
          {(Object.keys(ROTATION_LABELS) as Queue[]).map((q) => (
            <li key={q}>
              <button className={only === q ? "on" : ""} title={ROTATION_LABELS[q][1]} onClick={() => onQueue(q)}>
                <span>{ROTATION_LABELS[q][0]}</span>
                <span className="n">{count(summary.inbox[q] ?? 0)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {st && !st.available ? (
        <p className="muted small">Turning photos by their faces needs the face detector: {st.reason}</p>
      ) : running ? (
        <p className="muted small">
          Looking for faces… {st?.progress ? `${count(st.progress.done)} of ${count(st.progress.total)}` : ""}
        </p>
      ) : (
        <div className="autorotate">
          <button
            onClick={() => start(false)}
            title="Looks for upright faces in every photo turned each way. Photos you turned yourself are left alone; each turn can be undone."
          >
            Turn sideways photos by their faces
          </button>
          <details>
            <summary className="muted small">Options</summary>
            <label className="small">
              <input type="checkbox" checked={allCameras} onChange={(e) => setAllCameras(e.target.checked)} /> Also
              cameras with an orientation sensor
            </label>
            <label className="small">
              <input type="checkbox" checked={suggestOnly} onChange={(e) => setSuggestOnly(e.target.checked)} /> Only
              suggest: turn nothing
            </label>
            {(summary.autorotate?.looked ?? 0) > 0 && (
              <button className="link small" onClick={() => start(true)}>
                Look again at the photos with nothing decided
              </button>
            )}
          </details>
        </div>
      )}
      {st?.last?.error && <p className="flag small">The last run stopped: {st.last.error}</p>}
      {last && !running && (
        <p className="muted small">
          Last run: looked at {count(last.looked)}, turned {count(last.turned)}, to check {count(last.to_check)}.
          {last.undone ? (
            " Undone."
          ) : last.still_turned > 0 ? (
            <>
              {" "}
              <button className="link small" onClick={() => undoRun(last.id)}>
                Undo its {count(last.still_turned)} turns
              </button>
            </>
          ) : null}
        </p>
      )}
      {error && <p className="flag small">{error}</p>}
    </section>
  );
}
