// Every photo's restoration runs in one place (ADR 0013): what is running and what waits in the queue, in the
// order memento will run them, and the latest finished runs. A photo opens in the viewer to compare its results.

import { useEffect, useState } from "react";
import { api, QueuedJob, RestoreModel, RestoreOverview, thumbUrl } from "./api";
import { dateLabel, timestamp } from "./format";
import { jobLabel, progressLabel, restoreStatus } from "./Restore";
import { WorkerPanel } from "./WorkerPanel";

interface Props {
  overview: RestoreOverview | null;
  onOpen: (h: string) => void;
  onChanged: () => void; // a run was stopped or cancelled: read the list again
}

export function RestoreQueue({ overview, onOpen, onChanged }: Props) {
  const [models, setModels] = useState<RestoreModel[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    restoreStatus().then(
      (s) => setModels(s.models ?? []),
      () => undefined,
    );
  }, []);

  const act = (p: Promise<unknown>) => {
    setError("");
    p.then(onChanged, (e) => setError(String(e)));
  };

  const row = (j: QueuedJob, place: number | null) => (
    <li key={j.id} className="qrow">
      <button className="qthumb" title="Open in the viewer" onClick={() => onOpen(j.hash)}>
        <img src={thumbUrl(j.hash, j.rotation)} alt="" loading="lazy" />
      </button>
      <div className="qbody">
        <div className="job-head">
          <span>
            {jobLabel(j, models)}
            <span className="muted"> · {j.name ?? j.hash.slice(0, 12)}</span>
          </span>
          <span className={"state " + j.status}>{place ? `${j.status} · #${place}` : j.status}</span>
        </div>
        <div className="muted small">
          {j.status === "running" && progressLabel(j.progress)}
          {j.status === "queued" && (j.note ?? `asked ${timestamp(j.created)}`)}
          {j.status === "done" &&
            `${j.width} × ${j.height}${j.seconds != null ? ` · ${Math.round(j.seconds)} s` : ""} · ${timestamp(j.finished)}`}
          {j.status === "failed" && (j.error ?? "failed")}
          {j.status === "stopped" && `stopped ${timestamp(j.finished)}`}
          {j.date ? ` · photo from ${dateLabel(j.date.slice(0, 10), null)}` : ""}
        </div>
        <div className="job-actions">
          <button className="link" onClick={() => onOpen(j.hash)}>
            Open photo
          </button>
          {j.status === "running" && !j.progress?.stopping && (
            <button className="link" onClick={() => act(api.stopRestoration(j.id))}>
              Stop
            </button>
          )}
          {j.status === "queued" && (
            <button className="link" onClick={() => act(api.deleteRestoration(j.id))}>
              Cancel
            </button>
          )}
        </div>
      </div>
    </li>
  );

  return (
    <div className="dups queue">
      <header className="dups-head">
        <div>
          <h2>Restorations</h2>
          <p className="muted">
            The runs of every photo. memento runs one at a time, in the order they were asked for; the list updates
            on its own while something is pending.
          </p>
        </div>
      </header>
      <WorkerPanel />
      {error && <p className="flag">{error}</p>}
      {!overview ? (
        <p className="muted">Loading…</p>
      ) : (
        <>
          <h3>Pending ({overview.active.length})</h3>
          {overview.active.length ? (
            <ul className="jobs qlist">
              {overview.active.map((j, i) => row(j, j.status === "queued" ? i + (overview.active[0].status === "running" ? 0 : 1) : null))}
            </ul>
          ) : (
            <p className="muted">Nothing is running or waiting.</p>
          )}
          <h3>Finished lately</h3>
          {overview.recent.length ? (
            <ul className="jobs qlist">{overview.recent.map((j) => row(j, null))}</ul>
          ) : (
            <p className="muted">No finished runs yet.</p>
          )}
        </>
      )}
    </div>
  );
}
