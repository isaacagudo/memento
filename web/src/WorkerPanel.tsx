// The model worker's updates and live settings (ADR 0023), on the Restorations page: the commit it runs, the branch
// it follows, "Update now" (or follow another branch to try it), a restart, and the settings read at every run.

import { useEffect, useState } from "react";
import { api, WorkerInfo, WorkerSetting } from "./api";
import { timestamp } from "./format";

const short = (sha?: string | null) => (sha ? sha.slice(0, 12) : "unknown");

export function WorkerPanel() {
  const [info, setInfo] = useState<WorkerInfo | null>(null);
  const [error, setError] = useState("");
  const [branch, setBranch] = useState("");
  const [edits, setEdits] = useState<Record<string, string>>({});
  const [tick, setTick] = useState(0);

  const busy = (i: WorkerInfo | null) => {
    const p = i?.update?.phase;
    return !!i?.update?.restarting || !!i?.health?.restarting || (!!p && !["idle", "up to date", "failed"].includes(p));
  };

  useEffect(() => {
    let live = true;
    let timer = 0;
    api.worker().then(
      (i) => {
        if (!live) return;
        setInfo(i);
        setError("");
        if (busy(i) || i.health?.error) timer = window.setTimeout(() => setTick((n) => n + 1), 3000);
      },
      (e) => {
        if (!live) return;
        setError(String(e));
        timer = window.setTimeout(() => setTick((n) => n + 1), 5000);
      },
    );
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [tick]);

  if (info && !info.available) return null; // restoration runs here, not on a worker
  const act = (p: Promise<unknown>) => {
    setError("");
    p.then(
      () => setTick((n) => n + 1),
      (e) => setError(String(e)),
    );
  };

  const h = info?.health;
  const u = info?.update;
  const settings: WorkerSetting[] = info?.tuning?.settings ?? [];
  const changed = Object.keys(edits).length > 0;
  const save = () => {
    const values: Record<string, number> = {};
    for (const [k, v] of Object.entries(edits)) if (v.trim() !== "" && !isNaN(Number(v))) values[k] = Number(v);
    act(api.workerTuning(values).then(() => setEdits({})));
  };

  return (
    <details className="worker-panel" open={busy(info) || undefined}>
      <summary>
        Model worker
        {h && !h.error ? ` · memento ${h.version ?? ""}${h.commit ? ` (${short(h.commit)})` : ""}` : ""}
        {h?.restarting ? " · restarting" : u?.phase && u.phase !== "idle" ? ` · ${u.phase}` : ""}
      </summary>
      {!info && !error && <p className="muted small">Asking the worker…</p>}
      {h?.error && <p className="flag small">The worker does not answer: {h.error}</p>}
      {u && !u.available && <p className="muted small">Updates are off: {u.reason}</p>}
      {u?.available && (
        <div className="worker-update">
          <p className="small">
            Follows branch <strong>{u.branch}</strong> of {u.source}
            {u.every_minutes ? `, checked every ${u.every_minutes} min` : ", checked when you ask"}
            {u.last_check ? ` (last ${timestamp(u.last_check)})` : ""}. Runs commit {short(u.commit)}
            {u.latest && u.latest !== u.commit ? `; the branch is at ${short(u.latest)}` : ""}.
          </p>
          <p className="small">
            <strong>{u.restarting ? `Restarting: ${u.restarting}` : u.phase}</strong>
            {u.target && u.phase !== "up to date" ? ` · ${short(u.target)}` : ""}
          </p>
          {u.error && <pre className="worker-log">{u.error}</pre>}
          {u.rolled_back && (
            <p className="flag small">
              Commit {short(u.rolled_back.from)} did not start; {short(u.rolled_back.to)} was put back (
              {timestamp(u.rolled_back.at)}).
            </p>
          )}
          <div className="worker-actions">
            <button disabled={busy(info)} onClick={() => act(api.workerUpdate(null))}>
              Update now
            </button>
            <input
              placeholder="another branch, to try it"
              value={branch}
              onChange={(e) => setBranch(e.target.value)}
              spellCheck={false}
            />
            <button disabled={busy(info) || !branch.trim()} onClick={() => act(api.workerUpdate(branch.trim()).then(() => setBranch("")))}>
              Follow it
            </button>
            <button disabled={busy(info)} onClick={() => act(api.workerRestart())} title="When no run is in progress">
              Restart
            </button>
          </div>
          {u.history && u.history.length > 0 && (
            <ul className="small muted worker-history">
              {u.history.map((x) => (
                <li key={x.at}>
                  {timestamp(x.at)}: {short(x.from)} → {short(x.to)} ({x.branch})
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
      {settings.length > 0 && (
        <div className="worker-settings">
          <p className="small muted">Settings read at the start of every run: a change applies to the next one.</p>
          <table className="small">
            <tbody>
              {settings.map((s) => (
                <tr key={s.name} title={s.help}>
                  <td>{s.name}</td>
                  <td>
                    <input
                      type="number"
                      step={s.integer ? 1 : 0.01}
                      min={s.low}
                      max={s.high}
                      value={edits[s.name] ?? String(s.value)}
                      onChange={(e) => setEdits((x) => ({ ...x, [s.name]: e.target.value }))}
                    />
                  </td>
                  <td className="muted">
                    {s.changed ? (
                      <button className="link" onClick={() => act(api.workerTuning({ [s.name]: null }))}>
                        default {s.default}
                      </button>
                    ) : (
                      "default"
                    )}
                  </td>
                  <td className="muted">{s.help}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <button disabled={!changed} onClick={save}>
            Save settings
          </button>
        </div>
      )}
      {error && <p className="flag small">{error}</p>}
    </details>
  );
}
