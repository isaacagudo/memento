// memento's home screen: filters on top, the problems inbox and sources on the left, the timeline in the
// middle, and the viewer over it. The open asset lives in the URL hash (#asset=<hash>).

import { useCallback, useEffect, useMemo, useState } from "react";
import { api, Days, Filters, NO_FILTERS, Queue, Summary } from "./api";
import { count, QUEUE_LABELS } from "./format";
import { Timeline } from "./Timeline";
import { Viewer } from "./Viewer";

function hashAsset(): string | null {
  const m = /asset=([0-9a-f]+)/.exec(window.location.hash);
  return m ? m[1] : null;
}

export function App() {
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [days, setDays] = useState<Days | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<string | null>(hashAsset());

  useEffect(() => {
    api.summary(filters.nonpersonal).then(setSummary, (e) => setError(String(e)));
  }, [filters.nonpersonal]);
  useEffect(() => {
    setDays(null);
    api.days(filters).then(setDays, (e) => setError(String(e)));
  }, [filters]);
  useEffect(() => {
    const on = () => setOpen(hashAsset());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const go = useCallback((h: string | null) => {
    if (h) window.location.hash = `asset=${h}`;
    else history.replaceState(null, "", window.location.pathname + window.location.search);
    setOpen(h);
  }, []);
  const close = useCallback(() => go(null), [go]);

  const set = (patch: Partial<Filters>) => setFilters((f) => ({ ...f, ...patch }));
  const shown = useMemo(() => (days ? days.days.reduce((s, d) => s + d[1], 0) + days.undated : 0), [days]);

  if (error) return <div className="fatal">memento could not load: {error}</div>;

  return (
    <div className="app">
      <header className="top">
        <h1>
          <img src="/favicon.svg" alt="" width={22} height={22} />
          memento
        </h1>
        <span className="muted">
          {days ? `${count(shown)} of ${count(summary?.total ?? shown)}` : "Loading…"}
        </span>
        <div className="filters">
          <label>
            Kind
            <select value={filters.kind} onChange={(e) => set({ kind: e.target.value })}>
              <option value="">All</option>
              <option value="photo">Photos{summary ? ` (${count((summary.kinds.image ?? 0) + (summary.kinds.raw ?? 0))})` : ""}</option>
              <option value="raw">RAW only{summary?.kinds.raw ? ` (${count(summary.kinds.raw)})` : ""}</option>
              <option value="video">Videos{summary ? ` (${count(summary.kinds.video ?? 0)})` : ""}</option>
            </select>
          </label>
          <label>
            Camera
            <select value={filters.camera} onChange={(e) => set({ camera: e.target.value })}>
              <option value="">All</option>
              {summary?.cameras.map((c) => (
                <option key={c.name ?? "-"} value={c.name ?? "-"}>
                  {c.name ?? "No camera"} ({count(c.count)})
                </option>
              ))}
            </select>
          </label>
          <button
            className={"toggle" + (filters.only === "no_date" ? " on" : "")}
            onClick={() => set({ only: filters.only === "no_date" ? "" : "no_date" })}
          >
            No date
          </button>
          <button
            className={"toggle" + (filters.only === "no_location" ? " on" : "")}
            onClick={() => set({ only: filters.only === "no_location" ? "" : "no_location" })}
          >
            No GPS
          </button>
          <label className="check" title="Icons, wallpapers, stock and cached images flagged by archivero">
            <input
              type="checkbox"
              checked={filters.nonpersonal}
              onChange={(e) => set({ nonpersonal: e.target.checked })}
            />
            Show non-personal{summary ? ` (${count(summary.hidden_nonpersonal)})` : ""}
          </label>
          {(filters.kind || filters.camera || filters.source || filters.only) && (
            <button className="link" onClick={() => setFilters({ ...NO_FILTERS, nonpersonal: filters.nonpersonal })}>
              Clear filters
            </button>
          )}
        </div>
      </header>
      <div className="body">
        <aside className="side">
          <section>
            <h3>Problems</h3>
            <ul className="inbox">
              {summary &&
                (Object.keys(QUEUE_LABELS) as Queue[]).map((q) => (
                  <li key={q}>
                    <button
                      className={filters.only === q ? "on" : ""}
                      title={QUEUE_LABELS[q][1]}
                      onClick={() => set({ only: filters.only === q ? "" : q })}
                    >
                      <span>{QUEUE_LABELS[q][0]}</span>
                      <span className="n">{count(summary.inbox[q] ?? 0)}</span>
                    </button>
                  </li>
                ))}
            </ul>
            <p className="muted small">Fixing comes later; for now these are counts and filters.</p>
          </section>
          <section>
            <h3>Sources</h3>
            <ul className="sources">
              <li>
                <button className={filters.source === "" ? "on" : ""} onClick={() => set({ source: "" })}>
                  <span>All</span>
                </button>
              </li>
              {summary?.sources.map((s) => (
                <li key={s.id}>
                  <button
                    className={filters.source === String(s.id) ? "on" : ""}
                    title={s.root}
                    onClick={() => set({ source: String(s.id) })}
                  >
                    <span>
                      {s.label}
                      <code className="small muted root">{s.root}</code>
                    </span>
                    <span className="n">{count(s.count)}</span>
                  </button>
                </li>
              ))}
              {summary && summary.no_source > 0 && (
                <li>
                  <button className={filters.source === "0" ? "on" : ""} onClick={() => set({ source: "0" })}>
                    <span>No machine recognized</span>
                    <span className="n">{count(summary.no_source)}</span>
                  </button>
                </li>
              )}
            </ul>
          </section>
          {summary && (
            <p className="muted small inv" title={summary.inventory}>
              Inventory: <code>{summary.root ?? summary.inventory}</code>
              <br />
              memento {summary.version}, read-only
            </p>
          )}
        </aside>
        <main className="main">
          {days ? (
            <Timeline days={days} filters={filters} onOpen={go} focus={open} />
          ) : (
            <div className="timeline empty">
              <p>Loading…</p>
            </div>
          )}
        </main>
      </div>
      {open && <Viewer hash={open} filters={filters} onClose={close} onGo={go} />}
    </div>
  );
}
