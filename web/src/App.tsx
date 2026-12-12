// memento's home screen: filters and the search box on top, the problems inbox and sources on the left, the
// timeline (or the near duplicates, People, a search) in the middle, and the viewer over it. The view and the open
// asset live in the URL hash (#view=duplicates&group=<hash>&asset=<hash>, #view=search&q=…).

import { useCallback, useEffect, useMemo, useState } from "react";
import { api, Days, faceUrl, Filters, Item, Moment, NO_FILTERS, Picking, Queue, RestoreOverview, Summary } from "./api";
import { count, QUALITY_QUEUE, QUEUE_LABELS } from "./format";
import { AutoRotate } from "./AutoRotate";
import { Duplicates } from "./Duplicates";
import { People } from "./People";
import { restoreStatus } from "./Restore";
import { RestoreQueue } from "./RestoreQueue";
import { Search, SearchRoute } from "./Search";
import { Timeline } from "./Timeline";
import { Viewer } from "./Viewer";

type View = "timeline" | "duplicates" | "restorations" | "people" | "search";
const VIEWS: View[] = ["timeline", "duplicates", "restorations", "people", "search"];
interface Route extends SearchRoute {
  view: View;
  group: string | null; // duplicates: the asset whose group is shown first
  asset: string | null; // open in the viewer
  t: number | null; // a video open in the viewer starts here (seconds), e.g. at a search result's moment
  person: number | null; // people: the group of similar faces open (ADR 0017)
}

function readRoute(): Route {
  const p = new URLSearchParams(window.location.hash.replace(/^#/, ""));
  const h = (k: string) => (/^[0-9a-f]+$/.test(p.get(k) ?? "") ? p.get(k) : null);
  const view = VIEWS.find((v) => v === p.get("view")) ?? "timeline";
  const person = /^[0-9]+$/.test(p.get("pgroup") ?? "") ? Number(p.get("pgroup")) : null;
  const ignore = (p.get("ignore") ?? "").split(",").filter((x) => /^c[0-9]+$/.test(x));
  const order = p.get("order") === "date" ? "date" : "relevance";
  const secs = (k: string) => (/^[0-9]+(\.[0-9]+)?$/.test(p.get(k) ?? "") ? Number(p.get(k)) : null);
  return {
    view,
    group: h("group"),
    asset: h("asset"),
    t: secs("t"),
    person,
    q: p.get("q") ?? "",
    ignore,
    similar: h("similar"),
    similarAt: secs("at"),
    order,
  };
}

function writeRoute(r: Route) {
  const p = new URLSearchParams();
  if (r.view !== "timeline") p.set("view", r.view);
  if (r.group) p.set("group", r.group);
  if (r.asset) p.set("asset", r.asset);
  if (r.asset && r.t !== null) p.set("t", String(r.t));
  if (r.person !== null && r.view === "people") p.set("pgroup", String(r.person));
  if (r.view === "search") {
    if (r.similar) p.set("similar", r.similar);
    if (r.similar && r.similarAt !== null) p.set("at", String(r.similarAt));
    else if (r.q) p.set("q", r.q);
    if (r.ignore.length && !r.similar) p.set("ignore", r.ignore.join(","));
    if (r.order === "date" && !r.similar) p.set("order", "date");
  }
  const s = p.toString();
  if (s) window.location.hash = s;
  else history.replaceState(null, "", window.location.pathname + window.location.search);
}

export function App() {
  const [filters, setFilters] = useState<Filters>(NO_FILTERS);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [days, setDays] = useState<Days | null>(null);
  const [error, setError] = useState("");
  const [route, setRoute] = useState<Route>(readRoute());
  const [stamp, setStamp] = useState(0); // bumped when a duplicates decision changes the counts
  const [counts, setCounts] = useState(0); // bumped when only the sidebar counts change (restorations)
  const [patches, setPatches] = useState<Record<string, Partial<Item>>>({}); // viewer changes, shown at once
  const [queue, setQueue] = useState<RestoreOverview | null>(null); // every photo's restoration runs
  const [queueStamp, setQueueStamp] = useState(0); // bumped to read the runs again
  const [picking, setPicking] = useState<Picking | null>(null); // choosing references for a face (ADR 0015)
  const [sequence, setSequence] = useState<string[]>([]); // search results: the viewer's arrows follow them
  const [moments, setMoments] = useState<Record<string, Moment[]>>({}); // search results: the videos' moments
  const [typed, setTyped] = useState(route.q); // the search box
  useEffect(() => setTyped(route.view === "search" && !route.similar ? route.q : ""), [route.view, route.q, route.similar]);
  const open = route.asset;
  const pending = queue?.active.length ?? 0;
  // with a model worker the Restorations page is always reachable: it holds the worker's updates (ADR 0023)
  const [onWorker, setOnWorker] = useState(false);
  useEffect(() => {
    restoreStatus().then(
      (s) => setOnWorker(!!s.where?.startsWith("worker at")),
      () => undefined,
    );
  }, []);

  useEffect(() => {
    api.summary(filters.nonpersonal).then(setSummary, (e) => setError(String(e)));
  }, [filters.nonpersonal, stamp, counts]);
  useEffect(() => {
    setDays(null);
    api.days(filters).then(setDays, (e) => setError(String(e)));
  }, [filters, stamp]);
  // The runs are read on load, when the viewer closes, after a change, and every few seconds while some run is
  // pending or the list is shown.
  useEffect(() => {
    let live = true;
    api.restoreOverview().then(
      (q) => live && setQueue(q),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [open, counts, queueStamp]);
  useEffect(() => {
    if (!pending && route.view !== "restorations") return;
    const t = window.setTimeout(() => setQueueStamp((n) => n + 1), 3000);
    return () => window.clearTimeout(t);
  }, [queue, pending, route.view]);
  useEffect(() => {
    const on = () => setRoute(readRoute());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const navigate = useCallback((patch: Partial<Route>) => {
    setRoute((r) => {
      const next = { ...r, ...patch };
      writeRoute(next);
      return next;
    });
  }, []);
  const go = useCallback((h: string | null, t?: number) => navigate({ asset: h, t: t ?? null }), [navigate]);
  const close = useCallback(() => go(null), [go]);
  const compare = useCallback((h: string) => navigate({ view: "duplicates", group: h, asset: null }), [navigate]);
  const findSimilar = useCallback(
    (h: string, t?: number) =>
      navigate({ view: "search", similar: h, similarAt: t ?? null, q: "", ignore: [], asset: null, group: null }),
    [navigate],
  );
  const searchRoute = useCallback((r: Partial<SearchRoute>) => navigate(r), [navigate]);
  const changed = useCallback(() => setStamp((n) => n + 1), []);
  const patch = useCallback((h: string, p: Partial<Item>) => {
    setPatches((all) => {
      const old = all[h] ?? {};
      if (Object.entries(p).every(([k, v]) => old[k as keyof Item] === v)) return all;
      return { ...all, [h]: { ...old, ...p } };
    });
    if ("restored" in p) setCounts((n) => n + 1);
  }, []);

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
        <nav className="tabs">
          <button
            className={route.view === "timeline" ? "on" : ""}
            onClick={() => navigate({ view: "timeline", group: null })}
          >
            Timeline
          </button>
          <button
            className={route.view === "duplicates" ? "on" : ""}
            onClick={() => navigate({ view: "duplicates", group: null })}
          >
            Duplicates{summary ? ` (${count(summary.dup_groups)})` : ""}
          </button>
          <button
            className={route.view === "people" ? "on" : ""}
            title="Faces that look alike, grouped in a tree (ADR 0017)"
            onClick={() => navigate({ view: "people", group: null, person: null })}
          >
            People
          </button>
          {queue && (pending > 0 || queue.recent.length > 0 || onWorker) && (
            <button
              className={route.view === "restorations" ? "on" : ""}
              title="Restoration runs of every photo: running, queued and finished lately"
              onClick={() => navigate({ view: "restorations", group: null })}
            >
              Restorations{pending ? ` (${pending} pending)` : ""}
            </button>
          )}
        </nav>
        <form
          className="searchbox"
          role="search"
          onSubmit={(e) => {
            e.preventDefault();
            const q = typed.trim();
            if (q) navigate({ view: "search", q, ignore: [], similar: null, similarAt: null, asset: null, group: null });
          }}
        >
          <input
            type="search"
            value={typed}
            placeholder="Search: niños en la playa en verano de 2015"
            aria-label="Search photos and videos with a sentence"
            title={
              summary?.search
                ? `${count(summary.search.indexed)} of ${count(summary.search.indexable)} photos and videos indexed` +
                  (summary.search.where ? `; sentences read on ${summary.search.where}` : "; reading sentences is off")
                : ""
            }
            onChange={(e) => setTyped(e.target.value)}
          />
        </form>
        {route.view === "timeline" && (
          <span className="muted">{days ? `${count(shown)} of ${count(summary?.total ?? shown)}` : "Loading…"}</span>
        )}
        {(route.view === "timeline" || route.view === "search") && (
          <div className="filters">
            <label>
              Kind
              <select value={filters.kind} onChange={(e) => set({ kind: e.target.value })}>
                <option value="">All</option>
                <option value="photo">
                  Photos{summary ? ` (${count((summary.kinds.image ?? 0) + (summary.kinds.raw ?? 0))})` : ""}
                </option>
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
            {summary && (summary.inbox.restored ?? 0) > 0 && (
              <button
                className={"toggle" + (filters.only === "restored" ? " on" : "")}
                title="Only photos with at least one finished restoration"
                onClick={() => set({ only: filters.only === "restored" ? "" : "restored" })}
              >
                ✦ Restored ({count(summary.inbox.restored)})
              </button>
            )}
            <label className="check" title="Icons, wallpapers, stock and cached images flagged by archivero">
              <input
                type="checkbox"
                checked={filters.nonpersonal}
                onChange={(e) => set({ nonpersonal: e.target.checked })}
              />
              Show non-personal{summary ? ` (${count(summary.hidden_nonpersonal)})` : ""}
            </label>
            <label className="check" title="Show only the kept version of each group of near duplicates">
              <input
                type="checkbox"
                checked={filters.hideVersions}
                onChange={(e) => set({ hideVersions: e.target.checked })}
              />
              Hide other versions{summary ? ` (${count(summary.other_versions)})` : ""}
            </label>
            {(filters.kind || filters.camera || filters.source || filters.only) && (
              <button
                className="link"
                onClick={() =>
                  setFilters({ ...NO_FILTERS, nonpersonal: filters.nonpersonal, hideVersions: filters.hideVersions })
                }
              >
                Clear filters
              </button>
            )}
          </div>
        )}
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
                      onClick={() => {
                        set({ only: filters.only === q ? "" : q });
                        if (route.view !== "timeline") navigate({ view: "timeline", group: null });
                      }}
                    >
                      <span>{QUEUE_LABELS[q][0]}</span>
                      <span className="n">{count(summary.inbox[q] ?? 0)}</span>
                    </button>
                  </li>
                ))}
            </ul>
            <p className="muted small">Fixing comes later; for now these are counts and filters.</p>
          </section>
          {summary && summary.quality.rated > 0 && (
            <section>
              <h3>Weak photos</h3>
              <ul className="inbox">
                <li>
                  <button
                    className={filters.only === "needs_improvement" ? "on" : ""}
                    title={QUALITY_QUEUE[1]}
                    onClick={() => {
                      set({ only: filters.only === "needs_improvement" ? "" : "needs_improvement" });
                      if (route.view !== "timeline") navigate({ view: "timeline", group: null });
                    }}
                  >
                    <span>{QUALITY_QUEUE[0]}</span>
                    <span className="n">{count(summary.inbox.needs_improvement ?? 0)}</span>
                  </button>
                </li>
              </ul>
              <p className="muted small">
                MUSIQ scores of {count(summary.quality.rated)} photos, in the queue under{" "}
                {Math.round(summary.quality.cutoff)}. Your marks in the viewer win.
              </p>
            </section>
          )}
          {summary && (
            <AutoRotate
              summary={summary}
              only={filters.only}
              onChanged={changed}
              onQueue={(q) => {
                set({ only: filters.only === q ? "" : q });
                if (route.view !== "timeline") navigate({ view: "timeline", group: null });
              }}
            />
          )}
          {summary && (summary.inbox.restored ?? 0) > 0 && (
            <section>
              <h3>Your work</h3>
              <ul className="inbox">
                <li>
                  <button
                    className={filters.only === "restored" ? "on" : ""}
                    title="Photos with at least one finished restoration"
                    onClick={() => {
                      set({ only: filters.only === "restored" ? "" : "restored" });
                      if (route.view !== "timeline") navigate({ view: "timeline", group: null });
                    }}
                  >
                    <span>✦ Restored</span>
                    <span className="n">{count(summary.inbox.restored)}</span>
                  </button>
                </li>
              </ul>
            </section>
          )}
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
          {route.view === "duplicates" ? (
            <Duplicates focus={route.group} onOpen={go} onChanged={changed} />
          ) : route.view === "people" ? (
            <People group={route.person} onGroup={(person) => navigate({ person })} onOpen={go} />
          ) : route.view === "search" ? (
            <Search
              route={route}
              filters={filters}
              status={summary?.search ?? null}
              patches={patches}
              focus={open}
              onRoute={searchRoute}
              onOpen={go}
              onSequence={setSequence}
              onMoments={setMoments}
            />
          ) : route.view === "restorations" ? (
            <RestoreQueue overview={queue} onOpen={go} onChanged={() => setQueueStamp((n) => n + 1)} />
          ) : days ? (
            <Timeline days={days} filters={filters} patches={patches} onOpen={go} focus={open} />
          ) : (
            <div className="timeline empty">
              <p>Loading…</p>
            </div>
          )}
        </main>
      </div>
      {open && (
        <Viewer
          hash={open}
          filters={filters}
          onClose={close}
          onGo={go}
          onCompare={compare}
          onSimilar={summary?.search.indexed ? findSimilar : undefined}
          sequence={route.view === "search" ? sequence : null}
          start={route.t}
          moments={route.view === "search" ? moments[open] : undefined}
          onPatch={patch}
          onChanged={changed}
          picking={picking}
          onPicking={setPicking}
        />
      )}
      {picking && !open && (
        <div className="pickbar">
          <img src={faceUrl(picking.face)} alt="" />
          <span>
            Choosing references for this face: open any photo and use “+ Add” under a face of the same person.
          </span>
          <button className="link" onClick={() => go(picking.hash)}>
            Back to its photo
          </button>
          <button className="link" onClick={() => setPicking(null)}>
            Done
          </button>
        </div>
      )}
    </div>
  );
}
