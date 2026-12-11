// Scene search (ADR 0024): the photos and videos that match a sentence, or that look like one photo. The filters
// memento read in the sentence are chips: taking one away puts its words back into what the model reads.

import { useEffect, useState } from "react";
import { api, Filters, Found, Item, SearchChip, SearchSummary, thumbUrl } from "./api";
import { count, dateLabel, duration } from "./format";

const PAGE = 200;

export interface SearchRoute {
  q: string;
  ignore: string[]; // chips put back into the sentence
  similar: string | null; // "photos like this one" instead of a sentence
  order: "relevance" | "date";
}

interface Props {
  route: SearchRoute;
  filters: Filters;
  status: SearchSummary | null;
  patches: Record<string, Partial<Item>>;
  focus: string | null;
  onRoute: (r: Partial<SearchRoute>) => void;
  onOpen: (hash: string) => void;
  onSequence: (hashes: string[]) => void; // the viewer's arrows follow the results
}

interface State {
  items: Found[];
  total: number;
  likely: number;
  chips: SearchChip[];
  description: string;
  missing: number;
}

export function Search({ route, filters, status, patches, focus, onRoute, onOpen, onSequence }: Props) {
  const [state, setState] = useState<State | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const { q, ignore, similar, order } = route;
  const key = JSON.stringify([q, ignore, similar, order, filters]);

  useEffect(() => {
    let live = true;
    setState(null);
    setError("");
    setLoading(true);
    const done = (s: State) => {
      if (!live) return;
      setState(s);
      setLoading(false);
    };
    const fail = (e: unknown) => {
      if (!live) return;
      setError(String(e instanceof Error ? e.message : e));
      setLoading(false);
    };
    if (similar) {
      api
        .similar(similar, filters, 0, PAGE)
        .then((r) => done({ items: r.items, total: r.total, likely: r.total, chips: [], description: "", missing: 0 }), fail);
    } else if (q.trim()) {
      api
        .search(q, ignore, order, filters, 0, PAGE)
        .then(
          (r) =>
            done({
              items: r.items,
              total: r.total,
              likely: r.likely,
              chips: r.query.chips,
              description: r.query.description,
              missing: r.missing,
            }),
          fail,
        );
    } else {
      setLoading(false);
    }
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  useEffect(() => onSequence(state ? state.items.map((i) => i.hash) : []), [state, onSequence]);

  const more = () => {
    if (!state) return;
    const add = (items: Found[]) => setState((s) => (s ? { ...s, items: [...s.items, ...items] } : s));
    const req = similar
      ? api.similar(similar, filters, state.items.length, PAGE).then((r) => add(r.items))
      : api.search(q, ignore, order, filters, state.items.length, PAGE).then((r) => add(r.items));
    req.catch((e) => setError(String(e instanceof Error ? e.message : e)));
  };

  const off = status && !status.where && !similar;
  const notIndexed = status && status.indexed === 0;
  const items = state?.items ?? [];
  const firstUnlikely = similar || order === "date" ? -1 : items.findIndex((i) => i.likely === false);

  return (
    <div className="search-view">
      <div className="search-head">
        {similar ? (
          <div className="search-what">
            <img className="similar-to" src={thumbUrl(similar)} alt="" onClick={() => onOpen(similar)} />
            <span>Photos and videos that look like this one</span>
          </div>
        ) : (
          <div className="search-what">
            {state?.chips.map((c) => (
              <span key={c.id} className="chip" title={`From “${c.text}”${c.from ? `: ${c.from} to ${c.to}` : ""}`}>
                {c.label}
                <button
                  aria-label={`Search without this filter: read “${c.text}” as part of the description`}
                  title="Take this filter away: its words are read with the rest"
                  onClick={() => onRoute({ ignore: [...ignore, c.id] })}
                >
                  ×
                </button>
              </span>
            ))}
            {state && state.description && (
              <span className="muted">
                showing <q>{state.description}</q>
              </span>
            )}
            {ignore.length > 0 && (
              <button className="link" onClick={() => onRoute({ ignore: [] })}>
                Read the dates again
              </button>
            )}
          </div>
        )}
        <div className="search-counts">
          {state && (
            <span className="muted">
              {state.total === 0
                ? "Nothing found"
                : similar
                  ? `${count(state.total)} alike`
                  : state.description
                    ? `${count(state.likely)} likely match${state.likely === 1 ? "" : "es"}, ${count(
                        state.total - state.likely,
                      )} less likely`
                    : `${count(state.total)} in these dates`}
              {state.missing > 0 && ` · ${count(state.missing)} not indexed yet`}
            </span>
          )}
          {!similar && state?.description && (
            <span className="tabs small-tabs">
              <button className={order === "relevance" ? "on" : ""} onClick={() => onRoute({ order: "relevance" })}>
                Best match
              </button>
              <button className={order === "date" ? "on" : ""} onClick={() => onRoute({ order: "date" })}>
                Newest first
              </button>
            </span>
          )}
        </div>
      </div>
      {off && notIndexed !== true && (
        <p className="note">
          Reading sentences is off: get the text model with <code>memento models get siglip2-b16</code>, or start{" "}
          <code>memento serve --worker URL</code>. Searches made before still work.
        </p>
      )}
      {notIndexed && (
        <p className="note">
          Nothing is indexed for search yet: run <code>memento search --index</code> (with <code>--worker URL</code>{" "}
          on a faster machine). Dates in the sentence work already.
        </p>
      )}
      {error && <p className="error">{error}</p>}
      {loading && <p className="muted">Searching…</p>}
      <div className="results">
        {items.map((got, i) => {
          const it = patches[got.hash] ? { ...got, ...patches[got.hash] } : got;
          return (
            <FoundCell
              key={it.hash}
              it={it}
              divider={i === firstUnlikely}
              focus={it.hash === focus}
              onOpen={onOpen}
              similar={!!similar}
            />
          );
        })}
      </div>
      {state && items.length < state.total && (
        <button className="more" onClick={more}>
          Show more ({count(state.total - items.length)})
        </button>
      )}
    </div>
  );
}

function FoundCell({
  it,
  divider,
  focus,
  onOpen,
  similar,
}: {
  it: Found;
  divider: boolean;
  focus: boolean;
  onOpen: (h: string) => void;
  similar: boolean;
}) {
  const how =
    it.score === undefined
      ? ""
      : similar
        ? ` · similarity ${it.score.toFixed(2)}`
        : ` · ${it.likely ? "likely" : "less likely"} (margin ${it.score.toFixed(3)}, chance ${(100 * (it.chance ?? 0)).toFixed(1)} %)`;
  return (
    <>
      {divider && <div className="divider">Less likely</div>}
      <button
        className={"cell" + (focus ? " focus" : "") + (it.nonpersonal ? " nonpersonal" : "") + (it.likely === false ? " unlikely" : "")}
        onClick={() => onOpen(it.hash)}
        title={dateLabel(it.date, it.date_source) + how}
      >
        {it.thumb ? (
          <img src={thumbUrl(it.hash, it.rotation)} loading="lazy" alt="" draggable={false} />
        ) : (
          <span className="nothumb">{it.kind}</span>
        )}
        {it.kind === "video" && <span className="badge video">▶ {duration(it.duration)}</span>}
        {it.kind === "raw" && <span className="badge raw">RAW</span>}
        {it.date && <span className="badge fn when">{it.date.slice(0, 4)}</span>}
      </button>
    </>
  );
}
