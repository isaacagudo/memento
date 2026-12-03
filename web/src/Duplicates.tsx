// Near duplicates (ADR 0011): every group side by side, the version memento proposes to keep and why, and the
// metadata the kept version would take from the others. The user can keep another version, take a photo out of
// its group, or undo either; nothing is deleted.

import { useCallback, useEffect, useState } from "react";
import { api, DupGroup, DupSort, DupSummary, Version, thumbUrl } from "./api";
import { bytes, count, dateLabel, DATE_SOURCES, megapixels } from "./format";

const PAGE = 30;

// One card in the list. After a decision the card stays where it is and shows what is left of its group, so the
// list never jumps; a card whose group is gone keeps its versions with a note and an Undo.
interface Entry {
  key: string;
  g: DupGroup | null; // null: no longer a group
  last: Version[]; // the versions the card showed last
  undo: string | null; // the photo the user just took out, offered back
}

const entry = (g: DupGroup, key = `g${g.id}-${g.best}`): Entry => ({ key, g, last: g.members, undo: null });
type Names = "" | "same" | "different";

interface Props {
  focus: string | null; // an asset whose group is shown first (from the viewer)
  onOpen: (hash: string) => void;
  onChanged: () => void; // decisions change the timeline counts
}

export function Duplicates({ focus, onOpen, onChanged }: Props) {
  const [summary, setSummary] = useState<DupSummary | null>(null);
  const [sort, setSort] = useState<DupSort>("saved");
  const [names, setNames] = useState<Names>("");
  const [groups, setGroups] = useState<Entry[]>([]);
  const [more, setMore] = useState(true);
  const [pinned, setPinned] = useState<Entry | null>(null);
  const [separated, setSeparated] = useState<{ hash: string; thumb: boolean }[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const refreshCounts = useCallback(() => {
    api.dupSummary().then(setSummary, (e) => setError(String(e)));
    api.dupSeparated().then(setSeparated, (e) => setError(String(e)));
  }, []);
  useEffect(refreshCounts, [refreshCounts]);
  useEffect(() => {
    api.dupGroups(sort, names, 0, PAGE).then(
      (items) => {
        setGroups(items.map((g) => entry(g)));
        setMore(items.length === PAGE);
      },
      (e) => setError(String(e)),
    );
  }, [sort, names]);
  useEffect(() => {
    if (!focus) return setPinned(null);
    api.dupGroupOf(focus).then(
      (g) => setPinned(entry(g, "pinned")),
      () => setPinned(null),
    );
  }, [focus]);

  // Groups already shown are not shown twice when more are loaded (a decision can move a group).
  const loadMore = () =>
    api.dupGroups(sort, names, groups.length, PAGE).then((items) => {
      setGroups((cur) => {
        const seen = new Set(cur.flatMap((e) => (e.g ? e.g.members.map((m) => m.hash) : [])));
        return [...cur, ...items.filter((g) => !g.members.some((m) => seen.has(m.hash))).map((g) => entry(g))];
      });
      setMore(items.length === PAGE);
    });

  /** What is left of a card's group after a decision on photo h. */
  const after = async (e: Entry, h: string, action: "keep" | "separate" | null): Promise<Entry> => {
    const others = e.last.map((m) => m.hash).filter((x) => x !== h);
    const tries = action === "separate" ? others : [h, ...others];
    for (const t of tries) {
      const g = await api.dupGroupOf(t).catch(() => null);
      if (g) return { key: e.key, g, last: g.members, undo: action === "separate" ? h : null };
    }
    return { key: e.key, g: null, last: e.last, undo: action === "separate" ? h : null };
  };

  const decide = async (h: string, action: "keep" | "separate" | null) => {
    setBusy(true);
    try {
      await api.dupDecide(h, action);
      const touches = (e: Entry) => e.undo === h || e.last.some((m) => m.hash === h);
      const update = async (list: Entry[]) => Promise.all(list.map((e) => (touches(e) ? after(e, h, action) : e)));
      setGroups(await update(groups));
      if (pinned) setPinned((await update([pinned]))[0]);
      refreshCounts();
      onChanged();
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  const shown = pinned ? [pinned, ...groups.filter((e) => !(e.g && pinned.g && e.g.best === pinned.g.best))] : groups;
  return (
    <div className="dups">
      <header className="dups-head">
        <div>
          <h2>Near duplicates</h2>
          {summary && (
            <p className="muted">
              {summary.groups
                ? `${count(summary.groups)} groups of the same picture resized or recompressed: ${count(summary.extra)} extra versions, ${bytes(summary.saved)}.`
                : "No near duplicates found."}{" "}
              Exact copies (same file content) are already one photo: {count(summary.exact.assets)} photos have{" "}
              {count(summary.exact.copies)} extra copies, {bytes(summary.exact.bytes)}.
            </p>
          )}
          <p className="muted small">
            Nothing is deleted. The versions not kept will be left out of the export and listed for archivero's cleanup
            proposals.
          </p>
        </div>
        <div className="dups-ctl">
          <label title="Copies of one picture often keep its file name (IMG_1234 in two folders)">
            File names
            <select value={names} onChange={(e) => setNames(e.target.value as Names)}>
              <option value="">All groups</option>
              <option value="same">Same name in every version{summary ? ` (${count(summary.same_name)})` : ""}</option>
              <option value="different">
                Different names{summary ? ` (${count(summary.groups - summary.same_name)})` : ""}
              </option>
            </select>
          </label>
          <label>
            Order
            <select value={sort} onChange={(e) => setSort(e.target.value as DupSort)}>
              <option value="saved">Most space in other versions</option>
              <option value="versions">Most versions</option>
              <option value="date">By date</option>
              <option value="distance">Least alike first</option>
            </select>
          </label>
        </div>
      </header>
      {error && <p className="error">{error}</p>}
      {shown.map((e) =>
        e.g ? (
          <GroupCard
            key={e.key}
            g={e.g}
            undo={e.undo}
            pinned={e === pinned}
            busy={busy}
            onOpen={onOpen}
            onDecide={decide}
          />
        ) : (
          <Dissolved key={e.key} e={e} busy={busy} onOpen={onOpen} onDecide={decide} />
        ),
      )}
      {more && groups.length > 0 && (
        <button className="more" onClick={loadMore}>
          Show more groups
        </button>
      )}
      {separated.length > 0 && (
        <section className="separated">
          <h3>Taken out of their group ({count(separated.length)})</h3>
          <div className="sep-list">
            {separated.map((s) => (
              <div key={s.hash} className="sep">
                <button className="thumb" onClick={() => onOpen(s.hash)}>
                  {s.thumb ? (
                    <img src={thumbUrl(s.hash)} alt="" loading="lazy" />
                  ) : (
                    <span className="nothumb">no thumbnail</span>
                  )}
                </button>
                <button className="link" disabled={busy} onClick={() => decide(s.hash, null)}>
                  Undo
                </button>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

function Dissolved({
  e,
  busy,
  onOpen,
  onDecide,
}: {
  e: Entry;
  busy: boolean;
  onOpen: (h: string) => void;
  onDecide: (h: string, a: "keep" | "separate" | null) => void;
}) {
  return (
    <article className="group dissolved">
      <header>
        <span className="muted">No longer a group: what is left is a single photo.</span>
        {e.undo && (
          <button className="link" disabled={busy} onClick={() => onDecide(e.undo!, null)}>
            Undo
          </button>
        )}
      </header>
      <div className="sep-list">
        {e.last.map((m) => (
          <div key={m.hash} className="sep">
            <button className="thumb" onClick={() => onOpen(m.hash)}>
              {m.thumb ? (
                <img src={thumbUrl(m.hash)} alt="" loading="lazy" />
              ) : (
                <span className="nothumb">{m.kind}</span>
              )}
            </button>
            <span className="small muted">{m.hash === e.undo ? "taken out" : megapixels(m.width, m.height)}</span>
          </div>
        ))}
      </div>
    </article>
  );
}

function GroupCard({
  g,
  undo,
  pinned,
  busy,
  onOpen,
  onDecide,
}: {
  g: DupGroup;
  undo: string | null;
  pinned: boolean;
  busy: boolean;
  onOpen: (h: string) => void;
  onDecide: (h: string, a: "keep" | "separate" | null) => void;
}) {
  const v = g.members;
  const maxPx = Math.max(...v.map((m) => (m.width ?? 0) * (m.height ?? 0)));
  const idx = new Map(v.map((m, i) => [m.hash, i + 1]));

  const rows: [string, (m: Version) => React.ReactNode, ((m: Version) => boolean)?][] = [
    ["Resolution", (m) => megapixels(m.width, m.height), (m) => (m.width ?? 0) * (m.height ?? 0) === maxPx],
    ["File", (m) => `${m.format ?? m.kind}, ${bytes(m.size)}`],
    [
      "Date in the file",
      (m) => (m.date_taken ? m.date_taken : <span className="muted">none</span>),
      (m) => !!m.date_taken,
    ],
    [
      "Timeline date",
      (m) =>
        `${dateLabel(m.date, m.date_source)}${m.date && m.date_source && !m.date_taken ? ` (${DATE_SOURCES[m.date_source] ?? m.date_source})` : ""}`,
    ],
    ["Camera", (m) => m.camera ?? <span className="muted">none</span>, (m) => !!m.camera],
    ["Software", (m) => m.software ?? ""],
    [
      "GPS",
      (m) => (m.gps ? `${m.gps[0].toFixed(4)}, ${m.gps[1].toFixed(4)}` : <span className="muted">none</span>),
      (m) => !!m.gps,
    ],
    ["Copies", (m) => (m.copies === 1 ? "1" : `${m.copies} (identical files)`)],
    ["Path", (m) => <code className="path small">{m.path}</code>],
    ["dHash distance", (m) => (m.rank === 0 ? "–" : String(m.distance ?? ""))],
  ];

  return (
    <article className={"group" + (pinned ? " pinned" : "")}>
      <header>
        <strong>{g.date ? dateLabel(g.date, v.some((m) => m.date_taken) ? null : "filename") : "No date"}</strong>
        <span className="muted">
          {" "}
          · {g.count} versions · {bytes(g.saved)} in the others
        </span>
        {g.same_name && (
          <span className="badge samename" title="A copy of every version has the same file name">
            same file name
          </span>
        )}
        {undo && (
          <span className="small muted">
            {" "}
            · one photo taken out{" "}
            <button className="link" disabled={busy} onClick={() => onDecide(undo, null)}>
              Undo
            </button>
          </span>
        )}
        <span className="why">
          Keeps version 1: <b>{v[0].reason}</b>
        </span>
      </header>
      <div className="cmp" style={{ gridTemplateColumns: `120px repeat(${v.length}, minmax(180px, 300px))` }}>
        <div className="lbl" />
        {v.map((m, i) => (
          <div key={m.hash} className={"ver" + (m.best ? " best" : "")}>
            <button className="thumb" onClick={() => onOpen(m.hash)} title="Open in the viewer">
              {m.thumb ? (
                <img src={thumbUrl(m.hash)} alt="" loading="lazy" />
              ) : (
                <span className="nothumb">{m.kind}</span>
              )}
            </button>
            <div className="vhead">
              <span>Version {i + 1}</span>
              {m.best ? <span className="badge kept">Kept</span> : <span className="badge other">Other version</span>}
            </div>
            <div className="actions">
              {!m.best && (
                <button disabled={busy} onClick={() => onDecide(m.hash, "keep")}>
                  Keep this one
                </button>
              )}
              <button
                disabled={busy}
                onClick={() => onDecide(m.hash, "separate")}
                title="It is not the same picture as the others"
              >
                Not the same
              </button>
              {m.decision && (
                <button className="link" disabled={busy} onClick={() => onDecide(m.hash, null)}>
                  Undo my choice
                </button>
              )}
            </div>
          </div>
        ))}
        {rows.map(([label, cell, good]) => (
          <Row key={label} label={label} v={v} cell={cell} good={good} />
        ))}
      </div>
      {g.merged && (
        <p className="merged small">
          <b>Merged metadata</b> (applied at export): {mergedText(g.merged, idx)}
        </p>
      )}
    </article>
  );
}

function Row({
  label,
  v,
  cell,
  good,
}: {
  label: string;
  v: Version[];
  cell: (m: Version) => React.ReactNode;
  good?: (m: Version) => boolean;
}) {
  const differ = good && v.some((m) => good(m)) && v.some((m) => !good(m));
  return (
    <>
      <div className="lbl">{label}</div>
      {v.map((m) => (
        <div key={m.hash} className={"val" + (m.best ? " best" : "") + (differ && good!(m) ? " good" : "")}>
          {cell(m)}
        </div>
      ))}
    </>
  );
}

function mergedText(merged: NonNullable<DupGroup["merged"]>, idx: Map<string, number>): string {
  const names = { date: "date", gps: "GPS", camera: "camera" } as const;
  const have: string[] = [];
  const none: string[] = [];
  for (const k of ["date", "gps", "camera"] as const) {
    const f = merged[k];
    if (!f) none.push(names[k]);
    else have.push(`${names[k]} from ${f.from ? `version ${idx.get(f.from)}` : "the kept version"}`);
  }
  return [have.join(", "), none.length ? `no version has ${none.join(" or ")}` : ""].filter(Boolean).join("; ") + ".";
}
