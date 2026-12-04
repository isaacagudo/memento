// The timeline: months → days → thumbnails, virtualized (only the visible rows exist in the DOM), loaded
// one month at a time as it scrolls into view. Undated assets come last, ordered by folder.

import { useVirtualizer } from "@tanstack/react-virtual";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api, Days, Filters, Item, thumbUrl } from "./api";
import { count, dayLabel, duration, monthLabel, monthName } from "./format";

const TARGET = 150; // preferred thumbnail size, px
const GAP = 4;
const MONTH_H = 56;
const DAY_H = 30;
const PAGE = 500; // undated assets per request
const UNDATED = "undated";

type Row =
  | { t: "month"; month: string; count: number }
  | { t: "day"; day: string; count: number; suspicious: number }
  | { t: "undated"; count: number }
  | { t: "cells"; group: string; start: number; n: number };

function buildRows(days: Days, cols: number) {
  const rows: Row[] = [];
  const monthRow = new Map<string, number>();
  const monthTotals = new Map<string, number>();
  for (const [day, n] of days.days) monthTotals.set(day.slice(0, 7), (monthTotals.get(day.slice(0, 7)) ?? 0) + n);
  let month = "";
  let offset = 0;
  for (const [day, n, sus] of days.days) {
    const m = day.slice(0, 7);
    if (m !== month) {
      month = m;
      offset = 0;
      monthRow.set(m, rows.length);
      rows.push({ t: "month", month: m, count: monthTotals.get(m) ?? 0 });
    }
    rows.push({ t: "day", day, count: n, suspicious: sus });
    for (let i = 0; i < n; i += cols) rows.push({ t: "cells", group: m, start: offset + i, n: Math.min(cols, n - i) });
    offset += n;
  }
  if (days.undated) {
    monthRow.set(UNDATED, rows.length);
    rows.push({ t: "undated", count: days.undated });
    for (let i = 0; i < days.undated; i += cols)
      rows.push({ t: "cells", group: UNDATED, start: i, n: Math.min(cols, days.undated - i) });
  }
  return { rows, monthRow };
}

function lastDay(month: string) {
  const [y, m] = month.split("-").map(Number);
  return `${month}-${String(new Date(Date.UTC(y, m, 0)).getUTCDate()).padStart(2, "0")}`;
}

/** Month and undated-page cache, reset whenever the filters change. */
function useGroups(filters: Filters) {
  const store = useRef(new Map<string, Item[] | "loading">());
  const [, setVersion] = useState(0);
  useEffect(() => {
    store.current = new Map();
    setVersion((v) => v + 1);
  }, [filters]);

  const ensure = useCallback(
    (key: string) => {
      if (store.current.has(key)) return;
      store.current.set(key, "loading");
      const map = store.current;
      const done = (items: Item[]) => {
        if (store.current !== map) return; // filters changed meanwhile
        map.set(key, items);
        setVersion((v) => v + 1);
      };
      const fail = () => map.delete(key);
      if (key.startsWith(UNDATED + ":")) {
        const page = Number(key.split(":")[1]);
        api.undated(filters, page * PAGE, PAGE).then(done, fail);
      } else {
        api.range(filters, `${key}-01`, lastDay(key)).then(done, fail);
      }
    },
    [filters],
  );

  const item = (group: string, idx: number): Item | undefined => {
    const key = group === UNDATED ? `${UNDATED}:${Math.floor(idx / PAGE)}` : group;
    const got = store.current.get(key);
    if (got === undefined) ensure(key);
    if (!got || got === "loading") return undefined;
    return got[group === UNDATED ? idx % PAGE : idx];
  };
  return item;
}

interface Props {
  days: Days;
  filters: Filters;
  patches: Record<string, Partial<Item>>; // changes made in the viewer since the month was loaded
  onOpen: (hash: string) => void;
  focus: string | null; // hash shown in the viewer: its cell is highlighted
}

export function Timeline({ days, filters, patches, onOpen, focus }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth - 32));
    ro.observe(el);
    setWidth(el.clientWidth - 32);
    return () => ro.disconnect();
  }, []);

  const cols = Math.max(2, Math.floor((width + GAP) / (TARGET + GAP)));
  const cell = Math.floor((width - GAP * (cols - 1)) / cols);
  const { rows, monthRow } = useMemo(() => buildRows(days, cols), [days, cols]);
  const item = useGroups(filters);

  const virt = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scroller.current,
    estimateSize: (i) => {
      const r = rows[i];
      return r.t === "cells" ? cell + GAP : r.t === "day" ? DAY_H : MONTH_H;
    },
    overscan: 6,
  });
  useEffect(() => virt.measure(), [cell, rows, virt]);
  useEffect(() => virt.scrollToOffset(0), [filters, virt]);

  const visible = virt.getVirtualItems();
  // The first row actually on screen (the virtualizer also renders a few rows above it).
  const top = (virt.scrollOffset ?? 0) + MONTH_H;
  const firstVisible = visible.find((v) => v.end > top && rows[v.index]?.t === "cells") ?? visible[0];
  const current = firstVisible
    ? (() => {
        const r = rows[firstVisible.index];
        if (!r) return "";
        if (r.t === "cells") return r.group;
        if (r.t === "month") return r.month;
        if (r.t === "day") return r.day.slice(0, 7);
        return UNDATED;
      })()
    : "";

  const jump = (month: string) => {
    const i = monthRow.get(month);
    if (i !== undefined) virt.scrollToIndex(i, { align: "start" });
  };

  if (!rows.length) {
    return (
      <div className="timeline empty">
        <p>Nothing matches these filters.</p>
      </div>
    );
  }

  return (
    <div className="timeline-wrap">
      <div className="timeline" ref={scroller}>
        <div style={{ height: virt.getTotalSize(), position: "relative" }}>
          {visible.map((v) => {
            const r = rows[v.index];
            const style = {
              position: "absolute" as const,
              top: 0,
              left: 0,
              right: 0,
              transform: `translateY(${v.start}px)`,
            };
            if (r.t === "month")
              return (
                <h2 key={v.key} className="month" style={{ ...style, height: MONTH_H }}>
                  {monthLabel(r.month)} <span className="muted">{count(r.count)}</span>
                </h2>
              );
            if (r.t === "undated")
              return (
                <h2 key={v.key} className="month" style={{ ...style, height: MONTH_H }}>
                  No date <span className="muted">{count(r.count)}, ordered by folder</span>
                </h2>
              );
            if (r.t === "day")
              return (
                <div key={v.key} className="day" style={{ ...style, height: DAY_H }}>
                  {dayLabel(r.day)} <span className="muted">· {count(r.count)}</span>
                  {r.suspicious > 0 && (
                    <span className="badge warn" title="Placeholder or impossible dates on this day">
                      {count(r.suspicious)} suspicious
                    </span>
                  )}
                </div>
              );
            return (
              <div
                key={v.key}
                className="cells"
                style={{ ...style, height: cell + GAP, gridTemplateColumns: `repeat(${cols}, ${cell}px)`, gap: GAP }}
              >
                {Array.from({ length: r.n }, (_, k) => {
                  const got = item(r.group, r.start + k);
                  if (!got) return <div key={k} className="cell loading" style={{ height: cell }} />;
                  const it = patches[got.hash] ? { ...got, ...patches[got.hash] } : got;
                  return (
                    <button
                      key={it.hash}
                      className={
                        "cell" +
                        (it.hash === focus ? " focus" : "") +
                        (it.nonpersonal ? " nonpersonal" : "") +
                        (it.dup === "version" ? " version" : "")
                      }
                      style={{ height: cell }}
                      onClick={() => onOpen(it.hash)}
                      title={it.date ?? "No date"}
                    >
                      {it.thumb ? (
                        <img src={thumbUrl(it.hash, it.rotation)} loading="lazy" alt="" draggable={false} />
                      ) : (
                        <span className="nothumb">{it.kind}</span>
                      )}
                      {it.kind === "video" && <span className="badge video">▶ {duration(it.duration)}</span>}
                      {it.kind === "raw" && <span className="badge raw">RAW</span>}
                      {it.date_source === "filename" && (
                        <span className="badge fn" title="Date taken from the file name">
                          name
                        </span>
                      )}
                      {it.date_source === "mtime" && (
                        <span className="badge fn" title="Approximate: the oldest modification date of its copies">
                          ≈ modified
                        </span>
                      )}
                      {it.dup === "version" && (
                        <span className="badge dup" title="Another version of this picture is kept (near duplicates)">
                          other version
                        </span>
                      )}
                      {it.restored > 0 && (
                        <span
                          className="badge restored"
                          title={`${it.restored} restoration${it.restored === 1 ? "" : "s"}: open it to compare`}
                        >
                          ✦ {it.restored}
                        </span>
                      )}
                      {it.nonpersonal && (
                        <span className="badge np" title="Flagged by archivero as not a personal photo">
                          not personal
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </div>
      </div>
      <DensityStrip days={days} current={current} onJump={jump} />
    </div>
  );
}

/** Years down the side, one bar per month (length = number of assets); red where suspicious dates pile up. */
function DensityStrip({ days, current, onJump }: { days: Days; current: string; onJump: (m: string) => void }) {
  const { years, max } = useMemo(() => {
    const per = new Map<string, [number, number]>();
    for (const [day, n, sus] of days.days) {
      const m = day.slice(0, 7);
      const v = per.get(m) ?? [0, 0];
      per.set(m, [v[0] + n, v[1] + sus]);
    }
    const ys = [...new Set([...per.keys()].map((m) => m.slice(0, 4)))].sort();
    let mx = 1;
    for (const [n] of per.values()) mx = Math.max(mx, n);
    return {
      years: ys.map((y) => ({
        y,
        months: Array.from({ length: 12 }, (_, i) => {
          const m = `${y}-${String(i + 1).padStart(2, "0")}`;
          return { m, v: per.get(m) };
        }),
      })),
      max: mx,
    };
  }, [days]);

  return (
    <nav className="density" aria-label="Jump to a month">
      {years.map(({ y, months }) => (
        <div key={y} className={"year" + (current.startsWith(y) ? " current" : "")}>
          <button className="ylabel" onClick={() => onJump(months.find((x) => x.v)!.m)}>
            {y}
          </button>
          {months.map(({ m, v }) =>
            v ? (
              <button
                key={m}
                className={"bar" + (m === current ? " current" : "") + (v[1] ? " sus" : "")}
                style={{ width: `${Math.max(8, (Math.sqrt(v[0]) / Math.sqrt(max)) * 100)}%` }}
                title={`${monthName(Number(m.slice(5)))} ${y}: ${count(v[0])}${v[1] ? `, ${count(v[1])} suspicious` : ""}`}
                onClick={() => onJump(m)}
              />
            ) : (
              <span key={m} className="bar none" />
            ),
          )}
        </div>
      ))}
      {days.undated > 0 && (
        <button className={"ylabel nodate" + (current === UNDATED ? " current" : "")} onClick={() => onJump(UNDATED)}>
          No date
        </button>
      )}
    </nav>
  );
}
