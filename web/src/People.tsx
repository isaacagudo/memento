// People, phase 1 (ADR 0017): find the faces of every photo, and look at the tree that groups similar faces. Each
// group opens as a trunk with the branches that joined it; every join shows the pair of faces that made it and
// how similar they are, and any face shows its path: the chain of such pairs to the group's most typical face.
// Nothing here is decided yet: confirming, naming and undoing come in phase 2.

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  faceThumbUrl,
  LeftOut,
  PathStep,
  peopleApi,
  PeopleGroup,
  PeopleGroupDetail,
  PeopleGate,
  PeopleNode,
  PeopleStatus,
  PersonFace,
  Strength,
} from "./api";
import { count } from "./format";

const PAGE = 60;
const STRENGTH: Record<Strength, [string, string]> = {
  sure: ["sure", "similarity 0.50 or more"],
  probable: ["probable", "similarity from 0.36 to 0.50: the same person by OpenCV's own threshold"],
  doubtful: ["doubtful", "similarity from 0.25 to 0.36: small, blurred or turned faces, or two people alike"],
};

const year = (d: string | null) => (d ? d.slice(0, 4) : null);
function years(first: string | null, last: string | null) {
  const a = year(first);
  const b = year(last);
  if (!a) return "no date";
  return a === b ? a : `${a}–${b}`;
}
const sim = (s: number) => s.toFixed(2);

function Badge({ s, value }: { s: Strength; value?: number }) {
  return (
    <span className={"strength " + s} title={STRENGTH[s][1]}>
      {value !== undefined ? `${sim(value)} ` : ""}
      {STRENGTH[s][0]}
    </span>
  );
}

function Face({
  f,
  size = 64,
  onClick,
  title,
  on,
}: {
  f: PersonFace;
  size?: number;
  onClick?: () => void;
  title?: string;
  on?: boolean;
}) {
  return (
    <button
      className={"pface" + (on ? " on" : "")}
      style={{ width: size, height: size }}
      onClick={onClick}
      title={title ?? (f.date ? f.date.slice(0, 10) : "no date")}
    >
      <img src={faceThumbUrl(f)} alt="" width={size} height={size} loading="lazy" />
    </button>
  );
}

function eta(started: number, done: number, total: number) {
  const secs = ((Date.now() / 1000 - started) / Math.max(done, 1)) * (total - done);
  if (!done || !isFinite(secs)) return "";
  if (secs < 90) return " · under 2 min left";
  if (secs < 5400) return ` · about ${Math.round(secs / 60)} min left`;
  return ` · about ${(secs / 3600).toFixed(1)} h left`;
}

function ScanPanel({ st, onChange }: { st: PeopleStatus; onChange: (s: PeopleStatus) => void }) {
  const [start, setStart] = useState(st.last_scan?.start ?? "");
  const [end, setEnd] = useState(st.last_scan?.end ?? "");
  const [everything, setEverything] = useState(false);
  const [retry, setRetry] = useState(false);
  const [error, setError] = useState("");
  const [since, setSince] = useState<{ t: number; done: number } | null>(null);
  const scan = st.scan;
  const p = scan.progress;
  useEffect(() => {
    if (!scan.running) setSince(null);
    else if (p && !since) setSince({ t: Date.now() / 1000, done: p.done });
  }, [scan.running, p, since]);

  const act = (f: () => Promise<PeopleStatus>) => {
    setError("");
    f().then(onChange, (e) => setError(String(e)));
  };
  const c = st.counts;
  return (
    <section className="people-scan">
      <p>
        Faces found in <b>{count(c.scanned)}</b> of {count(c.photos)} photos: <b>{count(c.faces)}</b> faces
        {c.failed ? `, ${count(c.failed)} photos could not be read` : ""}.
      </p>
      {!scan.available ? (
        <p className="muted small">Finding faces needs the face models: {scan.reason}</p>
      ) : scan.running ? (
        <p>
          {scan.waiting ? (
            <span className="muted">Waiting: {scan.waiting}. </span>
          ) : (
            <span>
              Looking for faces… {p ? `${count(p.done)} of ${count(p.total)} photos, ${count(p.faces)} faces` : ""}
              {p && since ? eta(since.t, p.done - since.done, p.total - since.done) : ""}{" "}
            </span>
          )}
          <button className="link" onClick={() => act(peopleApi.stop)}>
            Stop
          </button>
          <span className="muted small"> (what it found is kept; the next scan goes on from there)</span>
        </p>
      ) : (
        <div className="scan-form">
          <label>
            From <input value={start} placeholder="YYYY" size={10} onChange={(e) => setStart(e.target.value)} />
          </label>
          <label>
            to <input value={end} placeholder="YYYY" size={10} onChange={(e) => setEnd(e.target.value)} />
          </label>
          <button onClick={() => act(() => peopleApi.scan(start.trim(), end.trim(), everything, retry))}>
            {c.scanned ? "Find the faces of the photos not analysed yet" : "Find the faces of every photo"}
          </button>
          <label className="check small">
            <input type="checkbox" checked={everything} onChange={(e) => setEverything(e.target.checked)} /> also
            non-personal pictures
          </label>
          {c.failed > 0 && (
            <label className="check small">
              <input type="checkbox" checked={retry} onChange={(e) => setRetry(e.target.checked)} /> try again the{" "}
              {count(c.failed)} that could not be read
            </label>
          )}
          <span className="muted small">
            With dates (YYYY, YYYY-MM or YYYY-MM-DD) it goes from the middle of the range outwards; without, every
            photo, those without a date last. A restoration you start goes first.
          </span>
        </div>
      )}
      {scan.last?.error && <p className="flag small">The last scan stopped: {scan.last.error}</p>}
      {scan.build_error && <p className="flag small">The tree could not be built: {scan.build_error}</p>}
      {error && <p className="flag small">{error}</p>}
    </section>
  );
}

function TreeLine({
  st,
  onChange,
  onReason,
}: {
  st: PeopleStatus;
  onChange: (s: PeopleStatus) => void;
  onReason: (r: string) => void;
}) {
  const t = st.tree;
  const [error, setError] = useState("");
  const rebuild = () => {
    setError("");
    peopleApi.rebuild().then(onChange, (e) => setError(String(e)));
  };
  return (
    <p className="muted small">
      {st.scan.building
        ? "Building the tree…"
        : t
          ? `Tree of ${count(t.faces)} faces, built ${new Date(t.built * 1000).toLocaleString()}: ${count(st.groups)} groups, ${count(t.faces - t.grouped)} faces alone. ` +
            (t.core !== undefined
              ? `Groups grow from ${count(t.core)} good faces; ${count(t.attached ?? 0)} of the ${count(t.faces - t.core)} poorer ones joined one. `
              : "")
          : "No tree yet. "}
      {!st.scan.building && t && Object.keys(t.left_out ?? {}).length > 0 && (
        <>
          Left out, too poor to compare:{" "}
          {Object.entries(t.left_out).map(([k, n], i) => (
            <span key={k}>
              {i > 0 && ", "}
              {k === "no vector" ? (
                `${count(n)} ${k}`
              ) : (
                <button className="link small" onClick={() => onReason(k)} title="See these faces">
                  {count(n)} {k}
                </button>
              )}
            </span>
          ))}
          .{" "}
        </>
      )}
      {!st.scan.building && st.counts.faces > 0 && (
        <button className="link small" onClick={rebuild}>
          {t?.new_faces ? `Build it again with the ${count(t.new_faces)} new faces` : t ? "Build it again" : "Build it"}
        </button>
      )}
      {error && <span className="flag small"> {error}</span>}
    </p>
  );
}

function GroupCard({ g, onOpen }: { g: PeopleGroup; onOpen: () => void }) {
  return (
    <button className="pgroup" onClick={onOpen}>
      <div className="pgroup-faces">
        {g.faces.slice(0, 6).map((f) => (
          <img key={f.id} src={faceThumbUrl(f)} alt="" loading="lazy" />
        ))}
      </div>
      <div className="pgroup-text">
        <b>Group {g.id}</b> <Badge s={g.strength} />
        <br />
        <span className="small muted">
          {count(g.size)} faces · {count(g.photos)} photos · {years(g.first, g.last)}
        </span>
      </div>
    </button>
  );
}

// ---- one group: its tree as a trunk with the branches that joined it ----

interface Tree {
  nodes: Map<number, PeopleNode>;
  faces: Map<number, PersonFace>;
  kids: Map<number, { nodes: PeopleNode[]; faces: PersonFace[] }>;
  leaves: Map<number, PersonFace[]>; // every face under a node
}

function makeTree(g: PeopleGroupDetail): Tree {
  const nodes = new Map(g.nodes.map((n) => [n.id, n]));
  const faces = new Map(g.faces.map((f) => [f.id, f]));
  const kids = new Map<number, { nodes: PeopleNode[]; faces: PersonFace[] }>();
  const kid = (id: number) => {
    let k = kids.get(id);
    if (!k) kids.set(id, (k = { nodes: [], faces: [] }));
    return k;
  };
  for (const n of g.nodes) if (n.parent !== null) kid(n.parent).nodes.push(n);
  for (const f of g.faces) if (f.node != null) kid(f.node).faces.push(f);
  const leaves = new Map<number, PersonFace[]>();
  // nodes are numbered in the order they were made: children before parents
  for (const n of g.nodes) {
    const k = kid(n.id);
    leaves.set(n.id, [...k.faces, ...k.nodes.flatMap((c) => leaves.get(c.id) ?? [])]);
  }
  return { nodes, faces, kids, leaves };
}

type Side = { node: PeopleNode } | { face: PersonFace };
const sideSize = (s: Side) => ("node" in s ? s.node.size : 1);

// Follow the larger side from a node down to a single face (the core); the smaller sides met on the way are the
// branches that joined, each with the merge that joined it.
function trunk(t: Tree, id: number) {
  const joined: { side: Side; via: PeopleNode }[] = [];
  let cur: Side = { node: t.nodes.get(id)! };
  while ("node" in cur) {
    const k = t.kids.get(cur.node.id)!;
    const sides: Side[] = [...k.nodes.map((node) => ({ node })), ...k.faces.map((face) => ({ face }))];
    sides.sort((a, b) => sideSize(b) - sideSize(a));
    joined.push({ side: sides[1], via: cur.node });
    cur = sides[0];
  }
  return { core: cur.face, joined };
}

function best(fs: PersonFace[], n: number) {
  return [...fs].sort((a, b) => b.quality - a.quality).slice(0, n);
}

function Pair({ t, via }: { t: Tree; via: PeopleNode }) {
  const a = t.faces.get(via.a);
  const b = t.faces.get(via.b);
  return (
    <span className="ppair" title={`These two faces made the join: similarity ${sim(via.sim)}; the two sides are, on average, ${sim(via.cohesion)} similar`}>
      {a && <img src={faceThumbUrl(a)} alt="" />}↔{b && <img src={faceThumbUrl(b)} alt="" />}
      <Badge s={via.strength} value={via.sim} />
    </span>
  );
}

function Branch({ t, id, pick, picked }: { t: Tree; id: number; pick: (f: PersonFace) => void; picked: number | null }) {
  const { core, joined } = useMemo(() => trunk(t, id), [t, id]);
  const [open, setOpen] = useState<Record<number, boolean>>({});
  const branches = joined.filter((j) => "node" in j.side).sort((a, b) => sideSize(b.side) - sideSize(a.side));
  const singles = joined.filter((j) => "face" in j.side).sort((a, b) => a.via.sim - b.via.sim);
  return (
    <div className="pbranch">
      <div className="psingles">
        <span className="small muted">Core face</span>
        <Face f={core} onClick={() => pick(core)} on={picked === core.id} />
        {singles.length > 0 && (
          <span className="small muted">
            {singles.length === 1 ? "1 face" : `${count(singles.length)} faces`} joined one by one, weakest first
            (the similarity with the face it joined):
          </span>
        )}
      </div>
      {singles.length > 0 && (
        <div className="psingles">
          {singles.map(({ side, via }) => {
            const f = (side as { face: PersonFace }).face;
            return (
              <figure key={f.id} className="psingle">
                <Face f={f} onClick={() => pick(f)} on={picked === f.id} />
                <figcaption className={"strength " + via.strength}>{sim(via.sim)}</figcaption>
              </figure>
            );
          })}
        </div>
      )}
      {branches.map(({ side, via }) => {
        const n = (side as { node: PeopleNode }).node;
        const leaves = t.leaves.get(n.id) ?? [];
        return (
          <div key={n.id} className="pjoin">
            <button className="pjoin-head" onClick={() => setOpen((o) => ({ ...o, [n.id]: !o[n.id] }))}>
              <span className="caret">{open[n.id] ? "▾" : "▸"}</span>
              <span>
                Branch of <b>{count(n.size)}</b> faces, {years(n.first, n.last)}
              </span>
              <span className="pfaces">
                {best(leaves, 5).map((f) => (
                  <img key={f.id} src={faceThumbUrl(f)} alt="" loading="lazy" />
                ))}
              </span>
              <span className="small muted">joined by</span>
              <Pair t={t} via={via} />
            </button>
            {open[n.id] && <Branch t={t} id={n.id} pick={pick} picked={picked} />}
          </div>
        );
      })}
    </div>
  );
}

function FacePanel({
  f,
  to,
  onOpen,
  onClose,
}: {
  f: PersonFace;
  to: number | null;
  onOpen: (h: string) => void;
  onClose: () => void;
}) {
  const [steps, setSteps] = useState<PathStep[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    setSteps(null);
    setError("");
    peopleApi.path(f.id, to ?? undefined).then(
      (p) => setSteps(p.steps),
      (e) => setError(String(e)),
    );
  }, [f.id, to]);
  return (
    <aside className="ppanel">
      <div className="ppanel-head">
        <Face f={f} size={96} />
        <div>
          <p>{f.date ? f.date.slice(0, 10) : "No date"}</p>
          <button onClick={() => onOpen(f.hash)}>Open its photo</button>{" "}
          <button className="link" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
      <h4>Why it is in this group</h4>
      {error && <p className="flag small">{error}</p>}
      {steps && steps.length <= 1 && <p className="muted small">It is the group's most typical face.</p>}
      {steps && steps.length > 1 && (
        <>
          <p className="muted small">
            The chain of pairs of similar faces that joined it to the group's most typical face, each with its
            similarity:
          </p>
          <div className="ppath">
            {steps.map((s) => (
              <span key={s.id} className="pstep">
                <Face f={s} size={56} onClick={() => onOpen(s.hash)} title={`${s.date?.slice(0, 10) ?? "no date"}: open its photo`} />
                <span className="small muted">{year(s.date) ?? "—"}</span>
                {s.sim !== null && s.strength && <Badge s={s.strength} value={s.sim} />}
              </span>
            ))}
          </div>
        </>
      )}
    </aside>
  );
}

function GroupView({ id, onBack, onOpen }: { id: number; onBack: () => void; onOpen: (h: string) => void }) {
  const [g, setG] = useState<PeopleGroupDetail | null>(null);
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<PersonFace | null>(null);
  useEffect(() => {
    setG(null);
    setPicked(null);
    peopleApi.group(id).then(setG, (e) => setError(String(e)));
  }, [id]);
  const t = useMemo(() => (g ? makeTree(g) : null), [g]);
  if (error)
    return (
      <div className="people">
        <button className="link" onClick={onBack}>
          ‹ All groups
        </button>
        <p className="flag">{error}</p>
      </div>
    );
  if (!g || !t) return <div className="people muted">Loading…</div>;
  const typical = g.representatives[0] ?? null;
  return (
    <div className="people with-panel">
      <div className="people-main">
        <button className="link" onClick={onBack}>
          ‹ All groups
        </button>
        <h2>
          Group {g.id} <Badge s={g.strength} />
        </h2>
        <p className="muted">
          {count(g.size)} faces in {count(g.photos)} photos, {years(g.first, g.last)}. On average its faces are{" "}
          {sim(g.cohesion)} similar; its weakest join is {sim(g.weakest)}. Click a face to see why it is here.
        </p>
        <div className="psingles">
          <span className="small muted">Most typical faces:</span>
          {g.representatives.map((r) => t.faces.get(r)).map(
            (f) => f && <Face key={f.id} f={f} onClick={() => setPicked(f)} on={picked?.id === f.id} />,
          )}
        </div>
        <Branch t={t} id={g.root} pick={setPicked} picked={picked?.id ?? null} />
      </div>
      {picked && <FacePanel f={picked} to={typical} onOpen={onOpen} onClose={() => setPicked(null)} />}
    </div>
  );
}

// ---- the view ----

interface Props {
  group: number | null;
  onGroup: (id: number | null) => void;
  onOpen: (h: string) => void;
}

const GATE_OF: Record<string, { key: keyof PeopleGate; label: string; step: number }> = {
  tilted: { key: "max_roll", label: "Let in faces tilted up to (degrees)", step: 5 },
  unsure: { key: "min_score", label: "Let in faces the detector is at least this sure of", step: 0.05 },
  small: { key: "min_px", label: "Let in faces at least this wide (px in the analysed picture)", step: 4 },
  "blurred or dark": { key: "min_sharpness", label: "Let in faces at least this sharp", step: 5 },
  profile: { key: "max_yaw", label: "Let in faces turned up to (yaw)", step: 0.05 },
  "low detail": { key: "min_detail", label: "Let in faces with at least this real detail (px)", step: 2 },
  "not a person": { key: "min_person", label: "Let in faces at least this likely a real person (CLIP)", step: 0.05 },
  "like many faces": { key: "max_lookalikes", label: "Let in faces that look like up to this many others", step: 5 },
};

const MEASURE: Record<string, (v: number) => string> = {
  score: (v) => `score ${v.toFixed(2)}`,
  px: (v) => `${Math.round(v)} px`,
  sharpness: (v) => `sharpness ${v.toFixed(0)}`,
  yaw: (v) => `yaw ${v.toFixed(2)}`,
  roll: (v) => `${Math.round(v)}°`,
  lookalikes: (v) => `like ${v}`,
  person: (v) => `person ${v.toFixed(2)}`,
  detail: (v) => `${v} px real`,
};

function LeftOutPanel({
  reason,
  st,
  onClose,
  onChange,
  onOpen,
}: {
  reason: string;
  st: PeopleStatus;
  onClose: () => void;
  onChange: (s: PeopleStatus) => void;
  onOpen: (hash: string) => void;
}) {
  const [worst, setWorst] = useState(false);
  const [list, setList] = useState<LeftOut | null>(null);
  const [error, setError] = useState("");
  const gate = GATE_OF[reason];
  const [value, setValue] = useState<string>(
    gate && st.tree ? String(st.tree.gate[gate.key]) : "",
  );
  const built = st.tree?.built ?? 0;
  useEffect(() => {
    setList(null);
    peopleApi.leftOut(reason, 0, PAGE * 2, worst).then(setList, (e) => setError(String(e)));
  }, [reason, worst, built]);
  useEffect(() => {
    if (gate && st.tree) setValue(String(st.tree.gate[gate.key]));
  }, [reason, built]); // eslint-disable-line react-hooks/exhaustive-deps
  const more = () => {
    if (!list) return;
    peopleApi
      .leftOut(reason, list.items.length, PAGE * 2, worst)
      .then((l) => setList({ ...l, items: [...list.items, ...l.items] }), (e) => setError(String(e)));
  };
  const rebuild = () => {
    const v = Number(value);
    if (!gate || !Number.isFinite(v)) return;
    setError("");
    peopleApi.rebuild({ [gate.key]: v }).then(onChange, (e) => setError(String(e)));
  };
  return (
    <section className="pleftout">
      <p>
        <b>
          {list ? count(list.total) : "…"} faces left out: {reason}
        </b>{" "}
        <button className="link small" onClick={onClose}>
          Close
        </button>
      </p>
      <p className="muted small">
        {reason === "sideways"
          ? "Their photos need turning first: they come in once turned (Turn sideways photos by their faces)."
          : `${worst ? "The poorest first" : "Those nearest to coming in first"}, each with the value that left it out.`}{" "}
        <button className="link small" onClick={() => setWorst((w) => !w)}>
          {worst ? "Nearest to coming in first" : "Poorest first"}
        </button>
      </p>
      {gate && st.tree && (
        <p className="small">
          <label>
            {gate.label}:{" "}
            <input
              type="number"
              step={gate.step}
              value={value}
              onChange={(e) => setValue(e.target.value)}
              style={{ width: "6em" }}
            />
          </label>{" "}
          <button className="link small" onClick={rebuild} disabled={st.scan.building}>
            {st.scan.building ? "Building…" : "Build the tree again with this"}
          </button>
        </p>
      )}
      {error && <p className="flag small">{error}</p>}
      {list && (
        <div className="psingles">
          {list.items.map((f) => (
            <figure key={f.id} className="pleft">
              <Face f={f} onClick={() => onOpen(f.hash)} title="Open its photo" />
              <figcaption className="muted small">
                {f.kind && f.kind !== "person" ? `${f.kind} · ` : ""}
                {MEASURE[list.measure]?.(f.value) ?? f.value}
              </figcaption>
            </figure>
          ))}
        </div>
      )}
      {list && list.items.length < list.total && (
        <button className="more" onClick={more}>
          More faces
        </button>
      )}
    </section>
  );
}

export function People({ group, onGroup, onOpen }: Props) {
  const [st, setSt] = useState<PeopleStatus | null>(null);
  const [stamp, setStamp] = useState(0);
  const [error, setError] = useState("");
  const [pairs, setPairs] = useState(false);
  const [groups, setGroups] = useState<{ total: number; smaller: number; items: PeopleGroup[] } | null>(null);
  const [alone, setAlone] = useState<{ total: number; items: PersonFace[] } | null>(null);
  const [showAlone, setShowAlone] = useState(false);
  const [reason, setReason] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    peopleApi.status().then(
      (s) => live && setSt(s),
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, [stamp]);
  const busy = !!st && (st.scan.running || st.scan.building);
  useEffect(() => {
    if (!busy) return;
    const t = window.setTimeout(() => setStamp((n) => n + 1), 2000);
    return () => window.clearTimeout(t);
  }, [st, busy]);
  const built = st?.tree?.built ?? 0;
  useEffect(() => {
    if (group !== null) return;
    peopleApi.groups(0, PAGE, pairs ? 2 : 3).then(setGroups, (e) => setError(String(e)));
  }, [built, pairs, group]);
  useEffect(() => {
    if (!showAlone) return;
    peopleApi.ungrouped(0, PAGE * 2).then(setAlone, (e) => setError(String(e)));
  }, [built, showAlone]);
  const more = useCallback(() => {
    if (!groups) return;
    peopleApi
      .groups(groups.items.length, PAGE, pairs ? 2 : 3)
      .then((g) => setGroups({ ...g, items: [...groups.items, ...g.items] }), (e) => setError(String(e)));
  }, [groups, pairs]);

  if (error) return <div className="people flag">{error}</div>;
  if (!st) return <div className="people muted">Loading…</div>;
  if (group !== null) return <GroupView id={group} onBack={() => onGroup(null)} onOpen={onOpen} />;
  return (
    <div className="people">
      <header className="dups-head">
        <div>
          <h2>People</h2>
          <p className="muted">
            Faces that look alike, grouped in a tree: each group is probably one person. A group shows, for every
            join, the pair of faces that made it and how similar they are. Nothing is decided yet: groups are
            numbered by size and change when the tree is built again.
          </p>
          <TreeLine st={st} onChange={setSt} onReason={setReason} />
        </div>
      </header>
      <ScanPanel st={st} onChange={setSt} />
      {reason && (
        <LeftOutPanel reason={reason} st={st} onClose={() => setReason(null)} onChange={setSt} onOpen={onOpen} />
      )}
      {groups && (
        <>
          <p className="muted small">
            {count(groups.total)} groups of {pairs ? "2" : "3"} faces or more
            {!pairs && groups.smaller > 0 && (
              <>
                {" "}
                ·{" "}
                <button className="link small" onClick={() => setPairs(true)}>
                  also the {count(groups.smaller)} pairs
                </button>
              </>
            )}
          </p>
          <div className="pgroups">
            {groups.items.map((g) => (
              <GroupCard key={g.id} g={g} onOpen={() => onGroup(g.id)} />
            ))}
          </div>
          {groups.items.length < groups.total && (
            <button className="more" onClick={more}>
              More groups
            </button>
          )}
        </>
      )}
      {st.tree && st.tree.faces > st.tree.grouped && (
        <section className="palone">
          <button className="link" onClick={() => setShowAlone((s) => !s)}>
            {showAlone ? "Hide" : "Show"} the {count(st.tree.faces - st.tree.grouped)} faces no other face is close
            enough to
          </button>
          {showAlone && alone && (
            <>
              <p className="muted small">
                Best faces first: someone seen once, or a face to look at. Small or blurred faces mostly end here,
                which is better than in the wrong group.
              </p>
              <div className="psingles">
                {alone.items.map((f) => (
                  <Face key={f.id} f={f} onClick={() => onOpen(f.hash)} title="Open its photo" />
                ))}
              </div>
            </>
          )}
        </section>
      )}
    </div>
  );
}
