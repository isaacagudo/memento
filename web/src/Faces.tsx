// Faces and their references (ADR 0015): the faces found in a photo, drawn over it; marking the ones that matter;
// and, for each of those, choosing better faces of the same person (suggested from photos taken around the same
// time, or picked by hand in any photo) to guide its restoration.

import { useCallback, useEffect, useState } from "react";
import { api, Face, faceUrl, FaceSuggestion, FaceSuggestions, Picking, PhotoFaces } from "./api";

// Load the faces of a photo, and find them (a fraction of a second on the worker) when they are not known yet
// or were found with another rotation.
export function useFaces(hash: string, rotation: number | undefined, isPhoto: boolean) {
  const [data, setData] = useState<PhotoFaces | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [stamp, setStamp] = useState(0);
  useEffect(() => {
    setData(null);
    setError("");
  }, [hash]);
  useEffect(() => {
    if (!isPhoto || rotation === undefined) return;
    let live = true;
    api.faces(hash).then(
      (d) => {
        if (!live) return;
        setData(d);
        if (d.status.available && ((!d.scanned && !d.error) || d.stale)) {
          setBusy(true);
          api
            .scanFaces(hash)
            .then(
              (s) => live && setData(s),
              (e) => live && setError(String(e)),
            )
            .finally(() => live && setBusy(false));
        }
      },
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, [hash, rotation, isPhoto, stamp]);
  const reload = useCallback(() => setStamp((n) => n + 1), []);
  const rescan = useCallback(() => {
    setBusy(true);
    setError("");
    api
      .scanFaces(hash, true)
      .then(setData, (e) => setError(String(e)))
      .finally(() => setBusy(false));
  }, [hash]);
  const patch = useCallback(
    (id: number, p: Partial<Face>) =>
      setData((d) => (d ? { ...d, faces: d.faces.map((f) => (f.id === id ? { ...f, ...p } : f)) } : d)),
    [],
  );
  return { data, error, busy, reload, rescan, patch };
}

// Boxes over the photo; a click marks or unmarks the face as important.
export function FaceOverlay({ faces, picking, onToggle }: { faces: Face[]; picking: Picking | null; onToggle: (f: Face) => void }) {
  return (
    <>
      {faces.map((f) => (
        <button
          key={f.id}
          className={"facebox" + (f.important ? " on" : "") + (picking?.face === f.id ? " target" : "")}
          style={{
            left: `${f.box[0] * 100}%`,
            top: `${f.box[1] * 100}%`,
            width: `${f.box[2] * 100}%`,
            height: `${f.box[3] * 100}%`,
          }}
          title={`${f.important ? "Important face (click to unmark)" : "Click to mark as important"} · ${quality(f)}`}
          onClick={(e) => {
            e.stopPropagation();
            onToggle(f);
          }}
        >
          {f.important && <span>★</span>}
        </button>
      ))}
    </>
  );
}

const quality = (f: { quality: number; px: number | null }) =>
  `${f.px ? `${f.px} px wide, ` : ""}quality ${Math.round(f.quality * 100)}%`;

export function ago(days: number | null): string {
  if (days === null) return "no date";
  const a = Math.abs(days);
  const s = days < 0 ? "−" : "+";
  if (a < 1) return "same day";
  if (a < 45) return `${s}${Math.round(a)} d`;
  if (a < 700) return `${s}${Math.round(a / 30.4)} mo`;
  return `${s}${(a / 365.25).toFixed(1)} y`;
}

interface PanelProps {
  hash: string;
  faces: ReturnType<typeof useFaces>;
  showBoxes: boolean;
  onShowBoxes: (on: boolean) => void;
  picking: Picking | null;
  onPick: (p: Picking | null) => void;
  onAddRef: (f: Face) => void;
  chosen: number[]; // references of the face being chosen for
}

// The faces of the photo in the side panel: mark the important ones, open the reference picker for each one, or
// (while choosing references for a face of another photo) add one of these faces to it.
export function FacesPanel({ hash, faces, showBoxes, onShowBoxes, picking, onPick, onAddRef, chosen }: PanelProps) {
  const { data, error, busy, rescan, patch } = faces;
  const [err, setErr] = useState("");
  const toggle = (f: Face) =>
    api.markFace(f.id, !f.important).then(
      (r) => patch(f.id, { important: r.important }),
      (e) => setErr(String(e)),
    );
  const elsewhere = picking && picking.hash !== hash;
  const n = data?.faces.length ?? 0;
  return (
    <details className="faces" open={n > 0 || !!elsewhere || undefined}>
      <summary>Faces{data?.scanned ? ` (${n})` : ""}</summary>
      {data && !data.status.available && <p className="muted small">{data.status.reason}</p>}
      {(error || err || data?.error) && <p className="flag">{error || err || data?.error}</p>}
      {busy && <p className="muted small">Looking for faces…</p>}
      {data?.scanned && !n && !busy && <p className="muted small">No faces found.</p>}
      {data?.faces.some((f) => f.sideways) && (
        <p className="flag">Some faces look sideways: turn the photo so that they are upright first.</p>
      )}
      {n > 0 && (
        <>
          <label className="check small">
            <input type="checkbox" checked={showBoxes} onChange={(e) => onShowBoxes(e.target.checked)} />
            Show the faces on the photo (click one to mark it)
          </label>
          <ul className="facelist">
            {data!.faces.map((f) => (
              <li key={f.id} className={(f.important ? "on" : "") + (picking?.face === f.id ? " target" : "")}>
                <img src={faceUrl(f.id)} alt="" loading="lazy" title={quality(f)} />
                <div className="small">
                  {elsewhere ? (
                    chosen.includes(f.id) ? (
                      <span className="muted">✓ chosen</span>
                    ) : (
                      <button
                        className="link"
                        onClick={() => onAddRef(f)}
                        title="Use this face as a reference for the face you are choosing references for"
                      >
                        + Add
                      </button>
                    )
                  ) : (
                    <>
                      <button className={"star" + (f.important ? " on" : "")} onClick={() => toggle(f)} title="Important face">
                        {f.important ? "★" : "☆"}
                      </button>
                      <button
                        className="link"
                        onClick={() => onPick(picking?.face === f.id ? null : { face: f.id, hash })}
                        title="Choose better faces of this person to guide its restoration"
                      >
                        {f.refs.length ? `${f.refs.length} ref.` : "References"}
                      </button>
                    </>
                  )}
                </div>
              </li>
            ))}
          </ul>
        </>
      )}
      {data?.status.available && (data.scanned || data.error) && (
        <button className="link small" onClick={rescan} disabled={busy}>
          Look for faces again
        </button>
      )}
    </details>
  );
}

const WINDOWS: [number, string][] = [
  [3, "±3 days"],
  [30, "±1 month"],
  [365, "±1 year"],
  [1826, "±5 years"],
];

interface PickerProps {
  picking: Picking;
  hash: string; // the photo shown now
  stamp: number; // bumped when a reference was added from another photo
  onGo: (h: string) => void;
  onDone: () => void;
  onChosen: (ids: number[]) => void;
}

// Choosing the references of one face: what is chosen, and the suggestions around its photo.
export function RefPicker({ picking, hash, stamp, onGo, onDone, onChosen }: PickerProps) {
  const [days, setDays] = useState(30);
  const [weak, setWeak] = useState(false);
  const [s, setS] = useState<FaceSuggestions | null>(null);
  const [error, setError] = useState("");
  const [tick, setTick] = useState(0);
  const here = picking.hash === hash;

  useEffect(() => {
    let live = true;
    api.faceSuggestions(picking.face, days, weak).then(
      (r) => {
        if (!live) return;
        setS(r);
        setError("");
        onChosen(r.chosen.map((c) => c.id));
      },
      (e) => live && setError(String(e)),
    );
    return () => {
      live = false;
    };
  }, [picking.face, days, weak, tick, stamp, onChosen]);
  // while photos around are being analysed, the suggestions grow
  useEffect(() => {
    if (!s?.status.queued) return;
    const t = window.setTimeout(() => setTick((n) => n + 1), 1500);
    return () => window.clearTimeout(t);
  }, [s]);

  const chosen = s?.chosen.map((c) => c.id) ?? [];
  const save = (refs: number[]) =>
    api.setRefs(picking.face, refs).then(
      () => setTick((n) => n + 1),
      (e) => setError(String(e)),
    );
  const toggle = (c: FaceSuggestion) =>
    save(chosen.includes(c.id) ? chosen.filter((x) => x !== c.id) : [...chosen, c.id]);
  const analyse = () =>
    api.scanNearby(picking.face, days).then(
      () => setTick((n) => n + 1),
      (e) => setError(String(e)),
    );

  const card = (c: FaceSuggestion, inChosen: boolean) => (
    <li key={c.id} className={"refcard" + (c.chosen ? " on" : "")}>
      <button
        className="refimg"
        onClick={() => toggle(c)}
        title={c.chosen ? "Remove this reference" : "Use this face as a reference"}
      >
        <img src={faceUrl(c.id)} alt="" loading="lazy" />
        {c.chosen && <span className="tick">✓</span>}
        {c.restored && <span className="rest" title="From a restored picture: details may be invented">✦</span>}
      </button>
      <div className="small">
        {inChosen && (
          <>
            <span className={"match " + c.match.replace(" ", "-")} title={`Similarity ${c.similarity}`}>
              {c.match}
            </span>{" "}
          </>
        )}
        <span className="muted">{c.outside ? "chosen" : ago(c.days)}</span>
      </div>
      <div className="small muted">
        {Math.round(c.quality * 100)}%{c.px ? ` · ${c.px} px` : ""}{" "}
        <button className="link" onClick={() => onGo(c.hash)} title="Open its photo">
          ↗
        </button>
        {inChosen && (
          <button className="link" onClick={() => toggle(c)} title="Remove">
            ×
          </button>
        )}
      </div>
    </li>
  );

  const rest = s?.suggestions.filter((c) => !c.chosen) ?? [];
  const people: FaceSuggestion[][] = [];
  for (const c of rest) {
    const last = people[people.length - 1];
    if (last && last[0].person === c.person) last.push(c);
    else people.push([c]);
  }
  return (
    <section className="picker">
      <div className="picker-head">
        <img src={faceUrl(picking.face)} alt="" />
        <div>
          <strong>References for this face</strong>
          <div className="small muted">
            {s ? `Quality ${Math.round(s.face.quality * 100)}%${s.face.px ? ` · ${s.face.px} px wide` : ""}` : ""}
          </div>
          <div className="small">
            {!here && (
              <button className="link" onClick={() => onGo(picking.hash)}>
                Back to its photo
              </button>
            )}{" "}
            <button className="link" onClick={onDone}>
              Done
            </button>
          </div>
        </div>
      </div>
      {error && <p className="flag">{error}</p>}
      <h4>Chosen ({chosen.length} of 8)</h4>
      {chosen.length ? (
        <ul className="refgrid">{s!.chosen.map((c) => card(c, true))}</ul>
      ) : (
        <p className="muted small">
          None yet. Pick 1 to 4 sharp, large faces of the same person, ideally looking the same way. Originals are
          better than restored pictures, whose details may be invented.
        </p>
      )}
      <p className="muted small">
        {here
          ? "Any face of any photo can be chosen too: open that photo (‹ ›, ↗ or the timeline; this choice stays open) and use “+ Add” under its face."
          : "Use “+ Add” under a face of this photo to choose it."}
      </p>
      <h4>Suggested</h4>
      <div className="picker-ctl small">
        <select value={days} onChange={(e) => setDays(Number(e.target.value))} aria-label="Photos taken within">
          {WINDOWS.map(([d, l]) => (
            <option key={d} value={d}>
              {l}
            </option>
          ))}
        </select>
        <label className="check">
          <input type="checkbox" checked={weak} onChange={(e) => setWeak(e.target.checked)} />
          weaker matches
        </label>
      </div>
      {s && (
        <p className="muted small">
          {s.window.dated ? `${s.window.photos} photos in this time` : `${s.window.photos} photos in its folder (no date)`}
          {s.window.unscanned > 0 && !s.status.queued && (
            <>
              {` · ${s.window.unscanned} not analysed yet. `}
              <button className="link" onClick={analyse}>
                Look for faces in them
              </button>
            </>
          )}
          {!!s.status.queued && ` · looking for faces, ${s.status.queued} to go…`}
          {s.status.waiting && ` · waiting: ${s.status.waiting}`}
        </p>
      )}
      {people.length ? (
        people.map((p) => (
          <div key={p[0].person}>
            <div className="small person">
              <span className={"match " + p[0].match.replace(" ", "-")}>{p[0].match}</span>{" "}
              <span className="muted" title={`Similarity with this person: ${p[0].person_similarity}`}>
                · person {p[0].person} · {p.length} {p.length === 1 ? "face" : "faces"}
              </span>
            </div>
            <ul className="refgrid">{p.map((c) => card(c, false))}</ul>
          </div>
        ))
      ) : (
        s && <p className="muted small">No faces of this person found around this photo yet.</p>
      )}
    </section>
  );
}
