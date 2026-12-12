// A video in the viewer with its strip (ADR 0026): the small frames memento read once from the video, a bar with
// the moments a search found, and a click on a frame or a moment to jump there. Starts at a search result's moment.

import { useEffect, useRef, useState } from "react";
import { api, frameUrl, Moment, originalUrl, Strip, thumbUrl } from "./api";
import { duration } from "./format";

interface Props {
  hash: string;
  length: number | null; // seconds, from the catalog
  start?: number | null;
  moments?: Moment[];
  onSimilar?: (hash: string, t?: number) => void;
}

export function VideoStage({ hash, length, start, moments, onSimilar }: Props) {
  const video = useRef<HTMLVideoElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const [frames, setFrames] = useState<Strip | null>(null);
  const [now, setNow] = useState(start ?? 0);

  useEffect(() => {
    let live = true;
    setFrames(null);
    api.strip(hash).then(
      (s) => live && setFrames(s),
      () => live && setFrames(null), // no strip yet: just the video
    );
    return () => {
      live = false;
    };
  }, [hash]);

  // a new start for the same video (another moment chosen from the results)
  useEffect(() => {
    const v = video.current;
    if (v && start != null && v.readyState >= 1) v.currentTime = start;
  }, [start]);

  const seek = (t: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = t;
    setNow(t);
  };

  const list = frames?.frames ?? [];
  const total = length || (list.length ? list[list.length - 1].t + 1 : 0);
  const current = list.length ? list.reduce((best, f) => (f.t <= now + 0.01 ? f : best), list[0]) : null;
  const inMoment = (t: number) => (moments ?? []).some((m) => t >= m.start - 0.01 && t <= m.end + 0.01);

  // keep the current frame in view in the strip
  useEffect(() => {
    if (!current || !strip.current) return;
    const el = strip.current.querySelector<HTMLElement>(`[data-idx="${current.idx}"]`);
    el?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [current]);

  return (
    <div className="video-stage">
      <video
        key={hash}
        ref={video}
        src={originalUrl(hash)}
        poster={thumbUrl(hash)}
        controls
        autoPlay={false}
        onLoadedMetadata={() => {
          if (start != null && video.current) video.current.currentTime = start;
        }}
        onTimeUpdate={() => video.current && setNow(video.current.currentTime)}
      />
      {(list.length > 0 || (moments && moments.length > 0)) && (
        <div className="video-strip">
          {total > 0 && moments && moments.length > 0 && (
            <div className="moment-bar" title="Moments that match the search">
              {moments.map((m) => (
                <button
                  key={m.frame}
                  className="moment"
                  style={{
                    left: `${(100 * m.start) / total}%`,
                    width: `max(6px, ${(100 * Math.max(m.end - m.start, 0.5)) / total}%)`,
                  }}
                  title={`${duration(m.start)} to ${duration(m.end)} · margin ${m.score.toFixed(3)}`}
                  onClick={() => seek(m.at)}
                />
              ))}
              <span className="playhead" style={{ left: `${(100 * now) / total}%` }} />
            </div>
          )}
          {list.length > 0 && (
            <div className="frames" ref={strip}>
              {list.map((f) => (
                <button
                  key={f.idx}
                  data-idx={f.idx}
                  className={"frame" + (current?.idx === f.idx ? " on" : "") + (inMoment(f.t) ? " hit" : "")}
                  title={duration(f.t)}
                  onClick={() => seek(f.t)}
                >
                  <img src={frameUrl(hash, f.idx)} loading="lazy" alt="" draggable={false} />
                </button>
              ))}
            </div>
          )}
          <div className="strip-foot muted small">
            {frames && (
              <span>
                {list.length} frames,{" "}
                {frames.plan === "keyframes" ? "the video's keyframes" : "one a second"} · quick pass
              </span>
            )}
            {onSimilar && list.length > 0 && (
              <button className="link" onClick={() => onSimilar(hash, Math.round(now * 10) / 10)}>
                Find photos and videos like this moment ({duration(now)})
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
