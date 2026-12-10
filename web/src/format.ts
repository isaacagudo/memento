// Display helpers. Dates from the API are local wall-clock strings 'YYYY-MM-DD HH:MM:SS': they are
// formatted as they are, never converted through a time zone.

const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];
const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

export const monthName = (m: number) => MONTHS[m - 1];

export function monthLabel(month: string): string {
  const [y, m] = month.split("-").map(Number);
  return `${MONTHS[m - 1]} ${y}`;
}

export function dayLabel(day: string): string {
  const [y, m, d] = day.split("-").map(Number);
  const wd = new Date(Date.UTC(y, m - 1, d)).getUTCDay();
  return `${WEEKDAYS[wd]} ${d} ${MONTHS[m - 1].slice(0, 3)}`;
}

export function dateLabel(date: string | null, source: string | null): string {
  if (!date) return "No date";
  const [day, time] = date.split(" ");
  const [y, m, d] = day.split("-").map(Number);
  const base = `${d} ${MONTHS[m - 1]} ${y}`;
  // A date from a file name has no time of day; a modification date is only approximate (ADR 0010).
  if (source === "mtime") return `≈ ${base}`;
  return source === "filename" || !time ? base : `${base}, ${time}`;
}

export const DATE_SOURCES: Record<string, string> = {
  exif_original: "EXIF DateTimeOriginal",
  exif_digitized: "EXIF DateTimeDigitized",
  exif_datetime: "EXIF DateTime",
  quicktime: "QuickTime creation date (local)",
  video_utc: "video creation time (UTC)",
  filename: "file name",
  exif: "EXIF",
  video_metadata: "video metadata",
  mtime: "file modification date",
};

// How the timeline placed an asset, for the viewer (ADR 0008, 0010).
export const PLACED_BY: Record<string, string> = {
  filename: "a date in a file name",
  mtime: "the oldest modification date of its copies, skipping days when many files were copied (approximate)",
};

export function bytes(n: number | null | undefined): string {
  if (n == null) return "";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = n;
  while (v >= 1000 && i < u.length - 1) {
    v /= 1000;
    i++;
  }
  return `${v.toFixed(v < 10 && i ? 1 : 0)} ${u[i]}`;
}

export function duration(s: number | null | undefined): string {
  if (s == null) return "";
  const t = Math.round(s);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const sec = String(t % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

export function timestamp(ts: number | null | undefined): string {
  if (ts == null) return "";
  const d = new Date(ts * 1000);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

export const count = (n: number) => n.toLocaleString("en-US");

export const QUEUE_LABELS: Record<string, [string, string]> = {
  no_date: ["No date", "No date in the content, in any file name or in a usable modification date"],
  filename_date: ["Date from file name only", "No date inside the file; placed by a date in a file name"],
  approx_date: [
    "Approximate date",
    "No date inside the file or its names; placed by the oldest modification date of its copies",
  ],
  suspicious_date: ["Suspicious date", "A placeholder (1 January, midnight) or an impossible date"],
  no_location: ["No location", "No GPS in the photo or video"],
  unreadable: ["Not fully read", "archivero could not read it completely (error, or a missing decoder)"],
  near_duplicates: ["Near duplicates", "Photos with a resized or recompressed version of the same picture elsewhere"],
};

// Automatic rotation from faces (ADR 0021): queue label and tooltip.
export const ROTATION_LABELS: Record<string, [string, string]> = {
  turned_by_faces: ["Turned by faces", "Turned automatically because their faces were sideways or upside down"],
  check_rotation: [
    "Check rotation",
    "A turn suggested, not applied: the faces disagree, or the run was told to only suggest",
  ],
};

// Photos that need an improvement (ADR 0022): queue label and tooltip, and the reasons the measures suggest.
export const QUALITY_QUEUE: [string, string] = [
  "Needs improvement",
  "MUSIQ rates the photo under your cut-off (blurred, shaken, small, compressed, dark…), or you marked it so",
];
export const QUALITY_REASONS: Record<string, string> = {
  small: "small: enlarge",
  compressed: "heavily compressed",
  dark: "dark",
  burnt: "burnt highlights (white sky or wall)",
  blurred: "probably blurred or shaken",
};

export function megapixels(w: number | null, h: number | null): string {
  if (!w || !h) return "";
  const mp = (w * h) / 1e6;
  return `${w} × ${h} (${mp < 1 ? mp.toFixed(2) : mp.toFixed(1)} MP)`;
}
