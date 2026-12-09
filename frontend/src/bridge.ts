// Calls to the Python Api class in app.py through window.pywebview.api
import { demoApi } from "./demo";

export type Settings = {
  theme: "light" | "dark" | "system";
  input_dirs: string[];
  timing: Timing;
  output_dir: string;
  tecan_path: string;
  model_path: string;
  device: "gpu" | "cpu";
  channel: number;
  threshold: number;
  min_distance: number;
  qc_per_well: number;
  preview_fields: number;
  batch_size: number;
  loader_threads: number;
};

export type Library = { name: string; path: string; inside: boolean };

export type DeviceInfo = {
  state: "running" | "done";
  gpu?: boolean;
  name?: string;
  memory_gb?: number;
  cuda?: string;
  torch?: string;
  torch_cuda_build?: boolean;
  onnx_providers?: string[];
  cpu?: number;
  reason?: string;
  seconds?: number;
  libraries?: Library[];
  foreign?: string[];
  isolated_path?: string[];
  isolated_vars?: string[];
  error?: string;
};

export type WellInfo = { well: string; images: number };

export type Acquisition = {
  id: string;
  root: number;
  root_name: string;
  subfolder: string;
  prefix: string;
  t: number;
  images: number;
  wells: number;
  detected: string;
  source: "image" | "name" | "";
};

export type InputSummary = {
  folders: string[];
  missing: string[];
  duplicates: number;
  tiff_count: number;
  unmatched: number;
  channels: { channel: number; images: number }[];
  channel: number;
  images: number;
  plate: 96 | 384;
  wells: WellInfo[];
  fields_min: number;
  fields_max: number;
  acquisitions: Acquisition[];
  suggested_output?: string;
  error?: string;
};

/** Stored per input: time zero and per acquisition edits */
export type Timing = {
  zero?: string;
  rows?: Record<string, { hours?: number | null; include?: boolean }>;
};

export type TimeRow = Acquisition & {
  include: boolean;
  hours: number | null;
  hours_source: "manual" | "detected" | "single" | "";
};

export type TimeTable = {
  zero: string;
  zero_source: "user" | "first" | "";
  rows: TimeRow[];
  included: number;
  missing: number;
  error?: string;
};

export type TecanInfo = { wells: number; treatments: string[]; map?: Record<string, string>; error?: string };

export type ModelEntry = {
  name: string;
  folder: string;
  formats: string[];
  paths: Record<string, string>;
  path: string;
  size_mb: number;
};

export type FieldRow = {
  index: number;
  well: string;
  field: string;
  time: number;
  acquisition: string;
  subfolder: string;
  file: string;
  count: number;
  treatment: string;
};

export type WellRow = { well: string; acquisition: string; treatment: string; fields: number; count: number; mean: number };

export type Detection = {
  fields: FieldRow[];
  wells: WellRow[];
  points: [number, number][];
  width: number;
  height: number;
};

export type ImageData = { src: string; width: number; height: number; error?: string };

export type ResultWell = { well: string; treatment: string; fields: number; counts: Record<string, number> };

export type AnalysisResult = {
  stopped: boolean;
  done: number;
  total: number;
  counted?: number;
  unreadable?: number;
  seconds: number;
  rate?: number;
  engine?: string;
  output_dir: string;
  qc_dir?: string;
  qc_images?: number;
  files: string[];
  acquisitions?: { id: string; label: string; hours: number }[];
  wells?: ResultWell[];
  plots?: boolean;
};

export type JobStatus = {
  kind?: string;
  state: "running" | "done" | "failed" | "stopped" | "unknown";
  done: number;
  total: number;
  info: {
    step?: string;
    well?: string;
    acquisition?: string;
    batch?: number;
    rate?: number;
    unreadable?: number;
    /** Cells and fields per acquisition and well, counted so far */
    live?: { counts: Record<string, Record<string, number>>; fields: Record<string, Record<string, number>> };
  };
  seconds: number;
  result?: unknown;
  error?: string;
};

export type AppStatus = {
  version: string;
  frozen: boolean;
  device: DeviceInfo;
  settings: Settings;
  result: AnalysisResult | null;
  running: string;
};

export type PreviewOptions = {
  model_path: string;
  device: string;
  batch_size: number;
  channel: number;
  wells: string[];
  per_well: number;
  acquisitions: string[];
};

export type AnalysisOptions = {
  model_path: string;
  device: string;
  batch_size: number;
  loader_threads: number;
  channel: number;
  threshold: number;
  min_distance: number;
  qc_per_well: number;
  output_dir: string;
  timing: Timing;
};

type Started = { job?: string; error?: string };

export type Api = {
  app_status: () => Promise<AppStatus>;
  device_status: () => Promise<DeviceInfo>;
  device_check: () => Promise<DeviceInfo>;
  settings_save: (partial: Partial<Settings>) => Promise<Settings>;
  choose_folder: (start: string) => Promise<{ path: string }>;
  choose_file: (kind: string, start: string) => Promise<{ path: string }>;
  folder_check: (path: string) => Promise<{ path?: string; error?: string }>;
  scan_input: (folders: string[], channel: number) => Promise<InputSummary>;
  input_summary: (channel: number) => Promise<InputSummary>;
  time_table: (channel: number, timing: Timing) => Promise<TimeTable>;
  output_check: (folder: string) => Promise<{ exists: boolean; results: boolean }>;
  tecan_read: (path: string) => Promise<TecanInfo>;
  models: (extra: string) => Promise<{ models: ModelEntry[] }>;
  open_path: (path: string) => Promise<{ ok?: boolean; error?: string }>;
  preview_start: (opts: PreviewOptions) => Promise<Started>;
  preview_detect: (threshold: number, minDistance: number, index: number) => Promise<Detection>;
  preview_image: (index: number, layer: string) => Promise<ImageData>;
  analysis_start: (opts: AnalysisOptions) => Promise<Started>;
  job_status: (job: string) => Promise<JobStatus>;
  job_stop: (job: string) => Promise<JobStatus>;
};

declare global {
  interface Window {
    pywebview?: { api: Api };
  }
}

export function api(): Api | null {
  if (window.pywebview?.api) return window.pywebview.api;
  if (import.meta.env.MODE === "demo") return demoApi;
  return null;
}

/** Resolves when the bridge is ready, or with null outside the app */
export function whenReady(): Promise<Api | null> {
  const now = api();
  if (now) return Promise.resolve(now);
  return new Promise((resolve) => {
    const done = () => resolve(api());
    window.addEventListener("pywebviewready", done, { once: true });
    setTimeout(done, 3000);
  });
}

/** Polls a job until it ends; onTick receives each status */
export function follow(job: string, onTick: (s: JobStatus) => void, every = 400): () => void {
  let stopped = false;
  const tick = async () => {
    const bridge = api();
    if (stopped || !bridge) return;
    const status = await bridge.job_status(job);
    onTick(status);
    if (status.state === "running" && !stopped) setTimeout(tick, every);
  };
  tick();
  return () => {
    stopped = true;
  };
}

export const num = (n: number | undefined | null, digits = 0) =>
  n === undefined || n === null || Number.isNaN(n)
    ? "not measured"
    : n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export function duration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "not known";
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${String(s % 60).padStart(2, "0")} s`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

export const baseName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path;

/** "2024-11-19T08:14:27" as "19 Nov 2024, 08:14" */
export function when(iso: string): string {
  if (!iso) return "not found";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const day = d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
  const time = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  return `${day}, ${time}`;
}

export const hoursText = (h: number | null | undefined) =>
  h === null || h === undefined ? "not set" : `${Number(h.toFixed(2))} h`;
