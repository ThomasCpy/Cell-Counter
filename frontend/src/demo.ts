// Synthetic backend for the demo build (npm run build:demo); not in the app build
import type {
  Acquisition,
  AnalysisOptions,
  AnalysisResult,
  Api,
  AppStatus,
  Detection,
  DeviceInfo,
  InputSummary,
  JobStatus,
  ModelEntry,
  PreviewOptions,
  Settings,
  TimeTable,
  Timing,
} from "./bridge";

export type Scenario = {
  view: "analysis" | "results" | "settings";
  empty: boolean;
  timing: boolean;
  running: boolean;
  cpu: boolean;
  dark: boolean;
  preview: string[];
};

export function demoScenario(): Scenario {
  const tokens = new Set(window.location.hash.replace(/^#/, "").split(/[,&]/).filter(Boolean));
  return {
    view: tokens.has("results") ? "results" : tokens.has("settings") ? "settings" : "analysis",
    empty: tokens.has("empty"),
    timing: tokens.has("timing"),
    running: tokens.has("running"),
    cpu: tokens.has("cpu"),
    dark: tokens.has("dark"),
    preview: tokens.has("empty") ? [] : ["B02", "C06", "E10"],
  };
}

const scenario = () => demoScenario();
const ROWS = "BCDEFG";
const COLS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const FIELDS = 9;
const FOLDERS = ["D:\\Imaging\\TCH080 HMC3 plate 1 day 0", "D:\\Imaging\\TCH080 HMC3 plate 1 day 1"];

// Day 0 scan, then a second run the next day with two time points
const ACQS: Omit<Acquisition, "images" | "wells">[] = [
  { id: "0||localhost261128091503|0", root: 0, root_name: "TCH080 HMC3 plate 1 day 0", subfolder: "", prefix: "localhost261128091503", t: 0, detected: "2026-11-28T09:15:41", source: "image" },
  { id: "1||localhost261129092207|1", root: 1, root_name: "TCH080 HMC3 plate 1 day 1", subfolder: "", prefix: "localhost261129092207", t: 1, detected: "2026-11-29T09:22:52", source: "image" },
  { id: "1||localhost261129092207|2", root: 1, root_name: "TCH080 HMC3 plate 1 day 1", subfolder: "", prefix: "localhost261129092207", t: 2, detected: "2026-11-29T21:23:10", source: "image" },
];
const DISPLAY = 1024;
const SCALE = DISPLAY / 2048;

function treatmentFor(well: string): string {
  const col = Number(well.slice(1));
  if (col <= 3) return "Vehicle";
  if (col <= 5) return "VNA318 0.1uM";
  if (col <= 7) return "VNA318 1uM";
  if (col <= 9) return "VNA318 10uM";
  return "LPS 100ng/mL + IFNg 10ng/mL";
}

const BASE: Record<string, number> = {
  Vehicle: 230,
  "VNA318 0.1uM": 222,
  "VNA318 1uM": 196,
  "VNA318 10uM": 141,
  "LPS 100ng/mL + IFNg 10ng/mL": 168,
};
const GROWTH: Record<string, number[]> = {
  Vehicle: [1, 1.28, 1.61],
  "VNA318 0.1uM": [1, 1.24, 1.52],
  "VNA318 1uM": [1, 1.12, 1.27],
  "VNA318 10uM": [1, 0.94, 0.86],
  "LPS 100ng/mL + IFNg 10ng/mL": [1, 1.05, 1.09],
};

const wells = ROWS.split("").flatMap((r) => COLS.map((c) => `${r}${String(c).padStart(2, "0")}`));

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seedOf(text: string): number {
  let h = 2166136261;
  for (const ch of text) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  return h >>> 0;
}

type Cell = { x: number; y: number; s: number; r: number };

function cellsFor(well: string, field: string, step = 0): Cell[] {
  const random = rng(seedOf(`${well}-${field}-${step}`));
  const t = treatmentFor(well);
  const n = Math.round(BASE[t] * GROWTH[t][step] * (0.85 + random() * 0.3));
  const out: Cell[] = [];
  for (let i = 0; i < n; i++) {
    const clump = random() < 0.25 && out.length > 0 ? out[Math.floor(random() * out.length)] : null;
    const x = clump ? clump.x + (random() - 0.5) * 34 : 20 + random() * (DISPLAY - 40);
    const y = clump ? clump.y + (random() - 0.5) * 34 : 20 + random() * (DISPLAY - 40);
    out.push({ x, y, s: 0.42 + random() * 0.56, r: 7 + random() * 5 });
  }
  const debris = Math.round(n * 0.35);
  for (let i = 0; i < debris; i++) {
    out.push({ x: random() * DISPLAY, y: random() * DISPLAY, s: 0.06 + random() * 0.4, r: 2 + random() * 2 });
  }
  return out;
}

function detectCells(cells: Cell[], threshold: number, minDistance: number): Cell[] {
  const md = minDistance * SCALE * 2;
  const kept: Cell[] = [];
  for (const c of [...cells].filter((c) => c.s > threshold).sort((a, b) => b.s - a.s)) {
    if (kept.every((k) => Math.hypot(k.x - c.x, k.y - c.y) >= md)) kept.push(c);
  }
  return kept;
}

const images = new Map<string, string>();

function drawField(well: string, field: string, layer: string, step = 0): string {
  const key = `${well}-${field}-${layer}-${step}`;
  const cached = images.get(key);
  if (cached) return cached;
  const canvas = document.createElement("canvas");
  canvas.width = DISPLAY;
  canvas.height = DISPLAY;
  const ctx = canvas.getContext("2d")!;
  const cells = cellsFor(well, field, step);
  if (layer === "probability") {
    ctx.fillStyle = "#f5faff";
    ctx.fillRect(0, 0, DISPLAY, DISPLAY);
    for (const c of cells) {
      const g = ctx.createRadialGradient(c.x, c.y, 0, c.x, c.y, 9);
      g.addColorStop(0, `rgba(0, 119, 204, ${c.s})`);
      g.addColorStop(0.5, `rgba(0, 178, 255, ${c.s * 0.55})`);
      g.addColorStop(1, "rgba(0, 178, 255, 0)");
      ctx.fillStyle = g;
      ctx.fillRect(c.x - 10, c.y - 10, 20, 20);
    }
  } else {
    const bg = ctx.createRadialGradient(DISPLAY * 0.45, DISPLAY * 0.5, 80, DISPLAY / 2, DISPLAY / 2, DISPLAY * 0.75);
    bg.addColorStop(0, "#9a9a9a");
    bg.addColorStop(1, "#7c7c7c");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, DISPLAY, DISPLAY);
    const noise = ctx.getImageData(0, 0, DISPLAY, DISPLAY);
    const random = rng(seedOf(key));
    for (let i = 0; i < noise.data.length; i += 4) {
      const d = (random() - 0.5) * 26;
      noise.data[i] += d;
      noise.data[i + 1] += d;
      noise.data[i + 2] += d;
    }
    ctx.putImageData(noise, 0, 0);
    for (const c of cells) {
      if (c.r < 5) {
        ctx.fillStyle = "rgba(40, 40, 40, 0.5)";
        ctx.beginPath();
        ctx.arc(c.x, c.y, c.r, 0, Math.PI * 2);
        ctx.fill();
        continue;
      }
      const halo = ctx.createRadialGradient(c.x, c.y, c.r * 0.6, c.x, c.y, c.r * 1.5);
      halo.addColorStop(0, "rgba(70, 70, 70, 0.55)");
      halo.addColorStop(0.55, "rgba(235, 235, 235, 0.85)");
      halo.addColorStop(1, "rgba(150, 150, 150, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(c.x, c.y, c.r * 1.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(95, 95, 95, 0.7)";
      ctx.beginPath();
      ctx.ellipse(c.x, c.y, c.r * 0.75, c.r * 0.6, c.x % 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "rgba(60, 60, 60, 0.6)";
      ctx.beginPath();
      ctx.arc(c.x + 1, c.y - 1, c.r * 0.28, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const url = canvas.toDataURL("image/png");
  images.set(key, url);
  return url;
}

const device = (): DeviceInfo =>
  scenario().cpu
    ? {
        state: "done", gpu: false, torch: "2.12.0+cpu", torch_cuda_build: false, cuda: "", cpu: 8,
        onnx_providers: ["CPUExecutionProvider"], reason: "PyTorch CPU build installed. GPU use needs the CUDA build.",
        seconds: 2.1, libraries: [], foreign: [], isolated_path: [], isolated_vars: [],
      }
    : {
        state: "done", gpu: true, name: "NVIDIA GeForce RTX 3060", memory_gb: 12.0, cuda: "12.8",
        torch: "2.12.0+cu128", torch_cuda_build: true, cpu: 24, seconds: 3.4,
        onnx_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        libraries: [
          { name: "cublas64_12.dll", path: "C:\\Apps\\Cell Counter\\_internal\\torch\\lib\\cublas64_12.dll", inside: true },
          { name: "cudart64_12.dll", path: "C:\\Apps\\Cell Counter\\_internal\\torch\\lib\\cudart64_12.dll", inside: true },
          { name: "cudnn64_9.dll", path: "C:\\Apps\\Cell Counter\\_internal\\torch\\lib\\cudnn64_9.dll", inside: true },
          { name: "onnxruntime.dll", path: "C:\\Apps\\Cell Counter\\_internal\\onnxruntime\\capi\\onnxruntime.dll", inside: true },
        ],
        foreign: [],
        isolated_path: ["C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.0\\bin", "C:\\tools\\cudnn\\bin"],
        isolated_vars: ["CUDA_PATH", "CUDA_PATH_V13_0"],
      };

let settings: Settings = {
  theme: "light",
  input_dirs: FOLDERS,
  timing: {},
  output_dir: "C:\\Users\\lab\\Documents\\Cell Counter results\\TCH080 HMC3 plate 1 day 0 and 1 more",
  tecan_path: "D:\\Tecan\\2026-11-28_TCH080_plate1.tdd",
  model_path: "C:\\Apps\\Cell Counter\\models\\Vandria_cell_counter_model_All.pth",
  device: "gpu",
  channel: 0,
  threshold: 0.5,
  min_distance: 5,
  qc_per_well: 10,
  preview_fields: 3,
  batch_size: 0,
  loader_threads: 0,
};

function initialSettings(): Settings {
  const sc = scenario();
  const base = { ...settings, theme: sc.dark ? "dark" : "light", device: sc.cpu ? "cpu" : "gpu" } as Settings;
  return sc.empty ? { ...base, input_dirs: [], output_dir: "", tecan_path: "" } : base;
}

const acquisitions = (): Acquisition[] => ACQS.map((a) => ({ ...a, images: wells.length * FIELDS, wells: wells.length }));

const summary = (folders: string[], channel: number): InputSummary => ({
  folders,
  missing: [],
  duplicates: 0,
  tiff_count: wells.length * FIELDS * ACQS.length * 2 + 4,
  unmatched: 4,
  channels: [
    { channel: 0, images: wells.length * FIELDS * ACQS.length },
    { channel: 1, images: wells.length * FIELDS * ACQS.length },
  ],
  channel,
  images: wells.length * FIELDS * ACQS.length,
  plate: 96,
  wells: wells.map((well) => ({ well, images: FIELDS * ACQS.length })),
  fields_min: FIELDS,
  fields_max: FIELDS,
  acquisitions: acquisitions(),
  suggested_output: `C:\\Users\\lab\\Documents\\Cell Counter results\\${folders[0].split("\\").pop()}${folders.length > 1 ? ` and ${folders.length - 1} more` : ""}`,
});

/** Same rules as counter/timing.py */
function resolve(timing: Timing): TimeTable {
  const given = timing.rows ?? {};
  const all = acquisitions();
  const included = all.filter((a) => given[a.id]?.include ?? true);
  const detected = included.map((a) => a.detected).filter(Boolean).sort();
  const zero = timing.zero || detected[0] || "";
  const rows = all.map((a) => {
    const entry = given[a.id] ?? {};
    const include = entry.include ?? true;
    if (typeof entry.hours === "number") return { ...a, include, hours: entry.hours, hours_source: "manual" as const };
    if (a.detected && zero) {
      const h = Math.round(((new Date(a.detected).getTime() - new Date(zero).getTime()) / 3600000) * 100) / 100;
      return { ...a, include, hours: h, hours_source: "detected" as const };
    }
    return { ...a, include, hours: null, hours_source: "" as const };
  });
  const chosen = rows.filter((r) => r.include);
  return {
    zero: zero ? zero.slice(0, 19) : "",
    zero_source: timing.zero ? "user" : zero ? "first" : "",
    rows,
    included: chosen.length,
    missing: chosen.filter((r) => r.hours === null).length,
  };
}

const models: ModelEntry[] = [
  {
    name: "Vandria_cell_counter_model_All", folder: "C:\\Apps\\Cell Counter\\models", formats: ["pth", "onnx"],
    paths: { pth: "C:\\Apps\\Cell Counter\\models\\Vandria_cell_counter_model_All.pth" },
    path: "C:\\Apps\\Cell Counter\\models\\Vandria_cell_counter_model_All.pth", size_mb: 29.4,
  },
  {
    name: "Vandria_cell_counter_model_morphology_HMC3", folder: "C:\\Apps\\Cell Counter\\models", formats: ["pth", "onnx"],
    paths: { pth: "C:\\Apps\\Cell Counter\\models\\Vandria_cell_counter_model_morphology_HMC3.pth" },
    path: "C:\\Apps\\Cell Counter\\models\\Vandria_cell_counter_model_morphology_HMC3.pth", size_mb: 29.4,
  },
];

type DemoJob = { kind: string; started: number; ms: number; total: number; result: unknown };
const jobs = new Map<string, DemoJob>();
let previewFields: { well: string; field: string; time: number; step: number }[] = [];
let lastResult: AnalysisResult | null = null;

function makeResult(opts: AnalysisOptions): AnalysisResult {
  const table = resolve(opts.timing ?? {});
  const rows = table.rows.filter((r) => r.include).sort((a, b) => (a.hours ?? 0) - (b.hours ?? 0));
  const ws = wells.map((well) => {
    const t = treatmentFor(well);
    const random = rng(seedOf(well));
    const counts: Record<string, number> = {};
    rows.forEach((r) => {
      const i = ACQS.findIndex((a) => a.id === r.id);
      counts[r.id] = Math.round(BASE[t] * FIELDS * GROWTH[t][i] * (0.9 + random() * 0.2) * (0.5 / opts.threshold) ** 0.15);
    });
    return { well, treatment: t, fields: FIELDS * rows.length, counts };
  });
  const out = opts.output_dir;
  const total = wells.length * FIELDS * rows.length;
  return {
    stopped: false, done: total, total, counted: total, unreadable: 0, seconds: 61.4, rate: 26.4,
    engine: "PyTorch, NVIDIA GeForce RTX 3060", output_dir: out, qc_dir: `${out}\\QC`, qc_images: 600,
    acquisitions: rows.map((r) => ({ id: r.id, label: `${Number((r.hours ?? 0).toFixed(2))} h`, hours: r.hours ?? 0 })),
    wells: ws, plots: rows.length > 1,
    files: [
      "cell_counts.xlsx", "cell_count_over_time.png", "cell_count_over_time_normalized.png",
      "cell_count_per_well_faceted.png", "cell_count_per_well_faceted_normalized.png", "run_settings.json",
    ].map((f) => `${out}\\${f}`),
  };
}

/** Counts so far: acquisitions in order, wells in order, fields in order */
function liveCounts(result: AnalysisResult, done: number) {
  const counts: Record<string, Record<string, number>> = {};
  const fields: Record<string, Record<string, number>> = {};
  const perAcq = wells.length * FIELDS;
  const acqs = result.acquisitions ?? [];
  const index = Math.min(acqs.length - 1, Math.floor(done / perAcq));
  acqs.slice(0, index + 1).forEach((a, i) => {
    const imagesDone = i < index ? perAcq : done - index * perAcq;
    counts[a.id] = {};
    fields[a.id] = {};
    for (const w of result.wells ?? []) {
      const k = wells.indexOf(w.well);
      const f = Math.max(0, Math.min(FIELDS, imagesDone - k * FIELDS));
      if (!f) continue;
      counts[a.id][w.well] = Math.round((w.counts[a.id] * f) / FIELDS);
      fields[a.id][w.well] = f;
    }
  });
  const current = acqs[index]?.id ?? "";
  const rem = done - index * perAcq;
  return { live: { counts, fields }, acquisition: current, well: wells[Math.min(wells.length - 1, Math.floor(rem / FIELDS))] };
}

const wait = <T,>(value: T, ms = 60) => new Promise<T>((resolve) => setTimeout(() => resolve(value), ms));

export const demoApi: Api = {
  app_status: () =>
    wait<AppStatus>({
      version: "0.1.0", frozen: true, device: device(), settings: initialSettings(),
      result: scenario().view === "results" ? makeResult({ ...settings } as unknown as AnalysisOptions) : lastResult,
      running: "",
    }),
  device_status: () => wait(device()),
  device_check: () => wait(device(), 400),
  settings_save: (partial) => {
    settings = { ...settings, ...partial };
    return wait(settings, 5);
  },
  choose_folder: () => wait({ path: FOLDERS[0] }),
  choose_file: (kind) =>
    wait({ path: kind === "tecan" ? "D:\\Tecan\\2026-11-28_TCH080_plate1.tdd" : models[1].path }),
  folder_check: (path) =>
    wait(/^[a-z]+:\/\//i.test(path.trim()) ? { error: "Web links not supported. Use a local or network folder path." } : { path: path.trim().replace(/^"|"$/g, "") }),
  scan_input: (folders, channel) => wait(folders.length ? summary(folders, channel) : { ...summary(FOLDERS, channel), error: "No image folder." }, 250),
  input_summary: (channel) => wait(summary(settings.input_dirs, channel)),
  time_table: (_channel, timing) => wait(resolve(timing), 10),
  output_check: () => wait({ exists: true, results: false }),
  tecan_read: () => {
    const map = Object.fromEntries(wells.map((w) => [w, treatmentFor(w)]));
    return wait({ wells: wells.length, treatments: [...new Set(Object.values(map))].sort(), map });
  },
  models: () => wait({ models }),
  open_path: () => wait({ ok: true }),
  preview_start: (opts: PreviewOptions) => {
    const id = `p${Date.now()}`;
    const chosen = ACQS.filter((a) => opts.acquisitions.includes(a.id));
    previewFields = [...opts.wells].sort().flatMap((well) =>
      (chosen.length ? chosen : ACQS.slice(0, 1)).flatMap((acq) => {
        const random = rng(seedOf(`${well}-${acq.id}`));
        const picks = new Set<number>();
        while (picks.size < Math.min(opts.per_well, FIELDS)) picks.add(Math.floor(random() * FIELDS));
        return [...picks].sort((a, b) => a - b).map((f) => ({ well, field: String(f).padStart(2, "0"), time: acq.t, step: ACQS.indexOf(acq) }));
      }));
    jobs.set(id, { kind: "preview", started: Date.now(), ms: 1400, total: previewFields.length, result: { stopped: false, fields: previewFields.length, skipped: 0, seconds: 1.4, engine: "PyTorch, NVIDIA GeForce RTX 3060" } });
    return wait({ job: id });
  },
  preview_detect: (threshold, minDistance, index): Promise<Detection> => {
    const fields = previewFields.map((f, i) => {
      const kept = detectCells(cellsFor(f.well, f.field, f.step), threshold, minDistance);
      return { index: i, well: f.well, field: f.field, time: f.time, acquisition: ACQS[f.step].id, subfolder: "", file: `${ACQS[f.step].prefix}_${f.time ? `t00${f.time}` : ""}${f.well}f${f.field}d0.TIFF`, count: kept.length, treatment: treatmentFor(f.well), kept };
    });
    const byWell = new Map<string, { well: string; acquisition: string; treatment: string; fields: number; count: number; mean: number }>();
    for (const f of fields) {
      const key = `${f.well}|${f.acquisition}`;
      const e = byWell.get(key) ?? { well: f.well, acquisition: f.acquisition, treatment: f.treatment, fields: 0, count: 0, mean: 0 };
      e.fields += 1;
      e.count += f.count;
      e.mean = Math.round((e.count / e.fields) * 10) / 10;
      byWell.set(key, e);
    }
    const shown = fields[index] ?? fields[0];
    return wait({
      fields: fields.map(({ kept: _kept, ...rest }) => rest),
      wells: [...byWell.values()],
      points: (shown?.kept ?? []).map((c) => [Math.round(c.x * 10) / 10, Math.round(c.y * 10) / 10] as [number, number]),
      width: DISPLAY,
      height: DISPLAY,
    }, 20);
  },
  preview_image: (index, layer) => {
    const f = previewFields[index];
    return wait(f ? { src: drawField(f.well, f.field, layer, f.step), width: DISPLAY, height: DISPLAY } : { src: "", width: 0, height: 0, error: "No preview field." });
  },
  analysis_start: (opts) => {
    const id = `a${Date.now()}`;
    lastResult = makeResult(opts);
    jobs.set(id, { kind: "analysis", started: Date.now() - 26000, ms: 64000, total: lastResult.total, result: lastResult });
    return wait({ job: id });
  },
  job_status: (id): Promise<JobStatus> => {
    const job = jobs.get(id);
    if (!job) return wait({ state: "unknown", done: 0, total: 0, info: {}, seconds: 0, error: "Job not found." });
    const elapsed = Date.now() - job.started;
    const done = Math.min(job.total, Math.floor((elapsed / job.ms) * job.total));
    const running = elapsed < job.ms;
    const live = job.kind === "analysis" ? liveCounts(job.result as AnalysisResult, done) : null;
    return wait({
      kind: job.kind, state: running ? "running" : "done", done, total: job.total, seconds: elapsed / 1000,
      info: live ? { step: "Counting", batch: 12, rate: 25.3, unreadable: 0, ...live } : { step: done ? "Model" : "Loading model" },
      result: running ? undefined : job.result,
    }, 10);
  },
  job_stop: (id) => {
    jobs.delete(id);
    return wait({ state: "stopped", done: 0, total: 0, info: {}, seconds: 0 });
  },
};
