import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Clock, Cpu, FolderOpen, Play, Plus, Square, X, Zap } from "lucide-react";
import {
  api,
  duration,
  follow,
  hoursText,
  num,
  type AnalysisResult,
  type Detection,
  type DeviceInfo,
  type InputSummary,
  type JobStatus,
  type ModelEntry,
  type Settings,
  type TecanInfo,
  type TimeRow,
  type TimeTable,
  type Timing,
} from "../bridge";
import { Button, Card, Field, PathField, PrimaryButton, ProgressBar, Segmented, Slider, Stat, Stepper, Warn } from "./controls";
import { PlatePicker } from "./PlateMap";
import { PreviewViewer } from "./PreviewViewer";
import { RunCounts, type RunAcquisition } from "./RunCounts";
import { TimePoints } from "./TimePoints";

// Same limit as MAX_FIELDS in counter/preview.py: each field keeps its probability map in RAM
const MAX_PREVIEW_FIELDS = 96;

type Props = {
  device: DeviceInfo;
  settings: Settings;
  onSettings: (partial: Partial<Settings>) => void;
  onResult: (result: AnalysisResult) => void;
  onOpenResults: () => void;
  autoPreview?: string[];
  autoRun?: boolean;
  autoTiming?: boolean;
};

/** Included acquisitions in time order, for selectors */
const ordered = (rows: TimeRow[]) =>
  rows.filter((r) => r.include).sort((a, b) => (a.hours ?? Infinity) - (b.hours ?? Infinity) || a.t - b.t);

const acqLabel = (r: TimeRow) => `${hoursText(r.hours)}, ${r.prefix} t${r.t}`;

export function Analysis({ device, settings, onSettings, onResult, onOpenResults, autoPreview, autoRun, autoTiming }: Props) {
  const s = settings;
  const [input, setInput] = useState<InputSummary | null>(null);
  const [scanning, setScanning] = useState(false);
  const [inputError, setInputError] = useState("");
  const [pasted, setPasted] = useState("");
  const [pasteError, setPasteError] = useState("");
  const [timeTable, setTimeTable] = useState<TimeTable | null>(null);
  const [timeOpen, setTimeOpen] = useState(false);
  const [tecan, setTecan] = useState<TecanInfo | null>(null);
  const [tecanError, setTecanError] = useState("");
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [outputState, setOutputState] = useState<{ exists: boolean; results: boolean } | null>(null);

  const [wells, setWells] = useState<Set<string>>(new Set());
  const [acqs, setAcqs] = useState<string[]>([]);
  const [previewStatus, setPreviewStatus] = useState<JobStatus | null>(null);
  const [previewKey, setPreviewKey] = useState("");
  const [previewError, setPreviewError] = useState("");
  const [runId, setRunId] = useState(0);
  const [detection, setDetection] = useState<Detection | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [fieldIndex, setFieldIndex] = useState(0);

  const [job, setJob] = useState<{ id: string; status: JobStatus | null } | null>(null);
  const [runError, setRunError] = useState("");
  const [lastRun, setLastRun] = useState<AnalysisResult | null>(null);
  const [panel, setPanel] = useState<"wells" | "counts">("wells");
  const [runAcqs, setRunAcqs] = useState<RunAcquisition[]>([]);

  const gpuChecked = device.state === "done";
  const gpuReady = gpuChecked && !!device.gpu;
  const effectiveDevice: "gpu" | "cpu" | null = !gpuChecked ? null : s.device === "gpu" && gpuReady ? "gpu" : "cpu";
  const analysisRunning = job?.status?.state === "running" || (job !== null && job.status === null);
  const previewRunning = previewStatus?.state === "running";
  const model = models.find((m) => m.path === s.model_path) ?? null;

  // Initial load: models, last input folders, Tecan file, output folder
  const loaded = useRef(false);
  useEffect(() => {
    if (loaded.current) return;
    loaded.current = true;
    const bridge = api();
    if (!bridge) return;
    bridge.models(s.model_path).then(({ models: found }) => {
      setModels(found);
      if (!found.some((m) => m.path === s.model_path) && found.length) onSettings({ model_path: found[0].path });
    });
    if (s.input_dirs.length) scanFolders(s.input_dirs, false);
    if (s.tecan_path) readTecan(s.tecan_path);
  }, []);

  useEffect(() => {
    if (!s.output_dir) return setOutputState(null);
    api()?.output_check(s.output_dir).then(setOutputState);
  }, [s.output_dir, lastRun]);

  // Time table follows the input, the channel and the timing edits
  useEffect(() => {
    if (!input) return setTimeTable(null);
    api()?.time_table(s.channel, s.timing).then((t) => setTimeTable(t.error ? null : t));
  }, [input, s.channel, s.timing]);

  // Test-well acquisition: first included one when the current one is gone
  useEffect(() => {
    const rows = ordered(timeTable?.rows ?? []);
    const ids = rows.map((r) => r.id);
    setAcqs((current) => {
      const kept = ids.filter((id) => current.includes(id));
      return kept.length ? kept : ids.slice(0, 1);
    });
  }, [timeTable]);

  async function scanFolders(folders: string[], changed: { output: boolean; timing?: Timing } | false) {
    const bridge = api();
    if (!bridge) return;
    if (changed) onSettings({ input_dirs: folders, ...(changed.timing ? { timing: changed.timing } : {}) });
    setDetection(null);
    setPreviewKey("");
    if (!folders.length) {
      setInput(null);
      setInputError("");
      return;
    }
    setScanning(true);
    setInputError("");
    try {
      const found = await bridge.scan_input(folders, s.channel);
      if (found.error) {
        setInput(null);
        setInputError(found.error);
        return;
      }
      setInput(found);
      const present = new Set(found.wells.map((w) => w.well));
      setWells((current) => new Set([...current].filter((w) => present.has(w))));
      if ((changed && changed.output) || !s.output_dir) onSettings({ output_dir: found.suggested_output ?? "" });
    } finally {
      setScanning(false);
    }
  }

  function addFolder(path: string) {
    const list = s.input_dirs;
    if (list.some((f) => f.toLowerCase() === path.toLowerCase())) return;
    // A new folder set starts with no time edits; one more folder keeps them
    scanFolders([...list, path], { output: list.length === 0, timing: list.length === 0 ? {} : undefined });
  }

  function removeFolder(path: string) {
    // Acquisition ids hold the folder position, so time edits reset
    scanFolders(s.input_dirs.filter((f) => f !== path), { output: false, timing: {} });
  }

  async function addPasted() {
    const bridge = api();
    if (!bridge || !pasted.trim()) return;
    const checked = await bridge.folder_check(pasted);
    if (checked.error || !checked.path) {
      setPasteError(checked.error ?? "Folder not found.");
      return;
    }
    setPasteError("");
    setPasted("");
    addFolder(checked.path);
  }

  async function readTecan(path: string) {
    const bridge = api();
    if (!bridge) return;
    setTecanError("");
    const info = await bridge.tecan_read(path);
    if (info.error) {
      setTecan(null);
      setTecanError(info.error);
    } else {
      setTecan(path ? info : null);
    }
  }

  async function chooseInput() {
    const chosen = await api()?.choose_folder(s.input_dirs[s.input_dirs.length - 1] ?? "");
    if (chosen?.path) addFolder(chosen.path);
  }

  async function chooseOutput() {
    const chosen = await api()?.choose_folder(s.output_dir || s.input_dirs[0] || "");
    if (chosen?.path) onSettings({ output_dir: chosen.path });
  }

  async function chooseTecan() {
    const chosen = await api()?.choose_file("tecan", s.tecan_path || s.input_dirs[0] || "");
    if (chosen?.path) {
      onSettings({ tecan_path: chosen.path });
      readTecan(chosen.path);
    }
  }

  async function chooseModel() {
    const chosen = await api()?.choose_file("model", s.model_path);
    if (!chosen?.path) return;
    const { models: found } = (await api()?.models(chosen.path)) ?? { models: [] };
    setModels(found);
    const entry = found.find((m) => Object.values(m.paths).includes(chosen.path));
    onSettings({ model_path: entry?.path ?? chosen.path });
  }

  async function setChannel(channel: number) {
    onSettings({ channel });
    if (!input) return;
    const found = await api()?.input_summary(channel);
    if (found && !found.error) setInput({ ...found, suggested_output: input.suggested_output });
  }

  // Preview
  const keyNow = JSON.stringify({
    model: s.model_path, device: effectiveDevice, channel: s.channel,
    wells: [...wells].sort(), per_well: s.preview_fields, acqs,
  });
  const stale = detection !== null && previewKey !== keyNow;

  const runPreview = useCallback(async (selected?: string[], times?: string[]) => {
    const bridge = api();
    if (!bridge || !effectiveDevice) return;
    const chosen = selected ?? [...wells];
    const timesChosen = times ?? acqs;
    setPreviewError("");
    const started = await bridge.preview_start({
      model_path: s.model_path, device: effectiveDevice, batch_size: s.batch_size, channel: s.channel,
      wells: chosen, per_well: s.preview_fields, acquisitions: timesChosen,
    });
    if (started.error || !started.job) {
      setPreviewError(started.error ?? "Preview not started.");
      return;
    }
    const key = JSON.stringify({
      model: s.model_path, device: effectiveDevice, channel: s.channel,
      wells: [...chosen].sort(), per_well: s.preview_fields, acqs: timesChosen,
    });
    setPreviewStatus({ state: "running", done: 0, total: 0, info: { step: "Loading model" }, seconds: 0 });
    follow(started.job, async (status) => {
      setPreviewStatus(status);
      if (status.state === "done") {
        const found = await api()?.preview_detect(s.threshold, s.min_distance, 0);
        setFieldIndex(0);
        setPreviewKey(key);
        setRunId((n) => n + 1);
        if (found) setDetection(found);
      } else if (status.state === "failed") {
        setPreviewError(status.error ?? "Preview failed.");
      }
    });
  }, [wells, effectiveDevice, s.model_path, s.batch_size, s.channel, s.preview_fields, s.threshold, s.min_distance, acqs]);

  // Live detection: threshold, minimum distance and field change re-run peaks only
  useEffect(() => {
    if (!detection || previewRunning) return;
    let live = true;
    setDetecting(true);
    const timer = setTimeout(async () => {
      const found = await api()?.preview_detect(s.threshold, s.min_distance, fieldIndex);
      if (live && found) setDetection(found);
      if (live) setDetecting(false);
    }, 90);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [s.threshold, s.min_distance, fieldIndex, runId]);

  // Demo build: open with a preview or a run
  const autoDone = useRef(false);
  useEffect(() => {
    if (autoDone.current || !input || !timeTable || !acqs.length || !effectiveDevice || !model) return;
    autoDone.current = true;
    if (autoTiming) setTimeOpen(true);
    if (autoPreview?.length) {
      // First and last time point, to show a preview across time points
      const times = timeRows.length > 1 ? [timeRows[0].id, timeRows[timeRows.length - 1].id] : acqs;
      setWells(new Set(autoPreview));
      setAcqs(times);
      runPreview(autoPreview, times);
    }
    if (autoRun) startAnalysis();
  }, [input, timeTable, acqs, effectiveDevice, model]);

  // Analysis
  const blockers = useMemo(() => {
    const out: string[] = [];
    if (!input) out.push("No image folder.");
    else if (!input.images) out.push(`No brightfield image in channel d${s.channel}.`);
    else if (timeTable && !timeTable.included) out.push("No acquisition included. Check Time points.");
    else if (timeTable?.missing) out.push(`Time (h) not set for ${timeTable.missing} acquisitions. Set it in Time points.`);
    if (!model) out.push("No model.");
    if (!s.output_dir) out.push("No output folder.");
    if (!gpuChecked) out.push("GPU check in progress.");
    return out;
  }, [input, timeTable, model, s.output_dir, s.channel, gpuChecked]);

  async function startAnalysis() {
    const bridge = api();
    if (!bridge || !effectiveDevice) return;
    setRunError("");
    setLastRun(null);
    setRunAcqs(ordered(timeTable?.rows ?? []).map((r) => ({ id: r.id, label: acqLabel(r), short: hoursText(r.hours) })));
    const started = await bridge.analysis_start({
      model_path: s.model_path, device: effectiveDevice, batch_size: s.batch_size, loader_threads: s.loader_threads,
      channel: s.channel, threshold: s.threshold, min_distance: s.min_distance, qc_per_well: s.qc_per_well,
      output_dir: s.output_dir, timing: s.timing,
    });
    if (started.error || !started.job) {
      setRunError(started.error ?? "Analysis not started.");
      return;
    }
    const id = started.job;
    setJob({ id, status: null });
    setPanel("counts");
    follow(id, (status) => {
      setJob({ id, status });
      if (status.state === "done" && status.result) {
        const result = status.result as AnalysisResult;
        setLastRun(result);
        onResult(result);
      } else if (status.state === "failed") {
        setRunError(status.error ?? "Analysis failed.");
      }
    }, 500);
  }

  function toggleWell(w: string) {
    setWells((current) => {
      const next = new Set(current);
      if (next.has(w)) next.delete(w);
      else next.add(w);
      return next;
    });
  }

  const present = useMemo(() => new Set(input?.wells.map((w) => w.well) ?? []), [input]);
  const locked = analysisRunning;
  const timeRows = ordered(timeTable?.rows ?? []);
  const showCounts = panel === "counts" && job !== null;
  const plannedFields = wells.size * Math.max(1, acqs.length) * s.preview_fields;
  const tooMany = plannedFields > MAX_PREVIEW_FIELDS;
  const acqNames = Object.fromEntries(timeRows.map((r) => [r.id, hoursText(r.hours)]));

  return (
    <div className="flex min-h-full flex-col">
      <div className="mx-auto w-full max-w-[1480px] flex-1 px-8 pb-10 pt-9">
        <h1 className="text-[30px] font-bold leading-[1.15] tracking-[-0.02em] text-ink">Analysis</h1>
        <p className="mt-2 max-w-[78ch] text-[14px] leading-relaxed text-slate">
          Counts cells in brightfield images. Writes counts per well, QC images and plots to the output folder.
          The preview on test wells shows the effect of each setting before the full run.
        </p>

        <div className="mt-7 grid grid-cols-[390px_minmax(0,1fr)] items-start gap-6">
          <div className="flex flex-col gap-5">
            <Card title="Input">
              <Field label="Image folders" hint="Local or network folders. The app reads all subfolders.">
                {s.input_dirs.length > 0 && (
                  <ul className="mb-2 flex flex-col gap-1.5">
                    {s.input_dirs.map((f) => (
                      <li key={f} className="flex items-center gap-2">
                        <div title={f} className={`path-tail min-w-0 flex-1 truncate rounded-[10px] border bg-frost px-3 py-2 font-mono text-[12px] text-ink ${
                          input?.missing.includes(f) ? "border-warn-line" : "border-line"}`}>
                          {f}
                        </div>
                        <button type="button" aria-label={`Remove ${f}`} title="Remove" onClick={() => removeFolder(f)} disabled={locked || scanning}
                          className="grid size-8 shrink-0 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink disabled:opacity-40">
                          <X size={15} />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    aria-label="Folder path"
                    placeholder="Paste a folder path"
                    value={pasted}
                    disabled={locked || scanning}
                    onChange={(e) => {
                      setPasted(e.target.value);
                      setPasteError("");
                    }}
                    onKeyDown={(e) => e.key === "Enter" && addPasted()}
                    className="h-8 min-w-0 flex-1 rounded-[10px] border border-line bg-surface px-3 font-mono text-[12px] text-ink placeholder:font-sans placeholder:text-slate"
                  />
                  <Button onClick={addPasted} disabled={locked || scanning || !pasted.trim()} icon={<Plus size={14} />}>Add</Button>
                  <Button onClick={chooseInput} disabled={locked || scanning} icon={<FolderOpen size={14} />}>Choose</Button>
                </div>
                {pasteError && <Warn>{pasteError}</Warn>}
                {scanning && <p className="mt-2 text-[12px] text-slate">Reading file names and acquisition times</p>}
                {inputError && <Warn>{inputError}</Warn>}
                {input && !!input.missing.length && <Warn>Folder not found: {input.missing.join(", ")}</Warn>}
                {input && !scanning && (
                  <div className="mt-3 grid grid-cols-4 gap-3">
                    <Stat label="Images" value={num(input.images)} />
                    <Stat label="Wells" value={num(input.wells.length)} />
                    <Stat label="Fields" value={input.fields_min === input.fields_max ? input.fields_max : `${input.fields_min} to ${input.fields_max}`} />
                    <Stat label="Acquisitions" value={num(input.acquisitions.length)} />
                  </div>
                )}
                {input && input.unmatched > 0 && (
                  <p className="mt-2 text-[12px] text-slate">
                    {num(input.unmatched)} TIFF files without well, field and channel in the name. Not used.
                  </p>
                )}
                {input && input.duplicates > 0 && (
                  <p className="mt-1 text-[12px] text-slate">{num(input.duplicates)} files found in more than one folder. Counted once.</p>
                )}
              </Field>
              {input && timeTable && (
                <Field label="Time points">
                  <div className="flex items-start gap-3">
                    <div className="flex min-w-0 flex-1 flex-wrap gap-1.5">
                      {timeRows.slice(0, 8).map((r) => (
                        <span key={r.id} title={acqLabel(r)}
                          className={`rounded-full px-2.5 py-0.5 font-mono text-[12px] ${r.hours === null ? "bg-warn-bg text-warn-ink" : "bg-mist text-azure-deep"}`}>
                          {hoursText(r.hours)}
                        </span>
                      ))}
                      {timeRows.length > 8 && <span className="text-[12px] text-slate">and {timeRows.length - 8} more</span>}
                      {!timeRows.length && <span className="text-[12px] text-slate">No acquisition included</span>}
                    </div>
                    <Button onClick={() => setTimeOpen(true)} disabled={scanning} icon={<Clock size={14} />}>Edit</Button>
                  </div>
                  {timeTable.missing > 0 && <Warn>Time (h) not set for {timeTable.missing} acquisitions.</Warn>}
                  {timeTable.included < timeTable.rows.length && (
                    <p className="mt-2 text-[12px] text-slate">
                      {timeTable.rows.length - timeTable.included} acquisitions excluded.
                    </p>
                  )}
                </Field>
              )}
              <Field
                label="Brightfield channel"
                hint="Microscope channel numbers start at 0. d0 is the first channel."
              >
                <Segmented<number>
                  label="Brightfield channel"
                  value={s.channel}
                  onChange={setChannel}
                  wrap
                  disabled={locked}
                  options={(input?.channels.length ? input.channels : [{ channel: 0, images: 0 }, { channel: 1, images: 0 }]).map((c) => ({
                    value: c.channel,
                    label: (
                      <span className="font-mono">
                        d{c.channel}
                        {input && <span className="ml-1.5 font-normal text-slate">{num(c.images)}</span>}
                      </span>
                    ),
                  }))}
                />
              </Field>
              <Field label="Tecan D300e file" hint={tecan ? undefined : "Optional. Without it, the treatment column holds Unknown."}>
                <PathField
                  path={s.tecan_path}
                  empty="No file"
                  onChoose={chooseTecan}
                  onClear={() => {
                    onSettings({ tecan_path: "" });
                    readTecan("");
                  }}
                  disabled={locked}
                />
                {tecanError && <Warn>{tecanError}</Warn>}
                {tecan && (
                  <p className="mt-2 text-[12px] text-slate">
                    <span className="font-mono text-ink">{num(tecan.wells)}</span> wells,{" "}
                    <span className="font-mono text-ink">{num(tecan.treatments.length)}</span> treatments
                  </p>
                )}
              </Field>
              <Field label="Output folder">
                <PathField path={s.output_dir} empty="No folder" onChoose={chooseOutput} disabled={locked} />
                {outputState?.results && !analysisRunning && (
                  <Warn>Folder holds results. Files with the same name are replaced.</Warn>
                )}
              </Field>
            </Card>

            <Card title="Model and device">
              <Field label="Model">
                <div role="radiogroup" aria-label="Model" className="flex flex-col gap-1">
                  {models.length === 0 && <p className="text-[13px] text-slate">No model in the models folder.</p>}
                  {models.map((m) => {
                    const on = m.path === s.model_path;
                    return (
                      <button
                        key={m.path}
                        type="button"
                        role="radio"
                        aria-checked={on}
                        disabled={locked}
                        onClick={() => onSettings({ model_path: m.path })}
                        title={m.path}
                        className={`flex items-center gap-2 rounded-[10px] border px-3 py-2 text-left transition-colors ${
                          on ? "border-azure-deep bg-mist" : "border-line hover:border-azure-deep"
                        }`}
                      >
                        <span className={`min-w-0 flex-1 truncate font-mono text-[12px] ${on ? "font-semibold text-azure-deep" : "text-ink"}`}>
                          {m.name}
                        </span>
                        {m.formats.map((f) => (
                          <span key={f} className="rounded-full bg-frost px-2 py-0.5 font-mono text-[11px] text-slate">{f}</span>
                        ))}
                      </button>
                    );
                  })}
                  <div className="mt-1">
                    <Button onClick={chooseModel} disabled={locked} icon={<FolderOpen size={14} />}>Open model file</Button>
                  </div>
                </div>
              </Field>
              <Field label="Device">
                <Segmented<"gpu" | "cpu">
                  label="Device"
                  value={effectiveDevice ?? s.device}
                  onChange={(device) => onSettings({ device })}
                  disabled={locked}
                  options={[
                    { value: "gpu", label: <span className="flex items-center gap-1.5"><Zap size={13} />GPU</span>, disabled: gpuChecked && !gpuReady, title: device.reason },
                    { value: "cpu", label: <span className="flex items-center gap-1.5"><Cpu size={13} />CPU</span> },
                  ]}
                />
                {!gpuChecked && <p className="mt-2 text-[12px] text-slate">GPU check in progress</p>}
                {gpuReady && (
                  <p className="mt-2 text-[12px] text-slate">
                    <span className="text-ink">{device.name}</span>, <span className="font-mono">{num(device.memory_gb, 1)}</span> GB, CUDA{" "}
                    <span className="font-mono">{device.cuda}</span>
                  </p>
                )}
                {gpuChecked && !gpuReady && <Warn>No GPU available. {device.reason} Analysis runs on CPU and is slower.</Warn>}
                {gpuReady && effectiveDevice === "cpu" && <p className="mt-2 text-[12px] text-slate">CPU selected. GPU available.</p>}
                {!!device.foreign?.length && (
                  <Warn>CUDA libraries loaded from outside the app: {device.foreign.join(", ")}</Warn>
                )}
              </Field>
            </Card>

            <Card title="Detection">
              <Field label="Threshold" hint="Minimum model probability for a peak to count as a cell.">
                <Slider label="Threshold" value={s.threshold} min={0.05} max={0.95} step={0.01}
                  onChange={(threshold) => onSettings({ threshold })} format={(v) => v.toFixed(2)} disabled={locked} />
              </Field>
              <Field label="Minimum distance" hint="Minimum distance between two peaks, in image pixels.">
                <Slider label="Minimum distance" value={s.min_distance} min={1} max={30} step={1}
                  onChange={(min_distance) => onSettings({ min_distance })} format={(v) => `${v} px`} disabled={locked} />
              </Field>
              <Field label="QC images per well" hint="Random fields per well. 0: no QC images.">
                <Stepper label="QC images per well" value={s.qc_per_well} min={0} max={50}
                  onChange={(qc_per_well) => onSettings({ qc_per_well })} disabled={locked} />
              </Field>
            </Card>
          </div>

          <Card
            title={showCounts ? "Cell counts" : "Test wells"}
            aside={job && input ? (
              <Segmented<"wells" | "counts">
                label="Plate map"
                value={showCounts ? "counts" : "wells"}
                onChange={setPanel}
                options={[
                  { value: "wells", label: "Test wells" },
                  { value: "counts", label: "Cell counts" },
                ]}
              />
            ) : undefined}
          >
            {!input ? (
              <p className="text-[13px] text-slate">No image folder. The plate map shows after the folders are read.</p>
            ) : showCounts && job ? (
              <RunCounts
                key={job.id}
                plate={input.plate}
                present={present}
                acquisitions={runAcqs}
                counts={job.status?.info.live?.counts ?? {}}
                fields={job.status?.info.live?.fields ?? {}}
                current={job.status?.info.acquisition}
                running={analysisRunning}
                done={job.status?.done ?? 0}
                total={job.status?.total ?? 0}
                treatments={tecan?.map}
              />
            ) : (
              <>
                <div className="mb-3 flex flex-wrap items-center gap-x-6 gap-y-2">
                  {timeRows.length > 1 && (
                    <div className="flex min-w-0 flex-wrap items-center gap-1.5" role="group" aria-label="Time points">
                      <span className="mr-1 text-[12px] text-slate">Time points</span>
                      {timeRows.map((r) => {
                        const on = acqs.includes(r.id);
                        return (
                          <button
                            key={r.id}
                            type="button"
                            aria-pressed={on}
                            title={acqLabel(r)}
                            disabled={previewRunning || (on && acqs.length === 1)}
                            onClick={() => setAcqs(on ? acqs.filter((a) => a !== r.id) : timeRows.map((x) => x.id).filter((id) => id === r.id || acqs.includes(id)))}
                            className={`h-7 rounded-full border px-2.5 font-mono text-[12px] transition-colors disabled:cursor-default ${
                              on ? "border-azure-deep bg-mist font-semibold text-azure-deep" : "border-line text-slate hover:border-azure-deep hover:text-azure-deep"
                            }`}
                          >
                            {hoursText(r.hours)}
                          </button>
                        );
                      })}
                    </div>
                  )}
                  <div className="flex items-center gap-2">
                    <span className="text-[12px] text-slate">Fields per well</span>
                    <Stepper label="Fields per well" value={s.preview_fields} min={1} max={12}
                      onChange={(preview_fields) => onSettings({ preview_fields })} disabled={previewRunning} />
                  </div>
                </div>
                <PlatePicker plate={input.plate} present={present} selected={wells} onToggle={toggleWell}
                  treatments={tecan?.map} disabled={previewRunning} />
                <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2">
                  <Button
                    onClick={() => runPreview()}
                    disabled={!wells.size || tooMany || !model || !effectiveDevice || previewRunning || analysisRunning}
                    icon={<Play size={14} />}
                  >
                    Run preview
                  </Button>
                  <p className="min-w-0 font-mono text-[13px] text-ink">
                    {wells.size ? [...wells].sort().join("  ") : <span className="font-sans text-slate">No test well</span>}
                  </p>
                  {wells.size > 0 && (
                    <p className={`text-[12px] ${tooMany ? "text-error" : "text-slate"}`}>
                      Up to <span className="font-mono">{plannedFields}</span> fields
                    </p>
                  )}
                  {previewRunning && previewStatus && (
                    <div className="ml-auto flex min-w-[220px] flex-col gap-1.5">
                      <ProgressBar done={previewStatus.done} total={previewStatus.total || 1} />
                      <p className="text-[12px] text-slate">
                        {previewStatus.info.step === "Model" ? `Model, field ${previewStatus.done} of ${previewStatus.total}` : previewStatus.info.step ?? "Starting"}
                      </p>
                    </div>
                  )}
                  {previewStatus?.state === "done" && !previewRunning && detection && (
                    <p className="ml-auto text-[12px] text-slate">
                      {detection.fields.length} fields, {effectiveDevice === "gpu" ? "GPU" : "CPU"}, {duration(previewStatus.seconds)}
                    </p>
                  )}
                </div>
                <p className="mt-2 text-[12px] leading-relaxed text-slate">
                  The model runs once on the preview fields. Threshold and minimum distance then update the count at once.
                  Maximum {MAX_PREVIEW_FIELDS} fields: wells x time points x fields per well.
                </p>
                {tooMany && <Warn>Too many preview fields. Select fewer wells, time points or fields per well.</Warn>}
                {previewError && <Warn>{previewError}</Warn>}
                {stale && !previewRunning && <Warn>Settings changed after the preview. Run the preview again.</Warn>}
                {detection && (
                  <PreviewViewer detection={detection} runId={runId} index={fieldIndex} onIndex={setFieldIndex} busy={detecting || previewRunning} names={acqNames} />
                )}
              </>
            )}
          </Card>
        </div>
      </div>

      {timeOpen && timeTable && (
        <TimePoints
          table={timeTable}
          timing={s.timing}
          disabled={locked}
          onChange={(timing) => onSettings({ timing })}
          onClose={() => setTimeOpen(false)}
        />
      )}

      <RunBar
        input={input}
        acquisitions={timeTable?.included ?? 0}
        device={effectiveDevice}
        deviceName={device.name}
        settings={s}
        blockers={blockers}
        job={job?.status ?? null}
        starting={job !== null && job.status === null}
        error={runError}
        lastRun={lastRun}
        onStart={startAnalysis}
        onStop={() => job && api()?.job_stop(job.id)}
        onOpenFolder={() => lastRun && api()?.open_path(lastRun.output_dir)}
        onOpenResults={onOpenResults}
        modelName={model?.name ?? ""}
      />
    </div>
  );
}

function RunBar({ input, acquisitions, device, deviceName, settings, blockers, job, starting, error, lastRun, onStart, onStop, onOpenFolder, onOpenResults, modelName }: {
  input: InputSummary | null;
  acquisitions: number;
  device: "gpu" | "cpu" | null;
  deviceName?: string;
  settings: Settings;
  blockers: string[];
  job: JobStatus | null;
  starting: boolean;
  error: string;
  lastRun: AnalysisResult | null;
  onStart: () => void;
  onStop: () => void;
  onOpenFolder: () => void;
  onOpenResults: () => void;
  modelName: string;
}) {
  const running = starting || job?.state === "running";
  const rate = job?.info.rate ?? 0;
  const left = rate > 0 && job ? (job.total - job.done) / rate : NaN;
  return (
    <div className="sticky bottom-0 z-10 border-t border-line bg-surface">
      <div className="mx-auto flex w-full max-w-[1480px] items-center gap-6 px-8 py-4">
        {running ? (
          <>
            <div className="min-w-0 flex-1">
              <div className="mb-2 flex flex-wrap items-baseline gap-x-5 gap-y-1 text-[13px]">
                <span className="font-semibold text-ink">
                  {!job ? "Starting" : job.info.step === "Counting" ? "Analysis in progress" : job.info.step ?? "Starting"}
                </span>
                {job && (
                  <span className="font-mono tabular-nums text-ink">
                    {num(job.done)} <span className="text-slate">of</span> {num(job.total)} <span className="font-sans text-slate">images</span>
                  </span>
                )}
                {job?.info.well && <span className="text-slate">Well <span className="font-mono text-ink">{job.info.well}</span></span>}
                {rate > 0 && <span className="text-slate"><span className="font-mono text-ink">{num(rate, 1)}</span> images/s</span>}
                {!!job?.info.batch && <span className="text-slate">Batch <span className="font-mono text-ink">{job.info.batch}</span></span>}
                {Number.isFinite(left) && <span className="text-slate">Time left <span className="font-mono text-ink">{duration(left)}</span></span>}
              </div>
              <ProgressBar done={job?.done ?? 0} total={job?.total || 1} />
            </div>
            <Button onClick={onStop} size="md" icon={<Square size={14} />}>Stop</Button>
          </>
        ) : (
          <>
            <div className="min-w-0 flex-1 text-[13px]">
              {lastRun ? (
                <p className="text-ink">
                  <span className="font-semibold">Analysis complete.</span>{" "}
                  <span className="font-mono">{num(lastRun.counted)}</span> images in {duration(lastRun.seconds)},{" "}
                  <span className="font-mono">{num(lastRun.rate, 1)}</span> images/s.
                </p>
              ) : job?.state === "stopped" ? (
                <p className="text-ink">Analysis stopped after <span className="font-mono">{num(job.done)}</span> images. Data files not written.</p>
              ) : blockers.length ? (
                <p className="text-slate">{blockers.join(" ")}</p>
              ) : (
                <p className="truncate text-slate">
                  <span className="font-mono text-ink">{num(input?.images)}</span> images,{" "}
                  <span className="font-mono text-ink">{num(input?.wells.length)}</span> wells,{" "}
                  <span className="font-mono text-ink">{num(acquisitions)}</span> acquisitions.{" "}
                  {device === "gpu" ? `GPU, ${deviceName ?? ""}.` : "CPU."} Threshold{" "}
                  <span className="font-mono text-ink">{settings.threshold.toFixed(2)}</span>, minimum distance{" "}
                  <span className="font-mono text-ink">{settings.min_distance} px</span>. Model{" "}
                  <span className="font-mono text-ink">{modelName}</span>.
                </p>
              )}
              {error && <p className="mt-1 text-[12px] text-error">{error}</p>}
            </div>
            {lastRun && (
              <>
                <Button onClick={onOpenFolder} size="md" icon={<FolderOpen size={15} />}>Open output folder</Button>
                <Button onClick={onOpenResults} size="md">Results</Button>
              </>
            )}
            <PrimaryButton onClick={onStart} disabled={blockers.length > 0} icon={<Play size={15} />}>
              Start analysis
            </PrimaryButton>
          </>
        )}
      </div>
    </div>
  );
}

