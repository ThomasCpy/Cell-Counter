import type { ReactNode } from "react";
import { RefreshCw } from "lucide-react";
import { num, type DeviceInfo, type Settings as SettingsData } from "../bridge";
import { applyTheme, type ThemeChoice } from "../theme";
import { Button, Card, Segmented, Stepper, Warn } from "./controls";

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[200px_minmax(0,1fr)] gap-4 border-t border-line py-2.5 text-[13px] first:border-t-0">
      <span className="text-slate">{label}</span>
      <span className="min-w-0 text-ink">{children}</span>
    </div>
  );
}

export function Settings({ settings, device, version, onSettings, onCheck }: {
  settings: SettingsData;
  device: DeviceInfo;
  version: string;
  onSettings: (partial: Partial<SettingsData>) => void;
  onCheck: () => void;
}) {
  const checking = device.state === "running";
  const autoBatch = settings.batch_size === 0;
  const autoThreads = settings.loader_threads === 0;
  return (
    <div className="mx-auto w-full max-w-[920px] px-8 pb-12 pt-9">
      <h1 className="text-[30px] font-bold leading-[1.15] tracking-[-0.02em] text-ink">Settings</h1>

      <Card title="Appearance" className="mt-7" aside={
        <Segmented<ThemeChoice>
          label="Appearance"
          value={settings.theme}
          onChange={(theme) => {
            applyTheme(theme);
            onSettings({ theme });
          }}
          options={[
            { value: "light", label: "Light" },
            { value: "dark", label: "Dark" },
            { value: "system", label: "As Windows" },
          ]}
        />
      }>
        <p className="text-[13px] text-slate">Applies at once. Kept for the next start.</p>
      </Card>

      <Card title="GPU check" className="mt-5" aside={
        <Button onClick={onCheck} disabled={checking} icon={<RefreshCw size={14} className={checking ? "animate-spin" : ""} />}>
          Check again
        </Button>
      }>
        {checking ? (
          <p className="text-[13px] text-slate">GPU check in progress</p>
        ) : (
          <>
            <Row label="Result">
              {device.gpu ? <span className="font-semibold text-azure-deep">GPU available</span> : <span className="font-semibold">No GPU available</span>}
            </Row>
            {!device.gpu && device.reason && <Row label="Cause">{device.reason}</Row>}
            {device.gpu && <Row label="Device">{device.name}, <span className="font-mono">{num(device.memory_gb, 1)}</span> GB</Row>}
            <Row label="PyTorch"><span className="font-mono">{device.torch || "not installed"}</span></Row>
            <Row label="CUDA build">{device.torch_cuda_build ? <span className="font-mono">CUDA {device.cuda}</span> : "No, CPU build"}</Row>
            <Row label="onnxruntime providers"><span className="font-mono">{device.onnx_providers?.join(", ") || "not installed"}</span></Row>
            <Row label="CPU threads"><span className="font-mono">{device.cpu}</span></Row>
            <Row label="Check time"><span className="font-mono">{num(device.seconds, 1)}</span> s</Row>
          </>
        )}
      </Card>

      <Card title="Isolation" className="mt-5">
        <p className="mb-3 text-[13px] leading-relaxed text-slate">
          The app uses only its own Python, PyTorch, CUDA and cuDNN libraries. At start, it removes system CUDA, cuDNN,
          TensorRT and onnxruntime folders from the search path of this process. The system and other programs do not change.
        </p>
        {!checking && (
          <>
            <Row label="Removed from search path">
              {device.isolated_path?.length ? (
                <ul className="flex flex-col gap-0.5">
                  {device.isolated_path.map((p) => <li key={p} className="truncate font-mono text-[12px]" title={p}>{p}</li>)}
                </ul>
              ) : "None found"}
            </Row>
            <Row label="Removed variables">
              {device.isolated_vars?.length ? <span className="font-mono text-[12px]">{device.isolated_vars.join(", ")}</span> : "None found"}
            </Row>
            <Row label="GPU libraries in use">
              {device.libraries?.length ? (
                <ul className="flex flex-col gap-1">
                  {device.libraries.map((l) => (
                    <li key={l.path} className="flex items-center gap-2" title={l.path}>
                      <span className="font-mono text-[12px]">{l.name}</span>
                      <span className={`rounded-full px-2 py-0.5 text-[11px] ${l.inside ? "bg-mist text-azure-deep" : "bg-warn-bg text-warn-ink"}`}>
                        {l.inside ? "app" : "outside the app"}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : "None loaded"}
            </Row>
            {!!device.foreign?.length && <Warn>Libraries from outside the app: {device.foreign.join(", ")}</Warn>}
          </>
        )}
      </Card>

      <Card title="Performance" className="mt-5">
        <Row label="Batch size">
          <div className="flex flex-wrap items-center gap-3">
            <Segmented<"auto" | "fixed">
              label="Batch size"
              value={autoBatch ? "auto" : "fixed"}
              onChange={(v) => onSettings({ batch_size: v === "auto" ? 0 : 8 })}
              options={[{ value: "auto", label: "Auto" }, { value: "fixed", label: "Fixed" }]}
            />
            {!autoBatch && (
              <Stepper label="Batch size" value={settings.batch_size} min={1} max={64}
                onChange={(batch_size) => onSettings({ batch_size })} />
            )}
          </div>
          <p className="mt-1.5 text-[12px] text-slate">
            Auto: from the GPU memory that one image uses and the free GPU memory. Halved after an out-of-memory error.
          </p>
        </Row>
        <Row label="Loading threads">
          <div className="flex flex-wrap items-center gap-3">
            <Segmented<"auto" | "fixed">
              label="Loading threads"
              value={autoThreads ? "auto" : "fixed"}
              onChange={(v) => onSettings({ loader_threads: v === "auto" ? 0 : Math.max(1, (device.cpu ?? 8) - 2) })}
              options={[{ value: "auto", label: `Auto (${device.cpu ?? "all"})` }, { value: "fixed", label: "Fixed" }]}
            />
            {!autoThreads && (
              <Stepper label="Loading threads" value={settings.loader_threads} min={1} max={Math.max(1, device.cpu ?? 64)}
                onChange={(loader_threads) => onSettings({ loader_threads })} />
            )}
          </div>
          <p className="mt-1.5 text-[12px] text-slate">Threads that read images and find peaks. Auto: all CPU threads.</p>
        </Row>
      </Card>

      <p className="mt-6 text-[12px] text-slate">Cell Counter <span className="font-mono">{version}</span>, Thomas Charpenay</p>
    </div>
  );
}
