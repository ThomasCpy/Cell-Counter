import { useCallback, useEffect, useRef, useState } from "react";
import { whenReady, type AnalysisResult, type Api, type AppStatus, type DeviceInfo, type Settings as SettingsData } from "./bridge";
import { demoScenario } from "./demo";
import { applyTheme } from "./theme";
import { Analysis } from "./components/Analysis";
import { PanelBoundary } from "./components/PanelBoundary";
import { Results } from "./components/Results";
import { Settings } from "./components/Settings";
import { Sidebar, type View } from "./components/Sidebar";

const DEMO = import.meta.env.MODE === "demo";
const scenario = DEMO ? demoScenario() : null;

export default function App() {
  const [bridge, setBridge] = useState<Api | null>(null);
  const [missing, setMissing] = useState(false);
  const [status, setStatus] = useState<AppStatus | null>(null);
  const [settings, setSettings] = useState<SettingsData | null>(null);
  const [device, setDevice] = useState<DeviceInfo>({ state: "running" });
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [newResult, setNewResult] = useState(false);
  const [view, setView] = useState<View>(scenario?.view ?? "analysis");
  const [collapsed, setCollapsed] = useState(false);

  // GPU check runs in Python at launch; poll until it ends
  const pollDevice = useCallback((api: Api) => {
    let live = true;
    const tick = async () => {
      const info = await api.device_status();
      if (!live) return;
      setDevice(info);
      if (info.state !== "done") setTimeout(tick, 700);
    };
    tick();
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    let stop: (() => void) | undefined;
    whenReady().then(async (api) => {
      if (!api) return setMissing(true);
      const s = await api.app_status();
      applyTheme(s.settings.theme);
      setBridge(api);
      setStatus(s);
      setSettings(s.settings);
      setDevice(s.device);
      setResult(s.result);
      if (s.device.state !== "done") stop = pollDevice(api);
    });
    return () => stop?.();
  }, [pollDevice]);

  // Settings: local at once, saved after a short pause
  const pending = useRef<Partial<SettingsData>>({});
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const onSettings = useCallback((partial: Partial<SettingsData>) => {
    setSettings((current) => (current ? { ...current, ...partial } : current));
    pending.current = { ...pending.current, ...partial };
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      const send = pending.current;
      pending.current = {};
      bridge?.settings_save(send);
    }, 300);
  }, [bridge]);

  const onCheck = useCallback(async () => {
    if (!bridge) return;
    const started = await bridge.device_check();
    if (started.error) return;
    setDevice(started);
    pollDevice(bridge);
  }, [bridge, pollDevice]);

  if (missing) {
    return (
      <div className="grid h-full place-items-center px-8 text-center">
        <p className="max-w-[60ch] text-[14px] text-slate">No connection to the app. Start Cell Counter from the desktop shortcut or with run.cmd.</p>
      </div>
    );
  }

  if (!status || !settings) {
    return <div className="h-full bg-frost" aria-busy="true" />;
  }

  return (
    <div className="flex h-full">
      <Sidebar view={view} onView={(v) => {
        setView(v);
        if (v === "results") setNewResult(false);
      }} collapsed={collapsed} onCollapse={setCollapsed} device={device} newResult={newResult} />
      <main className="relative min-w-0 flex-1 overflow-y-auto">
        <div className={view === "analysis" ? "min-h-full" : "hidden"}>
          <PanelBoundary name="Analysis view">
            <Analysis
              device={device}
              settings={settings}
              onSettings={onSettings}
              onResult={(r) => {
                setResult(r);
                setNewResult(true);
              }}
              onOpenResults={() => {
                setView("results");
                setNewResult(false);
              }}
              autoPreview={scenario?.view === "analysis" && !scenario.running ? scenario.preview : undefined}
              autoRun={scenario?.running}
              autoTiming={scenario?.timing}
            />
          </PanelBoundary>
        </div>
        {view === "results" && (
          <PanelBoundary name="Results view">
            <Results result={result} />
          </PanelBoundary>
        )}
        {view === "settings" && (
          <PanelBoundary name="Settings view">
            <Settings settings={settings} device={device} version={status.version} onSettings={onSettings} onCheck={onCheck} />
          </PanelBoundary>
        )}
      </main>
    </div>
  );
}
