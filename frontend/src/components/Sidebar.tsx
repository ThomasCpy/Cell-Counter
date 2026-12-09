import type { ReactNode } from "react";
import { ChevronsLeft, ChevronsRight, Cpu, LoaderCircle, Microscope, Settings as SettingsIcon, Table, Zap } from "lucide-react";
import type { DeviceInfo } from "../bridge";
import { Lockup, Mark } from "./Logo";

export type View = "analysis" | "results" | "settings";

function Item({ icon, label, active, collapsed, onClick, badge }: {
  icon: ReactNode;
  label: string;
  active: boolean;
  collapsed: boolean;
  onClick: () => void;
  badge?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      title={collapsed ? label : undefined}
      className={`relative flex h-10 w-full items-center gap-3 rounded-[10px] text-[14px] transition-colors ${
        collapsed ? "justify-center" : "px-3"
      } ${active ? "bg-mist font-semibold text-azure-deep" : "text-slate hover:bg-frost hover:text-ink"}`}
    >
      {icon}
      {!collapsed && <span className="truncate">{label}</span>}
      {badge && <span className={`size-2 rounded-full bg-azure ${collapsed ? "absolute right-2 top-2" : "ml-auto"}`} aria-label="New result" />}
    </button>
  );
}

function DeviceLine({ device, collapsed, onClick }: { device: DeviceInfo; collapsed: boolean; onClick: () => void }) {
  const checking = device.state !== "done";
  const gpu = !checking && !!device.gpu;
  const short = (device.name ?? "").replace(/^NVIDIA\s+(GeForce\s+)?/i, "");
  const label = checking ? "GPU check" : gpu ? short || "GPU" : "CPU only";
  const icon = checking ? (
    <LoaderCircle size={16} className="animate-spin text-slate" aria-hidden="true" />
  ) : gpu ? (
    <Zap size={16} className="text-azure" aria-hidden="true" />
  ) : (
    <Cpu size={16} className="text-warn-ink" aria-hidden="true" />
  );
  return (
    <button
      type="button"
      onClick={onClick}
      title={checking ? "GPU check in progress" : gpu ? `${device.name}, CUDA ${device.cuda}` : device.reason}
      className={`flex h-10 w-full items-center gap-3 rounded-[10px] text-[13px] text-slate transition-colors hover:bg-frost hover:text-ink ${
        collapsed ? "justify-center" : "px-3"
      }`}
    >
      {icon}
      {!collapsed && <span className={`truncate ${gpu ? "text-ink" : ""}`}>{label}</span>}
    </button>
  );
}

export function Sidebar({ view, onView, collapsed, onCollapse, device, newResult }: {
  view: View;
  onView: (v: View) => void;
  collapsed: boolean;
  onCollapse: (c: boolean) => void;
  device: DeviceInfo;
  newResult: boolean;
}) {
  return (
    <aside className={`flex h-full shrink-0 flex-col border-r border-line bg-surface transition-[width] duration-200 ${collapsed ? "w-[68px]" : "w-[236px]"}`}>
      <header className={`flex h-[72px] items-center ${collapsed ? "justify-center" : "px-5"}`}>
        {collapsed ? <Mark className="size-8" /> : <Lockup className="h-[38px] w-auto" />}
      </header>
      <nav aria-label="Main" className="flex flex-col gap-1 px-3 pt-2">
        <Item icon={<Microscope size={18} />} label="Analysis" active={view === "analysis"} collapsed={collapsed} onClick={() => onView("analysis")} />
        <Item icon={<Table size={18} />} label="Results" active={view === "results"} collapsed={collapsed} onClick={() => onView("results")} badge={newResult && view !== "results"} />
      </nav>
      <div className="mt-auto flex flex-col gap-1 border-t border-line px-3 py-3">
        <DeviceLine device={device} collapsed={collapsed} onClick={() => onView("settings")} />
        <Item icon={<SettingsIcon size={18} />} label="Settings" active={view === "settings"} collapsed={collapsed} onClick={() => onView("settings")} />
        <button
          type="button"
          onClick={() => onCollapse(!collapsed)}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className={`flex h-9 w-full items-center gap-3 rounded-[10px] text-[13px] text-slate transition-colors hover:bg-frost hover:text-ink ${
            collapsed ? "justify-center" : "px-3"
          }`}
        >
          {collapsed ? <ChevronsRight size={16} /> : <ChevronsLeft size={16} />}
          {!collapsed && <span>Collapse</span>}
        </button>
      </div>
    </aside>
  );
}
