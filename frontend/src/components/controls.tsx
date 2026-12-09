import type { CSSProperties, ReactNode } from "react";
import { Minus, Plus, TriangleAlert, X } from "lucide-react";

export function Card({ title, aside, children, className = "" }: {
  title?: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-[16px] border border-line bg-surface px-6 py-5 ${className}`}>
      {(title || aside) && (
        <header className="mb-4 flex items-center gap-3">
          {title && <h2 className="text-[17px] font-semibold text-ink">{title}</h2>}
          {aside && <div className="ml-auto flex items-center gap-2">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="border-t border-line py-3.5 first:border-t-0 first:pt-0 last:pb-0">
      <div className="mb-2 flex items-baseline gap-2">
        <span className="text-[13px] font-medium text-ink">{label}</span>
      </div>
      {children}
      {hint && <p className="mt-1.5 text-[12px] leading-relaxed text-slate">{hint}</p>}
    </div>
  );
}

type ButtonProps = {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  title?: string;
  icon?: ReactNode;
  size?: "sm" | "md";
};

export function PrimaryButton({ children, onClick, disabled, title, icon, size = "md" }: ButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex shrink-0 items-center gap-2 rounded-full bg-azure-deep font-semibold text-on-accent transition-colors hover:bg-azure-hover disabled:cursor-default disabled:opacity-50 disabled:hover:bg-azure-deep ${
        size === "sm" ? "h-8 px-4 text-[13px]" : "h-11 px-6 text-[14px]"
      }`}
    >
      {icon}
      {children}
    </button>
  );
}

export function Button({ children, onClick, disabled, title, icon, size = "sm" }: ButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`flex shrink-0 items-center gap-1.5 rounded-full border border-line bg-surface font-medium text-ink transition-colors hover:border-azure-deep hover:text-azure-deep disabled:cursor-default disabled:opacity-50 disabled:hover:border-line disabled:hover:text-ink ${
        size === "sm" ? "h-8 px-3.5 text-[13px]" : "h-11 px-5 text-[14px]"
      }`}
    >
      {icon}
      {children}
    </button>
  );
}

/** wrap: separate chips on more than one row, for a long list of options */
export function Segmented<T extends string | number>({ value, options, onChange, label, disabled, wrap }: {
  value: T;
  options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[];
  onChange: (v: T) => void;
  label: string;
  disabled?: boolean;
  wrap?: boolean;
}) {
  return (
    <div role="radiogroup" aria-label={label} className={wrap ? "flex flex-wrap gap-1.5" : "inline-flex rounded-full border border-line p-0.5"}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          title={o.title}
          disabled={disabled || o.disabled}
          onClick={() => onChange(o.value)}
          className={`rounded-full px-3.5 py-1 text-[13px] transition-colors disabled:cursor-default disabled:opacity-45 ${
            value === o.value ? "bg-mist font-semibold text-azure-deep" : "text-slate hover:text-ink"
          } ${wrap ? (value === o.value ? "border border-azure" : "border border-line") : ""}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Switch({ on, onChange, label, disabled }: {
  on: boolean;
  onChange: (v: boolean) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!on)}
      className={`relative h-6 w-11 shrink-0 rounded-full transition-colors disabled:opacity-60 ${on ? "bg-azure-deep" : "bg-line"}`}
    >
      <span className={`absolute top-0.5 block size-5 rounded-full bg-surface transition-[left] ${on ? "left-[22px]" : "left-0.5"}`} />
    </button>
  );
}

export function Slider({ value, min, max, step, onChange, format, label, disabled }: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format: (v: number) => string;
  label: string;
  disabled?: boolean;
}) {
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <div className="flex items-center gap-4">
      <input
        type="range"
        aria-label={label}
        className="slider"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        style={{ "--fill": `${fill}%` } as CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="w-[64px] shrink-0 text-right font-mono text-[14px] font-medium tabular-nums text-ink">
        {format(value)}
      </span>
    </div>
  );
}

export function Stepper({ value, min, max, onChange, label, suffix, disabled }: {
  value: number;
  min: number;
  max: number;
  onChange: (v: number) => void;
  label: string;
  suffix?: string;
  disabled?: boolean;
}) {
  const set = (v: number) => onChange(Math.max(min, Math.min(max, v)));
  return (
    <div className="inline-flex items-center gap-1 rounded-full border border-line p-0.5" aria-label={label}>
      <button type="button" aria-label={`${label}, less`} disabled={disabled || value <= min} onClick={() => set(value - 1)}
        className="grid size-7 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink disabled:opacity-40">
        <Minus size={14} />
      </button>
      <span className="min-w-[44px] text-center font-mono text-[13px] font-medium tabular-nums text-ink">
        {value}
        {suffix && <span className="text-slate"> {suffix}</span>}
      </span>
      <button type="button" aria-label={`${label}, more`} disabled={disabled || value >= max} onClick={() => set(value + 1)}
        className="grid size-7 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink disabled:opacity-40">
        <Plus size={14} />
      </button>
    </div>
  );
}

export function PathField({ path, empty, onChoose, onClear, disabled }: {
  path: string;
  empty: string;
  onChoose: () => void;
  onClear?: () => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      <div
        title={path || undefined}
        className={`min-w-0 flex-1 truncate rounded-[10px] border border-line bg-frost px-3 py-2 font-mono text-[12px] ${
          path ? "path-tail text-ink" : "text-slate"
        }`}
      >
        {path || empty}
      </div>
      {path && onClear && (
        <button type="button" aria-label="Clear" title="Clear" onClick={onClear} disabled={disabled}
          className="grid size-8 shrink-0 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink">
          <X size={15} />
        </button>
      )}
      <Button onClick={onChoose} disabled={disabled}>Choose</Button>
    </div>
  );
}

export function Warn({ children }: { children: ReactNode }) {
  return (
    <div className="mt-2 flex items-start gap-2 rounded-[10px] border border-warn-line bg-warn-bg px-3 py-2 text-[12px] leading-relaxed text-warn-ink">
      <TriangleAlert size={15} className="mt-0.5 shrink-0" aria-hidden="true" />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="min-w-0">
      <p className="text-[12px] text-slate">{label}</p>
      <p className="font-mono text-[17px] font-medium tabular-nums text-ink">{value}</p>
    </div>
  );
}

export function ProgressBar({ done, total }: { done: number; total: number }) {
  const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0;
  return (
    <div className="h-[7px] w-full overflow-hidden rounded-full bg-mist" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done}>
      <div className="h-full rounded-full bg-azure transition-[width] duration-300" style={{ width: `${pct}%` }} />
    </div>
  );
}
