import { useEffect, useMemo, useState } from "react";
import { RotateCcw, X } from "lucide-react";
import { hoursText, num, when, type TimeRow, type TimeTable, type Timing } from "../bridge";
import { Button, PrimaryButton, Segmented, Warn } from "./controls";

const SOURCE: Record<TimeRow["source"], string> = { image: "metadata", name: "plate name", "": "" };

const folderOf = (r: TimeRow) => (r.subfolder ? `${r.root_name}\\${r.subfolder}` : r.root_name);

type Props = {
  table: TimeTable;
  timing: Timing;
  onChange: (timing: Timing) => void;
  onClose: () => void;
  disabled?: boolean;
};

export function TimePoints({ table, timing, onChange, onClose, disabled }: Props) {
  const rows = timing.rows ?? {};
  const zeroMode: "first" | "user" = timing.zero ? "user" : "first";

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);

  function setRow(id: string, patch: { hours?: number | null; include?: boolean }) {
    const next = { ...rows, [id]: { ...rows[id], ...patch } };
    if (next[id].hours === null) delete next[id].hours;
    if (next[id].include === true) delete next[id].include;
    if (!Object.keys(next[id]).length) delete next[id];
    onChange({ ...timing, rows: next });
  }

  // Runs with more than one t: hours from an interval per time point
  const series = useMemo(() => {
    const groups = new Map<string, TimeRow[]>();
    for (const r of table.rows) {
      const key = `${r.root}|${r.subfolder}|${r.prefix}`;
      groups.set(key, [...(groups.get(key) ?? []), r]);
    }
    return [...groups.entries()].filter(([, g]) => g.length > 1).map(([key, g]) => ({
      key,
      rows: [...g].sort((a, b) => a.t - b.t),
    }));
  }, [table.rows]);

  function applyInterval(group: TimeRow[], interval: number) {
    const first = group[0];
    const base = first.hours ?? 0;
    const next = { ...rows };
    for (const r of group) next[r.id] = { ...next[r.id], hours: Math.round((base + (r.t - first.t) * interval) * 100) / 100 };
    onChange({ ...timing, rows: next });
  }

  return (
    <div className="fixed inset-0 z-40 grid place-items-center bg-ink/30 p-8" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div role="dialog" aria-modal="true" aria-label="Time points"
        className="flex max-h-full w-full max-w-[1080px] flex-col rounded-[16px] border border-line bg-surface shadow-[0_24px_64px_rgba(11,27,43,0.18)]">
        <header className="flex items-center gap-3 border-b border-line px-6 py-4">
          <h2 className="text-[17px] font-semibold text-ink">Time points</h2>
          <button type="button" aria-label="Close" onClick={onClose}
            className="ml-auto grid size-8 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink">
            <X size={16} />
          </button>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
          <p className="max-w-[90ch] text-[13px] leading-relaxed text-slate">
            An acquisition is one scan of the plate: folder, plate name and time point t. Two runs can have the same t.
            Time (h) is the time from time zero. The tables and plots use Time (h).
          </p>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <span className="text-[13px] font-medium text-ink">Time zero</span>
            <Segmented<"first" | "user">
              label="Time zero"
              value={zeroMode}
              disabled={disabled}
              onChange={(mode) =>
                onChange({ ...timing, zero: mode === "first" ? "" : (table.zero || new Date().toISOString()).slice(0, 16) })
              }
              options={[
                { value: "first", label: "First acquisition" },
                { value: "user", label: "Date and time" },
              ]}
            />
            {zeroMode === "user" ? (
              <input
                type="datetime-local"
                aria-label="Time zero, date and time"
                value={(timing.zero ?? "").slice(0, 16)}
                disabled={disabled}
                onChange={(e) => e.target.value && onChange({ ...timing, zero: e.target.value })}
                className="h-8 rounded-full border border-line bg-surface px-3 font-mono text-[13px] text-ink"
              />
            ) : (
              <span className="font-mono text-[13px] text-ink">{table.zero ? when(table.zero) : "not found"}</span>
            )}
          </div>

          <table className="mt-5 w-full text-[13px]">
            <thead>
              <tr className="text-left text-[12px] text-slate">
                <th className="w-8 pb-2 font-medium"><span className="sr-only">Include</span></th>
                <th className="pb-2 font-medium">Folder</th>
                <th className="pb-2 font-medium">Plate name</th>
                <th className="pb-2 text-right font-medium">t</th>
                <th className="pb-2 text-right font-medium">Images</th>
                <th className="pb-2 text-right font-medium">Wells</th>
                <th className="pb-2 pl-6 font-medium">Acquired</th>
                <th className="w-[150px] pb-2 text-right font-medium">Time (h)</th>
              </tr>
            </thead>
            <tbody>
              {table.rows.map((r) => (
                <tr key={r.id} className={`border-t border-line ${r.include ? "" : "opacity-50"}`}>
                  <td className="py-2">
                    <input type="checkbox" aria-label={`Include ${r.prefix} t${r.t}`} checked={r.include} disabled={disabled}
                      onChange={(e) => setRow(r.id, { include: e.target.checked })} className="size-4 accent-[var(--color-azure-deep)]" />
                  </td>
                  <td className="max-w-[220px] truncate py-2 font-mono text-[12px] text-ink" title={folderOf(r)}>{folderOf(r)}</td>
                  <td className="py-2 font-mono text-[12px] text-ink">{r.prefix}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-ink">{r.t}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate">{num(r.images)}</td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate">{num(r.wells)}</td>
                  <td className="py-2 pl-6">
                    <span className={r.detected ? "text-ink" : "text-slate"}>{when(r.detected)}</span>
                    {r.source && <span className="ml-2 rounded-full bg-frost px-2 py-0.5 text-[11px] text-slate">{SOURCE[r.source]}</span>}
                  </td>
                  <td className="py-2">
                    <div className="flex items-center justify-end gap-1">
                      {r.hours_source === "manual" && (
                        <button type="button" aria-label="Reset to the detected time" title="Reset to the detected time" disabled={disabled}
                          onClick={() => setRow(r.id, { hours: null })}
                          className="grid size-7 place-items-center rounded-full text-slate hover:bg-frost hover:text-ink">
                          <RotateCcw size={13} />
                        </button>
                      )}
                      <HoursInput row={r} disabled={disabled || !r.include} onCommit={(hours) => setRow(r.id, { hours })} />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {series.length > 0 && (
            <div className="mt-6 border-t border-line pt-4">
              <h3 className="text-[13px] font-medium text-ink">Interval per time point</h3>
              <p className="mt-1 text-[12px] text-slate">For runs with more than one t. Time (h) of the first t stays. Each next t adds the interval.</p>
              <div className="mt-3 flex flex-col gap-2">
                {series.map((g) => (
                  <IntervalRow key={g.key} rows={g.rows} disabled={disabled} onApply={(interval) => applyInterval(g.rows, interval)} />
                ))}
              </div>
            </div>
          )}
        </div>

        <footer className="flex items-center gap-3 border-t border-line px-6 py-4">
          <div className="min-w-0 flex-1 text-[13px]">
            {table.missing > 0 ? (
              <Warn>Time (h) not set for {table.missing} acquisitions. Type the hours, or set time zero and the interval.</Warn>
            ) : (
              <p className="text-slate">
                <span className="font-mono text-ink">{table.included}</span> of <span className="font-mono text-ink">{table.rows.length}</span> acquisitions included.
              </p>
            )}
          </div>
          <Button size="md" disabled={disabled} onClick={() => onChange({})}>Reset</Button>
          <PrimaryButton onClick={onClose}>Done</PrimaryButton>
        </footer>
      </div>
    </div>
  );
}

function HoursInput({ row, disabled, onCommit }: { row: TimeRow; disabled?: boolean; onCommit: (h: number | null) => void }) {
  const shown = row.hours === null ? "" : String(Number(row.hours.toFixed(2)));
  const [draft, setDraft] = useState(shown);
  useEffect(() => setDraft(shown), [shown]);

  function commit() {
    const text = draft.trim().replace(",", ".");
    if (text === shown) return;
    if (!text) return onCommit(null);
    const value = Number(text);
    if (Number.isFinite(value)) onCommit(value);
    else setDraft(shown);
  }

  return (
    <input
      type="text"
      inputMode="decimal"
      aria-label={`Time (h), ${row.prefix} t${row.t}`}
      value={draft}
      placeholder="not set"
      disabled={disabled}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      className={`h-8 w-[88px] rounded-[10px] border px-2.5 text-right font-mono text-[13px] tabular-nums ${
        row.hours === null && row.include ? "border-warn-line bg-warn-bg text-warn-ink placeholder:text-warn-ink" : "border-line bg-frost text-ink"
      } ${row.hours_source === "manual" ? "font-semibold" : ""}`}
    />
  );
}

function IntervalRow({ rows, disabled, onApply }: { rows: TimeRow[]; disabled?: boolean; onApply: (interval: number) => void }) {
  const first = rows[0];
  const last = rows[rows.length - 1];
  const guess = first.hours !== null && last.hours !== null && last.t > first.t ? (last.hours - first.hours) / (last.t - first.t) : NaN;
  const [text, setText] = useState(Number.isFinite(guess) ? String(Number(guess.toFixed(2))) : "");
  const value = Number(text.replace(",", "."));
  const valid = text.trim() !== "" && Number.isFinite(value) && value > 0;
  return (
    <div className="flex flex-wrap items-center gap-3 text-[13px]">
      <span className="min-w-0 font-mono text-[12px] text-ink">{first.prefix}</span>
      <span className="text-slate">
        t{first.t} to t{last.t}, first t at {hoursText(first.hours)}
      </span>
      <span className="ml-auto text-slate">Interval</span>
      <input
        type="text"
        inputMode="decimal"
        aria-label={`Interval in hours, ${first.prefix}`}
        value={text}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        className="h-8 w-[72px] rounded-[10px] border border-line bg-frost px-2.5 text-right font-mono text-[13px] text-ink"
      />
      <span className="text-slate">h</span>
      <Button disabled={disabled || !valid} onClick={() => onApply(value)}>Apply</Button>
    </div>
  );
}
