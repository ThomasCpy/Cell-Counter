import type { CSSProperties, ReactNode } from "react";
import { num } from "../bridge";

const SEQ = [
  "bg-seq-1 text-on-seq-1",
  "bg-seq-2 text-on-seq-2",
  "bg-seq-3 text-on-seq-3",
  "bg-seq-4 text-on-seq-4",
];

const NO_IMAGE = "bg-faint";

// Live count shade: ring and fill mix more azure for more cells
const ring = (x: number) => `color-mix(in oklab, var(--color-azure-deep) ${Math.round(25 + x * 75)}%, var(--color-surface))`;
const fill = (x: number) => `color-mix(in oklab, var(--color-azure) ${Math.round(6 + x * 40)}%, var(--color-surface))`;

export function plateShape(plate: 96 | 384) {
  return plate === 384 ? { rows: 16, cols: 24 } : { rows: 8, cols: 12 };
}

export const wellName = (r: number, c: number) => `${String.fromCharCode(65 + r)}${String(c + 1).padStart(2, "0")}`;

/** 12,400 as 12.4k so the number fits in a well */
const compact = (n: number) => (n >= 10000 ? `${Number((n / 1000).toFixed(1))}k` : num(n));

/** Row and column labels around the wells */
function Grid({ plate, well }: { plate: 96 | 384; well: (name: string) => ReactNode }) {
  const { rows, cols } = plateShape(plate);
  return (
    <table className="w-full table-fixed border-separate border-spacing-[3px]">
      <colgroup>
        <col className="w-5" />
      </colgroup>
      <thead>
        <tr>
          <th />
          {Array.from({ length: cols }, (_, c) => (
            <th key={c} className="font-mono text-[10px] font-normal text-slate">{c + 1}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {Array.from({ length: rows }, (_, r) => (
          <tr key={r}>
            <th className="pr-1 font-mono text-[10px] font-normal text-slate">{String.fromCharCode(65 + r)}</th>
            {Array.from({ length: cols }, (_, c) => (
              <td key={c}>{well(wellName(r, c))}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const round = (plate: 96 | 384) =>
  `mx-auto grid aspect-square w-full place-items-center rounded-full font-mono ${plate === 384 ? "max-w-[24px] text-[8px]" : "max-w-[44px] text-[10px]"}`;

/** Test-well picker: wells with images can be selected */
export function PlatePicker({ plate, present, selected, onToggle, treatments, disabled }: {
  plate: 96 | 384;
  present: Set<string>;
  selected: Set<string>;
  onToggle: (well: string) => void;
  treatments?: Record<string, string>;
  disabled?: boolean;
}) {
  return (
    <Grid
      plate={plate}
      well={(w) => {
        const has = present.has(w);
        const on = selected.has(w);
        const treatment = treatments?.[w];
        return (
          <button
            type="button"
            disabled={!has || disabled}
            aria-pressed={on}
            aria-label={`${w}${treatment ? `, ${treatment}` : ""}${has ? "" : ", no image"}`}
            title={has ? `${w}${treatment ? `: ${treatment}` : ""}` : `${w}: no image`}
            onClick={() => onToggle(w)}
            className={`${round(plate)} transition-colors ${
              on
                ? "border-2 border-azure-deep bg-mist font-semibold text-azure-deep"
                : has
                  ? "border border-line bg-surface text-slate hover:border-azure-deep hover:text-azure-deep"
                  : `${NO_IMAGE} cursor-default`
            }`}
          >
            {on ? w : ""}
          </button>
        );
      }}
    />
  );
}

/** Cells per well on round wells, shade relative to the lowest and highest well shown */
export function PlateCounts({ plate, present, values, fields, treatments }: {
  plate: 96 | 384;
  present: Set<string>;
  values: Record<string, number>;
  fields?: Record<string, number>;
  treatments?: Record<string, string>;
}) {
  const list = Object.values(values);
  const min = list.length ? Math.min(...list) : 0;
  const max = list.length ? Math.max(...list) : 0;
  const level = (v: number) => (max > min ? (v - min) / (max - min) : 1);
  const pending = [...present].some((w) => values[w] === undefined);
  return (
    <div>
      <Grid
        plate={plate}
        well={(w) => {
          const v = values[w];
          const t = treatments?.[w];
          if (v === undefined) {
            const has = present.has(w);
            return (
              <div
                title={`${w}${t ? `, ${t}` : ""}: ${has ? "not counted yet" : "no image"}`}
                className={`${round(plate)} ${has ? "border border-line bg-surface" : NO_IMAGE}`}
              />
            );
          }
          const x = level(v);
          const f = fields?.[w];
          return (
            <div
              title={`${w}${t ? `, ${t}` : ""}: ${num(v)} cells${f ? `, ${f} fields` : ""}`}
              style={{ borderColor: ring(x), backgroundColor: fill(x) } as CSSProperties}
              className={`${round(plate)} border-2 font-medium tabular-nums text-ink transition-colors duration-300`}
            >
              {plate === 96 ? compact(v) : ""}
            </div>
          );
        }}
      />
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-[12px] text-slate">
        {list.length > 0 && (
          <span className="flex items-center gap-2">
            <span className="font-mono tabular-nums">{num(min)}</span>
            <span className="inline-block h-3 w-28 rounded-full border border-line"
              style={{ background: `linear-gradient(to right, ${fill(0)}, ${fill(1)})` }} />
            <span className="font-mono tabular-nums">{num(max)}</span>
            <span>cells per well</span>
          </span>
        )}
        {pending && (
          <span className="flex items-center gap-1.5">
            <span className="inline-block size-3 rounded-full border border-line bg-surface" />
            Not counted yet
          </span>
        )}
        <span className="flex items-center gap-1.5">
          <span className={`inline-block size-3 rounded-full ${NO_IMAGE}`} />
          No image
        </span>
      </div>
    </div>
  );
}

/** Count per well on the azure ramp, each well keeps its number */
export function PlateHeat({ plate, values, treatments }: {
  plate: 96 | 384;
  values: Record<string, number>;
  treatments?: Record<string, string>;
}) {
  const list = Object.values(values);
  const min = list.length ? Math.min(...list) : 0;
  const max = list.length ? Math.max(...list) : 0;
  const step = (v: number) => (max > min ? Math.min(3, Math.floor(((v - min) / (max - min)) * 4)) : 3);
  const cell = plate === 384 ? "h-[24px] w-full text-[8px]" : "h-[38px] w-full text-[11px]";
  const bounds = [0, 1, 2, 3].map((i) => [min + ((max - min) * i) / 4, min + ((max - min) * (i + 1)) / 4]);
  return (
    <div>
      <Grid
        plate={plate}
        well={(w) => {
          const v = values[w];
          const t = treatments?.[w];
          return v === undefined ? (
            <div title={`${w}: no image`} className={`${cell} rounded-[8px] ${NO_IMAGE}`} />
          ) : (
            <div
              title={`${w}${t ? `, ${t}` : ""}: ${num(v)} cells`}
              className={`${cell} grid place-items-center overflow-hidden rounded-[8px] font-mono font-medium tabular-nums ${SEQ[step(v)]}`}
            >
              {num(v)}
            </div>
          );
        }}
      />
      <div className="mt-3 flex flex-wrap items-center gap-4 text-[12px] text-slate">
        {bounds.map(([a, b], i) => (
          <span key={i} className="flex items-center gap-1.5">
            <span className={`inline-block h-3 w-5 rounded-[4px] ${SEQ[i].split(" ")[0]}`} />
            <span className="font-mono tabular-nums">{num(a)} to {num(b)}</span>
          </span>
        ))}
        <span className="flex items-center gap-1.5">
          <span className={`inline-block h-3 w-5 rounded-[4px] ${NO_IMAGE}`} />
          No image
        </span>
      </div>
    </div>
  );
}
