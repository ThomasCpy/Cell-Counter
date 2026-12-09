import { num } from "../bridge";

const SEQ = [
  "bg-seq-1 text-on-seq-1",
  "bg-seq-2 text-on-seq-2",
  "bg-seq-3 text-on-seq-3",
  "bg-seq-4 text-on-seq-4",
];

export function plateShape(plate: 96 | 384) {
  return plate === 384 ? { rows: 16, cols: 24 } : { rows: 8, cols: 12 };
}

export const wellName = (r: number, c: number) => `${String.fromCharCode(65 + r)}${String(c + 1).padStart(2, "0")}`;

/** Test-well picker: wells with images can be selected */
export function PlatePicker({ plate, present, selected, onToggle, treatments, disabled }: {
  plate: 96 | 384;
  present: Set<string>;
  selected: Set<string>;
  onToggle: (well: string) => void;
  treatments?: Record<string, string>;
  disabled?: boolean;
}) {
  const { rows, cols } = plateShape(plate);
  const cell = plate === 384 ? "max-w-[24px] text-[8px]" : "max-w-[40px] text-[10px]";
  return (
    <div>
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
              {Array.from({ length: cols }, (_, c) => {
                const w = wellName(r, c);
                const has = present.has(w);
                const on = selected.has(w);
                const treatment = treatments?.[w];
                return (
                  <td key={c}>
                    <button
                      type="button"
                      disabled={!has || disabled}
                      aria-pressed={on}
                      aria-label={`${w}${treatment ? `, ${treatment}` : ""}${has ? "" : ", no image"}`}
                      title={has ? `${w}${treatment ? `: ${treatment}` : ""}` : `${w}: no image`}
                      onClick={() => onToggle(w)}
                      className={`mx-auto grid aspect-square w-full ${cell} place-items-center rounded-full font-mono transition-colors ${
                        on
                          ? "border-2 border-azure-deep bg-mist font-semibold text-azure-deep"
                          : has
                            ? "border border-line bg-surface text-slate hover:border-azure-deep hover:text-azure-deep"
                            : "border border-dashed border-faint bg-transparent text-transparent"
                      }`}
                    >
                      {on ? w : ""}
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Count per well on the azure ramp, each well keeps its number */
export function PlateHeat({ plate, values, treatments }: {
  plate: 96 | 384;
  values: Record<string, number>;
  treatments?: Record<string, string>;
}) {
  const { rows, cols } = plateShape(plate);
  const list = Object.values(values);
  const min = list.length ? Math.min(...list) : 0;
  const max = list.length ? Math.max(...list) : 0;
  const step = (v: number) => (max > min ? Math.min(3, Math.floor(((v - min) / (max - min)) * 4)) : 3);
  const cell = plate === 384 ? "h-[24px] w-full text-[8px]" : "h-[38px] w-full text-[11px]";
  const bounds = [0, 1, 2, 3].map((i) => [min + ((max - min) * i) / 4, min + ((max - min) * (i + 1)) / 4]);
  return (
    <div>
      <div>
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
                {Array.from({ length: cols }, (_, c) => {
                  const w = wellName(r, c);
                  const v = values[w];
                  const t = treatments?.[w];
                  return (
                    <td key={c}>
                      {v === undefined ? (
                        <div title={`${w}: no image`} className={`${cell} rounded-[8px] border border-dashed border-faint`} />
                      ) : (
                        <div
                          title={`${w}${t ? `, ${t}` : ""}: ${num(v)} cells`}
                          className={`${cell} grid place-items-center overflow-hidden rounded-[8px] font-mono font-medium tabular-nums ${SEQ[step(v)]}`}
                        >
                          {num(v)}
                        </div>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-4 text-[12px] text-slate">
        {bounds.map(([a, b], i) => (
          <span key={i} className="flex items-center gap-1.5">
            <span className={`inline-block h-3 w-5 rounded-[4px] ${SEQ[i].split(" ")[0]}`} />
            <span className="font-mono tabular-nums">{num(a)} to {num(b)}</span>
          </span>
        ))}
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-3 w-5 rounded-[4px] border border-dashed border-faint" />
          No image
        </span>
      </div>
    </div>
  );
}
