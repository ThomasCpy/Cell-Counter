import { useState } from "react";
import { num } from "../bridge";
import { Button, Slider } from "./controls";
import { PlateCounts } from "./PlateMap";

export type RunAcquisition = { id: string; label: string; short: string };

/** Cells per well during and after the full run, one time point at a time */
export function RunCounts({ plate, present, acquisitions, counts, fields, current, running, done, total, treatments }: {
  plate: 96 | 384;
  present: Set<string>;
  acquisitions: RunAcquisition[];
  counts: Record<string, Record<string, number>>;
  fields: Record<string, Record<string, number>>;
  current?: string;
  running: boolean;
  done: number;
  total: number;
  treatments?: Record<string, string>;
}) {
  // null: follow the acquisition in progress, or the last one after the run
  const [chosen, setChosen] = useState<number | null>(null);
  if (!acquisitions.length) return <p className="text-[13px] text-slate">No acquisition in the run.</p>;
  const following = Math.max(0, acquisitions.findIndex((a) => a.id === current));
  const index = Math.min(chosen ?? (running ? following : acquisitions.length - 1), acquisitions.length - 1);
  const shown = acquisitions[index];
  const counting = running && shown.id === current;
  return (
    <>
      {acquisitions.length > 1 && (
        <div className="mb-3 flex items-center gap-4">
          <span className="shrink-0 text-[12px] text-slate">Time point</span>
          <div className="min-w-0 flex-1">
            <Slider label="Time point" value={index} min={0} max={acquisitions.length - 1} step={1}
              onChange={setChosen} format={(i) => acquisitions[i]?.short ?? ""} />
          </div>
          {running && chosen !== null && <Button onClick={() => setChosen(null)}>Follow the run</Button>}
        </div>
      )}
      <p className="mb-2 text-[12px] text-slate">
        <span className="font-mono text-ink">{shown.label}</span>
        {counting && ", counting now"}
      </p>
      <PlateCounts plate={plate} present={present} values={counts[shown.id] ?? {}} fields={fields[shown.id]} treatments={treatments} />
      <p className="mt-3 text-[12px] leading-relaxed text-slate">
        Sum of the fields counted in the well. Darker wells have more cells than lighter wells at this time point.
        {running && (
          <>
            {" "}<span className="font-mono text-ink">{num(done)}</span> of <span className="font-mono text-ink">{num(total)}</span> images counted.
          </>
        )}
      </p>
    </>
  );
}
