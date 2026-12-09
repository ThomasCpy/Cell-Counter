import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { api, num, type Detection, type ImageData } from "../bridge";
import { Segmented, Switch } from "./controls";

export type Layer = "brightfield" | "probability";

export function PreviewViewer({ detection, runId, index, onIndex, busy, names }: {
  detection: Detection;
  runId: number;
  index: number;
  onIndex: (i: number) => void;
  busy: boolean;
  /** Acquisition id to time label, for example 24.12 h */
  names: Record<string, string>;
}) {
  const [layer, setLayer] = useState<Layer>("brightfield");
  const [marks, setMarks] = useState(true);
  const [image, setImage] = useState<ImageData | null>(null);
  const fields = detection.fields;
  const field = fields[index] ?? fields[0];

  useEffect(() => {
    let live = true;
    api()?.preview_image(index, layer).then((img) => live && setImage(img));
    return () => {
      live = false;
    };
  }, [index, layer, runId]);

  if (!field) return null;
  const several = new Set(fields.map((f) => f.acquisition)).size > 1;
  const name = (id: string) => names[id] ?? "time not set";
  const maxMean = Math.max(1, ...detection.wells.map((w) => w.mean));
  const radius = Math.max(4, detection.width / 150);

  return (
    <div className="mt-5 border-t border-line pt-5">
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1">
          <button type="button" aria-label="Previous field" disabled={index <= 0} onClick={() => onIndex(index - 1)}
            className="grid size-8 place-items-center rounded-full border border-line text-slate hover:text-ink disabled:opacity-40">
            <ChevronLeft size={16} />
          </button>
          <button type="button" aria-label="Next field" disabled={index >= fields.length - 1} onClick={() => onIndex(index + 1)}
            className="grid size-8 place-items-center rounded-full border border-line text-slate hover:text-ink disabled:opacity-40">
            <ChevronRight size={16} />
          </button>
        </div>
        <div className="min-w-0">
          <p className="font-mono text-[13px] font-medium text-ink">
            {field.well} field {field.field}
            {several && <span className="ml-2 text-azure-deep">{name(field.acquisition)}</span>}
          </p>
          <p className="truncate text-[12px] text-slate" title={field.file}>
            Field {index + 1} of {fields.length}, {field.treatment}
          </p>
        </div>
        <div className="ml-auto flex items-center gap-3">
          <Segmented<Layer>
            label="Image"
            value={layer}
            onChange={setLayer}
            options={[
              { value: "brightfield", label: "Brightfield" },
              { value: "probability", label: "Model output" },
            ]}
          />
          <label className="flex items-center gap-2 text-[13px] text-ink">
            <Switch on={marks} onChange={setMarks} label="Detections" />
            Detections
          </label>
        </div>
      </div>

      <div className="relative mx-auto mt-4 w-full max-w-[760px] overflow-hidden rounded-[12px] border border-line bg-frost" style={{ aspectRatio: `${detection.width} / ${detection.height}` }}>
        {image?.src && <img src={image.src} alt={`${field.well} field ${field.field}`} className="absolute inset-0 size-full" draggable={false} />}
        {marks && (
          <svg viewBox={`0 0 ${detection.width} ${detection.height}`} className="absolute inset-0 size-full" aria-hidden="true">
            {detection.points.map(([x, y], i) => (
              <circle key={i} cx={x} cy={y} r={radius} fill="none" stroke="#00B2FF" strokeWidth={1.8} vectorEffect="non-scaling-stroke" />
            ))}
          </svg>
        )}
        {busy && <div className="absolute inset-0 bg-surface/40" />}
      </div>

      <div className="mt-4 flex items-start gap-4">
        <div className="w-[150px] shrink-0 rounded-[12px] bg-mist px-4 py-3">
          <p className="text-[12px] text-slate">Cells in this field</p>
          <p className="font-mono text-[30px] font-medium leading-tight tabular-nums text-azure-deep">{num(field.count)}</p>
        </div>
        <div className="min-w-0 flex-1">
          <p className="mb-1.5 text-[12px] font-medium text-slate">Preview fields</p>
          <div className="flex flex-wrap gap-1.5">
            {fields.map((f) => (
              <button
                key={f.index}
                type="button"
                onClick={() => onIndex(f.index)}
                aria-pressed={f.index === index}
                className={`flex h-7 items-center gap-1.5 rounded-full border px-2.5 font-mono text-[12px] transition-colors ${
                  f.index === index ? "border-azure-deep bg-mist font-semibold text-azure-deep" : "border-line text-ink hover:border-azure-deep"
                }`}
              >
                <span>{f.well}</span>
                {several && <span className="text-slate">{name(f.acquisition)}</span>}
                <span className="text-slate">f{f.field}</span>
                <span className="tabular-nums">{num(f.count)}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <table className="mt-5 w-full text-[13px]">
        <thead>
          <tr className="text-left text-[12px] text-slate">
            <th className="pb-2 font-medium">Well</th>
            {several && <th className="pb-2 font-medium">Time point</th>}
            <th className="pb-2 font-medium">Treatment</th>
            <th className="pb-2 text-right font-medium">Fields</th>
            <th className="pb-2 text-right font-medium">Cells</th>
            <th className="pb-2 pl-4 font-medium">Mean per field</th>
          </tr>
        </thead>
        <tbody>
          {detection.wells.map((w) => (
            <tr key={`${w.well}|${w.acquisition}`} className="border-t border-line">
              <td className="py-2 font-mono font-medium text-ink">{w.well}</td>
              {several && <td className="py-2 font-mono text-ink">{name(w.acquisition)}</td>}
              <td className="max-w-[220px] truncate py-2 text-ink" title={w.treatment}>{w.treatment}</td>
              <td className="py-2 text-right font-mono tabular-nums text-slate">{w.fields}</td>
              <td className="py-2 text-right font-mono tabular-nums text-ink">{num(w.count)}</td>
              <td className="py-2 pl-4">
                <div className="flex items-center gap-3">
                  <div className="h-[7px] w-full max-w-[160px] rounded-full bg-mist">
                    <div className="h-full rounded-full bg-azure" style={{ width: `${(w.mean / maxMean) * 100}%` }} />
                  </div>
                  <span className="w-[48px] text-right font-mono tabular-nums text-ink">{num(w.mean, 1)}</span>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
