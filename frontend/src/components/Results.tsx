import { useMemo, useState } from "react";
import { FileSpreadsheet, FileImage, FileText, FolderOpen } from "lucide-react";
import { api, baseName, duration, num, type AnalysisResult } from "../bridge";
import { Button, Card, Stat } from "./controls";
import { PlateHeat } from "./PlateMap";

function fileIcon(path: string) {
  if (path.endsWith(".xlsx")) return <FileSpreadsheet size={16} className="text-azure-deep" aria-hidden="true" />;
  if (path.endsWith(".png")) return <FileImage size={16} className="text-azure-deep" aria-hidden="true" />;
  return <FileText size={16} className="text-azure-deep" aria-hidden="true" />;
}

export function Results({ result }: { result: AnalysisResult | null }) {
  const acqs = result?.acquisitions ?? [];
  const [chosen, setChosen] = useState<string | null>(null);
  const shown = acqs.find((a) => a.id === chosen) ?? acqs[acqs.length - 1] ?? null;

  const { values, treatments, plate } = useMemo(() => {
    const v: Record<string, number> = {};
    const t: Record<string, string> = {};
    let large = false;
    for (const w of result?.wells ?? []) {
      const c = shown ? w.counts[shown.id] : undefined;
      if (c !== undefined) v[w.well] = c;
      t[w.well] = w.treatment;
      if (w.well.charCodeAt(0) > 72 || Number(w.well.slice(1)) > 12) large = true;
    }
    return { values: v, treatments: t, plate: (large ? 384 : 96) as 96 | 384 };
  }, [result, shown]);

  if (!result) {
    return (
      <div className="mx-auto w-full max-w-[1100px] px-8 py-9">
        <h1 className="text-[30px] font-bold leading-[1.15] tracking-[-0.02em] text-ink">Results</h1>
        <p className="mt-3 text-[14px] text-slate">No analysis in this session.</p>
      </div>
    );
  }

  const open = (path: string) => api()?.open_path(path);

  return (
    <div className="mx-auto w-full max-w-[1300px] px-8 pb-12 pt-9">
      <div className="flex flex-wrap items-end gap-4">
        <div className="min-w-0">
          <h1 className="text-[30px] font-bold leading-[1.15] tracking-[-0.02em] text-ink">Results</h1>
          <p className="mt-2 truncate font-mono text-[12px] text-slate" title={result.output_dir}>{result.output_dir}</p>
        </div>
        <div className="ml-auto flex gap-2">
          {result.qc_dir && <Button size="md" onClick={() => open(result.qc_dir!)} icon={<FolderOpen size={15} />}>QC folder</Button>}
          <Button size="md" onClick={() => open(result.output_dir)} icon={<FolderOpen size={15} />}>Output folder</Button>
        </div>
      </div>

      <div className="mt-6 grid grid-cols-5 gap-4 rounded-[16px] border border-line bg-surface px-6 py-5">
        <Stat label="Images counted" value={num(result.counted)} />
        <Stat label="Unreadable" value={num(result.unreadable)} />
        <Stat label="Duration" value={duration(result.seconds)} />
        <Stat label="Images per second" value={num(result.rate, 1)} />
        <Stat label="QC images" value={num(result.qc_images)} />
      </div>
      <p className="mt-2 text-[12px] text-slate">{result.engine}</p>

      <div className="mt-6 grid grid-cols-[minmax(0,1fr)_340px] items-start gap-6">
        <Card
          title="Cells per well"
          aside={
            acqs.length > 1 && (
              <>
                <span className="text-[12px] text-slate">Acquisition</span>
                <select
                  aria-label="Acquisition"
                  value={shown?.id ?? ""}
                  onChange={(e) => setChosen(e.target.value)}
                  className="h-8 max-w-[300px] truncate rounded-full border border-line bg-surface px-3 font-mono text-[12px] text-ink"
                >
                  {acqs.map((a) => (
                    <option key={a.id} value={a.id}>{a.label}</option>
                  ))}
                </select>
              </>
            )
          }
        >
          <PlateHeat plate={plate} values={values} treatments={treatments} />
          <p className="mt-3 text-[12px] text-slate">Sum of all fields of the well{acqs.length > 1 && shown ? `, acquisition ${shown.label}` : ""}.</p>
        </Card>

        <Card title="Files">
          <ul className="flex flex-col gap-1">
            {result.files.map((f) => (
              <li key={f}>
                <button
                  type="button"
                  onClick={() => open(f)}
                  title={f}
                  className="flex h-9 w-full items-center gap-2.5 rounded-[10px] px-2.5 text-left text-[13px] text-ink transition-colors hover:bg-frost"
                >
                  {fileIcon(f)}
                  <span className="min-w-0 truncate">{baseName(f)}</span>
                </button>
              </li>
            ))}
          </ul>
          {!result.plots && <p className="mt-3 text-[12px] text-slate">One Time (h) value only. No plots written.</p>}
        </Card>
      </div>

      <Card title="Counts per well" className="mt-6">
        <div className="max-h-[520px] overflow-y-auto">
          <table className="w-full text-[13px]">
            <thead className="sticky top-0 bg-surface">
              <tr className="text-left text-[12px] text-slate">
                <th className="pb-2 font-medium">Well</th>
                <th className="pb-2 font-medium">Treatment</th>
                <th className="pb-2 text-right font-medium">Images</th>
                {acqs.map((a) => (
                  <th key={a.id} className="pb-2 text-right font-medium">{a.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(result.wells ?? []).map((w) => (
                <tr key={w.well} className="border-t border-line">
                  <td className="py-1.5 font-mono font-medium text-ink">{w.well}</td>
                  <td className="py-1.5 text-ink">{w.treatment}</td>
                  <td className="py-1.5 text-right font-mono tabular-nums text-slate">{w.fields}</td>
                  {acqs.map((a) => (
                    <td key={a.id} className="py-1.5 text-right font-mono tabular-nums text-ink">
                      {w.counts[a.id] === undefined ? <span className="font-sans text-slate">not measured</span> : num(w.counts[a.id])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
