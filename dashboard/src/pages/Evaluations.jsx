import React, { useEffect, useState } from "react";
import { api, post } from "../api.js";
import { usePolling } from "../hooks.js";
import { Badge, Bars, Card, ErrorNote, Table, money, pct, secs, when } from "../ui.jsx";

const METRICS = [
  ["task_completion_rate", "Task completion", pct],
  ["output_correctness_rate", "Output correctness", pct],
  ["tool_selection_accuracy", "Tool selection accuracy", pct],
  ["tool_success_rate", "Tool execution success", pct],
  ["hallucination_rate", "Hallucination frequency", pct],
  ["recovery_success_rate", "Recovery success", pct],
  ["avg_duration_s", "Avg execution time", secs],
  ["avg_tokens", "Avg tokens / task", (v) => (v == null ? "-" : Math.round(v).toLocaleString())],
  ["avg_cost_usd", "Cost / task", money],
];

export default function Evaluations() {
  const { data: datasets } = usePolling("/api/datasets", 0);
  const { data: agents } = usePolling("/api/agents", 0);
  const { data: evals, error, reload } = usePolling("/api/evaluations", 3000);
  const [dataset, setDataset] = useState("");
  const [chosen, setChosen] = useState([]);
  const [repeats, setRepeats] = useState(3);
  const [selected, setSelected] = useState(null);
  const [report, setReport] = useState(null);
  const [formError, setFormError] = useState(null);

  useEffect(() => { if (!dataset && datasets?.length) setDataset(datasets[0].name); }, [datasets, dataset]);
  // show the newest evaluation by default so the comparison is visible immediately
  useEffect(() => { if (!selected && evals?.length) setSelected(evals[0].id); }, [evals, selected]);
  useEffect(() => {
    if (!selected) return undefined;
    const load = () => api(`/api/evaluations/${selected}`).then(setReport).catch(setFormError);
    load();
    const id = setInterval(() => report?.status === "running" && load(), 2000);
    return () => clearInterval(id);
  }, [selected, report?.status]);

  async function start() {
    try {
      const res = await post("/api/evaluations", { dataset, agents: chosen, repeats: Number(repeats) });
      setFormError(null);
      setSelected(res.id);
      reload();
    } catch (e) {
      setFormError(e);
    }
  }

  const toggle = (name) => setChosen((c) => (c.includes(name) ? c.filter((n) => n !== name) : [...c, name]));
  const summary = report?.status === "completed" ? report.summary : null;

  return (
    <>
      <Card title="Run a benchmark">
        <div className="flex flex-wrap items-end gap-4">
          <label className="text-xs text-slate-500">Dataset
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} className="mt-1 block rounded border border-slate-300 px-2 py-1.5 text-sm">
              {(datasets || []).map((d) => <option key={d.name} value={d.name}>{d.name} ({d.cases} cases)</option>)}
            </select>
          </label>
          <label className="text-xs text-slate-500">Repeats per case
            <input type="number" min="1" max="50" value={repeats} onChange={(e) => setRepeats(e.target.value)} className="mt-1 block w-24 rounded border border-slate-300 px-2 py-1.5 text-sm" />
          </label>
          <fieldset className="flex flex-wrap gap-3 text-sm">
            <legend className="text-xs text-slate-500">Agents to compare</legend>
            {(agents || []).map((a) => (
              <label key={a.name} className="flex items-center gap-1">
                <input type="checkbox" checked={chosen.includes(a.name)} onChange={() => toggle(a.name)} />{a.name}
              </label>
            ))}
          </fieldset>
          <button onClick={start} disabled={!chosen.length || !dataset} className="rounded bg-indigo-600 px-3 py-2 text-sm text-white disabled:opacity-40">Run evaluation</button>
        </div>
        <p className="mt-2 text-xs text-slate-500">Benchmark runs auto-approve sensitive tools (the decision is still audited) and are hidden from the normal run list.</p>
        <div className="mt-2"><ErrorNote error={formError} /></div>
      </Card>

      {summary && (
        <Card title={`Comparison - ${report.dataset} (${report.repeats} repeats)`}>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr><th className="px-2 py-2">Metric</th>{Object.keys(summary).map((a) => <th key={a} className="px-2 py-2">{a}</th>)}</tr>
              </thead>
              <tbody>
                {METRICS.map(([key, label, fmt]) => (
                  <tr key={key} className="border-b border-slate-100">
                    <td className="px-2 py-2 text-slate-600">{label}</td>
                    {Object.entries(summary).map(([agent, m]) => <td key={agent} className="px-2 py-2 font-medium">{fmt(m[key])}</td>)}
                  </tr>
                ))}
                <tr><td className="px-2 py-2 text-slate-600">Runs</td>{Object.entries(summary).map(([a, m]) => <td key={a} className="px-2 py-2">{m.runs}</td>)}</tr>
              </tbody>
            </table>
          </div>
          <div className="mt-4 grid gap-6 md:grid-cols-2">
            <div><h3 className="mb-2 text-xs uppercase text-slate-500">Output correctness</h3>
              <Bars format={pct} items={Object.entries(summary).map(([a, m]) => ({ label: a, value: m.output_correctness_rate ?? 0 }))} /></div>
            <div><h3 className="mb-2 text-xs uppercase text-slate-500">Hallucination frequency</h3>
              <Bars format={pct} items={Object.entries(summary).map(([a, m]) => ({ label: a, value: m.hallucination_rate ?? 0, color: "bg-orange-500" }))} /></div>
          </div>
        </Card>
      )}
      {report?.status === "running" && <p className="text-sm text-slate-500">Evaluation running...</p>}
      {report?.status === "failed" && <ErrorNote error={{ message: JSON.stringify(report.summary) }} />}

      {report?.status === "completed" && (
        <Card title="Failed or incorrect cases">
          <Table rows={report.cases.filter((c) => !c.correct).map((c, i) => ({ ...c, id: i }))} empty="Every case was answered correctly."
            columns={[
              { label: "Agent", render: (c) => c.agent },
              { label: "Case", render: (c) => c.case_id },
              { label: "Status", render: (c) => <><Badge value={c.status} />{c.termination_reason && <span className="ml-1 text-xs text-slate-500">{c.termination_reason}</span>}</> },
              { label: "Flags", render: (c) => (c.hallucinations.length ? c.hallucinations.join("; ") : "-") },
              { label: "Run", render: (c) => <a className="font-mono text-xs text-indigo-600" href={`#/runs/${c.run_id}`}>{c.run_id}</a> },
            ]} />
        </Card>
      )}

      <Card title="Past evaluations">
        <ErrorNote error={error} />
        <Table rows={evals} onRowClick={(e) => setSelected(e.id)} empty="No evaluations yet."
          columns={[
            { label: "When", render: (e) => when(e.created_at) },
            { label: "Dataset", render: (e) => e.dataset },
            { label: "Agents", render: (e) => e.agents.join(", ") },
            { label: "Repeats", render: (e) => e.repeats },
            { label: "Status", render: (e) => <Badge value={e.status} /> },
          ]} />
      </Card>
    </>
  );
}
