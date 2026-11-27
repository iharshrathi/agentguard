import React, { useState } from "react";
import { post } from "../api.js";
import { usePolling } from "../hooks.js";
import { Badge, Card, ErrorNote, Json, Stat, money, secs } from "../ui.jsx";

const TYPE_STYLE = {
  decision: "border-indigo-300", tool: "border-sky-300", final: "border-green-400",
  approval: "border-amber-400", guardrail: "border-orange-500", error: "border-red-500", validation: "border-red-300",
};

function StepSummary({ step }) {
  const d = step.data || {};
  if (step.type === "decision") {
    return d.final ? "decided to give the final answer"
      : d.tool ? `decided to call ${d.tool}(${JSON.stringify(d.args)})` : "gave an invalid reply";
  }
  if (step.type === "tool") return step.ok ? `${step.name} returned: ${String(d.output ?? "").slice(0, 80)}` : `${step.name} failed: ${d.error}`;
  if (step.type === "final") return `final answer: ${String(d.answer ?? "").slice(0, 100)}`;
  if (step.type === "approval") return `human approval for ${step.name}: ${step.ok ? "approved" : "denied"}`;
  if (step.type === "guardrail") return `stopped by guardrail "${step.name}": ${d.message}`;
  return d.error || step.name || step.type;
}

export default function RunDetail({ runId }) {
  const { data: run, error, reload } = usePolling(`/api/runs/${runId}`, 2000);
  const { data: analysis } = usePolling(`/api/runs/${runId}/analysis`, 4000);
  const [selected, setSelected] = useState(null);
  const [actionError, setActionError] = useState(null);

  if (error) return <ErrorNote error={error} />;
  if (!run) return <p className="text-sm text-slate-500">Loading...</p>;

  const act = async (path) => { try { await post(path); setActionError(null); reload(); } catch (e) { setActionError(e); } };
  const canResume = ["failed", "interrupted"].includes(run.status) || (run.status === "terminated" && run.termination_reason === "cancelled");
  const pending = (run.approvals || []).filter((a) => a.status === "pending");
  const step = run.steps.find((s) => s.id === selected) || null;

  return (
    <>
      <div className="flex flex-wrap items-center gap-3">
        <a href="#/runs" className="text-sm text-indigo-600">&larr; Runs</a>
        <h1 className="font-mono text-sm">{run.id}</h1>
        <Badge value={run.status} />
        {run.termination_reason && <span className="text-xs text-slate-500">({run.termination_reason})</span>}
        <div className="ml-auto flex gap-2">
          {run.active && <button onClick={() => act(`/api/runs/${runId}/cancel`)} className="rounded border border-slate-300 px-3 py-1 text-sm">Cancel</button>}
          {canResume && <button onClick={() => act(`/api/runs/${runId}/resume`)} className="rounded bg-indigo-600 px-3 py-1 text-sm text-white">Resume from checkpoint</button>}
        </div>
      </div>
      <ErrorNote error={actionError} />

      <Card title="Task"><p className="text-sm">{run.task}</p>
        <p className="mt-2 text-xs text-slate-500">Agent: <b>{run.agent}</b></p></Card>

      {pending.map((a) => (
        <div key={a.id} className="rounded-lg border border-amber-300 bg-amber-50 p-4">
          <p className="text-sm font-medium">The agent wants to call <code>{a.tool}</code> and needs a human decision.</p>
          <div className="my-2"><Json value={a.args} /></div>
          <button onClick={() => post(`/api/approvals/${a.id}/decision`, { approved: true }).then(reload).catch(setActionError)} className="mr-2 rounded bg-green-600 px-3 py-1 text-sm text-white">Approve</button>
          <button onClick={() => post(`/api/approvals/${a.id}/decision`, { approved: false, reason: "denied in dashboard" }).then(reload).catch(setActionError)} className="rounded bg-red-600 px-3 py-1 text-sm text-white">Deny</button>
        </div>
      ))}

      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        <Stat label="Steps" value={run.step_count} />
        <Stat label="Tool calls" value={run.tool_calls} />
        <Stat label="Failures" value={run.failures} hint={`${run.retries} retries`} />
        <Stat label="Tokens" value={(run.input_tokens + run.output_tokens).toLocaleString()} />
        <Stat label="Cost" value={money(run.cost_usd)} />
      </div>

      {analysis && (
        <Card title="Why did it end this way?">
          <p className="text-sm">{analysis.summary}</p>
          {analysis.suggestion && <p className="mt-1 text-sm text-slate-600"><b>Suggestion:</b> {analysis.suggestion}</p>}
          {analysis.hallucination_flags.length > 0 && (
            <ul className="mt-2 list-disc pl-5 text-sm text-orange-700">
              {analysis.hallucination_flags.map((f) => <li key={f}>Possible hallucination: {f}</li>)}
            </ul>
          )}
          {Object.keys(analysis.failure_counts).length > 0 && (
            <p className="mt-2 text-xs text-slate-500">Failure kinds: {Object.entries(analysis.failure_counts).map(([k, n]) => `${k} x${n}`).join(", ")}</p>
          )}
        </Card>
      )}

      {run.answer && <Card title="Final answer"><p className="whitespace-pre-wrap text-sm">{run.answer}</p></Card>}
      {run.error && !run.answer && <ErrorNote error={{ message: run.error }} />}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Execution trace (click a step)">
          <ol className="space-y-2">
            {run.steps.map((s) => (
              <li key={s.id} onClick={() => setSelected(s.id)}
                  className={`cursor-pointer rounded border-l-4 bg-slate-50 p-2 text-sm hover:bg-slate-100 ${TYPE_STYLE[s.type] || "border-slate-300"} ${s.ok === false ? "bg-red-50" : ""} ${selected === s.id ? "ring-2 ring-indigo-400" : ""}`}>
                <div className="flex justify-between text-xs text-slate-500">
                  <span>#{s.idx} {s.type}{s.ok === false ? " (failed)" : ""}</span>
                  <span>{s.latency_ms ? `${s.latency_ms.toFixed(1)} ms` : ""}{s.input_tokens ? ` | ${s.input_tokens + s.output_tokens} tok` : ""}</span>
                </div>
                <div className="break-words"><StepSummary step={s} /></div>
              </li>
            ))}
          </ol>
        </Card>
        <Card title={step ? `Step #${step.idx} - ${step.type}` : "Step inspector"}>
          {step ? (
            <>
              <dl className="mb-2 grid grid-cols-2 gap-1 text-xs text-slate-600">
                <dt>Name</dt><dd>{step.name || "-"}</dd>
                <dt>OK</dt><dd>{String(step.ok)}</dd>
                <dt>Latency</dt><dd>{secs((step.latency_ms || 0) / 1000)}</dd>
                <dt>Tokens in/out</dt><dd>{step.input_tokens} / {step.output_tokens}</dd>
                <dt>Cost</dt><dd>{money(step.cost_usd)}</dd>
              </dl>
              <Json value={step.data} />
            </>
          ) : <p className="text-sm text-slate-500">Select a step to see exactly what the agent decided, which arguments it used, what the tool returned and why it failed.</p>}
        </Card>
      </div>
    </>
  );
}
