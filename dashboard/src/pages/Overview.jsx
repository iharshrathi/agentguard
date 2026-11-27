import React from "react";
import { usePolling } from "../hooks.js";
import { Badge, Bars, Card, ErrorNote, Stat, Table, money, when } from "../ui.jsx";

const ms = (v) => `${Number(v).toFixed(1)} ms`;

export default function Overview() {
  const { data: m, error } = usePolling("/api/metrics", 3000);
  const { data: runs } = usePolling("/api/runs?limit=8", 3000);
  const { data: evals } = usePolling("/api/evaluations", 10000);
  if (error) return <ErrorNote error={error} />;
  if (!m) return <p className="text-sm text-slate-500">Loading...</p>;

  const by = m.runs_by_status;
  const failed = (by.failed || 0) + (by.terminated || 0);
  const tools = Object.entries(m.tool_stats).map(([name, s]) => ({
    label: `${name} (${s.calls} calls)`, value: s.calls, color: s.failures ? "bg-amber-500" : "bg-indigo-500",
  }));
  const latestEval = (evals || []).find((e) => e.status === "completed");
  const breakers = Object.entries(m.circuit_breakers || {});

  return (
    <>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4 lg:grid-cols-6">
        <Stat label="Agents" value={m.agents} />
        <Stat label="Runs" value={m.runs_total} hint={`${by.running || 0} running`} />
        <Stat label="Failed / stopped" value={failed} hint={`${by.succeeded || 0} succeeded`} />
        <Stat label="Tokens" value={(m.input_tokens + m.output_tokens).toLocaleString()}
              hint={`${m.input_tokens.toLocaleString()} in / ${m.output_tokens.toLocaleString()} out`} />
        <Stat label="Estimated cost" value={money(m.cost_usd)} />
        <Stat label="Pending approvals" value={m.pending_approvals} />
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Latency">
          <dl className="space-y-2 text-sm">
            <div className="flex justify-between"><dt>LLM calls</dt><dd>{m.llm_latency.count}</dd></div>
            <div className="flex justify-between"><dt>LLM avg / p95</dt>
              <dd>{ms(m.llm_latency.avg_ms)} / {ms(m.llm_latency.p95_ms)}</dd></div>
            <div className="flex justify-between"><dt>Tool calls</dt><dd>{m.tool_latency.count}</dd></div>
            <div className="flex justify-between"><dt>Tool avg / p95</dt>
              <dd>{ms(m.tool_latency.avg_ms)} / {ms(m.tool_latency.p95_ms)}</dd></div>
          </dl>
        </Card>
        <Card title="Tool usage (amber = had failures)">
          {tools.length ? <Bars items={tools} /> : <p className="text-sm text-slate-500">No tool calls yet.</p>}
        </Card>
        <Card title="Health">
          <p className="mb-2 text-xs text-slate-500">Circuit breakers stop calls to dependencies that keep failing.</p>
          {breakers.length === 0 && <p className="text-sm text-slate-500">All circuits closed (nothing tripped).</p>}
          {breakers.map(([name, state]) => (
            <div key={name} className="flex justify-between text-sm">
              <span>{name}</span><Badge value={state} />
            </div>
          ))}
          {latestEval && (
            <p className="mt-3 text-xs text-slate-500">
              Latest evaluation: <a className="text-indigo-600" href="#/evaluations">{latestEval.dataset}</a> ({when(latestEval.created_at)})
            </p>
          )}
        </Card>
      </div>

      <Card title="Recent runs" right={<a href="#/runs" className="text-sm text-indigo-600">All runs</a>}>
        <Table rows={runs} onRowClick={(r) => (window.location.hash = `#/runs/${r.id}`)}
          columns={[
            { label: "Run", render: (r) => <span className="font-mono text-xs">{r.id}</span> },
            { label: "Agent", render: (r) => r.agent },
            { label: "Task", render: (r) => <span className="line-clamp-1">{r.task}</span> },
            { label: "Status", render: (r) => <Badge value={r.status} /> },
            { label: "Cost", render: (r) => money(r.cost_usd) },
          ]} />
      </Card>
    </>
  );
}
