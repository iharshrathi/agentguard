import React, { useState } from "react";
import { post } from "../api.js";
import { usePolling } from "../hooks.js";
import { Badge, Card, ErrorNote, Table, money, secs, when } from "../ui.jsx";

const STATUSES = ["", "running", "awaiting_approval", "succeeded", "failed", "terminated", "interrupted"];

export default function Runs() {
  const [status, setStatus] = useState("");
  const { data: runs, error, reload } = usePolling(`/api/runs?limit=100${status ? `&status=${status}` : ""}`, 3000);
  const { data: agents } = usePolling("/api/agents", 0);
  const [agent, setAgent] = useState("");
  const [task, setTask] = useState("Calculate 12 * 7 + 3");
  const [formError, setFormError] = useState(null);

  async function start() {
    try {
      const chosen = agent || agents?.[0]?.name;
      const res = await post("/api/runs", { agent: chosen, task });
      setFormError(null);
      window.location.hash = `#/runs/${res.run_id}`;
    } catch (e) {
      setFormError(e);
      reload();
    }
  }

  return (
    <>
      <Card title="Start a run">
        <div className="flex flex-wrap items-end gap-3">
          <label className="text-xs text-slate-500">Agent
            <select value={agent} onChange={(e) => setAgent(e.target.value)} className="mt-1 block rounded border border-slate-300 px-2 py-1.5 text-sm">
              {(agents || []).map((a) => <option key={a.name}>{a.name}</option>)}
            </select>
          </label>
          <label className="min-w-[16rem] flex-1 text-xs text-slate-500">Task
            <input value={task} onChange={(e) => setTask(e.target.value)} className="mt-1 block w-full rounded border border-slate-300 px-2 py-1.5 text-sm" />
          </label>
          <button onClick={start} className="rounded bg-indigo-600 px-3 py-2 text-sm text-white">Run</button>
        </div>
        <div className="mt-2"><ErrorNote error={formError} /></div>
      </Card>

      <Card title="Executions"
        right={<select value={status} onChange={(e) => setStatus(e.target.value)} className="rounded border border-slate-300 px-2 py-1 text-sm">
          {STATUSES.map((s) => <option key={s} value={s}>{s || "all statuses"}</option>)}</select>}>
        <ErrorNote error={error} />
        <Table rows={runs} onRowClick={(r) => (window.location.hash = `#/runs/${r.id}`)} empty="No runs match."
          columns={[
            { label: "Run", render: (r) => <span className="font-mono text-xs">{r.id}</span> },
            { label: "Agent", render: (r) => r.agent },
            { label: "Task", render: (r) => <span className="line-clamp-1 max-w-xs">{r.task}</span> },
            { label: "Status", render: (r) => <><Badge value={r.status} />{r.termination_reason && <div className="text-xs text-slate-500">{r.termination_reason}</div>}</> },
            { label: "Steps", render: (r) => `${r.steps} / ${r.tool_calls} tools` },
            { label: "Failures", render: (r) => r.failures },
            { label: "Duration", render: (r) => secs(r.finished_at ? r.finished_at - r.started_at : null) },
            { label: "Cost", render: (r) => money(r.cost_usd) },
            { label: "Started", render: (r) => when(r.started_at) },
          ]} />
      </Card>
    </>
  );
}
