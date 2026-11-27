import React, { useState } from "react";
import { post } from "../api.js";
import { usePolling } from "../hooks.js";
import { Badge, Card, ErrorNote, Json, Table, when } from "../ui.jsx";

export default function Approvals() {
  const { data: all, error, reload } = usePolling("/api/approvals", 2000);
  const [actionError, setActionError] = useState(null);
  const pending = (all || []).filter((a) => a.status === "pending");
  const history = (all || []).filter((a) => a.status !== "pending");

  async function decide(id, approved) {
    try {
      await post(`/api/approvals/${id}/decision`, { approved, reason: approved ? "approved in dashboard" : "denied in dashboard" });
      setActionError(null);
      reload();
    } catch (e) {
      setActionError(e);
    }
  }

  return (
    <>
      <ErrorNote error={error} />
      <ErrorNote error={actionError} />
      <Card title={`Waiting for a human (${pending.length})`}>
        {pending.length === 0 && <p className="py-4 text-center text-sm text-slate-500">No pending approvals. Sensitive tools such as send_email pause here until you decide.</p>}
        <div className="space-y-3">
          {pending.map((a) => (
            <div key={a.id} className="rounded border border-amber-300 bg-amber-50 p-3">
              <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
                <b>{a.agent}</b> wants to call <code className="rounded bg-white px-1">{a.tool}</code>
                <a className="text-indigo-600" href={`#/runs/${a.run_id}`}>view run</a>
                <span className="text-xs text-slate-500">{when(a.created_at)}</span>
              </div>
              <Json value={a.args} />
              <div className="mt-2 flex gap-2">
                <button onClick={() => decide(a.id, true)} className="rounded bg-green-600 px-3 py-1 text-sm text-white">Approve</button>
                <button onClick={() => decide(a.id, false)} className="rounded bg-red-600 px-3 py-1 text-sm text-white">Deny</button>
              </div>
            </div>
          ))}
        </div>
      </Card>
      <Card title="Decision history">
        <Table rows={history}
          columns={[
            { label: "Tool", render: (a) => <code>{a.tool}</code> },
            { label: "Agent", render: (a) => a.agent },
            { label: "Decision", render: (a) => <Badge value={a.status} /> },
            { label: "By", render: (a) => a.decided_by || "-" },
            { label: "Reason", render: (a) => a.reason || "-" },
            { label: "When", render: (a) => when(a.decided_at) },
          ]} />
      </Card>
    </>
  );
}
