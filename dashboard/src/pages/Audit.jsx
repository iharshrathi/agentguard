import React from "react";
import { usePolling } from "../hooks.js";
import { Card, ErrorNote, Table, when } from "../ui.jsx";

export default function Audit() {
  const { data, error } = usePolling("/api/audit?limit=300", 4000);
  return (
    <Card title="Audit trail (newest first)">
      <ErrorNote error={error} />
      <Table rows={data} empty="No audit events yet."
        columns={[
          { label: "When", render: (e) => when(e.ts) },
          { label: "Action", render: (e) => <span className={e.action.includes("denied") ? "font-semibold text-red-700" : ""}>{e.action}</span> },
          { label: "Agent", render: (e) => e.agent || "-" },
          { label: "Tool", render: (e) => e.tool || "-" },
          { label: "Run", render: (e) => (e.run_id ? <a className="font-mono text-xs text-indigo-600" href={`#/runs/${e.run_id}`}>{e.run_id}</a> : "-") },
          { label: "Detail", render: (e) => <span className="text-xs text-slate-600">{Object.keys(e.detail || {}).length ? JSON.stringify(e.detail) : ""}</span> },
        ]} />
    </Card>
  );
}
