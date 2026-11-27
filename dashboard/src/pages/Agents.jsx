import React, { useState } from "react";
import { api, post } from "../api.js";
import { usePolling } from "../hooks.js";
import { Badge, Card, ErrorNote, Table } from "../ui.jsx";

const EXAMPLE = {
  name: "demo-agent",
  provider: "simulated",
  model: "mock-strong",
  role: "operator",
  allowed_tools: ["calculator", "read_file", "send_email"],
  config: { error_rate: 0.0 },
};

export default function Agents() {
  const { data: agents, error, reload } = usePolling("/api/agents", 5000);
  const { data: tools } = usePolling("/api/tools", 0);
  const [text, setText] = useState(JSON.stringify(EXAMPLE, null, 2));
  const [formError, setFormError] = useState(null);

  async function register() {
    try {
      await post("/api/agents", JSON.parse(text));
      setFormError(null);
      reload();
    } catch (e) {
      setFormError(e);
    }
  }

  async function remove(name) {
    if (!window.confirm(`Delete agent ${name}?`)) return;
    try { await api(`/api/agents/${name}`, { method: "DELETE" }); reload(); } catch (e) { setFormError(e); }
  }

  return (
    <>
      <ErrorNote error={error} />
      <Card title="Registered agents">
        <Table rows={agents} empty="No agents yet. Register one below."
          columns={[
            { label: "Name", render: (a) => <span className="font-medium">{a.name}</span> },
            { label: "Framework", render: (a) => a.framework },
            { label: "Model", render: (a) => `${a.provider}:${a.model}` },
            { label: "Role", render: (a) => a.role },
            { label: "Allowed tools", render: (a) => a.allowed_tools.join(", ") || "-" },
            { label: "Loaded", render: (a) => <Badge value={a.loaded ? "closed" : "failed"} label={a.loaded ? "ready" : "not loaded"} /> },
            { label: "", render: (a) => <button onClick={() => remove(a.name)} className="text-xs text-red-600">delete</button> },
          ]} />
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Register a native agent (JSON)">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={12}
                    className="w-full rounded border border-slate-300 p-2 font-mono text-xs" />
          <div className="mt-2 flex items-center gap-3">
            <button onClick={register} className="rounded bg-indigo-600 px-3 py-1.5 text-sm text-white">Register</button>
            <span className="text-xs text-slate-500">Providers: openai, gemini, simulated, mock. Agents built with other frameworks are registered from Python.</span>
          </div>
          <div className="mt-2"><ErrorNote error={formError} /></div>
        </Card>
        <Card title="Tool registry">
          <Table rows={(tools || []).map((t) => ({ ...t, id: t.name }))}
            columns={[
              { label: "Tool", render: (t) => <span className="font-mono text-xs">{t.name}</span> },
              { label: "Permission", render: (t) => t.permission },
              { label: "Risk", render: (t) => t.risk },
              { label: "Approval", render: (t) => (t.requires_approval ? "required" : "-") },
              { label: "Sandboxed", render: (t) => (t.sandboxed ? "docker" : "-") },
            ]} />
        </Card>
      </div>
    </>
  );
}
