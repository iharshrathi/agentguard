import React, { useEffect, useState } from "react";
import { getApiKey, setApiKey } from "./api.js";
import { usePolling } from "./hooks.js";
import Overview from "./pages/Overview.jsx";
import Agents from "./pages/Agents.jsx";
import Runs from "./pages/Runs.jsx";
import RunDetail from "./pages/RunDetail.jsx";
import Approvals from "./pages/Approvals.jsx";
import Evaluations from "./pages/Evaluations.jsx";
import Audit from "./pages/Audit.jsx";

const TABS = [
  ["overview", "Overview"],
  ["agents", "Agents"],
  ["runs", "Runs"],
  ["approvals", "Approvals"],
  ["evaluations", "Evaluations"],
  ["audit", "Audit log"],
];

// Minimal hash router: "#/runs/run_123" -> ["runs", "run_123"]
function useRoute() {
  const parse = () => window.location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [route, setRoute] = useState(parse);
  useEffect(() => {
    const onChange = () => setRoute(parse());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export default function App() {
  const [page = "overview", id] = useRoute();
  const [key, setKey] = useState(getApiKey());
  const { data: metrics } = usePolling("/api/metrics", 4000);
  const pending = metrics?.pending_approvals ?? 0;

  let content;
  if (page === "runs" && id) content = <RunDetail runId={id} />;
  else if (page === "runs") content = <Runs />;
  else if (page === "agents") content = <Agents />;
  else if (page === "approvals") content = <Approvals />;
  else if (page === "evaluations") content = <Evaluations />;
  else if (page === "audit") content = <Audit />;
  else content = <Overview />;

  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-4 py-3">
          <a href="#/overview" className="text-lg font-bold text-indigo-700">AgentGuard</a>
          <nav className="flex flex-wrap gap-1">
            {TABS.map(([slug, label]) => (
              <a key={slug} href={`#/${slug}`}
                 className={`rounded px-3 py-1.5 text-sm ${page === slug ? "bg-indigo-600 text-white" : "text-slate-600 hover:bg-slate-100"}`}>
                {label}
                {slug === "approvals" && pending > 0 && (
                  <span className="ml-1 rounded-full bg-amber-500 px-1.5 text-xs text-white">{pending}</span>
                )}
              </a>
            ))}
          </nav>
          <input type="password" placeholder="API key (if required)" value={key}
                 onChange={(e) => { setKey(e.target.value); setApiKey(e.target.value); }}
                 className="ml-auto w-48 rounded border border-slate-300 px-2 py-1 text-sm" />
        </div>
      </header>
      <main className="mx-auto max-w-7xl space-y-4 px-4 py-6">{content}</main>
    </div>
  );
}
