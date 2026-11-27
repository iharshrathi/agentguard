import React from "react";

export const money = (v) => (v == null ? "-" : `$${Number(v).toFixed(v < 0.01 ? 5 : 3)}`);
export const pct = (v) => (v == null ? "-" : `${(v * 100).toFixed(0)}%`);
export const secs = (v) => (v == null ? "-" : `${Number(v).toFixed(2)}s`);
export const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString() : "-");

const STATUS_STYLES = {
  succeeded: "bg-green-100 text-green-800",
  running: "bg-blue-100 text-blue-800",
  pending: "bg-slate-100 text-slate-700",
  awaiting_approval: "bg-amber-100 text-amber-800",
  failed: "bg-red-100 text-red-800",
  terminated: "bg-orange-100 text-orange-800",
  interrupted: "bg-purple-100 text-purple-800",
  approved: "bg-green-100 text-green-800",
  denied: "bg-red-100 text-red-800",
  closed: "bg-green-100 text-green-800",
  open: "bg-red-100 text-red-800",
  half_open: "bg-amber-100 text-amber-800",
  completed: "bg-green-100 text-green-800",
};

export function Badge({ value, label }) {
  const style = STATUS_STYLES[value] || "bg-slate-100 text-slate-700";
  return <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${style}`}>{label ?? String(value).replace("_", " ")}</span>;
}

export function Card({ title, children, right }) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">{title}</h2>
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
      <div className="text-xs uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function Table({ columns, rows, onRowClick, empty = "Nothing here yet." }) {
  if (!rows || rows.length === 0) return <p className="py-6 text-center text-sm text-slate-500">{empty}</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
          <tr>{columns.map((c) => <th key={c.label} className="px-2 py-2 font-medium">{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={row.id ?? i} onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={`border-b border-slate-100 ${onRowClick ? "cursor-pointer hover:bg-slate-50" : ""}`}>
              {columns.map((c) => <td key={c.label} className="px-2 py-2 align-top">{c.render(row)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ErrorNote({ error }) {
  if (!error) return null;
  return <div className="rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">{error.message}</div>;
}

export function Json({ value }) {
  return (
    <pre className="max-h-64 overflow-auto rounded bg-slate-900 p-3 text-xs text-slate-100">
      {typeof value === "string" ? value : JSON.stringify(value, null, 2)}
    </pre>
  );
}

// Horizontal bars: items = [{label, value, color?}]
export function Bars({ items, format = (v) => v }) {
  const max = Math.max(1, ...items.map((i) => i.value));
  return (
    <div className="space-y-2">
      {items.map((item) => (
        <div key={item.label}>
          <div className="flex justify-between text-xs text-slate-600">
            <span>{item.label}</span><span>{format(item.value)}</span>
          </div>
          <div className="h-2 rounded bg-slate-100">
            <div className={`h-2 rounded ${item.color || "bg-indigo-500"}`} style={{ width: `${(item.value / max) * 100}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}
