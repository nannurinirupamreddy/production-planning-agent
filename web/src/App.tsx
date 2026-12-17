import { useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, deltaPts, loadColor, pct, type PlanRequest } from "./api";

export default function App() {
  const [week, setWeek] = useState(250);
  const [planId, setPlanId] = useState<number | null>(null);
  const [buffer, setBuffer] = useState(1);

  const solve = useMutation({
    mutationFn: (req: PlanRequest) => api.createPlan(week, req),
    onSuccess: (r) => setPlanId(r.plan_id),
  });
  const plan = useQuery({
    queryKey: ["plan", planId],
    queryFn: () => api.plan(planId!),
    enabled: planId !== null,
  });

  return (
    <main>
      <h1>Production Planning Agent</h1>
      <section className="controls">
        <label>Week <input type="number" min={1} value={week} onChange={(e) => setWeek(Number(e.target.value))} /></label>
        <label>Capacity used <select value={buffer} onChange={(e) => setBuffer(Number(e.target.value))}>
          <option value={1}>100%</option><option value={0.9}>90% (keep slack)</option>
        </select></label>
        <button disabled={solve.isPending} onClick={() => solve.mutate({ method: "cpsat", capacity_buffer: buffer })}>Plan with CP-SAT</button>
        <button disabled={solve.isPending} onClick={() => solve.mutate({ method: "greedy", capacity_buffer: buffer })}>Plan greedy (baseline)</button>
        {solve.isPending && <span aria-live="polite">Solving…</span>}
      </section>
      {solve.error && <p role="alert" className="error">{solve.error.message}</p>}
      {plan.data && <PlanPanel planId={plan.data.plan_id} />}
    </main>
  );
}

function PlanPanel({ planId }: { planId: number }) {
  const { data: p } = useQuery({ queryKey: ["plan", planId], queryFn: () => api.plan(planId) });
  if (!p) return null;
  const k = p.kpis;
  return (
    <>
      <section className="kpis" aria-label="Plan results">
        <Kpi label="On time (planned)" value={pct(k.on_time_rate)} />
        <Kpi label="Late / unscheduled" value={`${k.late} / ${k.unscheduled}`} />
        <Kpi label="Weighted tardiness" value={String(k.weighted_tardiness)} />
        <Kpi label="Utilization" value={pct(k.utilization)} />
        {p.simulation && <Kpi label="On time (simulated)" value={pct(p.simulation.mean_on_time_rate)} />}
        {p.simulation && <Kpi label="Bad week (p10)" value={pct(p.simulation.p10_on_time_rate)} />}
      </section>
      <p className="meta">Plan #{p.plan_id} · {p.method} · {p.status} · {Math.round(p.solve_ms)} ms</p>

      <table className="grid" aria-label="Machine load by day">
        <thead><tr><th>Machine</th>{p.days.map((d) => <th key={d}>{d}</th>)}</tr></thead>
        <tbody>
          {p.grid.map((row) => (
            <tr key={row.machine_id}>
              <th>{row.machine_id}</th>
              {row.load.map((v, i) => <td key={i} style={{ background: loadColor(v), color: v > 0.6 ? "#fff" : "#1b1b1b" }}>{pct(v)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>

      <div className="cols">
        <WhatIfForm planId={p.plan_id} machines={p.grid.map((g) => g.machine_id)} days={p.days} />
        <AskBox planId={p.plan_id} />
      </div>

      <h2>Not on time ({p.not_on_time.length})</h2>
      <ul className="late">
        {p.not_on_time.slice(0, 25).map((o) => (
          <li key={o.order_id}>{o.order_id} · P{o.priority} · due {o.due} · {o.status === "late" ? `runs ${o.day}` : "unscheduled"}</li>
        ))}
      </ul>
    </>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return <div className="kpi"><div className="kpi-value">{value}</div><div className="kpi-label">{label}</div></div>;
}

function WhatIfForm({ planId, machines, days }: { planId: number; machines: string[]; days: string[] }) {
  const [machine, setMachine] = useState(machines[0]);
  const [day, setDay] = useState(days[1]);
  const m = useMutation({ mutationFn: () => api.whatIf(planId, machine, day) });
  return (
    <section>
      <h2>What if a machine goes down?</h2>
      <form onSubmit={(e: FormEvent) => { e.preventDefault(); m.mutate(); }}>
        <select aria-label="Machine" value={machine} onChange={(e) => setMachine(e.target.value)}>{machines.map((x) => <option key={x}>{x}</option>)}</select>
        <select aria-label="Day" value={day} onChange={(e) => setDay(e.target.value)}>{days.map((x) => <option key={x}>{x}</option>)}</select>
        <button disabled={m.isPending}>{m.isPending ? "Re-planning…" : "Re-plan"}</button>
      </form>
      {m.error && <p role="alert" className="error">{m.error.message}</p>}
      {m.data && (
        <p>
          On time {pct(m.data.on_time_rate_before)} → {pct(m.data.on_time_rate_after)} ({deltaPts(m.data.on_time_rate_before, m.data.on_time_rate_after)}),
          {" "}{m.data.orders_moved} {m.data.orders_moved === 1 ? "order moves" : "orders move"}. Newly late: {m.data.newly_late.join(", ") || "none"}.
          Newly unscheduled: {m.data.newly_unscheduled.join(", ") || "none"}. <em>Proposal only; the saved plan is unchanged.</em>
        </p>
      )}
    </section>
  );
}

function AskBox({ planId }: { planId: number }) {
  const [q, setQ] = useState("How risky is this plan?");
  const m = useMutation({ mutationFn: () => api.ask(planId, q) });
  return (
    <section>
      <h2>Ask the planner</h2>
      <form onSubmit={(e: FormEvent) => { e.preventDefault(); m.mutate(); }}>
        <input aria-label="Question" value={q} onChange={(e) => setQ(e.target.value)} />
        <button disabled={m.isPending || q.trim().length < 3}>Ask</button>
      </form>
      {m.error && <p role="alert" className="error">{m.error.message}</p>}
      {m.data && <p className="answer">{m.data.text}</p>}
    </section>
  );
}
