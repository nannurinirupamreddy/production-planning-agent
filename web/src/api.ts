// Typed client for the planning API. VITE_API_URL defaults to the local FastAPI server.

export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export interface Kpis {
  orders: number;
  on_time: number;
  late: number;
  unscheduled: number;
  on_time_rate: number;
  weighted_tardiness: number;
  utilization: number;
}

export interface Simulation {
  runs: number;
  mean_on_time_rate: number;
  p10_on_time_rate: number;
  mean_late_orders: number;
}

export interface PlanView {
  plan_id: number;
  week: number;
  method: "cpsat" | "greedy";
  status: string;
  capacity_buffer: number;
  solve_ms: number;
  kpis: Kpis;
  simulation: Simulation | null;
  days: string[];
  grid: { machine_id: string; kind: string; load: number[] }[];
  not_on_time: { order_id: string; status: "late" | "unscheduled"; priority: number; due: string; day: string | null }[];
}

export interface WhatIf {
  machine_down: string;
  day: string;
  orders_moved: number;
  on_time_rate_before: number;
  on_time_rate_after: number;
  newly_late: string[];
  newly_unscheduled: string[];
}

export interface PlanRequest {
  method: "cpsat" | "greedy";
  capacity_buffer: number;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : `request failed (${res.status})`;
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  createPlan: (week: number, req: PlanRequest) =>
    call<{ plan_id: number }>(`/weeks/${week}/plans`, { method: "POST", body: JSON.stringify({ ...req, simulation_runs: 200 }) }),
  plan: (id: number) => call<PlanView>(`/plans/${id}`),
  whatIf: (id: number, machine_id: string, day: string) =>
    call<WhatIf>(`/plans/${id}/what-if`, { method: "POST", body: JSON.stringify({ machine_id, day }) }),
  ask: (id: number, question: string) =>
    call<{ text: string; order_ids: string[] }>(`/plans/${id}/ask`, { method: "POST", body: JSON.stringify({ question }) }),
};

/** 0.9175 -> "91.8%" */
export function pct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

/** Background for a machine-day cell: white when idle, deeper blue when full, red when over capacity. */
export function loadColor(load: number): string {
  if (load > 1) return "#d64545";
  const clamped = Math.max(0, Math.min(1, load));
  const light = Math.round(97 - clamped * 52);
  return `hsl(212, 70%, ${light}%)`;
}

/** Change in percentage points, signed: (0.92, 0.905) -> "-1.5 pts" */
export function deltaPts(before: number, after: number): string {
  const d = (after - before) * 100;
  return `${d >= 0 ? "+" : ""}${d.toFixed(1)} pts`;
}
