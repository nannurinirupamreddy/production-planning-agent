"""The planning assistant: answers a planner's questions about a week's plan.

The agent never makes up the plan. It answers by calling tools that read the
stored plan, re-run the solver for what-if questions, run the disruption
simulation, or look up similar past weeks. All the tools are read-only: the
agent can propose, but only the API's plan endpoint saves a new plan.

Guardrails, because a planner has to trust every number:
  1. Tools reject unknown order IDs, machine IDs and days, and the model is
     told the valid options and asked to retry.
  2. Every order ID in the final answer must have come back from a tool in
     this run.
  3. Every decimal or percentage in the final answer must match a value a
     tool returned (rates may be written as percentages).
  If 2 or 3 fail, the answer is sent back to the model to fix it.

Without an LLM configured, `route()` answers the common question types
directly with the same tools, so the API still works offline.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import psycopg
from pydantic import BaseModel
from pydantic_ai import Agent, ModelRetry, RunContext

from . import db
from .models import DAYS, Plan, Week
from .simulate import simulate
from .solver import solve_cpsat

ORDER_ID = re.compile(r"\bW\d+-\d{4}\b")
DECIMAL = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%|(?<![\w.])\d+\.\d+(?![\w.])")
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri"]


class Answer(BaseModel):
    text: str
    order_ids: list[str] = []


@dataclass
class Deps:
    conn: psycopg.Connection
    plan_id: int
    week: Week
    plan: Plan
    seen_ids: set[str] = field(default_factory=set)
    seen_numbers: set[str] = field(default_factory=set)
    tools_called: list[str] = field(default_factory=list)


def _norm(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".")


def record(deps: Deps, value) -> None:
    """Remember every ID and number a tool returned, so the answer can be checked."""
    if isinstance(value, dict):
        for v in value.values():
            record(deps, v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            record(deps, v)
    elif isinstance(value, bool):
        return
    elif isinstance(value, (int, float)):
        deps.seen_numbers.add(_norm(value))
        if isinstance(value, float) and 0 <= value <= 1:
            deps.seen_numbers.add(_norm(round(value * 100, 2)))  # 0.92 may be written as 92%
            deps.seen_numbers.add(_norm(round(value * 100, 1)))
    elif isinstance(value, str):
        deps.seen_ids.update(ORDER_ID.findall(value))


def check_answer(deps: Deps, answer: Answer) -> list[str]:
    problems = []
    ids = set(ORDER_ID.findall(answer.text)) | set(answer.order_ids)
    for oid in sorted(ids - deps.seen_ids):
        problems.append(f"order {oid} was not returned by any tool")
    for raw in DECIMAL.findall(answer.text):
        n = raw.rstrip("%")
        if _norm(float(n)) not in deps.seen_numbers:
            problems.append(f"the number {raw} does not match any tool result")
    return problems


# ---------- tools (plain functions, so the offline router can call them too)

def _orders(deps: Deps):
    return {o.id: o for o in deps.week.orders}


def plan_summary(deps: Deps) -> dict:
    orders = _orders(deps)
    placed = {a.order_id: a for a in deps.plan.assignments}
    late = sorted((oid for oid, a in placed.items() if a.day > orders[oid].due_day),
                  key=lambda i: (-orders[i].priority, i))
    unscheduled = sorted(deps.plan.unscheduled, key=lambda i: (-orders[i].priority, i))
    out = {"plan_id": deps.plan_id, "method": deps.plan.method, "kpis": deps.plan.kpis.model_dump(),
           "late_high_priority": [i for i in late if orders[i].priority == 3][:10],
           "unscheduled_high_priority": [i for i in unscheduled if orders[i].priority == 3][:10]}
    deps.tools_called.append("plan_summary")
    record(deps, out)
    return out


def explain_order(deps: Deps, order_id: str) -> dict:
    orders = _orders(deps)
    if order_id not in orders:
        raise ModelRetry(f"Unknown order {order_id}. Order IDs this week look like {deps.week.orders[0].id}.")
    o = orders[order_id]
    a = next((a for a in deps.plan.assignments if a.order_id == order_id), None)
    load: dict[tuple[str, int], int] = defaultdict(int)
    for x in deps.plan.assignments:
        load[x.machine_id, x.day] += orders[x.order_id].minutes
    same_kind = [m for m in deps.week.machines if m.kind == o.kind]
    room = {DAY_NAMES[d]: max(int(m.minutes_per_day * deps.plan.capacity_buffer) - load[m.id, d] for m in same_kind)
            for d in range(o.due_day + 1)}
    status = "unscheduled" if a is None else ("late" if a.day > o.due_day else "on time")
    out = {"order_id": o.id, "kind": o.kind, "minutes": o.minutes, "priority": o.priority,
           "due": DAY_NAMES[o.due_day], "status": status,
           "machine": a.machine_id if a else None, "day": DAY_NAMES[a.day] if a else None,
           "largest_free_minutes_on_a_capable_machine_by_due_day": room,
           "why": ("fits on or before its due day" if status == "on time" else
                   f"no {o.kind} machine had {o.minutes} free minutes on or before {DAY_NAMES[o.due_day]} "
                   f"once higher-value work was placed")}
    deps.tools_called.append("explain_order")
    record(deps, out)
    return out


def what_if_machine_down(deps: Deps, machine_id: str, day: str) -> dict:
    machines = {m.id for m in deps.week.machines}
    if machine_id not in machines:
        raise ModelRetry(f"Unknown machine {machine_id}. Valid machines: {', '.join(sorted(machines))}.")
    if day not in DAY_NAMES:
        raise ModelRetry(f"Day must be one of {DAY_NAMES}.")
    d = DAY_NAMES.index(day)
    new = solve_cpsat(deps.week, capacity_buffer=deps.plan.capacity_buffer, time_limit_s=3.0,
                      down={(machine_id, d)}, keep=deps.plan)
    before, after = deps.plan.kpis, new.kpis
    old_day = {a.order_id: a.day for a in deps.plan.assignments}
    orders = _orders(deps)
    newly_late = sorted(a.order_id for a in new.assignments
                        if a.day > orders[a.order_id].due_day and old_day.get(a.order_id, 99) <= orders[a.order_id].due_day)
    newly_unscheduled = sorted(set(new.unscheduled) - set(deps.plan.unscheduled))
    old_slot = {(a.order_id, a.machine_id, a.day) for a in deps.plan.assignments}
    moved = sum(1 for a in new.assignments if (a.order_id, a.machine_id, a.day) not in old_slot)
    out = {"machine_down": machine_id, "day": day, "orders_moved": moved,
           "on_time_rate_before": before.on_time_rate, "on_time_rate_after": after.on_time_rate,
           "weighted_tardiness_before": before.weighted_tardiness, "weighted_tardiness_after": after.weighted_tardiness,
           "newly_late": newly_late[:10], "newly_unscheduled": newly_unscheduled[:10],
           "note": "proposal only; the stored plan is unchanged"}
    deps.tools_called.append("what_if_machine_down")
    record(deps, out)
    return out


def simulate_plan(deps: Deps, runs: int = 200) -> dict:
    out = simulate(deps.week, deps.plan, runs=max(20, min(runs, 1000))).model_dump()
    deps.tools_called.append("simulate_plan")
    record(deps, out)
    return out


def similar_past_weeks(deps: Deps) -> dict:
    rows = [{k: (float(v) if hasattr(v, "is_finite") else v) for k, v in r.items()}
            for r in db.similar_weeks(deps.conn, deps.week.week, k=3)]
    out = {"similar_weeks": rows}
    deps.tools_called.append("similar_past_weeks")
    record(deps, out)
    return out


# ---------- the LLM agent

agent = Agent(
    deps_type=Deps,
    output_type=Answer,
    defer_model_check=True,
    retries=2,
    instructions=(
        "You help a factory production planner understand this week's plan. "
        "Answer only from tool results; never estimate or invent numbers or order IDs. "
        "Use plan_summary for overall questions, explain_order for a specific order, "
        "what_if_machine_down for breakdown questions, simulate_plan for risk, and "
        "similar_past_weeks to compare with history. Keep answers short and concrete."
    ),
)


@agent.tool
def tool_plan_summary(ctx: RunContext[Deps]) -> dict:
    """Overall KPIs for the plan and the high-priority orders that are late or unscheduled."""
    return plan_summary(ctx.deps)


@agent.tool
def tool_explain_order(ctx: RunContext[Deps], order_id: str) -> dict:
    """Where an order was placed and why it is on time, late, or unscheduled."""
    return explain_order(ctx.deps, order_id)


@agent.tool
def tool_what_if_machine_down(ctx: RunContext[Deps], machine_id: str, day: str) -> dict:
    """Re-plan as if a machine is down for a whole day (Mon-Fri) and compare with the current plan."""
    return what_if_machine_down(ctx.deps, machine_id, day)


@agent.tool
def tool_simulate_plan(ctx: RunContext[Deps], runs: int = 200) -> dict:
    """Replay the plan with random job-time noise and breakdowns; returns on-time rates."""
    return simulate_plan(ctx.deps, runs)


@agent.tool
def tool_similar_past_weeks(ctx: RunContext[Deps]) -> dict:
    """Past weeks with the most similar demand, and how their plans did."""
    return similar_past_weeks(ctx.deps)


@agent.output_validator
def validate_answer(ctx: RunContext[Deps], answer: Answer) -> Answer:
    problems = check_answer(ctx.deps, answer)
    if problems:
        raise ModelRetry("Fix these and answer again using only tool results: " + "; ".join(problems))
    return answer


# ---------- offline router: same tools, no LLM

MACHINE_ID = re.compile(r"\b[A-Z]{3}-\d\b")


def route(deps: Deps, question: str) -> Answer:
    q = question.lower()
    order = ORDER_ID.search(question)
    machine = MACHINE_ID.search(question)
    day = next((d for d in DAY_NAMES if d.lower() in q), None)
    if machine and day and any(w in q for w in ("down", "break", "fail", "lose", "lost")):
        r = what_if_machine_down(deps, machine.group(0), day)
        text = (f"If {r['machine_down']} is down on {day}, the on-time rate goes from "
                f"{r['on_time_rate_before']:.1%} to {r['on_time_rate_after']:.1%}. "
                f"{r['orders_moved']} {'order moves' if r['orders_moved'] == 1 else 'orders move'}. Newly late: {', '.join(r['newly_late']) or 'none'}. "
                f"Newly unscheduled: {', '.join(r['newly_unscheduled']) or 'none'}. The stored plan is unchanged.")
        ids = r["newly_late"] + r["newly_unscheduled"]
    elif order:
        r = explain_order(deps, order.group(0))
        where = f"on {r['machine']} on {r['day']}" if r["machine"] else "not scheduled"
        text = f"{r['order_id']} ({r['kind']}, priority {r['priority']}, due {r['due']}) is {r['status']}: {where}. Reason: {r['why']}."
        ids = [r["order_id"]]
    elif any(w in q for w in ("risk", "simulat", "disrupt", "breakdowns", "how likely")):
        r = simulate_plan(deps)
        text = (f"Across {r['runs']} simulated weeks with job-time noise and breakdowns, {r['mean_on_time_rate']:.1%} "
                f"of orders finish on time on average, and {r['p10_on_time_rate']:.1%} in a bad (1-in-10) week.")
        ids = []
    elif any(w in q for w in ("similar", "history", "before", "last time", "past")):
        r = similar_past_weeks(deps)
        parts = [f"week {w['week']} (planned {w['planned_on_time_rate']:.1%} on time)" for w in r["similar_weeks"]
                 if w["planned_on_time_rate"] is not None]
        text = "Most similar past weeks: " + (", ".join(parts) or "none with a saved plan") + "."
        ids = []
    else:
        r = plan_summary(deps)
        k = r["kpis"]
        text = (f"{k['on_time']} of {k['orders']} orders are on time ({k['on_time_rate']:.1%}), {k['late']} late, "
                f"{k['unscheduled']} unscheduled. High-priority orders not on time: "
                f"{', '.join(r['late_high_priority'] + r['unscheduled_high_priority']) or 'none'}.")
        ids = r["late_high_priority"] + r["unscheduled_high_priority"]
    answer = Answer(text=text, order_ids=ids)
    problems = check_answer(deps, answer)
    assert not problems, problems  # the router only states tool results
    return answer
