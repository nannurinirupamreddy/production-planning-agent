"""Weekly production planning: CP-SAT model and a greedy baseline.

Decision: put each order on one machine of the right kind on one day, or leave
it unscheduled. A machine-day can't hold more minutes than its shift
(optionally only a fraction of it, to leave slack for disruptions).

Objective, in order of importance:
  1. schedule as much priority-weighted work as possible
  2. minimise priority-weighted lateness (days after the due day)
  3. prefer earlier days, so slack sits at the end of the week
"""
from __future__ import annotations

import time
from collections import defaultdict

from ortools.sat.python import cp_model

from .models import DAYS, Assignment, Kpis, Plan, Week

UNSCHEDULED_PENALTY_DAYS = DAYS + 2  # never scheduling is worse than the latest slot


def kpis_for(week: Week, assignments: list[Assignment], unscheduled: list[str], capacity_buffer: float = 1.0) -> Kpis:
    orders = {o.id: o for o in week.orders}
    on_time = late = tard = planned = 0
    for a in assignments:
        o = orders[a.order_id]
        planned += o.minutes
        if a.day <= o.due_day:
            on_time += 1
        else:
            late += 1
            tard += o.priority * (a.day - o.due_day)
    for oid in unscheduled:
        tard += orders[oid].priority * UNSCHEDULED_PENALTY_DAYS
    available = sum(m.minutes_per_day for m in week.machines) * DAYS
    n = len(week.orders)
    return Kpis(orders=n, on_time=on_time, late=late, unscheduled=len(unscheduled),
                on_time_rate=round(on_time / n, 4) if n else 1.0, weighted_tardiness=tard,
                utilization=round(planned / available, 4))


def check_plan(week: Week, plan: Plan) -> list[str]:
    """Every rule a plan must satisfy. Empty list means valid."""
    problems = []
    orders = {o.id: o for o in week.orders}
    machines = {m.id: m for m in week.machines}
    seen = set()
    load: dict[tuple[str, int], int] = defaultdict(int)
    for a in plan.assignments:
        if a.order_id in seen:
            problems.append(f"{a.order_id} scheduled twice")
        seen.add(a.order_id)
        o, m = orders.get(a.order_id), machines.get(a.machine_id)
        if not o or not m:
            problems.append(f"unknown order or machine in {a}")
            continue
        if o.kind != m.kind:
            problems.append(f"{o.id} needs {o.kind} but is on {m.id} ({m.kind})")
        if not 0 <= a.day < DAYS:
            problems.append(f"{o.id} on day {a.day}")
        load[(m.id, a.day)] += o.minutes
    for (mid, day), used in load.items():
        cap = int(machines[mid].minutes_per_day * plan.capacity_buffer)
        if used > cap:
            problems.append(f"{mid} day {day}: {used} > {cap} minutes")
    if seen | set(plan.unscheduled) != set(orders) or seen & set(plan.unscheduled):
        problems.append("every order must be either scheduled once or unscheduled")
    return problems


def solve_cpsat(week: Week, capacity_buffer: float = 1.0, time_limit_s: float = 10.0,
                down: set[tuple[str, int]] | None = None, workers: int = 2,
                keep: Plan | None = None, move_penalty: int = 300) -> Plan:
    """`down` = machine-days with no capacity, for what-if questions.
    `keep` = the current plan: moving one of its orders to a different machine
    or day costs `move_penalty`, so a re-plan changes as little as it can.
    (One day late costs 1000 x priority, so lateness still matters more.)"""
    t0 = time.perf_counter()
    down = down or set()
    model = cp_model.CpModel()
    by_kind = defaultdict(list)
    for m in week.machines:
        by_kind[m.kind].append(m)
    x = {}
    for o in week.orders:
        for m in by_kind[o.kind]:
            for d in range(DAYS):
                if (m.id, d) not in down:
                    x[o.id, m.id, d] = model.new_bool_var(f"x_{o.id}_{m.id}_{d}")
    sched = {}
    for o in week.orders:
        vs = [v for (oid, _, _), v in x.items() if oid == o.id]
        sched[o.id] = sum(vs)
        model.add(sum(vs) <= 1)
    cell = defaultdict(list)
    for (oid, mid, d), v in x.items():
        cell[mid, d].append((oid, v))
    minutes = {o.id: o.minutes for o in week.orders}
    for m in week.machines:
        cap = int(m.minutes_per_day * capacity_buffer)
        for d in range(DAYS):
            items = cell.get((m.id, d), [])
            if items:
                model.add(sum(minutes[oid] * v for oid, v in items) <= cap)
    obj = []
    for o in week.orders:
        w = o.priority
        obj.append(w * UNSCHEDULED_PENALTY_DAYS * 1000 * (1 - sched[o.id]))
        for m in by_kind[o.kind]:
            for d in range(DAYS):
                v = x.get((o.id, m.id, d))
                if v is not None:
                    obj.append((w * max(0, d - o.due_day) * 1000 + d) * v)
    if keep is not None:
        # start the search from the current plan (minus any slots that no longer exist)
        kept = {(a.order_id, a.machine_id, a.day) for a in keep.assignments}
        for key, v in x.items():
            model.add_hint(v, 1 if key in kept else 0)
        for a in keep.assignments:
            v = x.get((a.order_id, a.machine_id, a.day))
            # if the old slot is gone (machine down), moving is unavoidable: pay it as a constant
            obj.append(move_penalty * (1 - v) if v is not None else move_penalty)
    model.minimize(sum(obj))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = 1
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no plan found: {solver.status_name(status)}")
    assignments = [Assignment(order_id=oid, machine_id=mid, day=d)
                   for (oid, mid, d), v in x.items() if solver.value(v)]
    done = {a.order_id for a in assignments}
    unscheduled = [o.id for o in week.orders if o.id not in done]
    return Plan(week=week.week, method="cpsat", capacity_buffer=capacity_buffer, assignments=assignments,
                unscheduled=unscheduled, kpis=kpis_for(week, assignments, unscheduled, capacity_buffer),
                solve_ms=round((time.perf_counter() - t0) * 1000, 1),
                status="OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE")


def solve_greedy(week: Week, capacity_buffer: float = 1.0, down: set[tuple[str, int]] | None = None) -> Plan:
    """Earliest-due-date first, highest priority first on ties; first machine-day
    with room. This is roughly how a planner fills a spreadsheet by hand."""
    t0 = time.perf_counter()
    down = down or set()
    free = {(m.id, d): (0 if (m.id, d) in down else int(m.minutes_per_day * capacity_buffer))
            for m in week.machines for d in range(DAYS)}
    by_kind = defaultdict(list)
    for m in week.machines:
        by_kind[m.kind].append(m)
    assignments, unscheduled = [], []
    for o in sorted(week.orders, key=lambda o: (o.due_day, -o.priority, -o.minutes)):
        slot = next(((m.id, d) for d in range(DAYS) for m in by_kind[o.kind] if free[m.id, d] >= o.minutes), None)
        if slot is None:
            unscheduled.append(o.id)
            continue
        free[slot] -= o.minutes
        assignments.append(Assignment(order_id=o.id, machine_id=slot[0], day=slot[1]))
    return Plan(week=week.week, method="greedy", capacity_buffer=capacity_buffer, assignments=assignments,
                unscheduled=unscheduled, kpis=kpis_for(week, assignments, unscheduled, capacity_buffer),
                solve_ms=round((time.perf_counter() - t0) * 1000, 1))
