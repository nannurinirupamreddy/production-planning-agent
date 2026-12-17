"""Monte Carlo replay of a plan under real-world disruption.

A plan says which orders run on which machine-day. Reality differs: jobs take
longer or shorter than estimated, and machines break down. This replays the
plan many times with random disruption and reports how often orders still
finish by their due day.

Replay rules for one machine:
  - each day it works through that day's planned orders, most urgent first
  - actual minutes = planned minutes x lognormal noise (median 1.0)
  - on a breakdown day it loses half its shift
  - work that doesn't fit spills over to the next day, ahead of that day's
    planned work; anything still unfinished after Friday counts as late
"""
from __future__ import annotations

import random
import statistics
from collections import defaultdict

from pydantic import BaseModel

from .models import DAYS, Plan, Week


class SimResult(BaseModel):
    runs: int
    mean_on_time_rate: float
    p10_on_time_rate: float  # 1-in-10 bad week
    mean_late_orders: float


def simulate(week: Week, plan: Plan, runs: int = 200, seed: int = 0,
             noise_sigma: float = 0.15, breakdown_p: float = 0.03) -> SimResult:
    orders = {o.id: o for o in week.orders}
    machines = {m.id: m for m in week.machines}
    queue: dict[tuple[str, int], list[str]] = defaultdict(list)
    for a in plan.assignments:
        queue[a.machine_id, a.day].append(a.order_id)
    for key in queue:
        queue[key].sort(key=lambda oid: (orders[oid].due_day, -orders[oid].priority))
    rng = random.Random(seed)
    rates, lates = [], []
    n = len(week.orders)
    for _ in range(runs):
        on_time = 0
        for mid, m in machines.items():
            carry: list[tuple[str, float]] = []  # (order, minutes still to do)
            for d in range(DAYS):
                minutes_left = m.minutes_per_day * (0.5 if rng.random() < breakdown_p else 1.0)
                todo = carry + [(oid, orders[oid].minutes * rng.lognormvariate(0, noise_sigma))
                                for oid in queue.get((mid, d), [])]
                carry = []
                for oid, need in todo:
                    if need <= minutes_left:
                        minutes_left -= need
                        if d <= orders[oid].due_day:
                            on_time += 1
                    else:
                        carry.append((oid, need - max(minutes_left, 0)))
                        minutes_left = 0
        rates.append(on_time / n)
        lates.append(n - on_time)
    rates.sort()
    return SimResult(runs=runs, mean_on_time_rate=round(statistics.mean(rates), 4),
                     p10_on_time_rate=round(rates[max(0, int(0.1 * runs) - 1)], 4),
                     mean_late_orders=round(statistics.mean(lates), 1))
