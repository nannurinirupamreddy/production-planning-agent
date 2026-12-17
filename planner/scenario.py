"""Deterministic synthetic factory weeks.

A plant with 5 kinds of machines and a week of orders that slightly exceeds
capacity on purpose, so the planner has to make real trade-offs: which orders
go late, and which customers that hurts.
"""
from __future__ import annotations

import random

from .models import DAYS, Machine, Order, Week

KINDS = ["laser", "press", "weld", "paint", "assembly"]
MACHINES_PER_KIND = 3
SHIFT_MINUTES = 2 * 8 * 60  # two 8-hour shifts


def make_machines() -> list[Machine]:
    return [Machine(id=f"{k[:3].upper()}-{i + 1}", kind=k, minutes_per_day=SHIFT_MINUTES)
            for k in KINDS for i in range(MACHINES_PER_KIND)]


def make_week(week: int, n_orders: int = 400, load: float = 1.08, seed: int | None = None) -> Week:
    """`load` is total order minutes / total machine minutes for the week."""
    rng = random.Random(seed if seed is not None else week)
    machines = make_machines()
    capacity = {k: MACHINES_PER_KIND * SHIFT_MINUTES * DAYS for k in KINDS}
    # demand is uneven across kinds, like a real plant: one bottleneck, one slack
    share = [1.25, 1.0, 1.0, 0.85, 0.9]
    kinds = rng.choices(KINDS, weights=share, k=n_orders)
    raw = [rng.lognormvariate(0, 0.6) for _ in range(n_orders)]
    total_by_kind: dict[str, float] = {}
    for k, r in zip(kinds, raw):
        total_by_kind[k] = total_by_kind.get(k, 0) + r
    target_total = load * sum(capacity.values())
    target_by_kind = {k: target_total * s / sum(share) for k, s in zip(KINDS, share)}
    orders = []
    for i, (k, r) in enumerate(zip(kinds, raw)):
        minutes = max(15, min(SHIFT_MINUTES, round(r / total_by_kind[k] * target_by_kind[k])))
        due = min(DAYS - 1, int(rng.triangular(0, DAYS, DAYS - 1)))
        priority = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
        orders.append(Order(id=f"W{week}-{i + 1:04d}", kind=k, minutes=minutes, due_day=due, priority=priority))
    return Week(week=week, machines=machines, orders=orders)
