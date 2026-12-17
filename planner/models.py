"""Shared types. Times are integer minutes so the solver and the checks never
disagree because of float rounding."""
from __future__ import annotations

from pydantic import BaseModel, Field

DAYS = 5  # a planning week is Monday-Friday, days 0..4


class Machine(BaseModel):
    id: str
    kind: str  # which operations it can run, e.g. "laser"
    minutes_per_day: int = Field(gt=0)


class Order(BaseModel):
    id: str
    kind: str  # needs a machine of this kind
    minutes: int = Field(gt=0)  # processing time
    due_day: int = Field(ge=0, lt=DAYS)
    priority: int = Field(ge=1, le=3)  # 3 = key customer; weights lateness


class Week(BaseModel):
    week: int
    machines: list[Machine]
    orders: list[Order]


class Assignment(BaseModel):
    order_id: str
    machine_id: str
    day: int


class Kpis(BaseModel):
    orders: int
    on_time: int
    late: int
    unscheduled: int
    on_time_rate: float  # on_time / orders
    weighted_tardiness: int  # sum of priority * days late
    utilization: float  # planned minutes / available minutes


class Plan(BaseModel):
    week: int
    method: str  # "cpsat" or "greedy"
    capacity_buffer: float = 1.0  # fraction of each machine-day the plan may fill
    assignments: list[Assignment]
    unscheduled: list[str]
    kpis: Kpis
    solve_ms: float
    status: str = "OK"
