"""Postgres storage, with pgvector for "have we seen a week like this before?".

Each week gets a 25-number demand fingerprint: for every machine kind and due
day, the minutes of work due that day divided by that kind's daily capacity.
Two weeks with close fingerprints stress the plant the same way, so how the
past one went is a useful hint for the new one.
"""
from __future__ import annotations

import json
import os

import psycopg
from psycopg.rows import dict_row

from .models import DAYS, Assignment, Kpis, Machine, Order, Plan, Week
from .scenario import KINDS

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS machines (
    id text PRIMARY KEY,
    kind text NOT NULL,
    minutes_per_day int NOT NULL CHECK (minutes_per_day > 0)
);
CREATE TABLE IF NOT EXISTS weeks (
    week int PRIMARY KEY,
    fingerprint vector(25) NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id text PRIMARY KEY,
    week int NOT NULL REFERENCES weeks(week) ON DELETE CASCADE,
    kind text NOT NULL,
    minutes int NOT NULL CHECK (minutes > 0),
    due_day int NOT NULL CHECK (due_day BETWEEN 0 AND 4),
    priority int NOT NULL CHECK (priority BETWEEN 1 AND 3)
);
CREATE INDEX IF NOT EXISTS orders_week ON orders(week);
CREATE TABLE IF NOT EXISTS plans (
    id serial PRIMARY KEY,
    week int NOT NULL REFERENCES weeks(week) ON DELETE CASCADE,
    method text NOT NULL,
    capacity_buffer real NOT NULL,
    status text NOT NULL,
    solve_ms real NOT NULL,
    kpis jsonb NOT NULL,
    simulation jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS plans_week ON plans(week, id DESC);
CREATE TABLE IF NOT EXISTS assignments (
    plan_id int NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
    order_id text NOT NULL REFERENCES orders(id) ON DELETE CASCADE,
    machine_id text NOT NULL REFERENCES machines(id),
    day int NOT NULL CHECK (day BETWEEN 0 AND 4),
    PRIMARY KEY (plan_id, order_id)
);
"""
# HNSW index for nearest-neighbour search on fingerprints (cosine distance)
INDEX = "CREATE INDEX IF NOT EXISTS weeks_fingerprint ON weeks USING hnsw (fingerprint vector_cosine_ops);"


def fingerprint(week: Week) -> list[float]:
    cap = {k: sum(m.minutes_per_day for m in week.machines if m.kind == k) for k in KINDS}
    fp = [0.0] * (len(KINDS) * DAYS)
    for o in week.orders:
        fp[KINDS.index(o.kind) * DAYS + o.due_day] += o.minutes / cap[o.kind]
    return [round(v, 5) for v in fp]


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or os.environ["DATABASE_URL"], row_factory=dict_row, autocommit=True)


def init(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.execute(INDEX)


def save_week(conn: psycopg.Connection, week: Week) -> None:
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO machines (id, kind, minutes_per_day) VALUES (%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                            [(m.id, m.kind, m.minutes_per_day) for m in week.machines])
            cur.execute("INSERT INTO weeks (week, fingerprint) VALUES (%s, %s) ON CONFLICT (week) DO UPDATE SET fingerprint = EXCLUDED.fingerprint",
                        (week.week, str(fingerprint(week))))
            cur.execute("DELETE FROM orders WHERE week = %s", (week.week,))
            with cur.copy("COPY orders (id, week, kind, minutes, due_day, priority) FROM STDIN") as cp:
                for o in week.orders:
                    cp.write_row((o.id, week.week, o.kind, o.minutes, o.due_day, o.priority))


def load_week(conn: psycopg.Connection, week: int) -> Week:
    rows = conn.execute("SELECT id, kind, minutes, due_day, priority FROM orders WHERE week = %s ORDER BY id", (week,)).fetchall()
    if not rows:
        raise KeyError(f"week {week} not found")
    machines = [Machine(**r) for r in conn.execute("SELECT id, kind, minutes_per_day FROM machines ORDER BY id")]
    return Week(week=week, machines=machines, orders=[Order(**r) for r in rows])


def save_plan(conn: psycopg.Connection, plan: Plan, simulation: dict | None = None) -> int:
    with conn.transaction():
        pid = conn.execute(
            "INSERT INTO plans (week, method, capacity_buffer, status, solve_ms, kpis, simulation) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (plan.week, plan.method, plan.capacity_buffer, plan.status, plan.solve_ms,
             json.dumps(plan.kpis.model_dump()), json.dumps(simulation) if simulation else None)).fetchone()["id"]
        with conn.cursor() as cur:
            with cur.copy("COPY assignments (plan_id, order_id, machine_id, day) FROM STDIN") as cp:
                for a in plan.assignments:
                    cp.write_row((pid, a.order_id, a.machine_id, a.day))
    return pid


def load_plan(conn: psycopg.Connection, plan_id: int) -> tuple[Plan, dict | None]:
    row = conn.execute("SELECT * FROM plans WHERE id = %s", (plan_id,)).fetchone()
    if not row:
        raise KeyError(f"plan {plan_id} not found")
    assigned = [Assignment(**r) for r in conn.execute(
        "SELECT order_id, machine_id, day FROM assignments WHERE plan_id = %s ORDER BY order_id", (plan_id,))]
    done = {a.order_id for a in assigned}
    all_ids = [r["id"] for r in conn.execute("SELECT id FROM orders WHERE week = %s ORDER BY id", (row["week"],))]
    plan = Plan(week=row["week"], method=row["method"], capacity_buffer=row["capacity_buffer"], status=row["status"],
                solve_ms=row["solve_ms"], kpis=Kpis(**row["kpis"]), assignments=assigned,
                unscheduled=[i for i in all_ids if i not in done])
    return plan, row["simulation"]


def similar_weeks(conn: psycopg.Connection, week: int, k: int = 3) -> list[dict]:
    """Past weeks whose demand looked most like this one, with how their latest
    plan did (planned on-time rate and simulated on-time rate)."""
    return conn.execute(
        """
        SELECT w.week, round((w.fingerprint <=> t.fingerprint)::numeric, 4) AS distance,
               p.method, (p.kpis->>'on_time_rate')::float AS planned_on_time_rate,
               (p.simulation->>'mean_on_time_rate')::float AS simulated_on_time_rate
        FROM weeks t
        JOIN weeks w ON w.week <> t.week AND w.week < t.week
        LEFT JOIN LATERAL (SELECT method, kpis, simulation FROM plans WHERE plans.week = w.week ORDER BY id DESC LIMIT 1) p ON true
        WHERE t.week = %s
        ORDER BY w.fingerprint <=> t.fingerprint
        LIMIT %s
        """, (week, k)).fetchall()
