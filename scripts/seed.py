"""Seed Postgres with a year-plus of history and the current week.

    DATABASE_URL=postgres://... python scripts/seed.py --weeks 250

Weeks 1..N-1 are history: each gets a CP-SAT plan (short time limit) and a
disruption simulation, so similar-week lookups have outcomes to show.
Week N is the current, unplanned week.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner import db  # noqa: E402
from planner.scenario import make_week  # noqa: E402
from planner.simulate import simulate  # noqa: E402
from planner.solver import solve_cpsat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=250)
    ap.add_argument("--orders", type=int, default=400)
    ap.add_argument("--history-time-limit", type=float, default=2.0)
    a = ap.parse_args()
    conn = db.connect()
    db.init(conn)
    t0 = time.time()
    for wk in range(1, a.weeks + 1):
        week = make_week(wk, n_orders=a.orders)
        db.save_week(conn, week)
        if wk < a.weeks:
            plan = solve_cpsat(week, time_limit_s=a.history_time_limit)
            db.save_plan(conn, plan, simulate(week, plan, runs=50, seed=wk).model_dump())
        if wk % 25 == 0:
            print(f"week {wk}/{a.weeks} ({time.time() - t0:.0f}s)", flush=True)
    n = conn.execute("SELECT count(*) AS n FROM orders").fetchone()["n"]
    print(f"seeded {a.weeks} weeks, {n} orders; current week = {a.weeks}")


if __name__ == "__main__":
    main()
