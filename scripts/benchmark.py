"""CP-SAT vs the greedy baseline on fresh weeks, plus a slack-vs-no-slack check.

    python scripts/benchmark.py --weeks 20 --time-limit 10

Weeks use seeds 10001.. so they never overlap the seeded history.
CP-SAT runs on 2 threads with a wall-clock limit, so its numbers can move a
little from run to run.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner.scenario import make_week  # noqa: E402
from planner.simulate import simulate  # noqa: E402
from planner.solver import check_plan, solve_cpsat, solve_greedy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=20)
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", default="results/benchmark.json")
    a = ap.parse_args()
    rows = []
    for i in range(a.weeks):
        w = make_week(1000 + i, seed=10001 + i)
        plans = {"greedy": solve_greedy(w), "cpsat": solve_cpsat(w, time_limit_s=a.time_limit),
                 "cpsat_90": solve_cpsat(w, capacity_buffer=0.9, time_limit_s=a.time_limit)}
        row = {"week": w.week}
        for name, p in plans.items():
            assert not check_plan(w, p), check_plan(w, p)
            sim = simulate(w, p, runs=a.runs, seed=i)
            row[name] = {"on_time_rate": p.kpis.on_time_rate, "weighted_tardiness": p.kpis.weighted_tardiness,
                         "unscheduled": p.kpis.unscheduled, "solve_ms": p.solve_ms, "status": p.status,
                         "sim_mean": sim.mean_on_time_rate, "sim_p10": sim.p10_on_time_rate}
        rows.append(row)
        print(json.dumps(row), flush=True)

    def mean(name, key):
        return round(statistics.mean(r[name][key] for r in rows), 4)

    summary = {name: {k: mean(name, k) for k in
                      ("on_time_rate", "weighted_tardiness", "unscheduled", "solve_ms", "sim_mean", "sim_p10")}
               for name in ("greedy", "cpsat", "cpsat_90")}
    summary["weeks"] = len(rows)
    summary["cpsat_beats_greedy_on_tardiness"] = sum(r["cpsat"]["weighted_tardiness"] < r["greedy"]["weighted_tardiness"] for r in rows)
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "weeks": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
