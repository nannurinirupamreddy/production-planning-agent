import pytest

from planner.models import Assignment, Machine, Order, Week
from planner.scenario import make_week
from planner.simulate import simulate
from planner.solver import check_plan, kpis_for, solve_cpsat, solve_greedy


def test_both_planners_produce_valid_plans(small_week):
    for plan in (solve_greedy(small_week), solve_cpsat(small_week, time_limit_s=3)):
        assert check_plan(small_week, plan) == []


def test_capacity_buffer_leaves_slack_on_every_machine_day(small_week):
    plan = solve_cpsat(small_week, capacity_buffer=0.8, time_limit_s=3)
    assert check_plan(small_week, plan) == []  # check_plan uses the buffered capacity
    loose = solve_cpsat(small_week, capacity_buffer=1.0, time_limit_s=3)
    assert plan.kpis.utilization <= loose.kpis.utilization


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_cpsat_is_never_worse_than_greedy(seed):
    week = make_week(seed, n_orders=60, seed=seed)
    greedy, opt = solve_greedy(week), solve_cpsat(week, time_limit_s=3)
    assert opt.kpis.weighted_tardiness <= greedy.kpis.weighted_tardiness


def test_machine_down_gets_no_work(small_week):
    plan = solve_cpsat(small_week, time_limit_s=3, down={("LAS-1", 1), ("PAI-2", 0)})
    assert not [a for a in plan.assignments if (a.machine_id, a.day) in {("LAS-1", 1), ("PAI-2", 0)}]


def test_replanning_with_keep_moves_fewer_orders():
    week = make_week(2, n_orders=120, seed=2)
    base = solve_cpsat(week, time_limit_s=3)
    down = {(base.assignments[0].machine_id, base.assignments[0].day)}
    old = {(a.order_id, a.machine_id, a.day) for a in base.assignments}

    def moved(p):
        return sum((a.order_id, a.machine_id, a.day) not in old for a in p.assignments)

    stable = solve_cpsat(week, time_limit_s=3, down=down, keep=base)
    fresh = solve_cpsat(week, time_limit_s=3, down=down)
    assert moved(stable) < moved(fresh)
    assert check_plan(week, stable) == []


def tiny():
    return Week(week=9,
                machines=[Machine(id="LAS-1", kind="laser", minutes_per_day=100)],
                orders=[Order(id="W9-0001", kind="laser", minutes=60, due_day=0, priority=3),
                        Order(id="W9-0002", kind="laser", minutes=60, due_day=0, priority=1),
                        Order(id="W9-0003", kind="laser", minutes=50, due_day=4, priority=2)])


def test_kpis_math():
    w = tiny()
    k = kpis_for(w, [Assignment(order_id="W9-0001", machine_id="LAS-1", day=0),
                     Assignment(order_id="W9-0002", machine_id="LAS-1", day=2)], ["W9-0003"])
    assert (k.on_time, k.late, k.unscheduled) == (1, 1, 1)
    assert k.weighted_tardiness == 1 * 2 + 2 * 7  # 2 days late at priority 1; unscheduled at priority 2
    assert k.utilization == round(120 / 500, 4)


def test_cpsat_puts_the_key_customer_first_when_only_one_fits():
    plan = solve_cpsat(tiny(), time_limit_s=3)
    day_of = {a.order_id: a.day for a in plan.assignments}
    assert day_of["W9-0001"] == 0  # priority 3 gets Monday; priority 1 waits
    assert day_of["W9-0002"] > 0


@pytest.mark.parametrize("bad, problem", [
    (Assignment(order_id="W9-0001", machine_id="LAS-1", day=0), "scheduled twice"),
    (Assignment(order_id="W9-0002", machine_id="LAS-1", day=0), "> 100 minutes"),
])
def test_check_plan_catches_broken_plans(bad, problem):
    w = tiny()
    plan = solve_greedy(w)
    plan.assignments.append(bad)
    plan.unscheduled = [o for o in plan.unscheduled if o != bad.order_id]
    assert any(problem in p for p in check_plan(w, plan))


def test_check_plan_catches_wrong_machine_kind():
    w = tiny()
    w.machines.append(Machine(id="PAI-1", kind="paint", minutes_per_day=100))
    plan = solve_greedy(w)
    plan.assignments[0] = Assignment(order_id=plan.assignments[0].order_id, machine_id="PAI-1", day=0)
    assert any("needs laser" in p for p in check_plan(w, plan))


def test_simulation_without_disruption_matches_the_plan(small_week):
    plan = solve_cpsat(small_week, time_limit_s=3)
    calm = simulate(small_week, plan, runs=5, noise_sigma=0.0, breakdown_p=0.0)
    assert calm.mean_on_time_rate == plan.kpis.on_time_rate


def test_full_size_replan_stays_close_to_the_plan():
    """On a full 400-order week a one-machine outage should move only a few orders.
    (Without starting from the current plan, CP-SAT reshuffles hundreds in 3 s.)"""
    week = make_week(5, n_orders=400, seed=5)
    base = solve_cpsat(week, time_limit_s=3)
    old = {(a.order_id, a.machine_id, a.day) for a in base.assignments}
    replan = solve_cpsat(week, time_limit_s=3, down={("LAS-1", 1)}, keep=base)
    moved = sum((a.order_id, a.machine_id, a.day) not in old for a in replan.assignments)
    assert moved <= 20


def test_breakdowns_alone_lower_on_time_rate(small_week):
    plan = solve_cpsat(small_week, time_limit_s=3)
    calm = simulate(small_week, plan, runs=50, seed=1, noise_sigma=0.0, breakdown_p=0.0)
    broken = simulate(small_week, plan, runs=50, seed=1, noise_sigma=0.0, breakdown_p=0.3)
    assert broken.mean_on_time_rate < calm.mean_on_time_rate


def test_simulation_is_reproducible_and_disruption_hurts(small_week):
    plan = solve_cpsat(small_week, time_limit_s=3)
    a = simulate(small_week, plan, runs=50, seed=3)
    assert a == simulate(small_week, plan, runs=50, seed=3)
    rough = simulate(small_week, plan, runs=50, seed=3, noise_sigma=0.4, breakdown_p=0.2)
    assert rough.mean_on_time_rate < a.mean_on_time_rate
