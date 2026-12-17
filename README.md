# Production Planning Agent

This repo plans a factory's week. It decides which orders run on which machine and which day, uses a simulation to see how the plan holds up when things go wrong, and lets a planner ask questions about the plan in plain English. The agent answers only with numbers the tools actually computed.

![Plan view](docs/planner-ui.png)

**Stack:** Python, OR-Tools CP-SAT, FastAPI + Pydantic v2, Pydantic AI, PostgreSQL + pgvector, React + TypeScript + TanStack Query (Vite).

## The problem

A plant has 15 machines of 5 kinds (laser, press, weld, paint, assembly), each with two 8-hour shifts a day. Each week brings about 400 orders. Every order needs one kind of machine, has a processing time, a due day (Mon–Fri) and a customer priority from 1 to 3. Demand is slightly over capacity (about 108%), and the laser cells are the bottleneck.

The plan has to decide which orders go late, and which customers that hurts.

## How it plans

**CP-SAT model** (`planner/solver.py`):

- Each order goes on at most one machine-day, on a machine of the right kind.
- No machine-day goes over its shift. Optionally, the plan can leave slack by filling only 90% of each shift.
- The objective, in order of importance:
  1. Schedule as much priority-weighted work as possible.
  2. Minimise priority × days late.
  3. Prefer earlier days, so the slack sits at the end of the week.

**Greedy baseline:** earliest due date first, highest priority on ties, first machine-day with room. This is roughly what a planner does in a spreadsheet. A best-fit variant scored the same, so first-fit is a fair baseline.

**`check_plan()`** checks every rule on every plan: right machine kind, capacity, each order placed once. The benchmark asserts it on every plan it makes.

## Simulating the consequences

Real weeks don't go to plan. `planner/simulate.py` replays a plan hundreds of times with two kinds of disruption:

- job times vary (lognormal noise, σ = 0.15)
- machines break down (3% chance per machine-day of losing half the shift)

Work that doesn't fit spills into the next day. The simulation reports the average on-time rate and a bad (1-in-10) week.

## Results

These come from `scripts/benchmark.py`: 20 fresh weeks of 400 orders, a 10 s CP-SAT limit on 2 threads, and 200 simulated runs per plan. Full output is in `results/benchmark.json`.

| | Planned on time | Weighted lateness | Unscheduled | Simulated on time | Bad week (p10) |
|---|---|---|---|---|---|
| Greedy baseline | 79.5% | 424.8 | 44.6 | 71.2% | 68.4% |
| **CP-SAT** | **91.9%** | **178.9** | **21.9** | **85.4%** | **82.8%** |
| CP-SAT, 90% of capacity | 87.7% | 306.4 | 38.1 | 85.6% | 83.9% |

- CP-SAT beat the greedy baseline on weighted lateness in **20 of 20** weeks, cutting it **58%** (424.8 → 178.9). It also kept 14 points more orders on time under simulated disruption.
- **Planning with 10% slack wasn't worth it here.** It gave up 4.2 points of planned on-time rate for about the same simulated average and a 1-point better bad week. That's because spilled work rolls into the next day anyway. A plant with costlier overtime or stricter due dates might choose differently, and the simulation is how you'd check.
- CP-SAT stops at the 10 s limit with a feasible (not proven optimal) plan. Most of the gain is there after 1–2 s: on two test weeks, 1 s gave 91.3% and 91.5% on time against 92.0% and 90.8% at 10 s. Runs with 2 threads aren't bit-for-bit repeatable, so numbers can move slightly between runs.

## What-if re-planning that doesn't reshuffle the plant

When a machine goes down, a planner wants the smallest change that recovers, not a brand-new plan. The re-plan:

- adds a cost for every order that moves (lower than the cost of a day late)
- starts CP-SAT from the current plan using solution hints

**Without** those two, a 3 s re-plan for one laser down on Tuesday moved **339 of 400 orders**, and the on-time rate dropped to 65%. **With** them, it moved **4**, and the on-time rate went from 91.8% to 90.5%.

A test (`test_full_size_replan_stays_close_to_the_plan`) checks this on a full-size week.

## The agent, and why you can trust its numbers

`planner/agent.py` is a Pydantic AI agent with 5 tools. All of them are read-only. The agent can propose a change, but only the API's plan endpoint saves a plan.

| Tool | What it does |
|---|---|
| `plan_summary` | KPIs, plus high-priority orders that are late or unscheduled |
| `explain_order` | where an order went and why: the free minutes on capable machines up to its due day |
| `what_if_machine_down` | stable re-plan with one machine-day lost, compared with the current plan |
| `simulate_plan` | on-time risk under disruption |
| `similar_past_weeks` | pgvector search over 249 past weeks, with how each one went |

**Guardrails:**

1. Tools reject unknown order IDs, machines and days, and the model is told the valid options.
2. An output validator checks every order ID and every decimal or percentage in the final answer against values the tools actually returned in that run. Rates may be written as percentages. A made-up number gets the answer sent back to the model with the reason.
3. If the model still can't produce a checked answer, the API returns 502 instead of an unchecked answer.

Both behaviours are tested with a scripted `FunctionModel`:

- one test has the model claim "99.9% on time", and the validator forces a correction
- another has the model keep inventing an order ID, and the run fails rather than return it

Set `PLANNER_MODEL` (and install a provider extra) to use a real LLM. Without it, `/ask` uses a keyword router that calls the same tools, so the app works offline. I haven't measured how well a real LLM routes questions; only the guardrails and the router are tested.

## Similar weeks (pgvector)

Each week gets a 25-number demand fingerprint: for every machine kind and due day, the minutes due that day divided by daily capacity. These sit in a `vector(25)` column with an HNSW cosine index. "Have we seen a week like this?" returns the nearest *earlier* weeks and how their plans did. Future weeks are excluded, and a test covers that.

## Data

`scripts/seed.py` writes **250 weeks, 100,000 orders** to Postgres. It bulk-loads them with `COPY`. Each of the 249 history weeks gets a CP-SAT plan and a simulated outcome. Week 250 is the current, unplanned week. Seeding took about 9 minutes on 2 cores, mostly in the solver.

## Tests

**38 PyTest tests** against a real Postgres with pgvector, plus **4 Vitest tests**. They cover:

- plan validity, capacity and slack, and machine-down
- CP-SAT ≤ greedy on lateness
- a key customer winning the only free slot
- `check_plan` catching broken plans
- simulation reproducibility, and that breakdowns alone lower the on-time rate
- stable re-planning at full size
- the agent guardrails
- the offline router picking the right tool for 5 question types
- what-if not writing to the database
- every API endpoint, including 404s and 422s for bad input

To check the tests themselves, I broke the code on purpose 11 ways (no capacity limit, an order allowed twice, ignoring priority, ignoring machine-down, no re-plan hint, no order-ID guardrail, no number guardrail, unknown order accepted, no breakdowns in the simulation, future weeks in similar-week search, no input validation). Three of them got past the first version of the tests. I added a test for each, and now all 11 are caught.

The UI was also checked end to end in headless Chrome against the seeded database: plan, load grid, what-if and ask, with no console errors.

## Run it

```bash
pip install -r requirements.txt
export DATABASE_URL=postgres://postgres@localhost:5432/planner   # Postgres 16 with pgvector
python scripts/seed.py --weeks 250                              # 100,000 orders
uvicorn planner.api:app --port 8000

cd web && npm install && VITE_API_URL=http://localhost:8000 npm run dev
```

```bash
TEST_DATABASE_URL=postgres://... pytest -q      # needs a pgvector database
python scripts/benchmark.py --weeks 20 --time-limit 10
cd web && npm test
```

## Not built (yet)

- Langfuse tracing
- Temporal or dagster jobs
- multi-step routings (an order needing several machines in sequence)
- changeover times
