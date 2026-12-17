import asyncio

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from planner import db
from planner.agent import Answer, Deps, agent, check_answer, explain_order, plan_summary, route, what_if_machine_down
from planner.solver import solve_cpsat


@pytest.fixture
def deps(seeded):
    week = db.load_week(seeded, 3)
    plan = solve_cpsat(week, time_limit_s=3)
    pid = db.save_plan(seeded, plan)
    for wk in (1, 2):
        w = db.load_week(seeded, wk)
        db.save_plan(seeded, solve_cpsat(w, time_limit_s=2))
    return Deps(conn=seeded, plan_id=pid, week=week, plan=plan)


def test_guardrail_rejects_order_ids_and_numbers_no_tool_returned(deps):
    plan_summary(deps)
    rate = deps.plan.kpis.on_time_rate
    ok = Answer(text=f"{rate * 100:.1f}% of orders are on time.")
    assert check_answer(deps, ok) == []
    made_up = Answer(text="97.3% are on time, but W3-0999 is at risk.")
    problems = check_answer(deps, made_up)
    assert any("97.3%" in p for p in problems) and any("W3-0999" in p for p in problems)


def test_tools_reject_unknown_ids_with_a_hint(deps):
    with pytest.raises(ModelRetry, match="Unknown order"):
        explain_order(deps, "W3-9999")
    with pytest.raises(ModelRetry, match="Valid machines"):
        what_if_machine_down(deps, "XYZ-9", "Mon")
    with pytest.raises(ModelRetry, match="Day must be"):
        what_if_machine_down(deps, "LAS-1", "Sun")


def test_what_if_is_read_only(deps):
    before = deps.conn.execute("SELECT count(*) AS n FROM plans").fetchone()["n"]
    r = what_if_machine_down(deps, "LAS-1", "Tue")
    assert r["note"].startswith("proposal only")
    assert deps.conn.execute("SELECT count(*) AS n FROM plans").fetchone()["n"] == before


@pytest.mark.parametrize("question, must_call", [
    ("How does this week look?", "plan_summary"),
    ("Why is W3-0007 where it is?", "explain_order"),
    ("What if LAS-1 is down on Tue?", "what_if_machine_down"),
    ("How risky is this plan?", "simulate_plan"),
    ("Have we seen a week like this before?", "similar_past_weeks"),
])
def test_offline_router_picks_the_right_tool_and_passes_guardrails(deps, question, must_call):
    answer = route(deps, question)
    assert deps.tools_called == [must_call]
    assert check_answer(deps, answer) == []


def test_llm_agent_is_made_to_fix_a_made_up_number(deps):
    """Scripted model: calls a tool, then states a number the tool never
    returned. The guardrail must send it back; the corrected answer is kept."""
    seen_retry = []

    def model(messages, info: AgentInfo) -> ModelResponse:
        # the guardrail's rejection comes back as a retry/tool-return part saying "Fix these..."
        retry = [p for p in messages[-1].parts if "Fix these" in str(getattr(p, "content", ""))]
        out = info.output_tools[0].name
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="tool_plan_summary", args={})])
        if retry:
            seen_retry.append(str(retry[0].content))
            rate = deps.plan.kpis.on_time_rate
            return ModelResponse(parts=[ToolCallPart(tool_name=out, args={"text": f"{rate:.1%} on time."})])
        return ModelResponse(parts=[ToolCallPart(tool_name=out, args={"text": "99.9% on time."})])

    result = asyncio.run(agent.run("How is the week?", deps=deps, model=FunctionModel(model)))
    assert seen_retry and "99.9%" in seen_retry[0]
    assert "99.9" not in result.output.text
    assert check_answer(deps, result.output) == []


def test_llm_agent_gives_up_rather_than_return_an_unchecked_answer(deps):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def stubborn(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args={"text": "W3-0999 is late."})])

    with pytest.raises(UnexpectedModelBehavior):
        asyncio.run(agent.run("Anything late?", deps=deps, model=FunctionModel(stubborn)))
