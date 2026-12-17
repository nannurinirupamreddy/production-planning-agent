"""HTTP API (FastAPI + Pydantic v2).

  GET  /weeks/{week}                 order count and demand by machine kind
  POST /weeks/{week}/plans           solve and save a plan (cpsat or greedy), with a disruption simulation
  GET  /plans/{id}                   KPIs, simulation, machine-day load grid, orders not on time
  POST /plans/{id}/what-if           re-plan with a machine down for a day (not saved)
  GET  /weeks/{week}/similar         most similar past weeks (pgvector)
  POST /plans/{id}/ask               ask the planning assistant a question
"""
from __future__ import annotations

import os
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_ai import ModelRetry
from pydantic_ai.exceptions import UnexpectedModelBehavior

from . import db
from .agent import DAY_NAMES, Answer, Deps, agent, route, what_if_machine_down
from .models import DAYS
from .simulate import simulate
from .solver import solve_cpsat, solve_greedy


class PlanRequest(BaseModel):
    method: Literal["cpsat", "greedy"] = "cpsat"
    capacity_buffer: float = Field(1.0, ge=0.5, le=1.0)
    time_limit_s: float = Field(5.0, gt=0, le=30)
    simulation_runs: int = Field(100, ge=0, le=1000)


class WhatIfRequest(BaseModel):
    machine_id: str = Field(pattern=r"^[A-Z]{3}-\d$")
    day: Literal["Mon", "Tue", "Wed", "Thu", "Fri"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(database_url: str | None = None, model: object | None = None) -> FastAPI:
    """`model`: a Pydantic AI model (or model name). None = offline router.
    Set PLANNER_MODEL (e.g. "anthropic:claude-sonnet-4-5") to use an LLM."""
    model = model if model is not None else os.environ.get("PLANNER_MODEL")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.conn = db.connect(database_url)
        db.init(app.state.conn)
        yield
        app.state.conn.close()

    app = FastAPI(title="Production Planning Agent", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    def conn():
        return app.state.conn

    def week_or_404(week: int):
        try:
            return db.load_week(conn(), week)
        except KeyError:
            raise HTTPException(404, f"week {week} not found")

    def plan_or_404(plan_id: int):
        try:
            return db.load_plan(conn(), plan_id)
        except KeyError:
            raise HTTPException(404, f"plan {plan_id} not found")

    @app.get("/weeks/{week}")
    def get_week(week: int):
        w = week_or_404(week)
        demand: dict[str, int] = defaultdict(int)
        for o in w.orders:
            demand[o.kind] += o.minutes
        cap = defaultdict(int)
        for m in w.machines:
            cap[m.kind] += m.minutes_per_day * DAYS
        return {"week": week, "orders": len(w.orders),
                "load_by_kind": {k: round(demand[k] / cap[k], 3) for k in sorted(cap)}}

    @app.post("/weeks/{week}/plans", status_code=201)
    def create_plan(week: int, req: PlanRequest):
        w = week_or_404(week)
        plan = (solve_cpsat(w, req.capacity_buffer, req.time_limit_s) if req.method == "cpsat"
                else solve_greedy(w, req.capacity_buffer))
        sim = simulate(w, plan, runs=req.simulation_runs).model_dump() if req.simulation_runs else None
        pid = db.save_plan(conn(), plan, sim)
        return {"plan_id": pid, "method": plan.method, "status": plan.status, "solve_ms": plan.solve_ms,
                "kpis": plan.kpis, "simulation": sim}

    @app.get("/plans/{plan_id}")
    def get_plan(plan_id: int):
        plan, sim = plan_or_404(plan_id)
        w = week_or_404(plan.week)
        orders = {o.id: o for o in w.orders}
        used = defaultdict(int)
        for a in plan.assignments:
            used[a.machine_id, a.day] += orders[a.order_id].minutes
        grid = [{"machine_id": m.id, "kind": m.kind,
                 "load": [round(used[m.id, d] / m.minutes_per_day, 3) for d in range(DAYS)]} for m in w.machines]
        not_on_time = sorted(
            [{"order_id": a.order_id, "status": "late", "priority": orders[a.order_id].priority,
              "due": DAY_NAMES[orders[a.order_id].due_day], "day": DAY_NAMES[a.day]}
             for a in plan.assignments if a.day > orders[a.order_id].due_day] +
            [{"order_id": oid, "status": "unscheduled", "priority": orders[oid].priority,
              "due": DAY_NAMES[orders[oid].due_day], "day": None} for oid in plan.unscheduled],
            key=lambda r: (-r["priority"], r["order_id"]))
        return {"plan_id": plan_id, "week": plan.week, "method": plan.method, "status": plan.status,
                "capacity_buffer": plan.capacity_buffer, "solve_ms": plan.solve_ms, "kpis": plan.kpis,
                "simulation": sim, "days": DAY_NAMES, "grid": grid, "not_on_time": not_on_time}

    def deps_for(plan_id: int) -> Deps:
        plan, _ = plan_or_404(plan_id)
        return Deps(conn=conn(), plan_id=plan_id, week=week_or_404(plan.week), plan=plan)

    @app.post("/plans/{plan_id}/what-if")
    def what_if(plan_id: int, req: WhatIfRequest):
        try:
            return what_if_machine_down(deps_for(plan_id), req.machine_id, req.day)
        except ModelRetry as e:
            raise HTTPException(400, str(e))

    @app.get("/weeks/{week}/similar")
    def similar(week: int, k: int = 3):
        week_or_404(week)
        rows = db.similar_weeks(conn(), week, k=max(1, min(k, 10)))
        return {"week": week, "similar": [{**r, "distance": float(r["distance"])} for r in rows]}

    @app.post("/plans/{plan_id}/ask", response_model=Answer)
    async def ask(plan_id: int, req: AskRequest):
        deps = deps_for(plan_id)
        if model is None:
            try:
                return route(deps, req.question)
            except ModelRetry as e:
                raise HTTPException(400, str(e))
        try:
            result = await agent.run(req.question, deps=deps, model=model)
        except UnexpectedModelBehavior:
            # the model kept failing the guardrails: say so instead of returning an unchecked answer
            raise HTTPException(502, "the assistant could not produce an answer that passed the checks")
        return result.output

    return app


app = create_app() if os.environ.get("DATABASE_URL") else None
