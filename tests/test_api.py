import pytest
from fastapi.testclient import TestClient

from planner.api import create_app

from .conftest import TEST_DB


@pytest.fixture
def client(seeded):
    with TestClient(create_app(TEST_DB, model=None)) as c:
        yield c


def make_plan(client, week=3, **kw):
    body = {"method": "cpsat", "time_limit_s": 2, "simulation_runs": 20, **kw}
    r = client.post(f"/weeks/{week}/plans", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_week_summary(client):
    r = client.get("/weeks/3")
    assert r.status_code == 200
    assert r.json()["orders"] == 60 and set(r.json()["load_by_kind"]) == {"laser", "press", "weld", "paint", "assembly"}


def test_plan_round_trip_with_grid_and_late_list(client):
    created = make_plan(client)
    assert created["simulation"]["runs"] == 20
    r = client.get(f"/plans/{created['plan_id']}").json()
    assert r["kpis"] == created["kpis"]
    assert len(r["grid"]) == 15 and all(len(row["load"]) == 5 for row in r["grid"])
    assert all(v <= 1.0 for row in r["grid"] for v in row["load"])
    assert len(r["not_on_time"]) == r["kpis"]["late"] + r["kpis"]["unscheduled"]


def test_greedy_and_buffered_plans(client):
    g = make_plan(client, method="greedy")
    b = make_plan(client, capacity_buffer=0.9)
    assert g["method"] == "greedy" and b["kpis"]["utilization"] <= 0.9


def test_what_if_and_similar_weeks(client):
    make_plan(client, week=1)
    pid = make_plan(client)["plan_id"]
    r = client.post(f"/plans/{pid}/what-if", json={"machine_id": "LAS-1", "day": "Tue"})
    assert r.status_code == 200 and "orders_moved" in r.json()
    assert client.post(f"/plans/{pid}/what-if", json={"machine_id": "XYZ-9", "day": "Tue"}).status_code == 400
    sim = client.get("/weeks/3/similar").json()["similar"]
    assert [s["week"] for s in sim] and all(s["week"] < 3 for s in sim)
    # history only: week 2 may be compared with week 1, never with the later week 3
    assert [s["week"] for s in client.get("/weeks/2/similar").json()["similar"]] == [1]


def test_ask_offline(client):
    pid = make_plan(client)["plan_id"]
    r = client.post(f"/plans/{pid}/ask", json={"question": "How does this week look?"})
    assert r.status_code == 200 and "orders are on time" in r.json()["text"]
    assert client.post(f"/plans/{pid}/ask", json={"question": "Why is W3-9999 late?"}).status_code == 400


@pytest.mark.parametrize("path, body", [
    ("/weeks/3/plans", {"capacity_buffer": 1.5}),
    ("/weeks/3/plans", {"method": "magic"}),
    ("/weeks/3/plans", {"time_limit_s": 600}),
    ("/plans/1/what-if", {"machine_id": "las1", "day": "Tue"}),
    ("/plans/1/what-if", {"machine_id": "LAS-1", "day": "Sunday"}),
    ("/plans/1/ask", {"question": ""}),
])
def test_bad_input_is_422(client, path, body):
    make_plan(client)
    assert client.post(path, json=body).status_code == 422


def test_unknown_week_and_plan_are_404(client):
    assert client.get("/weeks/999").status_code == 404
    assert client.post("/weeks/999/plans", json={}).status_code == 404
    assert client.get("/plans/999").status_code == 404
