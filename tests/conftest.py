import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

import pytest

from planner import db
from planner.scenario import make_week

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgres://postgres@127.0.0.1:5433/planner_test")


@pytest.fixture
def small_week():
    return make_week(1, n_orders=60, seed=7)


@pytest.fixture
def conn():
    c = db.connect(TEST_DB)
    c.execute("DROP TABLE IF EXISTS assignments, plans, orders, weeks, machines CASCADE")
    db.init(c)
    yield c
    c.close()


@pytest.fixture
def seeded(conn):
    """Three small weeks in the database: 1 and 2 as history, 3 as current."""
    for wk in (1, 2, 3):
        db.save_week(conn, make_week(wk, n_orders=60, seed=wk))
    return conn
