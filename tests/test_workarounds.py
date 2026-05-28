"""Tests for the workaround engine's planning decisions."""

from nl2cosmos.cosmos_dialect import Limitation
from nl2cosmos.sql_analyzer import analyze
from nl2cosmos.workarounds import WorkaroundEngine

engine = WorkaroundEngine()


def _has(plan, lim):
    return lim in plan.limitations


def test_plain_query_passes_through():
    plan = engine.plan("SELECT c.id FROM c WHERE c.country = 'US'")
    assert plan.limitations == []
    assert not plan.needs_client_processing
    assert "WHERE c.country = 'US'" in plan.server_query


def test_single_order_by_stays_on_server():
    plan = engine.plan("SELECT c.id FROM c ORDER BY c.amount DESC")
    assert "ORDER BY c.amount DESC" in plan.server_query
    assert not plan.needs_client_processing


def test_group_by_with_order_by_splits():
    plan = engine.plan(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country ORDER BY total DESC"
    )
    assert _has(plan, Limitation.GROUP_BY_WITH_ORDER_BY)
    # server query must NOT contain ORDER BY
    assert "ORDER BY" not in plan.server_query.upper()
    assert "GROUP BY c.country" in plan.server_query
    assert plan.needs_client_processing


def test_having_is_removed_from_server():
    plan = engine.plan(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country HAVING total > 2"
    )
    assert _has(plan, Limitation.HAVING)
    assert "HAVING" not in plan.server_query.upper()


def test_group_by_paging_goes_client_side():
    plan = engine.plan(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country OFFSET 1 LIMIT 2"
    )
    assert _has(plan, Limitation.GROUP_BY_WITH_PAGING)
    assert "OFFSET" not in plan.server_query.upper()
    assert "LIMIT" not in plan.server_query.upper()


def test_top_n_rewritten_to_offset_limit_server_side():
    plan = engine.plan("SELECT TOP 3 c.id FROM c")
    assert _has(plan, Limitation.TOP)
    assert "TOP" not in plan.server_query.upper()
    assert "LIMIT 3" in plan.server_query.upper()


def test_top_n_with_order_by_pushes_to_server():
    plan = engine.plan("SELECT TOP 3 c.id, c.amount FROM c ORDER BY c.amount DESC")
    assert "ORDER BY c.amount DESC" in plan.server_query
    assert "LIMIT 3" in plan.server_query.upper()


def test_bottom_n_emulated():
    plan = engine.plan("SELECT BOTTOM 2 c.id, c.amount FROM c ORDER BY c.amount")
    assert _has(plan, Limitation.BOTTOM)
    assert "BOTTOM" not in plan.server_query.upper()
    assert plan.needs_client_processing


def test_multi_key_order_by_goes_client_side_by_default():
    plan = engine.plan("SELECT c.id FROM c ORDER BY c.country ASC, c.amount DESC")
    assert _has(plan, Limitation.MULTI_KEY_ORDER_BY)
    assert "ORDER BY" not in plan.server_query.upper()


def test_multi_key_order_by_can_be_pushed_to_server():
    eng = WorkaroundEngine(client_side_multi_sort=False)
    plan = eng.plan("SELECT c.id FROM c ORDER BY c.country ASC, c.amount DESC")
    assert "ORDER BY" in plan.server_query.upper()
    assert Limitation.MULTI_KEY_ORDER_BY not in plan.limitations


def test_distinct_with_order_by_reconciled_client_side():
    plan = engine.plan("SELECT DISTINCT c.country FROM c ORDER BY c.country")
    assert _has(plan, Limitation.DISTINCT_WITH_ORDER_BY)
    assert "ORDER BY" not in plan.server_query.upper()
    assert "DISTINCT" in plan.server_query.upper()


def test_explain_is_human_readable():
    plan = engine.plan(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country HAVING total > 2 ORDER BY total DESC"
    )
    text = plan.explain()
    assert "workarounds applied" in text
    assert "client pipeline" in text


def test_server_query_never_carries_unsupported_clauses():
    # The mini engine rejects unsupported shapes; planning must always be safe.
    from nl2cosmos._mini_engine import _reject_unsupported

    for q in [
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country ORDER BY total DESC",
        "SELECT c.country, COUNT(1) AS t FROM c GROUP BY c.country HAVING t > 1",
        "SELECT TOP 2 c.id FROM c",
        "SELECT BOTTOM 2 c.id FROM c ORDER BY c.amount",
        "SELECT c.id FROM c ORDER BY c.a, c.b",
    ]:
        plan = engine.plan(q)
        _reject_unsupported(analyze(plan.server_query))  # must not raise
