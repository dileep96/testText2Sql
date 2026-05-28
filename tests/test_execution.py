"""End-to-end execution tests: full query semantics over the in-memory engine.

These prove the workaround engine + post-processor reproduce the exact results
a user would expect, while never sending an unsupported clause to the server.
"""

import pytest

from nl2cosmos import CosmosQueryExecutor, InMemoryCosmosContainer
from nl2cosmos._mini_engine import UnsupportedServerQuery, run


def ex(container):
    return CosmosQueryExecutor(container)


def test_where_filter(container):
    res = ex(container).execute("SELECT c.id, c.amount FROM c WHERE c.country = 'US'")
    assert {r["id"] for r in res.rows} == {"1", "2", "3"}


def test_where_between(container):
    res = ex(container).execute("SELECT c.id FROM c WHERE c.amount BETWEEN 20 AND 50")
    assert {r["id"] for r in res.rows} == {"1", "2", "3", "7"}


def test_where_in(container):
    res = ex(container).execute("SELECT c.id FROM c WHERE c.country IN ('DE', 'JP')")
    assert {r["id"] for r in res.rows} == {"4", "5", "8"}


def test_group_by_count(container):
    res = ex(container).execute(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country"
    )
    counts = {r["country"]: r["total"] for r in res.rows}
    assert counts == {"US": 3, "DE": 2, "FR": 2, "JP": 1}


def test_group_by_with_order_by_desc(container):
    res = ex(container).execute(
        "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country ORDER BY total DESC"
    )
    totals = [r["total"] for r in res.rows]
    assert totals == sorted(totals, reverse=True)
    assert res.rows[0]["country"] == "US"
    assert res.used_workarounds


def test_group_by_sum_with_having(container):
    res = ex(container).execute(
        "SELECT c.country, SUM(c.amount) AS revenue FROM c "
        "GROUP BY c.country HAVING revenue > 60"
    )
    got = {r["country"]: r["revenue"] for r in res.rows}
    # US=100, DE=80, FR=130, JP=5  -> keep > 60
    assert got == {"US": 100, "DE": 80, "FR": 130}


def test_group_by_having_and_order_and_limit(container):
    res = ex(container).execute(
        "SELECT c.country, SUM(c.amount) AS revenue FROM c "
        "GROUP BY c.country HAVING revenue > 60 ORDER BY revenue DESC OFFSET 0 LIMIT 2"
    )
    assert [r["country"] for r in res.rows] == ["FR", "US"]


def test_top_n(container):
    res = ex(container).execute("SELECT TOP 2 c.id, c.amount FROM c ORDER BY c.amount DESC")
    assert [r["amount"] for r in res.rows] == [90, 70]


def test_bottom_n(container):
    res = ex(container).execute("SELECT BOTTOM 2 c.id, c.amount FROM c ORDER BY c.amount")
    assert [r["amount"] for r in res.rows] == [5, 10]


def test_multi_key_order_by(container):
    res = ex(container).execute(
        "SELECT c.id, c.country, c.amount FROM c ORDER BY c.country ASC, c.amount DESC"
    )
    pairs = [(r["country"], r["amount"]) for r in res.rows]
    assert pairs == sorted(pairs, key=lambda p: (p[0], -p[1]))
    # DE block before FR block, and within DE amounts descending
    assert pairs[0][0] == "DE" and pairs[0][1] == 70


def test_distinct_with_order_by(container):
    res = ex(container).execute("SELECT DISTINCT c.country FROM c ORDER BY c.country")
    assert [r["country"] for r in res.rows] == ["DE", "FR", "JP", "US"]


def test_offset_limit_plain(container):
    res = ex(container).execute("SELECT c.id FROM c ORDER BY c.amount DESC OFFSET 1 LIMIT 2")
    assert [r["id"] for r in res.rows] == ["4", "2"]  # 90(FR) skipped, then 70,50


def test_dataframe_output(container):
    res = ex(container).execute("SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country")
    df = res.dataframe
    assert list(df.columns) == ["country", "total"]
    assert len(df) == 4


# --- prove the strict in-memory engine rejects what Cosmos rejects ----------


@pytest.mark.parametrize(
    "bad_query",
    [
        "SELECT c.country, COUNT(1) AS t FROM c GROUP BY c.country ORDER BY t DESC",
        "SELECT c.country, COUNT(1) AS t FROM c GROUP BY c.country HAVING t > 1",
        "SELECT TOP 2 c.id FROM c",
        "SELECT BOTTOM 2 c.id FROM c ORDER BY c.amount",
        "SELECT c.id FROM c ORDER BY c.country, c.amount",
    ],
)
def test_strict_engine_rejects_unsupported(orders, bad_query):
    with pytest.raises(UnsupportedServerQuery):
        run(bad_query, orders, strict=True)


def test_avg_min_max(container):
    res = ex(container).execute(
        "SELECT c.country, AVG(c.amount) AS a, MIN(c.amount) AS mn, MAX(c.amount) AS mx "
        "FROM c WHERE c.country = 'US' GROUP BY c.country"
    )
    row = res.rows[0]
    assert row["mn"] == 20 and row["mx"] == 50
    assert row["a"] == pytest.approx((30 + 50 + 20) / 3)


def test_cross_partition_kwarg_fallback(orders):
    class NoKwargContainer:
        def query_items(self, query):  # no enable_cross_partition_query kwarg
            return run(query, orders, strict=True)

    res = CosmosQueryExecutor(NoKwargContainer()).execute("SELECT c.id FROM c WHERE c.country='JP'")
    assert [r["id"] for r in res.rows] == ["8"]
