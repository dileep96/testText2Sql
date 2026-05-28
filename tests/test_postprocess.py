"""Tests for the client-side post-processing steps and HAVING parser."""

from nl2cosmos.postprocess import (
    Condition,
    DistinctStep,
    HavingStep,
    OffsetLimitStep,
    Predicate,
    SortStep,
    parse_having,
)


def _rows():
    return [
        {"country": "US", "total": 3},
        {"country": "DE", "total": 2},
        {"country": "FR", "total": 2},
        {"country": "JP", "total": 1},
    ]


def test_having_filter_numeric():
    pred = parse_having("total > 2", lambda e: e)
    out = HavingStep(pred).apply(_rows())
    assert [r["country"] for r in out] == ["US"]


def test_having_resolves_aggregate_alias():
    pred = parse_having("COUNT(1) >= 2", resolve_key=lambda e: "total")
    out = HavingStep(pred).apply(_rows())
    assert {r["country"] for r in out} == {"US", "DE", "FR"}


def test_having_and_combinator():
    rows = [{"a": 5, "b": 1}, {"a": 5, "b": 9}, {"a": 1, "b": 9}]
    pred = parse_having("a = 5 AND b > 5", lambda e: e)
    out = HavingStep(pred).apply(rows)
    assert out == [{"a": 5, "b": 9}]


def test_having_or_combinator():
    rows = [{"a": 5}, {"a": 1}, {"a": 9}]
    pred = parse_having("a = 1 OR a = 9", lambda e: e)
    out = HavingStep(pred).apply(rows)
    assert [r["a"] for r in out] == [1, 9]


def test_sort_descending_then_limit():
    rows = SortStep([("total", True)]).apply(_rows())
    assert [r["total"] for r in rows] == [3, 2, 2, 1]
    paged = OffsetLimitStep(offset=0, limit=2).apply(rows)
    assert len(paged) == 2 and paged[0]["total"] == 3


def test_multi_key_sort_is_stable_and_correct():
    rows = [
        {"k": "b", "n": 2},
        {"k": "a", "n": 2},
        {"k": "a", "n": 1},
    ]
    out = SortStep([("k", False), ("n", True)]).apply(rows)
    assert out == [{"k": "a", "n": 2}, {"k": "a", "n": 1}, {"k": "b", "n": 2}]


def test_sort_handles_none_and_mixed_types():
    rows = [{"v": 3}, {"v": None}, {"v": "x"}, {"v": 1}]
    out = SortStep([("v", False)]).apply(rows)
    # None first, then numbers ascending, then strings
    assert out[0]["v"] is None
    assert [r["v"] for r in out[1:3]] == [1, 3]
    assert out[-1]["v"] == "x"


def test_offset_limit():
    rows = [{"i": i} for i in range(10)]
    out = OffsetLimitStep(offset=3, limit=4).apply(rows)
    assert [r["i"] for r in out] == [3, 4, 5, 6]


def test_distinct_on_keys():
    rows = [{"c": "US"}, {"c": "US"}, {"c": "DE"}]
    out = DistinctStep(["c"]).apply(rows)
    assert [r["c"] for r in out] == ["US", "DE"]


def test_predicate_missing_field_is_false():
    pred = Predicate([Condition("missing", ">", 1)])
    assert pred.evaluate({"other": 5}) is False
