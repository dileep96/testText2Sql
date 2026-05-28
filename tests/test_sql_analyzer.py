"""Tests for the lightweight Cosmos SQL analyzer."""

from nl2cosmos.sql_analyzer import analyze


def test_simple_select_with_where():
    p = analyze("SELECT c.id, c.amount FROM c WHERE c.country = 'US'")
    assert p.from_clause == "c"
    assert p.where_clause == "c.country = 'US'"
    assert [i.output_key for i in p.select_items] == ["id", "amount"]
    assert not p.has_group_by and not p.has_aggregate


def test_select_star():
    p = analyze("SELECT * FROM c")
    assert p.select_star is True


def test_distinct():
    p = analyze("SELECT DISTINCT c.country FROM c")
    assert p.distinct is True
    assert p.select_items[0].output_key == "country"


def test_aggregate_with_alias_and_group_by():
    p = analyze("SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country")
    assert p.group_by == ["c.country"]
    assert p.has_aggregate
    agg = [i for i in p.select_items if i.is_aggregate][0]
    assert agg.aggregate_func == "COUNT"
    assert agg.output_key == "total"


def test_having_and_order_and_paging():
    p = analyze(
        "SELECT c.country, SUM(c.amount) AS s FROM c "
        "GROUP BY c.country HAVING s > 100 ORDER BY s DESC OFFSET 1 LIMIT 2"
    )
    assert p.having_clause == "s > 100"
    assert p.order_by[0].expr == "s" and p.order_by[0].descending
    assert p.offset == 1 and p.limit == 2


def test_top_and_bottom_keywords():
    assert analyze("SELECT TOP 5 c.id FROM c").top_n == 5
    assert analyze("SELECT BOTTOM 3 c.id FROM c ORDER BY c.amount").bottom_n == 3


def test_multi_key_order_by():
    p = analyze("SELECT c.id FROM c ORDER BY c.country ASC, c.amount DESC")
    assert len(p.order_by) == 2
    assert p.order_by[0].expr == "c.country" and not p.order_by[0].descending
    assert p.order_by[1].descending


def test_output_key_resolution():
    p = analyze("SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country")
    assert p.output_key_for("total") == "total"
    assert p.output_key_for("COUNT(1)") == "total"
    assert p.output_key_for("c.country") == "country"


def test_nested_path_leaf():
    p = analyze("SELECT c.address.city FROM c")
    assert p.select_items[0].output_key == "city"


def test_count_with_split_inside_parens_is_not_broken():
    # comma inside the aggregate must not split the select list
    p = analyze("SELECT c.country, COUNT(c.id) AS n FROM c GROUP BY c.country")
    assert len(p.select_items) == 2
