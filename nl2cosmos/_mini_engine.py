"""A minimal in-memory Cosmos NoSQL engine for tests and the offline demo.

It executes the *server-side* subset of Cosmos NoSQL that our workaround engine
is allowed to emit, over a list of Python dicts. When ``strict=True`` it raises
on the query shapes a real Cosmos engine rejects, so tests can prove the
workaround engine never pushes an unsupported clause to the server.

This is NOT a production query engine. It uses ``eval`` on a sanitised,
self-generated WHERE expression and is only ever fed queries produced inside
this package.
"""

from __future__ import annotations

import re
from typing import Any

from .postprocess import _SortKey
from .sql_analyzer import ParsedQuery, SelectItem, analyze

Row = dict[str, Any]


class UnsupportedServerQuery(Exception):
    """Raised when a query shape would be rejected by the real Cosmos engine."""


def run(query: str, documents: list[Row], *, strict: bool = True) -> list[Row]:
    p = analyze(query)
    if strict:
        _reject_unsupported(p)

    docs = [d for d in documents if _passes_where(p.where_clause, d)]

    if p.has_group_by or p.has_aggregate:
        rows = _aggregate(p, docs)
        # ORDER BY on aggregated rows references the projected output key.
        if p.order_by:
            key = p.order_by[0]
            out_key = p.output_key_for(key.expr)
            rows.sort(key=lambda r: _SortKey(r.get(out_key)), reverse=key.descending)
        rows = _paginate(p, rows)
        return rows

    # Flat path: ORDER BY must be applied on the *documents* (Cosmos can order
    # by a field that isn't projected), then project, then page.
    if p.order_by:
        key = p.order_by[0]
        docs = sorted(
            docs, key=lambda d: _SortKey(_get_path(d, key.expr)), reverse=key.descending
        )
    rows = [_project(p, d) for d in docs]
    if p.distinct:
        rows = _distinct(rows)
    return _paginate(p, rows)


def _paginate(p: ParsedQuery, rows: list[Row]) -> list[Row]:
    if p.offset is None and p.limit is None:
        return rows
    start = p.offset or 0
    return rows[start:] if p.limit is None else rows[start : start + p.limit]


def _reject_unsupported(p: ParsedQuery) -> None:
    if p.having_clause:
        raise UnsupportedServerQuery("HAVING is not supported by Cosmos DB")
    if p.has_group_by and p.order_by:
        raise UnsupportedServerQuery("GROUP BY cannot be combined with ORDER BY")
    if p.top_n is not None:
        raise UnsupportedServerQuery("TOP is not a supported server clause")
    if p.bottom_n is not None:
        raise UnsupportedServerQuery("BOTTOM is not a Cosmos keyword")
    if (p.offset is not None or p.limit is not None) and p.has_group_by:
        raise UnsupportedServerQuery("OFFSET/LIMIT cannot be applied to GROUP BY results")
    if len(p.order_by) > 1:
        raise UnsupportedServerQuery("multi-key ORDER BY needs a composite index")


# --- field access ------------------------------------------------------------


def _get_path(doc: Row, path: str) -> Any:
    """Resolve ``c.a.b`` / ``a.b`` against a document; missing -> None."""
    parts = [seg for seg in re.split(r"\.", path.strip()) if seg]
    if parts and parts[0] == "c":  # strip the container alias
        parts = parts[1:]
    cur: Any = doc
    for seg in parts:
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return None
    return cur


# --- WHERE -------------------------------------------------------------------


def _passes_where(where: str | None, doc: Row) -> bool:
    if not where:
        return True
    expr = _compile_where(where)
    try:
        return bool(eval(expr, {"__builtins__": {}}, {"_d": doc, "_get": _get_path}))  # noqa: S307
    except Exception:
        return False


def _compile_where(where: str) -> str:
    s = where
    # 1) c.path -> _get(_d, 'c.path') first, so later rewrites don't touch the
    #    field path text that now lives inside a string literal.
    s = re.sub(r"c(?:\.\w+)+", lambda m: _ref(m.group(0)), s)

    # 2) <ref> BETWEEN x AND y -> (ref >= x and ref <= y); before AND rewriting.
    def _between(m: re.Match) -> str:
        ref, lo, hi = m.group(1), m.group(2), m.group(3)
        return f"({ref} >= {lo} and {ref} <= {hi})"

    s = re.sub(
        r"(_get\(_d, '[^']+'\))\s+BETWEEN\s+(\S+)\s+AND\s+(\S+)",
        _between, s, flags=re.IGNORECASE,
    )
    # operators / keywords
    s = re.sub(r"<>|!=", " != ", s)
    s = re.sub(r"(?<![<>=!])=(?!=)", " == ", s)
    s = re.sub(r"\bAND\b", " and ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bOR\b", " or ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bNOT\b", " not ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bIN\b", " in ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bNULL\b", "None", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTRUE\b", "True", s, flags=re.IGNORECASE)
    s = re.sub(r"\bFALSE\b", "False", s, flags=re.IGNORECASE)
    return s


def _ref(path: str) -> str:
    return f"_get(_d, {path.strip()!r})"


# --- projection / distinct ---------------------------------------------------


def _project(p: ParsedQuery, doc: Row) -> Row:
    if p.select_star or not p.select_items:
        return dict(doc)
    out: Row = {}
    for item in p.select_items:
        out[item.output_key] = _get_path(doc, _expr_path(item))
    return out


def _expr_path(item: SelectItem) -> str:
    # The projected expression sans alias is stored in raw; recover the path.
    raw = re.sub(r"\s+AS\s+.*$", "", item.raw, flags=re.IGNORECASE).strip()
    return raw


def _distinct(rows: list[Row]) -> list[Row]:
    seen: set = set()
    out: list[Row] = []
    for r in rows:
        ident = tuple(sorted(r.items()))
        if ident not in seen:
            seen.add(ident)
            out.append(r)
    return out


# --- aggregation -------------------------------------------------------------


def _aggregate(p: ParsedQuery, rows: list[Row]) -> list[Row]:
    group_keys = p.group_by  # list of expressions like 'c.country'
    groups: dict[tuple, list[Row]] = {}
    order: list[tuple] = []
    for d in rows:
        ident = tuple(_get_path(d, g) for g in group_keys)
        if ident not in groups:
            groups[ident] = []
            order.append(ident)
        groups[ident].append(d)
    if not group_keys:
        # whole-table aggregate: a single group (even over zero rows)
        groups = {(): rows}
        order = [()]

    result: list[Row] = []
    for ident in order:
        members = groups[ident]
        out: Row = {}
        for item in p.select_items:
            if item.is_aggregate:
                out[item.output_key] = _compute_aggregate(item, members)
            else:
                out[item.output_key] = _get_path(members[0], _expr_path(item)) if members else None
        result.append(out)
    return result


def _compute_aggregate(item: SelectItem, members: list[Row]) -> Any:
    func = (item.aggregate_func or "").upper()
    arg = (item.aggregate_arg or "").strip()
    if func == "COUNT":
        if arg in ("1", "*", ""):
            return len(members)
        return sum(1 for d in members if _get_path(d, arg) is not None)
    values = [_get_path(d, arg) for d in members]
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if func == "SUM":
        return sum(nums)
    if func == "AVG":
        return sum(nums) / len(nums) if nums else None
    if func == "MIN":
        return min(nums) if nums else None
    if func == "MAX":
        return max(nums) if nums else None
    return None
