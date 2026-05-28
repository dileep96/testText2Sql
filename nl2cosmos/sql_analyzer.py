"""A lightweight, dependency-free analyzer for Cosmos NoSQL SELECT queries.

We do not need a full SQL parser. The workaround engine only has to know which
clauses are present, what the SELECT list projects (and how each column is
named in the result), and the contents of GROUP BY / ORDER BY / OFFSET / LIMIT
/ HAVING / TOP / BOTTOM. This module extracts exactly that.

The analyzer is intentionally tolerant: it works on a single-container SELECT
query and ignores anything it does not recognise rather than raising, so an
imperfect LLM output still produces a usable plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SelectItem:
    """One element of the SELECT list."""

    raw: str
    """The original text, e.g. ``COUNT(1) AS total`` or ``c.country``."""
    output_key: str
    """Key the value lands under in the result document (alias or path leaf)."""
    is_aggregate: bool = False
    aggregate_func: Optional[str] = None  # COUNT / SUM / AVG / MIN / MAX
    aggregate_arg: Optional[str] = None  # e.g. ``c.price`` or ``1``


@dataclass
class OrderKey:
    """A single ORDER BY term."""

    expr: str
    descending: bool = False


@dataclass
class ParsedQuery:
    """Structured view of a Cosmos NoSQL SELECT query."""

    original: str
    select_items: list[SelectItem] = field(default_factory=list)
    select_star: bool = False
    distinct: bool = False
    top_n: Optional[int] = None
    bottom_n: Optional[int] = None
    from_clause: str = ""
    where_clause: Optional[str] = None
    group_by: list[str] = field(default_factory=list)
    having_clause: Optional[str] = None
    order_by: list[OrderKey] = field(default_factory=list)
    offset: Optional[int] = None
    limit: Optional[int] = None

    @property
    def has_group_by(self) -> bool:
        return bool(self.group_by)

    @property
    def has_aggregate(self) -> bool:
        return any(i.is_aggregate for i in self.select_items)

    def output_key_for(self, expr: str) -> str:
        """Resolve a HAVING/ORDER BY expression to the result document key.

        Handles three cases: a SELECT alias (``total``), a projected path
        (``c.country`` -> ``country``), or an aggregate spelled out the same way
        it appears in the SELECT list (``COUNT(1)`` -> its alias).
        """
        e = expr.strip()
        # 1) direct alias / key match
        for item in self.select_items:
            if item.output_key.lower() == e.lower():
                return item.output_key
        # 2) match against the raw aggregate text, e.g. ORDER BY COUNT(1)
        norm = _normalize_ws(e).lower()
        for item in self.select_items:
            if item.is_aggregate and _normalize_ws(_strip_alias(item.raw)).lower() == norm:
                return item.output_key
        # 3) a document path -> use its leaf segment
        return _path_leaf(e)


# --- clause keywords, ordered as they may appear in a query ------------------
_CLAUSE_PATTERN = re.compile(
    r"\b(GROUP\s+BY|ORDER\s+BY|HAVING|WHERE|OFFSET|LIMIT)\b",
    re.IGNORECASE,
)
_AGG_PATTERN = re.compile(r"^\s*(COUNT|SUM|AVG|MIN|MAX)\s*\((.*)\)\s*$", re.IGNORECASE)


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _strip_alias(item: str) -> str:
    """Remove a trailing ``AS alias`` (or bare alias) from a SELECT item."""
    m = re.search(r"\s+AS\s+[\w\[\]\"']+\s*$", item, re.IGNORECASE)
    if m:
        return item[: m.start()].strip()
    return item.strip()


def _path_leaf(expr: str) -> str:
    """``c.address.city`` -> ``city``; ``c['country']`` -> ``country``."""
    e = expr.strip().strip("\"'")
    e = re.sub(r"\[['\"]?|['\"]?\]", ".", e)  # bracket access -> dotted
    leaf = e.split(".")[-1].strip().strip("\"'[]")
    return leaf or e


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on ``sep`` but ignore separators inside parentheses."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _parse_select_item(raw: str) -> SelectItem:
    raw = raw.strip()
    expr = _strip_alias(raw)
    alias_m = re.search(r"\s+AS\s+([\w\[\]\"']+)\s*$", raw, re.IGNORECASE)
    alias = alias_m.group(1).strip("\"'[]") if alias_m else None

    agg_m = _AGG_PATTERN.match(expr)
    if agg_m:
        func = agg_m.group(1).upper()
        arg = agg_m.group(2).strip()
        output = alias or func.lower()
        return SelectItem(
            raw=raw, output_key=output, is_aggregate=True,
            aggregate_func=func, aggregate_arg=arg,
        )
    output = alias or _path_leaf(expr)
    return SelectItem(raw=raw, output_key=output)


def _parse_order_by(text: str) -> list[OrderKey]:
    keys: list[OrderKey] = []
    for term in _split_top_level(text):
        desc = bool(re.search(r"\bDESC\b", term, re.IGNORECASE))
        expr = re.sub(r"\s+(ASC|DESC)\s*$", "", term, flags=re.IGNORECASE).strip()
        keys.append(OrderKey(expr=expr, descending=desc))
    return keys


def analyze(query: str) -> ParsedQuery:
    """Parse a Cosmos NoSQL SELECT query into a :class:`ParsedQuery`."""
    q = _normalize_ws(query.strip().rstrip(";"))
    parsed = ParsedQuery(original=query.strip())

    sel_m = re.match(r"^\s*SELECT\s+(.*?)\s+FROM\s+(.*)$", q, re.IGNORECASE | re.DOTALL)
    if not sel_m:
        # Not a SELECT we understand; leave mostly empty so callers can fall back.
        return parsed

    select_part = sel_m.group(1).strip()
    rest = sel_m.group(2).strip()

    # DISTINCT
    if re.match(r"^DISTINCT\b", select_part, re.IGNORECASE):
        parsed.distinct = True
        select_part = re.sub(r"^DISTINCT\b", "", select_part, flags=re.IGNORECASE).strip()

    # TOP n / BOTTOM n (our convention) at the head of the projection
    top_m = re.match(r"^TOP\s+(\d+)\b", select_part, re.IGNORECASE)
    if top_m:
        parsed.top_n = int(top_m.group(1))
        select_part = select_part[top_m.end():].strip()
    bot_m = re.match(r"^BOTTOM\s+(\d+)\b", select_part, re.IGNORECASE)
    if bot_m:
        parsed.bottom_n = int(bot_m.group(1))
        select_part = select_part[bot_m.end():].strip()

    # SELECT list
    if select_part.strip() == "*":
        parsed.select_star = True
    else:
        parsed.select_items = [_parse_select_item(it) for it in _split_top_level(select_part)]

    # Split the remainder (FROM ...) into clauses by keyword boundaries.
    segments = _segment_clauses(rest)
    parsed.from_clause = segments["FROM"].strip()
    if segments.get("WHERE"):
        parsed.where_clause = segments["WHERE"].strip()
    if segments.get("GROUP BY"):
        parsed.group_by = _split_top_level(segments["GROUP BY"])
    if segments.get("HAVING"):
        parsed.having_clause = segments["HAVING"].strip()
    if segments.get("ORDER BY"):
        parsed.order_by = _parse_order_by(segments["ORDER BY"])
    if segments.get("OFFSET"):
        m = re.search(r"\d+", segments["OFFSET"])
        if m:
            parsed.offset = int(m.group())
    if segments.get("LIMIT"):
        m = re.search(r"\d+", segments["LIMIT"])
        if m:
            parsed.limit = int(m.group())
    return parsed


def _segment_clauses(rest: str) -> dict[str, str]:
    """Split ``<from> [WHERE..] [GROUP BY..] ...`` into a clause -> text map."""
    matches = list(_CLAUSE_PATTERN.finditer(rest))
    segments: dict[str, str] = {}
    if not matches:
        segments["FROM"] = rest
        return segments

    segments["FROM"] = rest[: matches[0].start()].strip()
    for i, m in enumerate(matches):
        key = _normalize_ws(m.group(1)).upper()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(rest)
        segments[key] = rest[start:end].strip()
    return segments
