"""Client-side post-processing steps used to emulate Cosmos DB limitations.

Each step is a small, declarative dataclass with an ``apply`` method that
transforms a list of result documents (``list[dict]``). The workaround engine
assembles an ordered pipeline of these steps; the executor runs whatever the
server could not.

Keeping these as data (rather than closures) makes execution plans inspectable
and trivially unit-testable.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

Row = dict[str, Any]


# --- HAVING predicate model --------------------------------------------------

_COMPARATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    "!=": operator.ne,
    "<>": operator.ne,
    "=": operator.eq,
    "==": operator.eq,
    ">": operator.gt,
    "<": operator.lt,
}
# Longest operators first so ">=" is matched before ">".
_COMP_PATTERN = re.compile(r"\s*(>=|<=|!=|<>|==|=|>|<)\s*")


@dataclass
class Condition:
    """A single ``<field> <op> <literal>`` comparison."""

    field_key: str
    op: str
    value: Any

    def evaluate(self, row: Row) -> bool:
        if self.field_key not in row:
            return False
        left = row[self.field_key]
        if left is None:
            return False
        try:
            return _COMPARATORS[self.op](left, self.value)
        except TypeError:
            # Mixed types (e.g. number vs str) -> compare as strings.
            return _COMPARATORS[self.op](str(left), str(self.value))


@dataclass
class Predicate:
    """Conjunction/disjunction of conditions.

    ``conditions`` are combined with ``combinator`` ("AND" or "OR"). This covers
    the overwhelming majority of HAVING clauses produced for analytics queries
    without pulling in a full expression parser.
    """

    conditions: list[Condition]
    combinator: str = "AND"

    def evaluate(self, row: Row) -> bool:
        if not self.conditions:
            return True
        results = (c.evaluate(row) for c in self.conditions)
        if self.combinator.upper() == "OR":
            return any(results)
        return all(results)


def _coerce_literal(token: str) -> Any:
    token = token.strip()
    if (token.startswith("'") and token.endswith("'")) or (
        token.startswith('"') and token.endswith('"')
    ):
        return token[1:-1]
    low = token.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None
    try:
        if re.fullmatch(r"[-+]?\d+", token):
            return int(token)
        return float(token)
    except ValueError:
        return token


def parse_having(having: str, resolve_key: Callable[[str], str]) -> Predicate:
    """Parse a HAVING string into a :class:`Predicate`.

    ``resolve_key`` maps an expression (alias or aggregate text) to the key it
    occupies in the result document, so ``HAVING COUNT(1) > 5`` and
    ``HAVING total > 5`` both work.
    """
    text = having.strip()
    combinator = "AND"
    # Split on the dominant boolean operator (no nested parens support needed).
    if re.search(r"\bOR\b", text, re.IGNORECASE) and not re.search(r"\bAND\b", text, re.IGNORECASE):
        combinator = "OR"
        parts = re.split(r"\bOR\b", text, flags=re.IGNORECASE)
    else:
        parts = re.split(r"\bAND\b", text, flags=re.IGNORECASE)

    conditions: list[Condition] = []
    for part in parts:
        part = part.strip().strip("()")
        if not part:
            continue
        m = _COMP_PATTERN.search(part)
        if not m:
            continue
        left = part[: m.start()].strip()
        op = m.group(1)
        right = part[m.end():].strip()
        conditions.append(Condition(resolve_key(left), op, _coerce_literal(right)))
    return Predicate(conditions=conditions, combinator=combinator)


# --- pipeline steps ----------------------------------------------------------


@dataclass
class HavingStep:
    predicate: Predicate

    def apply(self, rows: list[Row]) -> list[Row]:
        return [r for r in rows if self.predicate.evaluate(r)]


@dataclass
class DistinctStep:
    keys: list[str] | None = None  # None -> whole row distinct

    def apply(self, rows: list[Row]) -> list[Row]:
        seen: set = set()
        out: list[Row] = []
        for r in rows:
            if self.keys:
                ident = tuple(r.get(k) for k in self.keys)
            else:
                ident = tuple(sorted(r.items()))
            if ident not in seen:
                seen.add(ident)
                out.append(r)
        return out


@dataclass
class SortStep:
    keys: list[tuple[str, bool]]  # (output_key, descending)

    def apply(self, rows: list[Row]) -> list[Row]:
        out = list(rows)
        # Stable multi-key sort: apply least-significant key first.
        for key, descending in reversed(self.keys):
            out.sort(key=lambda r, k=key: _SortKey(r.get(k)), reverse=descending)
        return out


@dataclass
class OffsetLimitStep:
    offset: int = 0
    limit: int | None = None

    def apply(self, rows: list[Row]) -> list[Row]:
        start = self.offset or 0
        if self.limit is None:
            return rows[start:]
        return rows[start : start + self.limit]


@dataclass
class PostProcessor:
    """An ordered pipeline of steps applied to server results."""

    steps: list[Any] = field(default_factory=list)

    def apply(self, rows: list[Row]) -> list[Row]:
        for step in self.steps:
            rows = step.apply(rows)
        return rows

    @property
    def is_empty(self) -> bool:
        return not self.steps


class _SortKey:
    """Wrapper giving total ordering across mixed/None values.

    Cosmos documents are heterogeneous, so a column may contain numbers,
    strings, and missing values together. We order: None first, then numbers,
    then everything else by string form — never raising ``TypeError``.
    """

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value

    def _rank(self) -> tuple[int, Any]:
        v = self.value
        if v is None:
            return (0, 0)
        if isinstance(v, bool):
            return (1, int(v))
        if isinstance(v, (int, float)):
            return (1, v)
        return (2, str(v))

    def __lt__(self, other: "_SortKey") -> bool:
        a, b = self._rank(), other._rank()
        if a[0] != b[0]:
            return a[0] < b[0]
        try:
            return a[1] < b[1]
        except TypeError:
            return str(a[1]) < str(b[1])
