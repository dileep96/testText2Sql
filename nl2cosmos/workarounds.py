"""The workaround engine: split a Cosmos query into server + client work.

Given a :class:`~nl2cosmos.sql_analyzer.ParsedQuery`, this produces an
:class:`ExecutionPlan` containing:

* ``server_query`` -- a query that the Cosmos engine / Python SDK can actually
  run, and
* ``post_processor`` -- the ordered client-side pipeline that reproduces the
  full semantics the engine could not (HAVING, GROUP BY + ORDER BY, paging on
  aggregates, TOP/BOTTOM, multi-key sort, DISTINCT reconciliation).

The guiding principle: when a clause cannot be pushed to the server, fetch the
*superset* of rows the server can produce and finish the job on the client so
results stay correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cosmos_dialect import LIMITATION_DESCRIPTIONS, Limitation
from .postprocess import (
    DistinctStep,
    HavingStep,
    OffsetLimitStep,
    PostProcessor,
    SortStep,
    parse_having,
)
from .sql_analyzer import ParsedQuery, analyze


@dataclass
class ExecutionPlan:
    """A server query plus the client-side steps needed to complete it."""

    original_query: str
    server_query: str
    post_processor: PostProcessor = field(default_factory=PostProcessor)
    limitations: list[Limitation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def needs_client_processing(self) -> bool:
        return not self.post_processor.is_empty

    def explain(self) -> str:
        lines = [
            "Execution plan",
            f"  original : {self.original_query}",
            f"  server   : {self.server_query}",
        ]
        if self.limitations:
            lines.append("  workarounds applied:")
            for lim in self.limitations:
                lines.append(f"    - {lim.value}: {LIMITATION_DESCRIPTIONS[lim]}")
        if self.post_processor.steps:
            names = [type(s).__name__ for s in self.post_processor.steps]
            lines.append(f"  client pipeline: {' -> '.join(names)}")
        return "\n".join(lines)


class WorkaroundEngine:
    """Turns a parsed Cosmos query into an :class:`ExecutionPlan`.

    Args:
        client_side_multi_sort: when True (default), ORDER BY on 2+ keys is done
            on the client to avoid failures from a missing composite index.
    """

    def __init__(self, *, client_side_multi_sort: bool = True) -> None:
        self.client_side_multi_sort = client_side_multi_sort

    def plan(self, query: str) -> ExecutionPlan:
        parsed = analyze(query)
        if not parsed.from_clause and not parsed.select_items and not parsed.select_star:
            # Could not parse it; run as-is and hope the server accepts it.
            return ExecutionPlan(original_query=query, server_query=query)
        if parsed.has_group_by or parsed.has_aggregate:
            return self._plan_aggregate(parsed)
        return self._plan_flat(parsed)

    # -- aggregate / GROUP BY path -------------------------------------------
    def _plan_aggregate(self, p: ParsedQuery) -> ExecutionPlan:
        limitations: list[Limitation] = []
        notes: list[str] = []
        steps: list = []

        # Server runs SELECT ... FROM ... [WHERE] [GROUP BY]; nothing else.
        server = self._render_aggregate_server_query(p)

        # HAVING -> client filter on aggregated rows.
        if p.having_clause:
            limitations.append(Limitation.HAVING)
            predicate = parse_having(p.having_clause, p.output_key_for)
            steps.append(HavingStep(predicate))

        # ORDER BY on a GROUP BY result -> client sort.
        if p.order_by:
            if p.has_group_by:
                limitations.append(Limitation.GROUP_BY_WITH_ORDER_BY)
            sort_keys = [(p.output_key_for(k.expr), k.descending) for k in p.order_by]
            steps.append(SortStep(sort_keys))

        # TOP / BOTTOM on aggregates -> client limit (after ordering).
        steps += self._aggregate_top_bottom_steps(p, limitations, notes)

        # Explicit OFFSET/LIMIT on a GROUP BY result -> client paging.
        if (p.offset is not None or p.limit is not None) and p.has_group_by:
            limitations.append(Limitation.GROUP_BY_WITH_PAGING)
            steps.append(OffsetLimitStep(offset=p.offset or 0, limit=p.limit))

        return ExecutionPlan(
            original_query=p.original,
            server_query=server,
            post_processor=PostProcessor(steps),
            limitations=limitations,
            notes=notes,
        )

    def _aggregate_top_bottom_steps(
        self, p: ParsedQuery, limitations: list[Limitation], notes: list[str]
    ) -> list:
        steps: list = []
        if p.top_n is not None:
            limitations.append(Limitation.TOP)
            steps.append(OffsetLimitStep(offset=0, limit=p.top_n))
        if p.bottom_n is not None:
            limitations.append(Limitation.BOTTOM)
            # "bottom n" = lowest n on the ranking key. If an ORDER BY was given
            # we already sorted by it (descending or ascending as written); for
            # BOTTOM we want the ascending tail, so sort ascending then take n.
            if p.order_by:
                rank_key = p.output_key_for(p.order_by[0].expr)
                steps.append(SortStep([(rank_key, False)]))
            steps.append(OffsetLimitStep(offset=0, limit=p.bottom_n))
            notes.append("BOTTOM emulated as ascending sort on the ranking key + LIMIT.")
        return steps

    def _render_aggregate_server_query(self, p: ParsedQuery) -> str:
        select_list = ", ".join(i.raw for i in p.select_items) if p.select_items else "*"
        parts = [f"SELECT {select_list}", f"FROM {p.from_clause}"]
        if p.where_clause:
            parts.append(f"WHERE {p.where_clause}")
        if p.group_by:
            parts.append(f"GROUP BY {', '.join(p.group_by)}")
        return " ".join(parts)

    # -- flat (no aggregate) path --------------------------------------------
    def _plan_flat(self, p: ParsedQuery) -> ExecutionPlan:
        limitations: list[Limitation] = []
        notes: list[str] = []
        steps: list = []

        select_list = "*" if p.select_star else ", ".join(i.raw for i in p.select_items)
        distinct_kw = "DISTINCT " if p.distinct else ""
        parts = [f"SELECT {distinct_kw}{select_list}", f"FROM {p.from_clause}"]
        if p.where_clause:
            parts.append(f"WHERE {p.where_clause}")

        # ORDER BY: single key can stay server-side; multi-key goes client-side
        # (composite-index safety). DISTINCT + ORDER BY is reconciled on client.
        order_on_server = False
        if p.order_by:
            multi = len(p.order_by) > 1
            if p.distinct:
                limitations.append(Limitation.DISTINCT_WITH_ORDER_BY)
            if multi and self.client_side_multi_sort:
                limitations.append(Limitation.MULTI_KEY_ORDER_BY)
            push_to_server = not p.distinct and not (multi and self.client_side_multi_sort)
            if push_to_server:
                order_sql = ", ".join(
                    f"{k.expr} {'DESC' if k.descending else 'ASC'}" for k in p.order_by
                )
                parts.append(f"ORDER BY {order_sql}")
                order_on_server = True
            else:
                sort_keys = [(p.output_key_for(k.expr), k.descending) for k in p.order_by]
                steps.append(SortStep(sort_keys))

        if p.distinct:
            keys = None if p.select_star else [i.output_key for i in p.select_items]
            steps.append(DistinctStep(keys))

        # TOP / BOTTOM -> OFFSET/LIMIT. When ordering or distinct is handled on
        # the client we must also page on the client to stay correct.
        steps += self._flat_top_bottom(p, parts, steps, order_on_server, limitations, notes)

        # Explicit OFFSET/LIMIT (only push to server if nothing forced us client-side).
        if p.top_n is None and p.bottom_n is None and (p.offset is not None or p.limit is not None):
            if steps and not order_on_server:
                steps.append(OffsetLimitStep(offset=p.offset or 0, limit=p.limit))
            else:
                if p.offset is not None:
                    parts.append(f"OFFSET {p.offset}")
                else:
                    parts.append("OFFSET 0")
                if p.limit is not None:
                    parts.append(f"LIMIT {p.limit}")

        return ExecutionPlan(
            original_query=p.original,
            server_query=" ".join(parts),
            post_processor=PostProcessor(steps),
            limitations=limitations,
            notes=notes,
        )

    def _flat_top_bottom(
        self, p: ParsedQuery, parts: list[str], steps: list,
        order_on_server: bool, limitations: list[Limitation], notes: list[str],
    ) -> list:
        new_steps: list = []
        if p.top_n is not None:
            limitations.append(Limitation.TOP)
            if steps:  # ordering/distinct already client-side -> page client-side
                new_steps.append(OffsetLimitStep(offset=0, limit=p.top_n))
            else:
                parts.append("OFFSET 0")
                parts.append(f"LIMIT {p.top_n}")
        if p.bottom_n is not None:
            limitations.append(Limitation.BOTTOM)
            notes.append("BOTTOM emulated as ascending sort on the ranking key + LIMIT.")
            if p.order_by:
                rank_key = p.output_key_for(p.order_by[0].expr)
                new_steps.append(SortStep([(rank_key, False)]))
            new_steps.append(OffsetLimitStep(offset=0, limit=p.bottom_n))
        return new_steps
