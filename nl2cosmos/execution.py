"""Execute an :class:`~nl2cosmos.workarounds.ExecutionPlan` against Cosmos DB.

The executor depends only on a small :class:`CosmosContainerProtocol` -- the
subset of ``azure.cosmos.ContainerProxy`` we actually use. This keeps the
``azure-cosmos`` import optional and lets tests drive the whole pipeline with an
in-memory fake (see :class:`InMemoryCosmosContainer`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, runtime_checkable

import pandas as pd

from .workarounds import ExecutionPlan, WorkaroundEngine

Row = dict[str, Any]


@runtime_checkable
class CosmosContainerProtocol(Protocol):
    """Minimal interface compatible with ``azure.cosmos.ContainerProxy``."""

    def query_items(
        self, query: str, *, enable_cross_partition_query: bool = ..., **kwargs: Any
    ) -> Iterable[Row]: ...


@dataclass
class QueryResult:
    """Outcome of running a plan: the rows, a DataFrame, and how we got there."""

    rows: list[Row]
    plan: ExecutionPlan
    server_row_count: int

    @property
    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    @property
    def used_workarounds(self) -> bool:
        return bool(self.plan.limitations)


class CosmosQueryExecutor:
    """Runs Cosmos queries, transparently applying client-side workarounds."""

    def __init__(
        self,
        container: CosmosContainerProtocol,
        *,
        engine: WorkaroundEngine | None = None,
        enable_cross_partition: bool = True,
        max_item_count: int | None = None,
    ) -> None:
        self.container = container
        self.engine = engine or WorkaroundEngine()
        self.enable_cross_partition = enable_cross_partition
        self.max_item_count = max_item_count

    def plan(self, query: str) -> ExecutionPlan:
        return self.engine.plan(query)

    def execute(self, query: str) -> QueryResult:
        """Plan ``query``, run the server portion, then post-process."""
        plan = self.engine.plan(query)
        server_rows = self._run_server_query(plan.server_query)
        rows = plan.post_processor.apply(server_rows)
        return QueryResult(rows=rows, plan=plan, server_row_count=len(server_rows))

    def execute_plan(self, plan: ExecutionPlan) -> QueryResult:
        server_rows = self._run_server_query(plan.server_query)
        rows = plan.post_processor.apply(server_rows)
        return QueryResult(rows=rows, plan=plan, server_row_count=len(server_rows))

    def _run_server_query(self, query: str) -> list[Row]:
        kwargs: dict[str, Any] = {"enable_cross_partition_query": self.enable_cross_partition}
        if self.max_item_count is not None:
            kwargs["max_item_count"] = self.max_item_count
        try:
            return list(self.container.query_items(query, **kwargs))
        except TypeError:
            # Some container implementations (incl. newer SDKs) don't accept the
            # cross-partition kwarg; retry without it.
            return list(self.container.query_items(query))


# --- in-memory fake used by tests and the offline demo -----------------------


@dataclass
class InMemoryCosmosContainer:
    """A tiny Cosmos-like container backed by a list of dicts.

    It supports exactly the *server-side* query shapes our workaround engine
    emits: ``SELECT [DISTINCT] <projection> FROM c [WHERE ...] [GROUP BY ...]
    [ORDER BY <single> ASC|DESC] [OFFSET n LIMIT m]`` plus the aggregates
    COUNT/SUM/AVG/MIN/MAX. It deliberately rejects the shapes Cosmos itself
    rejects (GROUP BY + ORDER BY, HAVING, TOP/BOTTOM) so tests prove the
    engine never sends them to the server.
    """

    documents: list[Row] = field(default_factory=list)
    strict: bool = True
    """When True, raise on query shapes a real Cosmos engine would reject."""

    def query_items(
        self, query: str, *, enable_cross_partition_query: bool = True, **kwargs: Any
    ) -> list[Row]:
        from . import _mini_engine  # local import to avoid a heavy module at import time

        return _mini_engine.run(query, self.documents, strict=self.strict)
