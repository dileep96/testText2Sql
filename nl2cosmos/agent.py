"""Agentic glue tying the generator, workaround engine and executor together.

Two entry points:

* :class:`CosmosNL2SQL` -- a direct, framework-light facade: ask a question, get
  back the generated Cosmos query, the execution plan and a DataFrame.
* :func:`build_cosmos_agent` -- wires the same pipeline into a full
  ``databao-agent`` :class:`Agent` via a custom :class:`CosmosExecutor`, so
  Cosmos DB becomes a first-class databao data source even though the framework
  doesn't support it natively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TextIO

from .execution import CosmosContainerProtocol, CosmosQueryExecutor, QueryResult
from .generator import CosmosSqlGenerator, GenerationResult
from .llm import resolve
from .schema import CosmosContainerSchema
from .workarounds import WorkaroundEngine


@dataclass
class AskResult:
    """Everything produced by answering one natural-language question."""

    question: str
    generation: GenerationResult
    result: QueryResult

    @property
    def query(self) -> str:
        return self.generation.query

    @property
    def dataframe(self):  # -> pandas.DataFrame
        return self.result.dataframe

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self.result.rows

    def explain(self) -> str:
        return (
            f"Q: {self.question}\n"
            f"Generated Cosmos query:\n  {self.query}\n\n"
            f"{self.result.plan.explain()}\n"
            f"Rows: {len(self.rows)} (server returned {self.result.server_row_count})"
        )


class CosmosNL2SQL:
    """Natural language -> Cosmos query -> results, with workarounds applied."""

    def __init__(
        self,
        container: CosmosContainerProtocol,
        schemas: CosmosContainerSchema | list[CosmosContainerSchema],
        *,
        llm: str | Any = "openai:gpt-4o-mini",
        model: Any | None = None,
        engine: WorkaroundEngine | None = None,
        generator: CosmosSqlGenerator | None = None,
        enable_cross_partition: bool = True,
    ) -> None:
        self.executor = CosmosQueryExecutor(
            container, engine=engine, enable_cross_partition=enable_cross_partition
        )
        self.generator = generator or CosmosSqlGenerator(schemas, llm=llm, model=model)

    def generate(self, question: str) -> GenerationResult:
        """Generate a Cosmos query for ``question`` without executing it."""
        return self.generator.generate(question)

    def run_sql(self, query: str) -> QueryResult:
        """Execute a raw Cosmos query (planning + workarounds + execution)."""
        return self.executor.execute(query)

    def ask(self, question: str) -> AskResult:
        """Generate a query for ``question`` and execute it end to end."""
        generation = self.generator.generate(question)
        result = self.executor.execute(generation.query)
        return AskResult(question=question, generation=generation, result=result)


# --- databao-agent integration ----------------------------------------------


def _import_databao():
    import databao.agent as bao

    return bao


class CosmosExecutor:
    """A databao :class:`Executor` backed by :class:`CosmosNL2SQL`.

    Subclasses databao's ``Executor`` at runtime so the package imports cleanly
    even if databao is absent; the abstract contract (``execute``,
    ``register_tools``, ``drop_last_opa_group``) is fully implemented.
    """

    def __init__(self, nl2sql: CosmosNL2SQL) -> None:
        self.nl2sql = nl2sql
        self._tools: list[Any] = []

    # databao Executor contract -------------------------------------------
    def register_tools(self, tools: list[Any]) -> None:
        self._tools.extend(tools)

    def drop_last_opa_group(self, cache: Any, n: int = 1) -> None:
        # We are stateless across turns; nothing to roll back.
        return None

    def execute(
        self,
        opas: list[Any],
        cache: Any,
        llm_config: Any,
        agent_config: Any,
        domain: Any,
        *,
        rows_limit: int = 100,
        stream: bool = True,
        writer: TextIO | None = None,
    ):
        bao = _import_databao()
        question = opas[-1].query if opas else ""
        ask = self.nl2sql.ask(question)

        df = ask.dataframe
        if rows_limit and len(df) > rows_limit:
            df = df.head(rows_limit)

        text = (
            f"Answered using a Cosmos DB query.\n{ask.result.plan.explain()}\n"
            f"Returned {len(ask.rows)} rows."
        )
        meta = {
            "cosmos_query": ask.query,
            "server_query": ask.result.plan.server_query,
            "limitations": [lim.value for lim in ask.result.plan.limitations],
            "notes": ask.result.plan.notes,
        }
        return bao.ExecutionResult(text=text, meta=meta, code=ask.result.plan.server_query, df=df)


def make_cosmos_executor_class():
    """Return a ``CosmosExecutor`` subclass that inherits databao's ``Executor``.

    Done lazily so that importing ``nl2cosmos`` never hard-requires databao at
    class-definition time. The returned class is a proper ``Executor`` and is
    accepted by ``bao.agent(..., data_executor=...)``.
    """
    bao = _import_databao()

    class _DatabaoCosmosExecutor(CosmosExecutor, bao.Executor):  # type: ignore[misc]
        pass

    return _DatabaoCosmosExecutor


def build_cosmos_agent(
    container: CosmosContainerProtocol,
    schemas: CosmosContainerSchema | list[CosmosContainerSchema],
    *,
    llm: str | Any = "openai:gpt-4o-mini",
    name: str = "cosmos",
    enable_cross_partition: bool = True,
):
    """Build a databao :class:`Agent` that answers questions over Cosmos DB.

    Registers the container schema(s) as databao domain context and installs a
    :class:`CosmosExecutor` so the agent generates and runs Cosmos queries
    (with all workarounds) instead of SQLAlchemy SQL.
    """
    bao = _import_databao()
    schema_list = [schemas] if isinstance(schemas, CosmosContainerSchema) else list(schemas)

    domain = bao.domain()
    for schema in schema_list:
        schema.register_with_domain(domain)

    llm_config = resolve(llm)
    nl2sql = CosmosNL2SQL(
        container, schema_list, llm=llm_config, enable_cross_partition=enable_cross_partition
    )
    executor_cls = make_cosmos_executor_class()
    executor = executor_cls(nl2sql)

    return bao.agent(domain, name=name, llm_config=llm_config, data_executor=executor)
