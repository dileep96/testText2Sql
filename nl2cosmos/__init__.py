"""nl2cosmos -- natural-language to Azure Cosmos DB NoSQL, built on databao.

An agentic NL->query system that targets Azure Cosmos DB for NoSQL, which the
``databao-agent`` / ``databao-context-engine`` packages do not support out of
the box. It adds:

* a Cosmos dialect knowledge base (``cosmos_dialect``),
* an LLM generator that works with cloud *and* local models (``generator``/``llm``),
* a workaround engine that emulates clauses Cosmos / its Python SDK can't run
  server-side -- GROUP BY+ORDER BY, HAVING, TOP/BOTTOM N, paging on aggregates,
  multi-key ORDER BY, DISTINCT+ORDER BY (``workarounds``/``postprocess``),
* an executor that wraps the ``azure-cosmos`` SDK (``execution``), and
* a databao ``Executor`` adapter so Cosmos becomes a first-class databao source
  (``agent``).
"""

from .agent import (
    AskResult,
    CosmosExecutor,
    CosmosNL2SQL,
    build_cosmos_agent,
    make_cosmos_executor_class,
)
from .cosmos_dialect import COSMOS_DIALECT_GUIDE, Limitation, describe_limitations
from .execution import (
    CosmosContainerProtocol,
    CosmosQueryExecutor,
    InMemoryCosmosContainer,
    QueryResult,
)
from .generator import CosmosSqlGenerator, GenerationResult
from .llm import (
    cloud_anthropic,
    cloud_openai,
    local_ollama,
    local_openai_compatible,
    resolve,
)
from .schema import CosmosContainerSchema, CosmosField
from .sql_analyzer import ParsedQuery, analyze
from .workarounds import ExecutionPlan, WorkaroundEngine

__version__ = "0.1.0"

__all__ = [
    "AskResult",
    "CosmosExecutor",
    "CosmosNL2SQL",
    "build_cosmos_agent",
    "make_cosmos_executor_class",
    "COSMOS_DIALECT_GUIDE",
    "Limitation",
    "describe_limitations",
    "CosmosContainerProtocol",
    "CosmosQueryExecutor",
    "InMemoryCosmosContainer",
    "QueryResult",
    "CosmosSqlGenerator",
    "GenerationResult",
    "cloud_anthropic",
    "cloud_openai",
    "local_ollama",
    "local_openai_compatible",
    "resolve",
    "CosmosContainerSchema",
    "CosmosField",
    "ParsedQuery",
    "analyze",
    "ExecutionPlan",
    "WorkaroundEngine",
    "connect_container",
]


def connect_container(
    url: str,
    key: str,
    database: str,
    container: str,
):
    """Convenience: open a real Cosmos container via the ``azure-cosmos`` SDK.

    Returns a ``ContainerProxy`` satisfying :class:`CosmosContainerProtocol`.
    Requires the optional ``azure-cosmos`` dependency.
    """
    from azure.cosmos import CosmosClient

    client = CosmosClient(url, credential=key)
    return client.get_database_client(database).get_container_client(container)
