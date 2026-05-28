# nl2cosmos — Natural Language → Azure Cosmos DB (NoSQL), built on Databao

An **agentic natural-language-to-query system** that targets **Azure Cosmos DB
for NoSQL**. It is built on top of JetBrains'
[`databao-agent`](https://github.com/JetBrains/databao-agent) and
[`databao-context-engine`](https://github.com/JetBrains/databao-context-engine),
which provide a great NL→SQL agent and semantic context layer **but do not
support Cosmos DB** (they target PostgreSQL, MySQL, SQLite, DuckDB, BigQuery,
Snowflake — anything SQLAlchemy-ish).

Cosmos DB's NoSQL dialect *looks* like SQL but its engine and Python SDK
**cannot run several common analytical clauses** (e.g. `GROUP BY` together with
`ORDER BY`, `HAVING`, top/bottom-N, paging over aggregates). `nl2cosmos` closes
that gap with a **workaround engine** that splits every query into the part the
server can run and a deterministic client-side pipeline that reproduces the
rest — so the results are exactly what the user asked for.

Works with **both cloud and local LLMs** (OpenAI, Anthropic, Ollama, LM Studio,
vLLM, llama.cpp).

---

## Why this is needed: Cosmos DB limitations & our workarounds

These limitations were verified against the official docs and the Azure SDK for
Python (May 2026). See sources at the bottom.

| # | Cosmos DB / Python SDK limitation | Workaround in `nl2cosmos` |
|---|-----------------------------------|---------------------------|
| 1 | **`GROUP BY` cannot be combined with `ORDER BY`** | Run `GROUP BY` server-side, **sort the aggregated rows on the client**. |
| 2 | **No `HAVING` clause** in the grammar | Run the aggregation server-side, **evaluate the `HAVING` predicate on the client** (supports `AND`/`OR` of comparisons, by alias or aggregate text). |
| 3 | **`TOP n`** is legacy / fragile | Rewrite to the supported **`OFFSET 0 LIMIT n`**, or apply the limit client-side when it sits on a `GROUP BY`. |
| 4 | **No `BOTTOM` keyword** | Emulate **bottom-N** as *ascending sort on the ranking key + `LIMIT n`*. |
| 5 | **`OFFSET/LIMIT` can't page a `GROUP BY` result** server-side | **Page on the client** after aggregation. |
| 6 | **Multi-property `ORDER BY` needs a composite index** (runtime failure if missing) | **Multi-key sort on the client** by default (configurable: push to server if you have the composite index). |
| 7 | **`DISTINCT` may only be ordered by the projected fields** | **Reconcile `DISTINCT` + `ORDER BY` on the client**. |
| 8 | **Cross-partition queries** need an explicit opt-in / behave differently | Executor sets `enable_cross_partition_query=True` and gracefully falls back for SDK versions that drop the kwarg. |

The guiding principle: **when a clause can't be pushed to the server, fetch the
superset the server *can* produce and finish the job on the client** — results
stay correct, the user never sees a Cosmos error.

---

## Architecture

```
            natural language question
                      │
        ┌─────────────▼──────────────┐
        │  CosmosSqlGenerator (LLM)   │  cloud or local model + schema context
        └─────────────┬──────────────┘
                      │  Cosmos NoSQL query (may use HAVING/TOP/BOTTOM/…)
        ┌─────────────▼──────────────┐
        │   WorkaroundEngine          │  analyze → split into:
        │   ├─ server_query           │    a query Cosmos CAN run
        │   └─ PostProcessor pipeline │    client steps (having/sort/page/…)
        └─────────────┬──────────────┘
                      │
        ┌─────────────▼──────────────┐
        │   CosmosQueryExecutor       │  azure-cosmos SDK (or in-memory fake)
        └─────────────┬──────────────┘
                      │
                  pandas DataFrame
```

| Module | Responsibility |
|--------|----------------|
| `cosmos_dialect.py` | Knowledge base of Cosmos limitations + the prompt guide for the LLM. |
| `schema.py` | Describe containers (`CosmosContainerSchema`) and render semantic context. |
| `llm.py` | Cloud **and** local model configs on top of databao's `LLMConfig`. |
| `generator.py` | NL → Cosmos query via the LLM (test-injectable model). |
| `sql_analyzer.py` | Dependency-free analyzer for Cosmos `SELECT` queries. |
| `workarounds.py` | Split a query into a server query + client `PostProcessor`. |
| `postprocess.py` | Client-side steps: `HAVING`, sort, distinct, paging. |
| `execution.py` | Execute against Cosmos (`CosmosContainerProtocol`) + in-memory fake. |
| `_mini_engine.py` | In-memory Cosmos engine for offline tests/demo (rejects unsupported shapes, like the real engine). |
| `agent.py` | `CosmosNL2SQL` facade + `CosmosExecutor` databao adapter + `build_cosmos_agent`. |

---

## Install

```bash
pip install -r requirements.txt          # databao-agent, databao-context-engine, azure-cosmos, …
# or, as a package:
pip install -e ".[cosmos]"
```

## Quickstart (offline, no Azure / no API key)

```bash
python examples/demo.py
```

This runs the full pipeline against an in-memory Cosmos-like container with a
scripted model, printing the generated query, the execution plan (which
workarounds fired), and the results.

## Quickstart (real Cosmos DB + an LLM)

```python
from nl2cosmos import CosmosContainerSchema, CosmosField, CosmosNL2SQL, connect_container

container = connect_container(
    url="https://<acct>.documents.azure.com:443/",
    key="<primary-key>",
    database="store",
    container="orders",
)

schema = CosmosContainerSchema(
    name="orders",
    partition_key="/country",
    fields=[
        CosmosField("country", "string", "ISO country code"),
        CosmosField("amount", "number", "order total in USD"),
        CosmosField("status", "string"),
    ],
)

# Cloud LLM:
nl = CosmosNL2SQL(container, schema, llm="openai:gpt-4o-mini")
# …or a fully local LLM (nothing leaves your machine):
# nl = CosmosNL2SQL(container, schema, llm="ollama:llama3.1")

ask = nl.ask("revenue per country with more than 60, highest first")
print(ask.query)            # the generated Cosmos query
print(ask.explain())        # plan + which workarounds were applied
print(ask.dataframe)        # results as a pandas DataFrame
```

### Cloud vs local models

| Spec | Provider | Notes |
|------|----------|-------|
| `"openai:gpt-4o-mini"` | OpenAI (cloud) | needs `OPENAI_API_KEY` |
| `"anthropic:claude-sonnet-4-6"` | Anthropic (cloud) | needs `ANTHROPIC_API_KEY` |
| `"ollama:llama3.1"` | Ollama (local) | set `OLLAMA_HOST` to override |
| `"lmstudio:<model>"` | LM Studio (local) | OpenAI-compatible at `:1234/v1` |
| `"vllm:<model>"` | vLLM (local) | OpenAI-compatible at `:8000/v1` |

There are also explicit constructors: `cloud_openai()`, `cloud_anthropic()`,
`local_ollama()`, `local_openai_compatible(...)`.

## Using it as a first-class databao data source

`build_cosmos_agent` registers the container schema as databao **domain
context** and installs a custom `Executor`, so Cosmos becomes usable through the
normal databao agent surface:

```python
from nl2cosmos import build_cosmos_agent

agent = build_cosmos_agent(container, schema, llm="anthropic:claude-sonnet-4-6")
thread = agent.thread()
print(thread.ask("how many orders per country?").df())
```

Under the hood `CosmosExecutor` subclasses databao's `Executor`
(`register_tools` / `drop_last_opa_group` / `execute`) and returns a databao
`ExecutionResult` carrying the DataFrame, the server query, and the list of
workarounds applied.

## Running raw Cosmos queries (skip the LLM)

```python
res = nl.run_sql("SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country ORDER BY total DESC")
print(res.plan.explain())   # shows ORDER BY was moved client-side
print(res.dataframe)
```

---

## Tests

66 tests cover the analyzer, the workaround planner, the client-side
post-processors, end-to-end execution against the in-memory engine (which
**rejects** the same shapes a real Cosmos engine rejects), the LLM generator
(with a fake model), and the databao executor adapter.

```bash
pip install pytest
PYTHONPATH=. pytest -q
```

---

## Sources

- GROUP BY — https://learn.microsoft.com/azure/cosmos-db/nosql/query/group-by
- OFFSET LIMIT — https://learn.microsoft.com/azure/cosmos-db/nosql/query/offset-limit
- ORDER BY — https://learn.microsoft.com/azure/cosmos-db/nosql/query/order-by
- Subqueries — https://learn.microsoft.com/azure/cosmos-db/nosql/query/subquery
- SDK GROUP BY/aggregates issue — https://github.com/Azure/azure-sdk-for-python/issues/25868
- databao-agent — https://github.com/JetBrains/databao-agent
- databao-context-engine — https://github.com/JetBrains/databao-context-engine
