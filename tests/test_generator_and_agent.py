"""Tests for the LLM generator and the databao integration (with a fake model)."""

import pandas as pd

from nl2cosmos import (
    CosmosNL2SQL,
    CosmosSqlGenerator,
    Limitation,
    cloud_anthropic,
    cloud_openai,
    local_ollama,
    local_openai_compatible,
    resolve,
)


# --- LLM config: cloud + local ----------------------------------------------


def test_resolve_cloud_and_local_specs():
    assert resolve("openai:gpt-4o-mini").name == "gpt-4o-mini"
    assert "claude" in resolve("anthropic:claude-sonnet-4-6").name
    assert resolve("ollama:llama3.1").name == "ollama:llama3.1"
    lm = resolve("lmstudio:qwen2.5-coder")
    assert lm.api_base_url and lm.api_base_url.endswith("/v1")
    vllm = resolve("vllm:meta-llama/Llama-3.1-8B")
    assert "8000" in vllm.api_base_url


def test_constructors_set_expected_fields():
    assert cloud_openai("gpt-4o").name == "gpt-4o"
    assert "claude" in cloud_anthropic().name
    assert local_ollama("mistral").name == "ollama:mistral"
    assert local_openai_compatible("foo", base_url="http://h/v1").api_base_url == "http://h/v1"


# --- generator ---------------------------------------------------------------


def test_generator_uses_schema_in_system_prompt(schema, fake_model):
    gen = CosmosSqlGenerator(schema, model=fake_model)
    prompt = gen.system_prompt
    assert "orders" in prompt and "country" in prompt
    assert "Cosmos DB" in prompt


def test_generator_cleans_markdown_fences(schema):
    class FencedModel:
        def invoke(self, messages):
            class R:
                content = "```sql\nSELECT * FROM c\n```"
            return R()

    gen = CosmosSqlGenerator(schema, model=FencedModel())
    out = gen.generate("everything")
    assert out.query == "SELECT * FROM c"


def test_generator_strips_preamble(schema):
    class ChattyModel:
        def invoke(self, messages):
            class R:
                content = "Sure! Here is the query: SELECT c.id FROM c;"
            return R()

    gen = CosmosSqlGenerator(schema, model=ChattyModel())
    assert gen.generate("ids").query == "SELECT c.id FROM c"


def test_generator_handles_anthropic_block_content(schema):
    class BlockModel:
        def invoke(self, messages):
            class R:
                content = [{"type": "text", "text": "SELECT c.id FROM c"}]
            return R()

    gen = CosmosSqlGenerator(schema, model=BlockModel())
    assert gen.generate("ids").query == "SELECT c.id FROM c"


# --- full NL -> result facade ------------------------------------------------


def test_nl2sql_group_by_with_order(container, schema, fake_model):
    nl = CosmosNL2SQL(container, schema, model=fake_model)
    ask = nl.ask("count orders by country")
    assert Limitation.GROUP_BY_WITH_ORDER_BY in ask.result.plan.limitations
    assert ask.rows[0]["country"] == "US"  # highest count first
    assert isinstance(ask.dataframe, pd.DataFrame)
    assert "Generated Cosmos query" in ask.explain()


def test_nl2sql_having(container, schema, fake_model):
    nl = CosmosNL2SQL(container, schema, model=fake_model)
    ask = nl.ask("countries with more than 2 orders")
    assert Limitation.HAVING in ask.result.plan.limitations
    assert {r["country"] for r in ask.rows} == {"US"}


def test_nl2sql_top_n(container, schema, fake_model):
    nl = CosmosNL2SQL(container, schema, model=fake_model)
    ask = nl.ask("top 2 orders by amount")
    assert [r["amount"] for r in ask.rows] == [90, 70]


def test_nl2sql_bottom_n(container, schema, fake_model):
    nl = CosmosNL2SQL(container, schema, model=fake_model)
    ask = nl.ask("the 2 cheapest orders")
    assert [r["amount"] for r in ask.rows] == [5, 10]


def test_run_sql_direct(container, schema, fake_model):
    nl = CosmosNL2SQL(container, schema, model=fake_model)
    res = nl.run_sql("SELECT c.id FROM c WHERE c.country = 'JP'")
    assert [r["id"] for r in res.rows] == ["8"]


# --- databao executor adapter ------------------------------------------------


def test_cosmos_executor_returns_execution_result(container, schema, fake_model):
    import databao.agent as bao

    from nl2cosmos.agent import make_cosmos_executor_class

    nl = CosmosNL2SQL(container, schema, model=fake_model)
    executor_cls = make_cosmos_executor_class()
    executor = executor_cls(nl)
    assert isinstance(executor, bao.Executor)

    opa = bao.core.opa.Opa(query="count orders by country")
    result = executor.execute(
        [opa], cache=None, llm_config=None, agent_config=None, domain=None, rows_limit=100
    )
    assert isinstance(result, bao.ExecutionResult)
    assert "GROUP BY" in result.code.upper()
    assert result.df is not None and len(result.df) == 4
    assert "group_by_with_order_by" in result.meta["limitations"]


def test_schema_registers_with_databao_domain(schema):
    import databao.agent as bao

    domain = bao.domain()
    schema.register_with_domain(domain)  # should not raise
    assert domain is not None
