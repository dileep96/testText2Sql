"""Offline, runnable demo of nl2cosmos.

Runs entirely against an in-memory Cosmos-like container (no Azure account, no
API key required) using a scripted model, so you can see the workaround engine
in action. To use a real LLM, swap ``model=ScriptedModel(...)`` for
``llm="openai:gpt-4o-mini"`` (cloud) or ``llm="ollama:llama3.1"`` (local).

    python examples/demo.py
"""

from __future__ import annotations

from nl2cosmos import (
    CosmosContainerSchema,
    CosmosField,
    CosmosNL2SQL,
    InMemoryCosmosContainer,
    describe_limitations,
)

ORDERS = [
    {"id": "1", "country": "US", "category": "books", "amount": 30, "status": "paid"},
    {"id": "2", "country": "US", "category": "toys", "amount": 50, "status": "paid"},
    {"id": "3", "country": "US", "category": "books", "amount": 20, "status": "refunded"},
    {"id": "4", "country": "DE", "category": "books", "amount": 70, "status": "paid"},
    {"id": "5", "country": "DE", "category": "toys", "amount": 10, "status": "paid"},
    {"id": "6", "country": "FR", "category": "toys", "amount": 90, "status": "paid"},
    {"id": "7", "country": "FR", "category": "books", "amount": 40, "status": "paid"},
    {"id": "8", "country": "JP", "category": "toys", "amount": 5, "status": "paid"},
]


class ScriptedModel:
    """Stand-in for an LLM so the demo runs without network access."""

    SCRIPT = {
        "by country": "SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country ORDER BY total DESC",
        "revenue per country over": "SELECT c.country, SUM(c.amount) AS revenue FROM c GROUP BY c.country HAVING revenue > 60 ORDER BY revenue DESC",
        "top 3": "SELECT TOP 3 c.id, c.amount FROM c ORDER BY c.amount DESC",
        "cheapest 2": "SELECT BOTTOM 2 c.id, c.amount FROM c ORDER BY c.amount",
        "distinct countries": "SELECT DISTINCT c.country FROM c ORDER BY c.country",
    }

    def invoke(self, messages):
        q = str(messages[-1].content).lower()
        for needle, sql in self.SCRIPT.items():
            if needle in q:
                return type("R", (), {"content": sql})
        return type("R", (), {"content": "SELECT * FROM c"})


def main() -> None:
    print(describe_limitations())
    print("\n" + "=" * 70 + "\n")

    schema = CosmosContainerSchema(
        name="orders",
        partition_key="/country",
        description="Customer orders, one document per order.",
        fields=[
            CosmosField("country", "string", "ISO country code"),
            CosmosField("category", "string"),
            CosmosField("amount", "number", "order total in USD"),
            CosmosField("status", "string"),
        ],
    )
    container = InMemoryCosmosContainer(documents=ORDERS, strict=True)
    nl = CosmosNL2SQL(container, schema, model=ScriptedModel())

    questions = [
        "How many orders by country?",
        "Which countries have revenue per country over 60?",
        "Show the top 3 orders by amount",
        "What are the cheapest 2 orders?",
        "List the distinct countries",
    ]
    for q in questions:
        ask = nl.ask(q)
        print(ask.explain())
        print("Result:")
        print(ask.dataframe.to_string(index=False))
        print("\n" + "-" * 70 + "\n")


if __name__ == "__main__":
    main()
