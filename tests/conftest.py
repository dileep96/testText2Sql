"""Shared fixtures: an in-memory Cosmos container and a scripted fake LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from nl2cosmos import CosmosContainerSchema, CosmosField, InMemoryCosmosContainer


@pytest.fixture
def orders() -> list[dict[str, Any]]:
    """A small 'orders' dataset spanning several partitions (countries)."""
    return [
        {"id": "1", "country": "US", "category": "books", "amount": 30, "status": "paid"},
        {"id": "2", "country": "US", "category": "toys", "amount": 50, "status": "paid"},
        {"id": "3", "country": "US", "category": "books", "amount": 20, "status": "refunded"},
        {"id": "4", "country": "DE", "category": "books", "amount": 70, "status": "paid"},
        {"id": "5", "country": "DE", "category": "toys", "amount": 10, "status": "paid"},
        {"id": "6", "country": "FR", "category": "toys", "amount": 90, "status": "paid"},
        {"id": "7", "country": "FR", "category": "books", "amount": 40, "status": "paid"},
        {"id": "8", "country": "JP", "category": "toys", "amount": 5, "status": "paid"},
    ]


@pytest.fixture
def container(orders) -> InMemoryCosmosContainer:
    return InMemoryCosmosContainer(documents=orders, strict=True)


@pytest.fixture
def schema() -> CosmosContainerSchema:
    return CosmosContainerSchema(
        name="orders",
        alias="c",
        partition_key="/country",
        description="Customer orders, one document per order.",
        fields=[
            CosmosField("id", "string"),
            CosmosField("country", "string", "ISO country code"),
            CosmosField("category", "string"),
            CosmosField("amount", "number", "order total in USD"),
            CosmosField("status", "string", "paid or refunded"),
        ],
    )


@dataclass
class FakeResponse:
    content: str


class FakeChatModel:
    """A scripted LangChain-style model: maps questions -> canned queries."""

    def __init__(self, scripts: dict[str, str], default: str = "SELECT * FROM c") -> None:
        self.scripts = scripts
        self.default = default
        self.calls: list[list[Any]] = []

    def invoke(self, messages: Any) -> FakeResponse:
        self.calls.append(messages)
        human = messages[-1].content if messages else ""
        for needle, query in self.scripts.items():
            if needle.lower() in str(human).lower():
                return FakeResponse(content=query)
        return FakeResponse(content=self.default)


@pytest.fixture
def fake_model() -> FakeChatModel:
    return FakeChatModel(
        scripts={
            "by country": (
                "SELECT c.country, COUNT(1) AS total FROM c "
                "GROUP BY c.country ORDER BY total DESC"
            ),
            "more than": (
                "SELECT c.country, COUNT(1) AS total FROM c "
                "GROUP BY c.country HAVING total > 2"
            ),
            "top 2": "SELECT TOP 2 c.id, c.amount FROM c ORDER BY c.amount DESC",
            "cheapest": "SELECT BOTTOM 2 c.id, c.amount FROM c ORDER BY c.amount",
        }
    )
