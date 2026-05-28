"""Generate Cosmos NoSQL queries from natural language using an LLM.

The generator is provider-agnostic: it accepts either a databao
:class:`LLMConfig` (cloud or local) or any object exposing a LangChain-style
``invoke(messages) -> message`` interface. The latter makes it trivial to unit
test with a fake model and to plug in fully local models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .cosmos_dialect import COSMOS_DIALECT_GUIDE
from .llm import resolve
from .schema import CosmosContainerSchema


class ChatModel(Protocol):
    def invoke(self, messages: Any) -> Any: ...


@dataclass
class GenerationResult:
    """A generated query plus the prompt context used to produce it."""

    question: str
    query: str
    system_prompt: str
    raw_response: str


_SYSTEM_TEMPLATE = """\
You translate natural-language questions into a single Azure Cosmos DB for NoSQL query.

{dialect_guide}

SCHEMA CONTEXT
{schema_context}

Rules:
- Use only the containers and fields described above.
- Produce exactly one query that answers the question.
- Prefer aggregates + GROUP BY for "per/by/each" questions.
- Output ONLY the query text.
"""


class CosmosSqlGenerator:
    """Produces Cosmos NoSQL from natural language for one or more containers."""

    def __init__(
        self,
        schemas: CosmosContainerSchema | list[CosmosContainerSchema],
        *,
        llm: str | Any = "openai:gpt-4o-mini",
        model: ChatModel | None = None,
    ) -> None:
        self.schemas = [schemas] if isinstance(schemas, CosmosContainerSchema) else list(schemas)
        self._model = model
        self._llm_spec = llm
        self._llm_config = None if model is not None else resolve(llm)

    @property
    def system_prompt(self) -> str:
        schema_context = "\n\n".join(s.render_context() for s in self.schemas)
        return _SYSTEM_TEMPLATE.format(
            dialect_guide=COSMOS_DIALECT_GUIDE, schema_context=schema_context
        )

    def _get_model(self) -> ChatModel:
        if self._model is None:
            self._model = self._llm_config.new_chat_model()
        return self._model

    def generate(self, question: str) -> GenerationResult:
        from langchain_core.messages import HumanMessage, SystemMessage

        system = self.system_prompt
        messages = [SystemMessage(content=system), HumanMessage(content=question)]
        response = self._get_model().invoke(messages)
        raw = _content_to_text(response)
        query = _clean_query(raw)
        return GenerationResult(
            question=question, query=query, system_prompt=system, raw_response=raw
        )


def _content_to_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # some providers return content blocks
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def _clean_query(raw: str) -> str:
    """Strip markdown fences / stray prose around the generated query."""
    text = raw.strip()
    fence = re.search(r"```(?:sql|json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    # Keep from the first SELECT onward if the model added a preamble.
    m = re.search(r"\bSELECT\b", text, re.IGNORECASE)
    if m:
        text = text[m.start():]
    return text.strip().rstrip(";").strip()
