"""Describe Cosmos DB containers as semantic context for the LLM.

Cosmos DB is schema-agnostic, so there is no catalog to introspect the way the
databao context engine does for relational databases. Instead we let callers
declare a lightweight schema (or infer one from sample documents) and render it
into the textual context the generator feeds to the model. The rendered context
can also be registered with a databao :class:`Domain` via
:meth:`CosmosContainerSchema.register_with_domain`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass
class CosmosField:
    """A single field in a container's documents."""

    name: str
    type: str = "string"
    description: str | None = None
    example: Any | None = None

    def render(self) -> str:
        parts = [f"{self.name} ({self.type})"]
        if self.description:
            parts.append(f"- {self.description}")
        if self.example is not None:
            parts.append(f"e.g. {self.example!r}")
        return " ".join(parts)


@dataclass
class CosmosContainerSchema:
    """Semantic description of one Cosmos DB container."""

    name: str
    alias: str = "c"
    partition_key: str | None = None
    description: str | None = None
    fields: list[CosmosField] = field(default_factory=list)
    sample_documents: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def infer(
        cls,
        name: str,
        sample_documents: Iterable[dict[str, Any]],
        *,
        alias: str = "c",
        partition_key: str | None = None,
        description: str | None = None,
        max_samples: int = 3,
    ) -> "CosmosContainerSchema":
        """Infer a flat field list from sample documents (top-level keys)."""
        samples = list(sample_documents)
        fields: dict[str, CosmosField] = {}
        for doc in samples:
            for key, value in doc.items():
                if key.startswith("_"):  # skip Cosmos system fields (_rid, _ts...)
                    continue
                if key not in fields:
                    fields[key] = CosmosField(
                        name=key, type=_py_to_cosmos_type(value), example=value
                    )
        return cls(
            name=name,
            alias=alias,
            partition_key=partition_key,
            description=description,
            fields=list(fields.values()),
            sample_documents=samples[:max_samples],
        )

    def render_context(self) -> str:
        """Render this schema into prompt-ready text."""
        lines = [f"Container: {self.name} (aliased as `{self.alias}` in queries)"]
        if self.description:
            lines.append(f"Description: {self.description}")
        if self.partition_key:
            lines.append(f"Partition key: {self.partition_key}")
        if self.fields:
            lines.append("Fields:")
            for f in self.fields:
                lines.append(f"  - {self.alias}.{f.render()}")
        if self.sample_documents:
            lines.append("Sample documents:")
            for doc in self.sample_documents:
                lines.append(f"  {doc}")
        return "\n".join(lines)

    def register_with_domain(self, domain: Any) -> None:
        """Register this schema as a description on a databao :class:`Domain`.

        databao's in-memory domain accepts free-form descriptions, letting the
        Cosmos context flow through the same plumbing relational sources use.
        """
        domain.add_description(self.render_context())


def _py_to_cosmos_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "number"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if value is None:
        return "null"
    return "string"
