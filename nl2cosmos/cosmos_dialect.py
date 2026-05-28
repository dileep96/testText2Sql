"""Knowledge base of the Azure Cosmos DB for NoSQL query dialect.

This module centralises everything we know about the Cosmos DB NoSQL query
language and the limitations of the ``azure-cosmos`` Python SDK. The facts
encoded here are consumed in two places:

* :mod:`nl2cosmos.generator` injects :data:`COSMOS_DIALECT_GUIDE` into the LLM
  system prompt so the model produces queries that respect the dialect.
* :mod:`nl2cosmos.workarounds` uses :class:`Limitation` flags to decide which
  parts of a query must be emulated on the client because the engine / SDK
  cannot run them server-side.

References (verified May 2026):
  * GROUP BY ........ https://learn.microsoft.com/azure/cosmos-db/nosql/query/group-by
  * OFFSET LIMIT .... https://learn.microsoft.com/azure/cosmos-db/nosql/query/offset-limit
  * ORDER BY ........ https://learn.microsoft.com/azure/cosmos-db/nosql/query/order-by
  * Subqueries ...... https://learn.microsoft.com/azure/cosmos-db/nosql/query/subquery
  * SDK GROUP BY .... https://github.com/Azure/azure-sdk-for-python/issues/25868
"""

from __future__ import annotations

from enum import Enum


class Limitation(str, Enum):
    """A named Cosmos DB / SDK limitation that requires a client-side workaround."""

    GROUP_BY_WITH_ORDER_BY = "group_by_with_order_by"
    """``GROUP BY`` cannot be combined with ``ORDER BY`` in the same query."""

    HAVING = "having"
    """The ``HAVING`` clause does not exist in the Cosmos NoSQL grammar."""

    TOP = "top"
    """``TOP n`` is legacy; ``OFFSET 0 LIMIT n`` is the supported form."""

    BOTTOM = "bottom"
    """There is no ``BOTTOM`` keyword; it must be emulated with ORDER BY + LIMIT."""

    GROUP_BY_WITH_PAGING = "group_by_with_paging"
    """``OFFSET LIMIT`` cannot be applied to a ``GROUP BY`` result server-side."""

    MULTI_KEY_ORDER_BY = "multi_key_order_by"
    """ORDER BY on 2+ properties needs a composite index that may not exist."""

    DISTINCT_WITH_ORDER_BY = "distinct_with_order_by"
    """``DISTINCT`` may only be ordered by the distinct projection."""


# Human-readable explanation for every limitation, surfaced in plan metadata.
LIMITATION_DESCRIPTIONS: dict[Limitation, str] = {
    Limitation.GROUP_BY_WITH_ORDER_BY: (
        "Cosmos DB rejects ORDER BY together with GROUP BY. The aggregation is "
        "executed server-side and the ordering is applied on the client."
    ),
    Limitation.HAVING: (
        "Cosmos DB has no HAVING clause. The aggregation runs server-side and the "
        "HAVING predicate is evaluated on the aggregated rows on the client."
    ),
    Limitation.TOP: (
        "TOP n is rewritten to the supported 'OFFSET 0 LIMIT n' form (or applied "
        "client-side when it sits on top of a GROUP BY)."
    ),
    Limitation.BOTTOM: (
        "Cosmos DB has no BOTTOM keyword. 'BOTTOM n' is emulated by ordering "
        "ascending on the ranking key and limiting to n rows."
    ),
    Limitation.GROUP_BY_WITH_PAGING: (
        "OFFSET/LIMIT cannot be pushed onto a GROUP BY result, so paging is "
        "applied on the client after aggregation."
    ),
    Limitation.MULTI_KEY_ORDER_BY: (
        "ORDER BY on multiple properties requires a composite index. To avoid "
        "runtime failures the multi-key sort is performed on the client."
    ),
    Limitation.DISTINCT_WITH_ORDER_BY: (
        "DISTINCT can only be ordered by the projected fields. The DISTINCT/ORDER "
        "BY combination is reconciled on the client."
    ),
}


# Guide embedded into the LLM prompt. It teaches the model to emit *valid*
# Cosmos NoSQL, but also explicitly allows the non-standard TOP/BOTTOM keywords
# because our workaround engine knows how to translate them deterministically.
COSMOS_DIALECT_GUIDE = """\
You are writing queries for Azure Cosmos DB for NoSQL (the Cosmos SQL dialect).
It looks like SQL but differs in important ways:

GENERAL
- Every query reads from a single container. Always alias the container, e.g.
  `SELECT ... FROM c` where `c` is the container.
- Reference fields through the alias and the document path, e.g. `c.country`,
  `c.address.city`. There are no real tables or JOINs across containers.
- String literals use single quotes. Identifiers are case-sensitive.

CLAUSE ORDER (must appear in this order when present)
  SELECT -> FROM -> WHERE -> GROUP BY -> ORDER BY -> OFFSET ... LIMIT ...

SUPPORTED
- Filtering: WHERE with =, !=, <, <=, >, >=, AND, OR, NOT, IN, BETWEEN.
- Aggregates: COUNT, SUM, AVG, MIN, MAX. Always alias them, e.g.
  `SELECT c.country, COUNT(1) AS total FROM c GROUP BY c.country`.
- GROUP BY: the SELECT list may only contain the grouped fields plus aggregates.
- ORDER BY a single property; paging with `OFFSET n LIMIT m`.
- DISTINCT projections: `SELECT DISTINCT c.country FROM c`.

NOT SUPPORTED NATIVELY (emit them anyway using the conventions below; a
post-processor will translate them deterministically):
- HAVING: write it normally, e.g. `... GROUP BY c.country HAVING total > 10`.
  Reference aggregates by their SELECT alias inside HAVING.
- GROUP BY together with ORDER BY: write both; ordering is reconciled later.
- "top N": write `SELECT TOP N ...`.
- "bottom N" (the N smallest by a metric): write `SELECT BOTTOM N ... ORDER BY <metric>`.
  BOTTOM means the lowest-ranked rows on the ORDER BY key.

Return ONLY the query text, no commentary, no markdown fences.
"""


def describe_limitations() -> str:
    """Return a formatted list of all known limitations (handy for docs/CLI)."""
    lines = ["Azure Cosmos DB NoSQL limitations handled by nl2cosmos:"]
    for lim in Limitation:
        lines.append(f"  - {lim.value}: {LIMITATION_DESCRIPTIONS[lim]}")
    return "\n".join(lines)
