"""Model configuration supporting both cloud and local LLMs.

We reuse databao-agent's :class:`LLMConfig` (which already knows how to talk to
OpenAI, Anthropic, Ollama and any OpenAI-compatible endpoint) and add small,
explicit constructors so callers don't have to remember the exact knobs for
each provider.

Cloud providers
    * OpenAI    -> ``OPENAI_API_KEY``
    * Anthropic -> ``ANTHROPIC_API_KEY``

Local providers (no API key, everything stays on your machine)
    * Ollama          -> ``OLLAMA_HOST`` (defaults to http://localhost:11434)
    * LM Studio /
      vLLM / llama.cpp -> OpenAI-compatible server via ``api_base_url``
"""

from __future__ import annotations

from typing import Any

from databao.agent import LLMConfig

# Sensible defaults for OpenAI-compatible local servers.
LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
VLLM_BASE_URL = "http://localhost:8000/v1"


def cloud_openai(model: str = "gpt-4o-mini", *, temperature: float = 0.0, **kw: Any) -> LLMConfig:
    """Cloud OpenAI model. Requires ``OPENAI_API_KEY``."""
    return LLMConfig(name=model, temperature=temperature, **kw)


def cloud_anthropic(
    model: str = "claude-sonnet-4-6", *, temperature: float = 0.0, **kw: Any
) -> LLMConfig:
    """Cloud Anthropic model. Requires ``ANTHROPIC_API_KEY``."""
    return LLMConfig(name=model, temperature=temperature, **kw)


def local_ollama(model: str = "llama3.1", *, temperature: float = 0.0, **kw: Any) -> LLMConfig:
    """Local model served by Ollama. Set ``OLLAMA_HOST`` to override the host.

    databao routes any ``ollama:<model>`` name to a local Ollama server, so no
    API key is needed and no data leaves the machine.
    """
    name = model if model.startswith("ollama:") else f"ollama:{model}"
    return LLMConfig(name=name, temperature=temperature, **kw)


def local_openai_compatible(
    model: str,
    *,
    base_url: str = LM_STUDIO_BASE_URL,
    temperature: float = 0.0,
    **kw: Any,
) -> LLMConfig:
    """Local model exposed through an OpenAI-compatible server.

    Works with LM Studio, vLLM, llama.cpp's server, text-generation-webui, etc.
    Point ``base_url`` at the server's ``/v1`` endpoint.
    """
    return LLMConfig(name=model, temperature=temperature, api_base_url=base_url, **kw)


def resolve(spec: str | LLMConfig, **kw: Any) -> LLMConfig:
    """Resolve a convenient string spec (or pass-through config) to an ``LLMConfig``.

    Accepted specs::

        "openai:gpt-4o-mini"      -> cloud OpenAI
        "anthropic:claude-..."    -> cloud Anthropic
        "ollama:llama3.1"         -> local Ollama
        "lmstudio:<model>"        -> local LM Studio (OpenAI-compatible)
        "vllm:<model>"            -> local vLLM (OpenAI-compatible)
        "gpt-4o-mini"             -> treated as a cloud OpenAI model
    """
    if isinstance(spec, LLMConfig):
        return spec
    provider, _, model = spec.partition(":")
    provider = provider.lower()
    if provider == "openai":
        return cloud_openai(model or "gpt-4o-mini", **kw)
    if provider == "anthropic":
        return cloud_anthropic(model or "claude-sonnet-4-6", **kw)
    if provider == "ollama":
        return local_ollama(model or "llama3.1", **kw)
    if provider == "lmstudio":
        return local_openai_compatible(model, base_url=LM_STUDIO_BASE_URL, **kw)
    if provider == "vllm":
        return local_openai_compatible(model, base_url=VLLM_BASE_URL, **kw)
    # No recognised provider prefix: assume a bare cloud OpenAI model name.
    return cloud_openai(spec, **kw)
