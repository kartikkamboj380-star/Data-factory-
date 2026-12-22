"""Source discovery: pluggable providers.

The provider system is deliberately extensible: add a new module, decorate a
class with ``@register_provider("name")`` and it becomes available to the
planner/CLI.  No fixed website list exists anywhere in the codebase.
"""

from __future__ import annotations

import abc
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from ..util import keyword_pattern

log = logging.getLogger("datafactory.discovery")


@dataclass
class RawItem:
    """A raw payload produced by a provider, ready for the raw stage.

    Either ``body`` is already populated (inline payloads from APIs) or the
    item is a fetch task for the crawler (body empty => fetched later).
    """
    url: str
    provider: str
    body: bytes = b""
    content_type: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    inline: bool = True
    depth: int = 0


class SearchFailed(RuntimeError):
    """A provider's search request failed before returning anything, so the
    provider is reported as failed rather than as having no data."""


@dataclass
class DiscoveryContext:
    """Everything a provider needs to run (injected, no globals)."""
    fetcher: Any                     # AsyncFetcher
    config: Any                      # Config
    topic: str = ""
    dataset_type: str = "general"
    budget_bytes: int = 0            # collection byte budget for this run
    stop_event: Any = None           # asyncio.Event set when the job stops
    provider_options: dict[str, Any] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    state: Any = None                 # optional JobState (durable resume)
    cache: Any = None                 # optional ContentAddressedCache

    @property
    def options(self) -> dict[str, Any]:
        return self.provider_options

    def should_stop(self) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        if self.budget_bytes and self.counters.get("raw_bytes", 0) >= self.budget_bytes:
            return True
        return False


class SourceProvider(abc.ABC):
    """Base class for all data sources."""

    name: str = "base"
    description: str = ""
    # Rough capability tags used by the planner: "api", "crawl", "search",
    # "datasets", "archive", "docs"
    tags: set[str] = set()
    requires_network: bool = True

    @abc.abstractmethod
    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        """Yield raw items relevant to ``ctx.topic``. Must be restartable:
        progress is checkpointed by the orchestrator, not the provider."""

    def plan(self, ctx: DiscoveryContext) -> dict[str, Any]:
        """Optional: return a human/LLM-readable description of what this
        provider will do for the given topic (used by the agent planner)."""
        return {"provider": self.name, "strategy": self.description,
                "topic": ctx.topic}


# --------------------------------------------------------------------- registry
_REGISTRY: dict[str, type[SourceProvider]] = {}


def register_provider(
        name: str) -> Callable[[type[SourceProvider]],
                               type[SourceProvider]]:
    def deco(cls: type[SourceProvider]) -> type[SourceProvider]:
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def get_provider(name: str) -> SourceProvider:
    if name not in _REGISTRY:
        raise KeyError(f"unknown provider {name!r}; "
                       f"available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_providers() -> list[dict[str, str]]:
    return [{"name": n, "description": c.description,
             "tags": ",".join(sorted(c.tags))}
            for n, c in sorted(_REGISTRY.items())]


def load_all_providers() -> None:
    """Import built-in provider modules so they self-register."""
    from .providers import (  # noqa: F401  (import for side effect)
        archive_provider,
        docs_crawl_provider,
        ecosystems_provider,
        github_provider,
        gitlab_provider,
        huggingface_provider,
        local_provider,
        npm_provider,
        pypi_provider,
        reference_provider,
        web_provider,
    )


# ------------------------------------------------------------- topic utilities
_STOPWORDS = set(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "you", "your", "create", "make", "build", "new", "best", "top", "about", "into", "over", "under", "dataset", "data", "set", "please", "i", "want", "need", "containing", "contains", "including", "include", "includes", "beginner", "advanced", "intermediate", "knowledge", "source", "sources", "similar", "various", "different", "many", "much", "more", "most", "such", "same", "via", "per"])

_LANGUAGE_KEYWORDS: dict[str, list[str]] = {
    "python": ["python", "py", "django", "flask", "numpy", "pandas"],
    "c#": ["csharp", "c#", "dotnet", ".net", "asp.net", "blazor"],
    "csharp": ["csharp", "c#", "dotnet", ".net"],
    "javascript": ["javascript", "js", "node", "npm", "react", "typescript"],
    "typescript": ["typescript", "ts", "node"],
    "java": ["java", "spring", "jvm", "kotlin"],
    "c++": ["c++", "cpp", "cmake", "stl"],
    "cpp": ["c++", "cpp"],
    "go": ["golang", "go"],
    "rust": ["rust", "cargo"],
    "sql": ["sql", "database", "postgres", "mysql"],
    "php": ["php", "laravel"],
    "ruby": ["ruby", "rails"],
    "swift": ["swift", "ios"],
    "kotlin": ["kotlin", "android"],
}


def topic_keywords(topic: str, dataset_type: str = "general") -> list[str]:
    """Turn a free-text topic into query keywords (heuristic, no LLM needed)."""
    words = re.findall(r"[a-z0-9+#.]+", topic.lower())
    keywords = [w for w in words if w not in _STOPWORDS and len(w) > 1]
    # language expansion
    joined = " ".join(keywords)
    for lang, aliases in _LANGUAGE_KEYWORDS.items():
        if lang in joined or any(a in words for a in aliases):
            keywords.extend(aliases[:4])
    # de-dup, preserve order
    seen: set[str] = set()
    out: list[str] = []
    for k in keywords:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out[:12] or [topic.strip()[:60] or "programming"]


def topic_terms(topic: str) -> list[str]:
    """The topic's own words, without stopwords or language aliases."""
    words = (w.strip(".") if w != ".net" else w
             for w in re.findall(r"[a-z0-9+#.]+", topic.lower()))
    return list(dict.fromkeys(
        w for w in words if len(w) > 1 and w not in _STOPWORDS))


def query_from_keywords(keywords: list[str], max_terms: int = 4) -> str:
    return " ".join(keywords[:max_terms])


def relevance_score(text: str, keywords: list[str]) -> float:
    """Cheap keyword-overlap relevance in [0, 1]."""
    if not text or not keywords:
        return 0.0
    hay = text.lower()
    hits = sum(1 for k in keywords if keyword_pattern(k).search(hay))
    return min(1.0, hits / max(1, min(len(keywords), 5)))
