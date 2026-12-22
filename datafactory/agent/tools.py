"""Real tool/function calling for the agent.

Tools map 1:1 onto actual engine operations — the model never "pretends" to
browse: every capability it has is an implemented function that touches real
state (the plan, live progress counters, provider registry, budgets).
The deterministic planner works without any model; when an LLM is present
it refines the plan through these tools.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from ..discovery.base import available_providers
from .planner import Plan, ProviderPlan

log = logging.getLogger("datafactory.tools")

# OpenAI-style tool schema
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_providers",
            "description": "List available data source providers with their "
                           "capabilities (tags).",
            "parameters": {"type": "object", "properties": {},
                           "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_providers",
            "description": "Set the ordered list of providers to use for "
                           "this dataset job. Replaces the current list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "providers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Provider names in priority order",
                    },
                    "reason": {"type": "string"},
                },
                "required": ["providers"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_provider_option",
            "description": "Set an option for one provider (e.g. max_results, "
                           "seed_urls, query, max_pages).",
            "parameters": {
                "type": "object",
                "properties": {
                    "provider": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {},
                },
                "required": ["provider", "key", "value"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_export_formats",
            "description": "Set output formats for the dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formats": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["formats"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_progress",
            "description": "Read live job progress: phase, stage byte sizes, "
                           "record counts, collection counters.",
            "parameters": {"type": "object", "properties": {},
                           "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Confirm the plan is final and the job may start "
                           "execution. Call exactly once when done.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string",
                                "description": "One-line plan summary"},
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolExecutor:
    """Executes agent tool calls against the real engine objects."""

    def __init__(self, plan: Plan, state: Any = None,
                 progress_fn: Callable[[], dict] | None = None):
        self.plan = plan
        self.state = state            # JobState or None
        self.progress_fn = progress_fn
        self.finished = False
        self.audit_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------- dispatch
    async def execute(self, name: str, args: dict[str, Any]) -> str:
        handler = getattr(self, f"tool_{name}", None)
        if handler is None:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            result = handler(args or {})
        except Exception as exc:  # noqa: BLE001
            log.warning("tool %s failed: %s", name, exc)
            result = {"error": str(exc)}
        self.audit_log.append({"tool": name, "args": args,
                               "result": str(result)[:500]})
        return json.dumps(result, ensure_ascii=False)

    # -------------------------------------------------------------- tools
    def tool_list_providers(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"providers": available_providers()}

    def tool_set_providers(self, args: dict[str, Any]) -> dict[str, Any]:
        names = [str(n) for n in args.get("providers", [])]
        valid = {p["name"] for p in available_providers()}
        unknown = [n for n in names if n not in valid]
        known = [n for n in names if n in valid]
        if known:
            old = {p.name: p for p in self.plan.providers}
            self.plan.providers = [
                old.get(n) or ProviderPlan(name=n, rationale="llm-selected")
                for n in known
            ]
        return {"providers": [p.name for p in self.plan.providers],
                "unknown": unknown}

    def tool_set_provider_option(self, args: dict[str, Any]) -> dict[str, Any]:
        prov = str(args.get("provider", ""))
        key = str(args.get("key", ""))
        value = args.get("value")
        for p in self.plan.providers:
            if p.name == prov:
                p.options[key] = value
                return {"ok": True, "provider": prov, "key": key}
        # allow creating the provider entry
        if prov:
            self.plan.providers.append(
                ProviderPlan(name=prov, options={key: value},
                             rationale="llm-selected"))
            return {"ok": True, "provider": prov, "key": key,
                    "created": True}
        return {"error": "unknown provider"}

    def tool_set_export_formats(self, args: dict[str, Any]) -> dict[str, Any]:
        formats = [str(f).lower() for f in args.get("formats", [])]
        allowed = {"jsonl", "json", "csv", "txt", "parquet"}
        fmts = [f for f in formats if f in allowed]
        if fmts:
            self.plan.export_formats = fmts
        return {"formats": self.plan.export_formats,
                "rejected": [f for f in formats if f not in allowed]}

    def tool_get_progress(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.progress_fn:
            return self.progress_fn()
        if self.state is not None:
            return {"phase": self.state.get_phase(),
                    "counters": self.state.counters(),
                    "frontier": self.state.frontier_counts()}
        return {"error": "no progress source"}

    def tool_finish(self, args: dict[str, Any]) -> dict[str, Any]:
        self.finished = True
        return {"ok": True, "summary": args.get("summary", "")}

    # ----------------------------------------------------------- prompting
    def system_prompt(self) -> str:
        plan_json = json.dumps(self.plan.to_dict(), ensure_ascii=False,
                               indent=2)
        return (
            "You are the planning component of DATA FACTORY, an autonomous "
            "dataset creation agent. You refine a collection plan using the "
            "provided tools. You cannot access the web yourself — the "
            "engines do the crawling; you choose providers, options and "
            "export formats. Current draft plan:\n"
            f"{plan_json}\n"
            "Call tools to adjust the plan, then call finish exactly once "
            "with a one-line summary."
        )
