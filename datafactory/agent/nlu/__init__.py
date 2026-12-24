"""AI-powered NLU package (mission: AI-first understanding).

Exports the AI planner, the strict JSON contract and the provider
adapters.  The deterministic planner (``datafactory.agent.planner``)
remains the *recorded fallback*; nothing here renames or replaces it.
"""

from __future__ import annotations

from .planner import (
                      SYSTEM_PROMPT,
                      USER_TEMPLATE,
                      AIPlanner,
                      NLUOutcome,
                      apply_nlu_to_plan,
)
from .providers import (
                      AnthropicProvider,
                      NLUConfig,
                      NLUProvider,
                      OllamaProvider,
                      OpenAICompatProvider,
                      ProviderError,
                      ProviderResult,
                      ProviderTransientError,
                      build_nlu_provider,
                      probe_provider,
)
from .schema import (
                      NLU_JSON_SCHEMA,
                      NLU_SCHEMA_VERSION,
                      NLUSchemaError,
                      extract_json,
                      record_types_for,
                      validate_nlu_json,
)

__all__ = [
                      "NLU_JSON_SCHEMA",
                      "NLU_SCHEMA_VERSION",
                      "SYSTEM_PROMPT",
                      "USER_TEMPLATE",
                      "AIPlanner",
                      "AnthropicProvider",
                      "NLUConfig",
                      "NLUOutcome",
                      "NLUProvider",
                      "NLUSchemaError",
                      "OllamaProvider",
                      "OpenAICompatProvider",
                      "ProviderError",
                      "ProviderResult",
                      "ProviderTransientError",
                      "apply_nlu_to_plan",
                      "build_nlu_provider",
                      "extract_json",
                      "probe_provider",
                      "record_types_for",
                      "validate_nlu_json",
]
