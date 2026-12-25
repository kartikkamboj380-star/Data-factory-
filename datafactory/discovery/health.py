"""Provider health diagnostics: why a provider produced what it produced.

The previous run reported ``docs`` and ``web`` returning zero and ``GitLab``
returning ``SearchFailed`` with no explanation.  "Zero" is not one failure
mode — it can mean disabled, unconfigured, unreachable, rate-limited, an API
error, or a genuine empty result set — and each needs a different fix.  This
module classifies the outcome from the evidence the pipeline already has and
emits an actionable hint, so a report can say *why* rather than *0*.

It never claims a provider was tested: statuses are derived from what actually
happened in the run, and anything undetermined stays ``undetermined``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

#: the canonical set of provider outcomes
DISABLED = "disabled"
MISCONFIGURED = "misconfigured"
UNSUPPORTED = "unsupported"
NETWORK_BLOCKED = "network_blocked"
RATE_LIMITED = "rate_limited"
AUTH_OR_FORBIDDEN = "auth_or_forbidden"
API_FAILURE = "api_failure"
NO_RESULTS = "no_results"
OK = "ok"
STOPPED = "stopped"
UNDetermined = "undetermined"
NOT_RUN = "not_run"

_BLOCKED_RE = re.compile(
    r"(Name or service not known|Temporary failure in name resolution|"
    r"\[Errno -[23]\]|getaddrige|nodename nor servname|"
    r"ConnectError|ConnectTimeout|ReadTimeout|timed? out|"
    r"Network is unreachable|Connection refused|SSL|certificate|"
    r"Max retries exceeded|Failed to establish)", re.IGNORECASE)
_RATE_RE = re.compile(r"\b(429|rate.?limit|too many requests|retry-after)\b",
                      re.IGNORECASE)
_FORBID_RE = re.compile(r"\b(401|403|407|unauthoriz|forbidden|permission|"
                        r"token|api key)\b", re.IGNORECASE)
_SERVER_RE = re.compile(r"\b(50[0-4]|internal server|"
                        r"bad gateway|service unavailable|gateway time)"
                        r"\b", re.IGNORECASE)


def classify_transport(error_text: str = "", status: int = 0) -> str:
    """Map transport-level evidence onto one failure class."""
    text = error_text or ""
    if status == 429 or _RATE_RE.search(text):
        return RATE_LIMITED
    if status in (401, 403, 407) or _FORBID_RE.search(text):
        return AUTH_OR_FORBIDDEN
    if status >= 500 or _SERVER_RE.search(text):
        return API_FAILURE
    if _BLOCKED_RE.search(text) or status in (0,):
        return NETWORK_BLOCKED
    return API_FAILURE if text else UNDetermined


HINTS: dict[str, str] = {
    DISABLED: "provider is not in the plan's provider list (config.providers "
              "or planner scope rules); add it to run it.",
    MISCONFIGURED: "the provider needs options it did not receive (e.g. seed "
                   "URLs, a query, or a token); the plan is wrong, not the web.",
    UNSUPPORTED: "the provider cannot serve this request shape (topic/language "
                 "outside its index); choose another provider.",
    NETWORK_BLOCKED: "host unreachable from this environment (DNS/egress "
                     "blocked). Enable internet, allow the host, or rely on "
                     "providers that are reachable — core collection must not "
                     "depend on it.",
    RATE_LIMITED: "the endpoint throttled us; lower --max-inflight/concurrency, "
                  "raise the per-domain delay, or authenticate for a higher "
                  "quota.",
    AUTH_OR_FORBIDDEN: "credentials missing/insufficient or the resource is "
                       "private; set the provider token or drop the source.",
    API_FAILURE: "the remote endpoint answered with an error; retry later or "
                 "reduce the query complexity.",
    NO_RESULTS: "the provider worked and legitimately found nothing for these "
                "queries; broaden the query plan or add sources.",
    OK: "provider produced records.",
    STOPPED: "provider was cut off by the byte/record budget or a user pause; "
             "not a failure.",
    UNDetermined: "not enough evidence collected to name the cause; enable "
                  "DEBUG logging or capture the provider exception text.",
    NOT_RUN: "provider never started (queued behind a stop or a crash).",
}


def classify_provider(name: str, *, enabled: bool = True,
                      result: str = "", produced: int | None = None,
                      error_text: str = "", options: dict[str, Any] | None
                      = None,
                      required_options: Iterable[str] = ()) -> dict[str, Any]:
    """One provider's honest outcome + hint.

    ``result`` is the pipeline's own label ("ok:12", "error:SearchFailed",
    "unknown", "stopped_by_budget", ...).
    """
    options = options or {}
    produced = (produced if produced is not None
                else _produced_from(result))
    base: dict[str, Any] = {"provider": name, "produced": produced,
                            "raw_result": result or None}
    if not enabled:
        return {**base, "status": DISABLED, "hint": HINTS[DISABLED]}
    if result.startswith("unknown"):
        return {**base, "status": UNSUPPORTED,
                "detail": result, "hint": HINTS[UNSUPPORTED]}
    if result.startswith("stopped"):
        return {**base, "status": STOPPED, "detail": result,
                "hint": HINTS[STOPPED]}
    if result.startswith("error:"):
        kind = result.split(":", 1)[1]
        status = classify_transport(error_text)
        return {**base, "status": status, "exception": kind,
                "detail": (error_text or "")[:300], "hint": HINTS[status]}
    if produced and produced > 0:
        return {**base, "status": OK, "hint": HINTS[OK]}
    # produced == 0 with a clean "ok" result: distinguish "was never
    # configurable" from "searched and found nothing"
    missing = [k for k in required_options if not options.get(k)]
    if missing:
        return {**base, "status": MISCONFIGURED,
                "detail": f"missing provider options: {', '.join(missing)}",
                "hint": HINTS[MISCONFIGURED]}
    return {**base, "status": NO_RESULTS, "hint": HINTS[NO_RESULTS]}


def _produced_from(result: str) -> int | None:
    m = re.match(r"ok:(\d+)$", result or "")
    return int(m.group(1)) if m else None


#: options a provider must have before it can do anything at all
REQUIRED_OPTIONS: dict[str, tuple[str, ...]] = {
    "docs": ("seed_urls",),
    "web": (),          # can self-seed from search
    "local": ("paths",),
}


def provider_health(plans: Iterable[Any], results: dict[str, str],
                    *, enabled_providers: Iterable[str] | None = None,
                    errors: dict[str, str] | None = None) -> dict[str, Any]:
    """Build the ``provider_health.json`` block for a run.

    ``plans`` are ProviderPlan-like objects (``name`` + ``options``);
    ``results`` maps provider name -> the pipeline's result label.
    """
    enabled = set(enabled_providers) if enabled_providers is not None else None
    errors = errors or {}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for plan in plans:
        name = getattr(plan, "name", None) or (plan.get("name")
                                               if isinstance(plan, dict)
                                               else "")
        if not name:
            continue
        seen.add(name)
        opts = (getattr(plan, "options", None)
                or (plan.get("options") if isinstance(plan, dict) else None)
                or {})
        is_enabled = enabled is None or name in enabled
        rows.append(classify_provider(
            name, enabled=is_enabled, result=results.get(name, ""),
            options=opts, required_options=REQUIRED_OPTIONS.get(name, ()),
            error_text=errors.get(name, "")))
    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    zero = [r["provider"] for r in rows
            if r["status"] in (NO_RESULTS, MISCONFIGURED, NETWORK_BLOCKED,
                               RATE_LIMITED, AUTH_OR_FORBIDDEN, API_FAILURE)]
    return {
        "providers": rows,
        "by_status": summary,
        "non_contributing": zero,
        "note": "statuses are derived from this run's own outcomes; "
                "no provider result is inferred or simulated.",
    }
