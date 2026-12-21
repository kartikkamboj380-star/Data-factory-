"""Credential / PII redaction before training export (spec §10).

Detects accidental secrets in collected text and replaces them with a
visible ``[REDACTED:...]`` marker — never a silent edit: every hit is
counted and recorded on the record (``checks["redactions"]``) for the
audit trail.  Patterns cover common key formats (AWS, GitHub, Slack,
OpenAI-style, Hugging Face, Stripe, Google, JWTs, private-key blocks,
generic ``api_key=...`` assignments) plus email addresses (personal data
— off by default can be toggled via ``quality.redact_emails``).

Nothing here executes or transmits anything; it is a pure text filter.
"""

from __future__ import annotations

import re
from typing import Iterable

# (name, compiled pattern, replacement)
_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("private_key",
     re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
                r"-----END [A-Z ]*PRIVATE KEY-----"),
     "[REDACTED:private_key]"),
    ("aws_access_key",
     re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
     "[REDACTED:aws_key]"),
    ("github_token",
     re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"
                r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
     "[REDACTED:github_token]"),
    ("huggingface_token",
     re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
     "[REDACTED:hf_token]"),
    ("slack_token",
     re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
     "[REDACTED:slack_token]"),
    ("stripe_key",
     re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
     "[REDACTED:stripe_key]"),
    ("google_api_key",
     re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
     "[REDACTED:google_key]"),
    ("jwt",
     re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
                r"\.[A-Za-z0-9_-]{10,}\b"),
     "[REDACTED:jwt]"),
    ("bearer_token",
     re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{20,}"),
     "[REDACTED:bearer_token]"),
    ("secret_assignment",
     re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)"
                r"\s*[:=]\s*[\"']?[A-Za-z0-9+/_\-\.]{12,}[\"']?"),
     r"\1=[REDACTED]"),
    ("email",
     re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     "[REDACTED:email]"),
]

_NO_EMAIL = {"redacted:email"}


def redact(text: str, *, redact_emails: bool = True,
           rules: Iterable[str] | None = None) -> tuple[str, list[str]]:
    """Replace credentials/PII with visible markers.

    Returns ``(new_text, hits)`` where hits are rule names.  Pure and
    deterministic; unchanged text is returned as-is.
    """
    if not text:
        return text, []
    wanted = set(rules) if rules is not None else None
    hits: list[str] = []
    out = text
    for name, pattern, repl in _RULES:
        if name == "email" and not redact_emails:
            continue
        if wanted is not None and name not in wanted:
            continue
        new, n = pattern.subn(repl, out)
        if n:
            out = new
            hits.extend([name] * n)
    return out, hits


def contains_credential(text: str) -> bool:
    """Fast detection of credential-like content (email excluded)."""
    if not text:
        return False
    return any(p.search(text) for name, p, _ in _RULES if name != "email")
