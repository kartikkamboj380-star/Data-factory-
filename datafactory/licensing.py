"""License normalization and classification (SPDX-first, conservative).

Collected sources report licenses in many shapes: SPDX ids, full license
texts, URLs, "Non-proprietary", etc.  For provenance and the strict license
policy we need a *normalized SPDX identifier* whenever one can be determined
with confidence:

* exact SPDX id match (validated against the bundled SPDX list)
* well-known license *text* detection (MIT/Apache/BSD/GPL families)
* everything else stays ``unknown`` — never guessed

Also classifies licenses into families (permissive / copyleft / non-commercial
/ unknown) for the license report.
"""

from __future__ import annotations

import re
from typing import Any

# Common SPDX ids (subset: the ones observed in real package registries).
# A full SPDX list ships with `license-expression`; we keep a compact local
# list to stay dependency-light, plus `NOASSERTION`/`NONE` semantics.
KNOWN_SPDX = {
    "MIT", "MIT-0", "Apache-1.0", "Apache-1.1", "Apache-2.0", "BSD-1-Clause",
    "BSD-2-Clause", "BSD-2-Clause-Patent", "BSD-3-Clause", "BSD-3-Clause-Clear",
    "BSD-4-Clause", "ISC", "0BSD", "Zlib", "PNG", "Python-2.0",
    "Unlicense", "CC0-1.0", "CC-BY-1.0", "CC-BY-2.0", "CC-BY-3.0",
    "CC-BY-4.0", "CC-BY-SA-1.0", "CC-BY-SA-2.0", "CC-BY-SA-3.0",
    "CC-BY-SA-4.0", "CC-BY-NC-2.0", "CC-BY-NC-3.0", "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0", "CC-BY-ND-4.0",
    "GPL-1.0-only", "GPL-1.0-or-later", "GPL-2.0-only",
    "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
    "LGPL-2.0-only", "LGPL-2.1-only", "LGPL-2.1-or-later",
    "LGPL-3.0-only", "LGPL-3.0-or-later", "AGPL-1.0-only",
    "AGPL-3.0-only", "AGPL-3.0-or-later",
    "MPL-1.0", "MPL-1.1", "MPL-2.0", "EPL-1.0", "EPL-2.0",
    "CDDL-1.0", "CDDL-1.1", "OpenSSL", "PSF-2.0", "Python-2.0.1",
    "Artistic-2.0", "WTFPL", "CECILL-2.0", "EUPL-1.1", "EUPL-1.2",
    "BlueOak-1.0.0", "PostgreSQL", "Ruby", "PHP-3.0", "X11", "Xnet",
    "FTL", "libpng-2.0", "curl", "BSD-Source-Code", "bzip2-1.0.6",
    "OLDAP-2.8", "Unicode-DFS-2016", "Unicode-3.0", "UPL-1.0", "MIT-CMU",
    "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0",
}

# SPDX text fingerprints: distinctive phrases -> SPDX id
_TEXT_FINGERPRINTS: list[tuple[str, re.Pattern[str]]] = [
    ("MIT", re.compile(r"Permission is hereby granted, free of charge, to any "
                       r"person obtaining a copy of this software and "
                       r"associated documentation files", re.I)),
    ("Apache-2.0", re.compile(r"Apache License\s*Version 2\.0", re.I)),
    ("BSD-3-Clause", re.compile(r"Redistribution and use in source and binary "
                                r"forms, with or without modification", re.I)),
    ("ISC", re.compile(r"ISC License|Permission to use, copy, modify, and/or "
                       r"distribute this software for any purpose", re.I)),
    ("GPL-3.0-only", re.compile(r"GNU GENERAL PUBLIC LICENSE\s*Version 3", re.I)),
    ("GPL-2.0-only", re.compile(r"GNU GENERAL PUBLIC LICENSE\s*Version 2", re.I)),
    ("LGPL-3.0-only", re.compile(r"GNU LESSER GENERAL PUBLIC LICENSE\s*Version 3",
                                 re.I)),
    ("MPL-2.0", re.compile(r"Mozilla Public License Version 2\.0", re.I)),
    ("Unlicense", re.compile(r"This is free and unencumbered software released "
                             r"into the public domain", re.I)),
    ("CC-BY-4.0", re.compile(r"Creative Commons Attribution 4\.0", re.I)),
    ("WTFPL", re.compile(r"DO WHAT THE FUCK YOU WANT TO PUBLIC LICENSE", re.I)),
]

_COPYLEFT = {"GPL", "LGPL", "AGPL", "MPL", "CDDL", "EPL", "EUPL", "CECILL"}
_NON_COMMERCIAL = ("CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND")


def normalize_license(raw: str) -> str:
    """Return a normalized SPDX identifier or ``''`` (unknown).

    Handles: exact SPDX ids, "MIT License" style names, comma/AND/OR
    expressions with known parts, and full license texts.  Unknown input
    yields '' (never a guess); callers store 'unknown'.
    """
    s = (raw or "").strip()
    if not s:
        return ""
    if s.upper() in ("UNKNOWN", "NOASSERTION", "NONE"):
        return ""
    # exact SPDX match
    if s in KNOWN_SPDX:
        return s
    compact = re.sub(r"\s+", " ", s)
    # compound expressions first ("MIT OR Apache-2.0", "MIT, Apache-2.0")
    parts = re.split(r"\s*(?:,|\bAND\b|\bOR\b)\s*", compact, flags=re.I)
    if len(parts) > 1:
        known_parts = []
        for part in parts[:5]:
            if part.strip() and part.strip() != compact:
                norm = normalize_license(part)
                if norm and norm not in known_parts:
                    known_parts.append(norm)
        if known_parts:
            return " AND ".join(known_parts)
    # "MIT License", "The Apache License", "BSD 3-Clause", "Apache 2.0"...
    m = re.match(
        r"^(the\s+)?(mit|isc|apache|bsd|gpl|lgpl|agpl|mpl|epl|cddl|gnu|"
        r"unlicense)\b[^0-9]*([0-9][0-9.]*)?", compact, re.I)
    if m:
        head = m.group(2).upper()
        ver = (m.group(3) or "").rstrip(".")
        if ver and not ver.endswith(".0") and "." not in ver:
            ver += ".0"

        def _ver_family(prefix: str, default: str) -> str:
            if not ver:
                return default
            cand = f"{prefix}-{ver}-only"
            if cand in KNOWN_SPDX:
                return cand
            cand2 = f"{prefix}-{ver}"
            return cand2 if cand2 in KNOWN_SPDX else default

        candidates = {
            "MIT": "MIT", "ISC": "ISC", "UNLICENSE": "Unlicense",
            "APACHE": "Apache-2.0" if (not ver or ver.startswith("2"))
            else "Apache-1.1",
            "BSD": "BSD-3-Clause" if (not ver or ver.startswith("3"))
            else "BSD-2-Clause",
            "GPL": _ver_family("GPL", "GPL-3.0-only"),
            "LGPL": _ver_family("LGPL", "LGPL-3.0-only"),
            "AGPL": _ver_family("AGPL", "AGPL-3.0-only"),
            "MPL": "MPL-2.0" if not ver else _ver_family("MPL", "MPL-2.0"),
            "EPL": "EPL-2.0" if not ver else _ver_family("EPL", "EPL-2.0"),
            "CDDL": "CDDL-1.0" if not ver else _ver_family("CDDL", "CDDL-1.0"),
            "GNU": _ver_family("GPL", "GPL-3.0-only"),
        }
        if head in candidates:
            cand = candidates[head]
            if cand in KNOWN_SPDX:
                return cand
    # full license text
    for spdx, pattern in _TEXT_FINGERPRINTS:
        if pattern.search(s):
            return spdx
    return ""


def license_family(spdx: str) -> str:
    """Coarse family: permissive | copyleft | non-commercial | unknown."""
    s = (spdx or "").strip()
    if not s or s == "unknown":
        return "unknown"
    if any(s.startswith(nc) for nc in _NON_COMMERCIAL):
        return "non-commercial"
    if s.startswith("CC0") or s == "Unlicense":
        return "public-domain"
    base = re.split(r"[-.]", s)[0].upper()
    if base in _COPYLEFT:
        return "copyleft"
    if s in KNOWN_SPDX:
        return "permissive"
    return "unknown"


def license_report(records: Any) -> dict[str, Any]:
    """Aggregate license stats over records (iterable of Record or dicts)."""
    counts: dict[str, int] = {}
    families: dict[str, int] = {}
    for rec in records:
        lic = getattr(rec, "license", None)
        if lic is None and isinstance(rec, dict):
            lic = rec.get("license", "")
        norm = normalize_license(lic or "")
        key = norm or "unknown"
        counts[key] = counts.get(key, 0) + 1
        fam = license_family(key)
        families[fam] = families.get(fam, 0) + 1
    return {"normalized": counts, "families": families}
