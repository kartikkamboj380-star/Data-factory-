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
    "BSL-1.0",
}

# SPDX text fingerprints: distinctive phrases -> SPDX id
_TEXT_FINGERPRINTS: list[tuple[str, re.Pattern[str]]] = [
    ("MIT", re.compile(r"Permission is hereby granted, free of charge, to any "
                       r"person obtaining a copy of this software and "
                       r"associated documentation files", re.IGNORECASE)),
    ("Apache-2.0", re.compile(r"Apache License\s*Version 2\.0", re.IGNORECASE)),
    ("BSD-3-Clause", re.compile(r"Redistribution and use in source and binary "
                                r"forms, with or without modification", re.IGNORECASE)),
    ("ISC", re.compile(r"ISC License|Permission to use, copy, modify, and/or "
                       r"distribute this software for any purpose", re.IGNORECASE)),
    ("GPL-3.0-only", re.compile(r"GNU GENERAL PUBLIC LICENSE\s*Version 3", re.IGNORECASE)),
    ("GPL-2.0-only", re.compile(r"GNU GENERAL PUBLIC LICENSE\s*Version 2", re.IGNORECASE)),
    ("LGPL-3.0-only", re.compile(r"GNU LESSER GENERAL PUBLIC LICENSE\s*Version 3",
                                 re.IGNORECASE)),
    ("MPL-2.0", re.compile(r"Mozilla Public License Version 2\.0", re.IGNORECASE)),
    ("Unlicense", re.compile(r"This is free and unencumbered software released "
                             r"into the public domain", re.IGNORECASE)),
    ("CC-BY-4.0", re.compile(r"Creative Commons Attribution 4\.0", re.IGNORECASE)),
    ("WTFPL", re.compile(r"DO WHAT THE FUCK YOU WANT TO PUBLIC LICENSE", re.IGNORECASE)),
]

_COPYLEFT = {"GPL", "LGPL", "AGPL", "MPL", "CDDL", "EPL", "EUPL", "CECILL"}
_NON_COMMERCIAL = ("CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND")


_SPDX_BY_LOWER = {spdx.lower(): spdx for spdx in KNOWN_SPDX}

# names as they appear in registry metadata and trove classifiers, after
# _simplify() (lower case, "the"/"license"/"version" and punctuation removed)
_ALIASES = {
    "mit": "MIT", "expat": "MIT", "mit/x11": "MIT", "x11/mit": "MIT",
    "apache": "Apache-2.0", "apache 2": "Apache-2.0",
    "apache 2 0": "Apache-2.0", "apache2": "Apache-2.0",
    "apache2 0": "Apache-2.0", "asl 2 0": "Apache-2.0",
    "apache 1 1": "Apache-1.1",
    "bsd": "BSD-3-Clause", "new bsd": "BSD-3-Clause",
    "modified bsd": "BSD-3-Clause", "revised bsd": "BSD-3-Clause",
    "3 clause bsd": "BSD-3-Clause", "bsd 3": "BSD-3-Clause",
    "bsd 3 clause": "BSD-3-Clause", "bsd new": "BSD-3-Clause",
    "simplified bsd": "BSD-2-Clause", "freebsd": "BSD-2-Clause",
    "2 clause bsd": "BSD-2-Clause", "bsd 2": "BSD-2-Clause",
    "bsd 2 clause": "BSD-2-Clause", "zero clause bsd": "0BSD",
    "isc": "ISC", "iscl": "ISC", "zlib": "Zlib", "zlib/libpng": "Zlib",
    "mpl": "MPL-2.0", "mpl 2": "MPL-2.0", "mpl 2 0": "MPL-2.0",
    "mozilla public 2 0": "MPL-2.0", "mozilla public 2": "MPL-2.0",
    "mozilla public 2 0 mpl 2 0": "MPL-2.0",
    "mpl 1 1": "MPL-1.1", "epl 2 0": "EPL-2.0", "epl 1 0": "EPL-1.0",
    "eclipse public 2 0": "EPL-2.0",
    "psf": "PSF-2.0", "psf 2": "PSF-2.0", "psfl": "PSF-2.0",
    "python software foundation": "PSF-2.0",
    "unlicense": "Unlicense", "cc0": "CC0-1.0", "cc0 1 0": "CC0-1.0",
    "cc0 1 0 universal": "CC0-1.0",
    "cc0 1 0 universal public domain dedication": "CC0-1.0",
    "artistic 2 0": "Artistic-2.0", "boost 1 0": "BSL-1.0",
    "bsl 1 0": "BSL-1.0", "wtfpl": "WTFPL",
}

# GNU family: "GPLv3+", "GNU Lesser General Public License v2.1 (LGPLv2.1)"
_GNU_RE = re.compile(
    r"^(?:gnu\s+)?(?P<kind>affero|lesser|library)?\s*"
    r"(?:general\s+public(?:\s+license)?|(?P<abbr>[al]?gpl))\s*"
    r"(?:-|,)?\s*(?:version\s*|v\.?\s*)?(?P<ver>[123](?:\.\d)?)?"
    r"(?P<later>\s*\+|\s*-?\s*or[- ]later|\s+or\s+later(?:\s+version)?)?"
    r"(?P<only>\s*-?\s*only)?"
    r"(?:\s*\([al]?gpl[- ]?v?[123.]*\+?\))?$", re.IGNORECASE)
_MAX_NAME_CHARS = 100        # longer values are license texts or notices


def _simplify(name: str) -> str:
    s = name.lower()
    s = re.sub(r"\([^)]*\)", " ", s) if s.count("(") == 1 else s
    s = re.sub(r"\b(the|licen[cs]ed?|version|software(?!\s+foundation))\b",
               " ", s)
    s = re.sub(r"(?<![a-z])v(?=\d)", " ", s)
    s = re.sub(r"[-_.,()]+", " ", s)
    return " ".join(s.split())


def _normalize_name(name: str) -> str:
    """One license name -> SPDX id, '' when not recognised."""
    name = name.strip().strip("\"'")
    if not name:
        return ""
    exact = _SPDX_BY_LOWER.get(name.lower())
    if exact:
        return exact
    m = _GNU_RE.match(re.sub(r"\s+", " ", re.sub(r"^the\s+", "", name,
                                                  flags=re.IGNORECASE)))
    if m:
        abbr = (m["abbr"] or "").lower()
        kind = (m["kind"] or "").lower()
        family = ("AGPL" if abbr == "agpl" or kind == "affero" else
                  "LGPL" if abbr == "lgpl" or kind in ("lesser", "library")
                  else "GPL")
        if not m["ver"]:
            return ""               # "GPL" alone does not say which one
        ver = m["ver"] if "." in m["ver"] else m["ver"] + ".0"
        suffix = "or-later" if m["later"] else "only"
        cand = f"{family}-{ver}-{suffix}"
        return cand if cand in KNOWN_SPDX else ""
    simple = _simplify(name)
    if simple in _ALIASES:
        return _ALIASES[simple]
    return _SPDX_BY_LOWER.get(simple.replace(" ", "-"), "")


def normalize_license(raw: str) -> str:
    """Return a normalized SPDX identifier/expression or ``''`` (unknown).

    Handles SPDX ids and expressions (``OR`` / ``AND`` are kept: a choice is
    not a conjunction), the names used by registries and trove classifiers,
    comma-separated lists (read conservatively as ``AND``) and full license
    texts.  Anything else — including "UNKNOWN", proprietary notices and
    expressions with an unrecognised part — yields '' (never a guess).
    """
    s = (raw or "").strip()
    # "License :: OSI Approved :: MIT License" -> "MIT License"
    if s.startswith("License ::"):
        s = s.split("::")[-1].strip()
    if not s or s.upper() in ("UNKNOWN", "NOASSERTION", "NONE"):
        return ""
    if len(s) <= _MAX_NAME_CHARS and "\n" not in s:
        single = _normalize_name(s)
        if single:
            return single
        expr = s[1:-1] if s.startswith("(") and s.endswith(")") else s
        for splitter, joiner in ((r"\s+OR\s+", " OR "),
                                 (r"\s+AND\s+|\s*[,;]\s*", " AND ")):
            parts = re.split(splitter, expr)
            if len(parts) > 1:
                known = [_normalize_name(part) for part in parts]
                if all(known):
                    return joiner.join(dict.fromkeys(known))
                return ""
        return ""
    # full license text
    for spdx, pattern in _TEXT_FINGERPRINTS:
        if pattern.search(s):
            return spdx
    return ""


_FAMILY_ORDER = ("public-domain", "permissive", "copyleft",
                 "non-commercial", "no-derivatives",
                 "unknown")                        # least restrictive first


def allows_derivatives(spdx: str) -> bool:
    """Whether adapted copies may be redistributed.  Cleaning and chunking
    adapt a text, so NoDerivatives licenses do not allow it."""
    s = (spdx or "").strip()
    if " OR " in s:
        return any(allows_derivatives(part) for part in s.split(" OR "))
    return not any("-ND" in part for part in s.split(" AND "))


def license_family(spdx: str) -> str:
    """Coarse family: public-domain | permissive | copyleft | non-commercial |
    no-derivatives | unknown.  ``A OR B`` offers a choice (least restrictive
    applies), ``A AND B`` binds both (most restrictive applies)."""
    s = (spdx or "").strip()
    for joiner, pick in ((" OR ", min), (" AND ", max)):
        if joiner in s:
            return pick((license_family(part) for part in s.split(joiner)),
                        key=_FAMILY_ORDER.index)
    if not s or s == "unknown":
        return "unknown"
    if not allows_derivatives(s):
        return "no-derivatives"
    if any(s.startswith(nc) for nc in _NON_COMMERCIAL):
        return "non-commercial"
    if s.startswith("CC0") or s == "Unlicense":
        return "public-domain"
    base = re.split(r"[-.]", s)[0].upper()
    if base in _COPYLEFT or s.startswith("CC-BY-SA"):    # share-alike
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
