"""Curated reference sources per topic (each license statement checked).

Search ranking favours popular applications over teaching material, so for
topics listed here the planner first collects a few authoritative sources.
Override or extend with ``provider_options.reference.sources``; an entry
needs ``topics``, ``repo``, ``ref``, ``paths`` (files or directories),
``license`` (SPDX) and ``license_url``, and may list file names to skip in
``exclude`` and RST ``substitutions`` its documentation build defines.
"""

from __future__ import annotations

import re
from typing import Any

# CPython documents for C extension authors and interpreter internals
_CPYTHON_C_DOCS = (
    "abi3t-migration.rst", "clinic.rst", "cporting.rst", "extending.rst",
    "free-threading-extensions.rst", "gdb_helpers.rst",
    "instrumentation.rst", "isolating-extensions.rst", "perf_profiling.rst",
    "pyporting.rst", "remote_debugging.rst", "installed.rst", "index.rst")

REFERENCE_SOURCES: tuple[dict[str, Any], ...] = (
    {   # official tutorial, HOWTOs and FAQ; code examples are also 0BSD.
        # 3.13 rather than newer: its examples parse with Python 3.10+
        "topics": ("python",),
        "repo": "python/cpython",
        "ref": "3.13",
        "paths": ("Doc/tutorial", "Doc/howto", "Doc/faq"),
        "exclude": _CPYTHON_C_DOCS,
        # |names| the documentation build (Doc/conf.py) defines
        "substitutions": {
            "python_version_literal": "`Python 3.13`",
            "python_x_dot_y_literal": "`python3.13`",
            "python_x_dot_y_t_literal": "`python3.13t`",
            "python_x_dot_y_t_literal_config": "`python3.13t-config`",
            "x_dot_y_b2_literal": "`3.13.0b2`",
            "applications_python_version_literal":
                "`/Applications/Python 3.13/`",
            "usr_local_bin_python_x_dot_y_literal":
                "`/usr/local/bin/python3.13`",
        },
        "license": "PSF-2.0",
        "license_url":
            "https://github.com/python/cpython/blob/3.13/Doc/license.rst",
    },
    {   # explained language surprises, with runnable examples
        "topics": ("python",),
        "repo": "satwikkansal/wtfpython",
        "ref": "master",
        "paths": ("README.md",),
        "license": "WTFPL",
        "license_url":
            "https://github.com/satwikkansal/wtfpython/blob/master/LICENSE",
    },
    {   # design principles with Python examples
        "topics": ("python",),
        "repo": "zedr/clean-code-python",
        "ref": "master",
        "paths": ("README.md",),
        "license": "MIT",
        "license_url":
            "https://github.com/zedr/clean-code-python/blob/master/LICENSE",
    },
)


def matching_sources(topic: str, language: str = "",
                     sources: Any = None) -> list[dict[str, Any]]:
    """Sources whose topics are named by ``topic`` or ``language``."""
    words = set(re.findall(r"[a-z0-9+#.]+", f"{topic} {language}".lower()))
    words = {w.strip(".") for w in words}
    return [s for s in (sources or REFERENCE_SOURCES)
            if words & {str(t).lower() for t in s.get("topics", ())}]
