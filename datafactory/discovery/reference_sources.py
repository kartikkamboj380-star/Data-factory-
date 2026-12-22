"""Curated reference sources per topic (each license statement checked).

Search ranking favours popular applications over teaching material, so for
topics listed here the planner first collects a few authoritative sources.
Sources marked ``extended`` (long reference manuals) are collected by the
``reference_library`` provider after the other sources, to fill what is left.

Override or extend with ``provider_options.reference.sources``; an entry
needs ``topics``, ``repo``, ``ref``, ``paths`` (files or directories),
``license`` (SPDX) and ``license_url``, and may list file names to skip in
``exclude``, RST ``substitutions`` its documentation build defines, and a
``batch`` size to fetch a long list lazily.
"""

from __future__ import annotations

import re
from typing import Any

# providers whose documents are curated teaching material
CURATED_PROVIDERS = frozenset({"reference", "reference_library"})

# CPython documents for C extension authors and interpreter internals
_CPYTHON_C_DOCS = (
    "abi3t-migration.rst", "clinic.rst", "cporting.rst", "extending.rst",
    "free-threading-extensions.rst", "gdb_helpers.rst",
    "instrumentation.rst", "isolating-extensions.rst", "perf_profiling.rst",
    "pyporting.rst", "remote_debugging.rst", "installed.rst", "index.rst")

# |names| CPython's documentation build (Doc/conf.py) defines
_CPYTHON_SUBSTITUTIONS = {
    "python_version_literal": "`Python 3.13`",
    "python_x_dot_y_literal": "`python3.13`",
    "python_x_dot_y_t_literal": "`python3.13t`",
    "python_x_dot_y_t_literal_config": "`python3.13t-config`",
    "x_dot_y_b2_literal": "`3.13.0b2`",
    "applications_python_version_literal": "`/Applications/Python 3.13/`",
    "usr_local_bin_python_x_dot_y_literal": "`/usr/local/bin/python3.13`",
}
_CPYTHON_LICENSE = {
    "license": "PSF-2.0",
    "license_url":
        "https://github.com/python/cpython/blob/3.13/Doc/license.rst",
}
# the modules people reach for first, then the rest of the library
_LIBRARY_FIRST = tuple(f"Doc/library/{name}.rst" for name in (
    "collections", "itertools", "functools", "pathlib", "dataclasses",
    "typing", "enum", "contextlib", "re", "json", "datetime", "os.path",
    "os", "sys", "string", "math", "random", "statistics", "heapq", "bisect", "copy",
    "csv", "logging", "argparse", "unittest", "unittest.mock", "doctest",
    "pdb", "timeit", "threading", "concurrent.futures", "asyncio-task",
    "asyncio-queue", "subprocess", "sqlite3", "pickle", "shutil", "tempfile",
    "io", "abc", "operator", "inspect", "urllib.request"))
# removed modules and pages that only list other pages
_LIBRARY_SKIP = tuple(f"{name}.rst" for name in (
    "aifc", "asynchat", "asyncore", "audioop", "cgi", "cgitb", "chunk",
    "crypt", "distutils", "imghdr", "imp", "mailcap", "msilib", "nis",
    "nntplib", "ossaudiodev", "pipes", "smtpd", "sndhdr", "spwd", "sunau",
    "telnetlib", "uu", "xdrlib", "index", "allos", "archiving", "binary",
    "cmdlinelibs", "concurrency", "crypto", "custominterp", "datatypes",
    "debug", "development", "distribution", "fileformats", "filesys",
    "frameworks", "functional", "i18n", "internet", "ipc", "language",
    "markup", "mm", "modules", "netdata", "numeric", "persistence",
    "python", "removed", "superseded", "text", "tk", "unix", "windows",
    "audit_events", "asyncio-api-index", "asyncio-llapi-index", "grammar"))

REFERENCE_SOURCES: tuple[dict[str, Any], ...] = (
    {   # official tutorial, HOWTOs and FAQ; code examples are also 0BSD.
        # 3.13 rather than newer: its examples parse with Python 3.10+
        "topics": ("python",),
        "repo": "python/cpython",
        "ref": "3.13",
        "paths": ("Doc/tutorial", "Doc/howto", "Doc/faq"),
        "exclude": _CPYTHON_C_DOCS,
        "substitutions": _CPYTHON_SUBSTITUTIONS,
        **_CPYTHON_LICENSE,
    },
    {   # a beginner's book; chapters include the programs they discuss
        "topics": ("python",),
        "repo": "swaroopch/byte-of-python",
        "ref": "master",
        "paths": tuple(f"{name}.md" for name in (
            "about_python", "first_steps", "basics", "op_exp",
            "control_flow", "functions", "modules", "data_structures",
            "problem_solving", "oop", "io", "exceptions", "stdlib", "more")),
        "license": "CC-BY-SA-4.0",
        "license_url":
            "https://github.com/swaroopch/byte-of-python#license",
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
    {   # style rules with their rationale (code samples are Apache-2.0)
        "topics": ("python",),
        "repo": "google/styleguide",
        "ref": "gh-pages",
        "paths": ("pyguide.md",),
        "license": "CC-BY-3.0",
        "license_url": "https://github.com/google/styleguide#licensing",
    },
    {   # type hints
        "topics": ("python",),
        "repo": "python/mypy",
        "ref": "master",
        "paths": tuple(f"docs/source/{name}.rst" for name in (
            "getting_started", "cheat_sheet_py3",
            "type_inference_and_annotations", "builtin_types",
            "kinds_of_types", "class_basics", "protocols", "generics",
            "type_narrowing", "literal_types", "typed_dict", "more_types",
            "dynamic_typing", "final_attrs", "duck_type_compatibility",
            "metaclasses", "common_issues", "runtime_troubles",
            "existing_code")),
        "license": "MIT",
        "license_url": "https://github.com/python/mypy/blob/master/LICENSE",
    },
    {   # testing
        "topics": ("python",),
        "repo": "pytest-dev/pytest",
        "ref": "main",
        "paths": ("doc/en/how-to",),
        "exclude": ("index.rst", "bash-completion.rst",
                    "existingtestsuite.rst", "writing_hook_functions.rst"),
        "license": "MIT",
        "license_url":
            "https://github.com/pytest-dev/pytest/blob/main/LICENSE",
    },
    {   # the standard library and language references
        "extended": True,
        "topics": ("python",),
        "repo": "python/cpython",
        "ref": "3.13",
        "paths": (*_LIBRARY_FIRST, "Doc/library", "Doc/reference"),
        "exclude": (*_CPYTHON_C_DOCS, *_LIBRARY_SKIP),
        "substitutions": _CPYTHON_SUBSTITUTIONS,
        "batch": 16,
        **_CPYTHON_LICENSE,
    },
)


def matching_sources(topic: str, language: str = "",
                     sources: Any = None) -> list[dict[str, Any]]:
    """Sources whose topics are named by ``topic`` or ``language``."""
    words = set(re.findall(r"[a-z0-9+#.]+", f"{topic} {language}".lower()))
    words = {w.strip(".") for w in words}
    return [s for s in (sources or REFERENCE_SOURCES)
            if words & {str(t).lower() for t in s.get("topics", ())}]
