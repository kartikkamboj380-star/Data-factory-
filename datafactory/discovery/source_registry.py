"""Authoritative, crawl-oriented source allowlist (mission Part C).

The previous run's ``docs`` provider returned zero because
``DocsCrawlProvider.discover()`` only crawls ``options["seed_urls"]`` and
**nothing in the planner ever set that key** — so the provider was correctly
skipping, not silently failing.  This module gives the planner real, license-
checked seeds for authoritative Python documentation instead of leaving the
provider unconfigured.

Design rules carried from the mission:
* default scope is *Python the language* — official docs, PEPs, the packaging
  guide and the pytest docs — never third-party package pages;
* ecosystem docs (mypy, pytest, …) are only seeded when the request explicitly
  scopes that project, so package docs cannot dominate a language dataset;
* every entry carries stable ``source_id``, canonical URL, license + the URL
  that *evidences* that license, and an extraction/robots policy;
* ``allowed_domains``/``deny_domains`` from operator config always win — the
  registry is a default, not a bypass of user policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

REGISTRY_VERSION = "2026.12"

#: collection scopes kept separate (mission Part B/C)
SCOPE_LANGUAGE = "python_language"      # default for "Python data"
SCOPE_STDLIB = "python_stdlib"          # standard-library / API reference
SCOPE_ECOSYSTEM = "python_ecosystem"    # third-party docs, explicit only
SCOPE_REPOS = "python_code"             # code repositories, license-checked


@dataclass(frozen=True)
class AuthoritativeSource:
    """One allowlisted documentation source the crawler may be pointed at."""

    source_id: str
    canonical_url: str
    title: str
    scopes: tuple[str, ...]
    languages: tuple[str, ...] = ("python",)
    seeds: tuple[str, ...] = ()
    include_paths: tuple[str, ...] = ()
    exclude_paths: tuple[str, ...] = ()
    content_type: str = "documentation"
    license: str = ""
    license_evidence_url: str = ""
    license_status: str = "declared"     # declared | unknown | incompatible
    redistributable: bool = True
    max_pages: int = 60
    robots_delay_s: float = 1.0
    stale_markers: tuple[str, ...] = ("python 2", "python2", "from __future__")
    requires_explicit_scope: bool = False
    difficulty_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PY2_STALE = ("python 2", "python2", "unicode(", "print \"", "has_key(")

SOURCES: tuple[AuthoritativeSource, ...] = (
    AuthoritativeSource(
        source_id="docs-python-tutorial",
        canonical_url="https://docs.python.org/3/tutorial/",
        title="The Python Tutorial (official)",
        scopes=(SCOPE_LANGUAGE,),
        seeds=("https://docs.python.org/3/tutorial/index.html",
               "https://docs.python.org/3/tutorial/introduction.html",
               "https://docs.python.org/3/tutorial/controlflow.html",
               "https://docs.python.org/3/tutorial/classes.html",
               "https://docs.python.org/3/tutorial/errors.html",
               "https://docs.python.org/3/tutorial/stdlib.html",
               "https://docs.python.org/3/tutorial/venv.html"),
        include_paths=("/3/tutorial/",),
        content_type="tutorial",
        license="Python-Software-Foundation-2.0",
        license_evidence_url="https://docs.python.org/3/license.html",
        max_pages=40, difficulty_hint="beginner",
    ),
    AuthoritativeSource(
        source_id="docs-python-language-reference",
        canonical_url="https://docs.python.org/3/reference/",
        title="Python Language Reference (data model, syntax, execution)",
        scopes=(SCOPE_LANGUAGE,),
        seeds=("https://docs.python.org/3/reference/datamodel.html",
               "https://docs.python.org/3/reference/executionmodel.html",
               "https://docs.python.org/3/reference/import.html",
               "https://docs.python.org/3/reference/simple_stmts.html",
               "https://docs.python.org/3/reference/compound_stmts.html",
               "https://docs.python.org/3/reference/lexical_analysis.html"),
        include_paths=("/3/reference/",),
        content_type="documentation",
        license="Python-Software-Foundation-2.0",
        license_evidence_url="https://docs.python.org/3/license.html",
        max_pages=40, difficulty_hint="advanced",
    ),
    AuthoritativeSource(
        source_id="docs-python-howtos",
        canonical_url="https://docs.python.org/3/howto/",
        title="Python HOWTOs (descriptors, metaclasses, typing, asyncio, GIL)",
        scopes=(SCOPE_LANGUAGE, SCOPE_STDLIB),
        seeds=("https://docs.python.org/3/howto/descriptor.html",
               "https://docs.python.org/3/howto/functional.html",
               "https://docs.python.org/3/howto/annotations.html",
               "https://docs.python.org/3/library/asyncio.html",
               "https://docs.python.org/3/library/concurrent.futures.html",
               "https://docs.python.org/3/library/threading.html"),
        include_paths=("/3/howto/", "/3/library/asyncio", "/3/library/"
                       "concurrent.futures", "/3/library/threading",
                       "/3/library/multiprocessing"),
        content_type="documentation",
        license="Python-Software-Foundation-2.0",
        license_evidence_url="https://docs.python.org/3/license.html",
        max_pages=60, difficulty_hint="advanced",
    ),
    AuthoritativeSource(
        source_id="docs-python-library",
        canonical_url="https://docs.python.org/3/library/",
        title="Python Standard Library Reference",
        scopes=(SCOPE_STDLIB,),
        seeds=("https://docs.python.org/3/library/index.html",
               "https://docs.python.org/3/library/dataclasses.html",
               "https://docs.python.org/3/library/typing.html",
               "https://docs.python.org/3/library/pathlib.html",
               "https://docs.python.org/3/library/json.html",
               "https://docs.python.org/3/library/csv.html",
               "https://docs.python.org/3/library/unittest.html",
               "https://docs.python.org/3/library/logging.html",
               "https://docs.python.org/3/library/gc.html",
               "https://docs.python.org/3/library/ast.html"),
        include_paths=("/3/library/",),
        # autogenerated-ish index/link pages carry no prose worth exporting
        exclude_paths=("/3/library/allos.html", "/3/py-modindex.html"),
        content_type="reference",
        license="Python-Software-Foundation-2.0",
        license_evidence_url="https://docs.python.org/3/license.html",
        max_pages=80, difficulty_hint="intermediate",
    ),
    AuthoritativeSource(
        source_id="peps-python-org",
        canonical_url="https://peps.python.org/",
        title="Python Enhancement Proposals (PEPs)",
        scopes=(SCOPE_LANGUAGE,),
        seeds=("https://peps.python.org/pep-0484/",     # type hints
               "https://peps.python.org/pep-0492/",     # async/await
               "https://peps.python.org/pep-0526/",     # variable annotations
               "https://peps.python.org/pep-0557/",     # dataclasses
               "https://peps.python.org/pep-0561/",     # package typing
               "https://peps.python.org/pep-0585/",     # builtin generics
               "https://peps.python.org/pep-0603/",     # protected namespace
               "https://peps.python.org/pep-0613/",     # FastAlias
               "https://peps.python.org/pep-0696/",     # defaults for TypeVars
               "https://peps.python.org/pep-0702/",     # deprecation
               "https://peps.python.org/pep-0380/",     # yield from
               "https://peps.python.org/pep-0318/"),    # decorators
        include_paths=("/pep-",),
        content_type="specification",
        license="cc-by-4.0",
        license_evidence_url="https://peps.python.org/pep-0001/",
        max_pages=30, difficulty_hint="advanced",
    ),
    AuthoritativeSource(
        source_id="packaging-python-org",
        canonical_url="https://packaging.python.org/",
        title="Python Packaging User Guide",
        scopes=(SCOPE_LANGUAGE,),
        seeds=("https://packaging.python.org/en/latest/tutorials/"
               "python-packaging/",
               "https://packaging.python.org/en/latest/guides/"
               "installing-using-pip-and-virtual-environments/",
               "https://packaging.python.org/en/latest/guides/"
               "writing-pyproject-toml/",
               "https://packaging.python.org/en/latest/key-points/"),
        include_paths=("/en/latest/",),
        content_type="tutorial",
        license="Apache-2.0",
        license_evidence_url="https://github.com/pypa/packaging.python.org/"
                             "blob/main/LICENSE",
        max_pages=30, difficulty_hint="intermediate",
    ),
    AuthoritativeSource(
        source_id="docs-pytest-org",
        canonical_url="https://docs.pytest.org/",
        title="pytest documentation",
        scopes=(SCOPE_ECOSYSTEM,),
        seeds=("https://docs.pytest.org/en/stable/get-started.html",
               "https://docs.pytest.org/en/stable/how-to/fixtures.html",
               "https://docs.pytest.org/en/stable/how-to/mark.html",
               "https://docs.pytest.org/en/stable/reference.html"),
        include_paths=("/en/stable/",),
        content_type="documentation",
        license="MIT",
        license_evidence_url="https://github.com/pytest-dev/pytest/blob/main/"
                             "LICENSE",
        max_pages=25, difficulty_hint="intermediate",
        requires_explicit_scope=True,
    ),
    AuthoritativeSource(
        source_id="mypy-readthedocs",
        canonical_url="https://mypy.readthedocs.io/en/stable/",
        title="mypy static typing documentation",
        scopes=(SCOPE_ECOSYSTEM,),
        seeds=("https://mypy.readthedocs.io/en/stable/introduction_to_types."
               "html",
               "https://mypy.readthedocs.io/en/stable/builtin_types.html",
               "https://mypy.readthedocs.io/en/stable/generics.html",
               "https://mypy.readthedocs.io/en/stable/protocols.html"),
        include_paths=("/en/stable/",),
        content_type="documentation",
        license="MIT",
        license_evidence_url="https://github.com/python/mypy/blob/master/"
                             "LICENSE",
        max_pages=25, difficulty_hint="advanced",
        requires_explicit_scope=True,
    ),
)

_BY_ID = {s.source_id: s for s in SOURCES}

#: host -> registry sources, for ``allowed_domains`` cross-checks
def hosts_for(source: AuthoritativeSource) -> set[str]:
    from urllib.parse import urlparse
    hosts = {urlparse(source.canonical_url).netloc}
    hosts.update(urlparse(u).netloc for u in source.seeds)
    return {h for h in hosts if h}


def _project_tokens(src: AuthoritativeSource) -> set[str]:
    """Names a request can use to explicitly scope this source."""
    from urllib.parse import urlparse
    host = urlparse(src.canonical_url).netloc
    generic = {"docs", "www", "readthedocs", "org", "com", "io", "en",
               "github", "python", "rtfd"}
    labels = {p for p in host.split(".") if p and p not in generic}
    labels |= {p for p in src.source_id.split("-") if p not in generic}
    return labels


def sources_for(scopes: Iterable[str] = (), language: str = "",
                explicit_projects: Iterable[str] = ()) \
        -> list[AuthoritativeSource]:
    """Registry entries usable for a plan, honouring scope separation.

    ``explicit_projects`` names ecosystem projects the request itself asked for
    (e.g. "pytest", "mypy"); sources that require an explicit scope are only
    returned when the request named them.
    """
    wanted = set(scopes) or {SCOPE_LANGUAGE}
    projects = {p.lower().strip() for p in explicit_projects if p}
    out: list[AuthoritativeSource] = []
    for src in SOURCES:
        if language and src.languages and language not in src.languages:
            continue
        if not (wanted & set(src.scopes)):
            continue
        if src.requires_explicit_scope:
            if not (projects & _project_tokens(src)):
                continue
        out.append(src)
    return out


def seed_urls(sources: Iterable[AuthoritativeSource], *, cap: int = 40,
              allow_domains: Iterable[str] = (),
              deny_domains: Iterable[str] = ()) -> list[str]:
    """Flatten registry seeds into crawler ``seed_urls`` (deduped, capped).

    Operator ``allowed_domains``/``deny_domains`` are applied here, so a
    restricted config can never be widened by the registry.
    """
    allow = {d.lower().lstrip(".") for d in allow_domains if d}
    deny = {d.lower().lstrip(".") for d in deny_domains if d}
    out: list[str] = []
    seen: set[str] = set()
    for src in sources:
        src_hosts = hosts_for(src)
        if deny and any(h == d or h.endswith("." + d)
                        for h in src_hosts for d in deny):
            continue
        if allow and not any(h == a or h.endswith("." + a)
                             for h in src_hosts for a in allow):
            continue
        for url in src.seeds:
            if url in seen:
                continue
            seen.add(url)
            out.append(url)
            if len(out) >= cap:
                return out
    return out


def allowed_domains_for(sources: Iterable[AuthoritativeSource]) -> list[str]:
    hosts: set[str] = set()
    for src in sources:
        hosts.update(hosts_for(src))
    return sorted(hosts)


def source_meta(sources: Iterable[AuthoritativeSource]) -> list[dict[str, Any]]:
    """Per-source records for the plan / manifest / license-eligibility table."""
    return [s.to_dict() for s in sources]


def license_eligibility(source: AuthoritativeSource) -> dict[str, Any]:
    """Rights decision for redistribution, honest about unknowns."""
    if source.license_status != "declared" or not source.license:
        return {"source_id": source.source_id, "eligible": False,
                "status": "unknown_license",
                "action": "quarantine (never relabel permissive)"}
    return {"source_id": source.source_id, "eligible": bool(
        source.redistributable), "license": source.license,
        "status": source.license_status,
        "evidence": source.license_evidence_url,
        "action": "collect" if source.redistributable else "exclude"}


def looks_like_stale_python2(text: str) -> bool:
    """Conservative Python-2 staleness signal (mission: exclude or label)."""
    low = (text or "")[:4000].lower()
    hits = sum(1 for m in _PY2_STALE if m in low)
    return hits >= 2
