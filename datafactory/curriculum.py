"""Python curriculum ontology + coverage measurement (mission Part B).

Two jobs:

1. ``CURRICULUM`` — a versioned beginner/intermediate/advanced concept map
   taken from what the Python language actually teaches, each concept with the
   surface aliases that evidence it and the AST constructs that imply it.
2. ``build_coverage()`` — measure which (concept x difficulty x content type)
   cells the collected records genuinely cover.

Coverage is deliberately strict: a concept counts as covered only when the
record *body* carries the concept with substance (mentions outside the title
plus, for code-bearing records, a matching construct).  A topic word in a
filename, URL or page title marks ``title_only`` and never "covered" — the
mission calls that out explicitly.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

CURRICULUM_VERSION = "2026.12.1"

BEGINNER, INTERMEDIATE, ADVANCED = "beginner", "intermediate", "advanced"


@dataclass(frozen=True)
class Concept:
    """One teachable Python concept."""

    name: str
    level: str
    aliases: tuple[str, ...]
    #: ast node names whose presence evidences this concept
    constructs: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    #: minimum non-title mentions required before calling it "covered"
    min_mentions: int = 2
    module: str = ""


def _c(name, level, aliases, constructs=(), prereq=(), min_mentions=2,
       module=""):
    return Concept(name, level, tuple(a.lower() for a in aliases),
                   tuple(constructs), tuple(prereq), min_mentions, module)


CURRICULUM: tuple[Concept, ...] = (
    # ------------------------------------------------------------- BEGINNER
    _c("installation and interpreter", BEGINNER,
       ("install python", "interpreter", "repl", "interactive shell",
        "python3 command", "venv create"), ("Call",)),
    _c("syntax and indentation", BEGINNER,
       ("indentation", "syntax", "line continuation", "comments", "#"),
       (), min_mentions=2),
    _c("variables and assignment", BEGINNER,
       ("variable", "assignment", "binding", "name"), ("Assign",)),
    _c("basic types", BEGINNER,
       ("int", "float", "bool", "str", "none", "numeric type", "boolean",
        "integer"), ("Constant",)),
    _c("operators and expressions", BEGINNER,
       ("operator", "arithmetic", "comparison operator", "floor division",
        "modulo", "precedence"), ("BinOp", "Compare", "UnaryOp")),
    _c("strings", BEGINNER,
       ("string", "f-string", "str.format", "slice", "concatenation",
        "escape sequence"), ("JoinedStr", "Subscript")),
    _c("input and output", BEGINNER,
       ("print(", "input(", "output formatting", "read from standard input"),
       ("Call",)),
    _c("conditionals", BEGINNER, ("if statement", "elif", "else",
                                  "conditional", "comparison"),
       ("If",)),
    _c("loops", BEGINNER, ("for loop", "while loop", "iteration", "range(",
                           "break", "continue"), ("For", "While")),
    _c("functions", BEGINNER, ("def ", "function", "argument", "parameter",
                               "return value", "docstring"),
       ("FunctionDef", "Return", "Arguments")),
    _c("basic collections", BEGINNER, ("list", "tuple", "dict", "set",
                                       "dictionary", "indexing", "mutable"),
       ("List", "Tuple", "Dict", "Set")),
    _c("modules and imports", BEGINNER, ("import ", "from ", "module",
                                         "namespace package", "__init__.py"),
       ("Import", "ImportFrom")),
    _c("basic exceptions", BEGINNER, ("try", "except", "raise",
                                      "traceback", "valueerror",
                                      "typeerror"), ("Try", "Raise")),
    _c("file i/o", BEGINNER, ("open(", "reading files", "writing files",
                              "context manager", "with open"),
       ("With", "Call")),
    # ---------------------------------------------------------- INTERMEDIATE
    _c("comprehensions", INTERMEDIATE, ("list comprehension", "dict "
                                        "comprehension", "set comprehension",
                                        "comprehension"),
       ("ListComp", "DictComp", "SetComp")),
    _c("iterators and generators", INTERMEDIATE,
       ("iterator protocol", "__iter__", "__next__", "yield", "generator",
        "itertools"), ("Yield", "YieldFrom"),
       prereq=("loops", "functions")),
    _c("decorators", INTERMEDIATE, ("decorator", "@wraps", "@property",
                                    "wrapper function", "functools"),
       ("FunctionDef",), prereq=("functions",)),
    _c("object-oriented programming", INTERMEDIATE,
       ("class ", "instance", "method", "self", "attribute", "encapsulation",
        "object oriented"), ("ClassDef",), prereq=("functions",)),
    _c("inheritance and composition", INTERMEDIATE,
       ("inheritance", "super()", "base class", "composition", "mixin",
        "isinstance", "polymorphism"), ("ClassDef",),
       prereq=("object-oriented programming",)),
    _c("dataclasses", INTERMEDIATE, ("dataclass", "@dataclass",
                                     "field(default", "frozen=True"),
       ("ClassDef",), prereq=("object-oriented programming",)),
    _c("properties", INTERMEDIATE, ("@property", "setter", "getter",
                                    "descriptor"), (),
       prereq=("decorators", "object-oriented programming")),
    _c("exceptions in depth", INTERMEDIATE, ("custom exception", "finally",
                                             "exception chaining", "raise from",
                                             "contextlib"), ("Try", "Raise"),
       prereq=("basic exceptions",)),
    _c("context managers", INTERMEDIATE, ("context manager", "with statement",
                                          "__enter__", "__exit__",
                                          "contextlib"), ("With",)),
    _c("pathlib and filesystem", INTERMEDIATE, ("pathlib", "path(",
                                                "glob", "mkdir",
                                                "filesystem path"),
       ("Call",), module="pathlib"),
    _c("json and csv", INTERMEDIATE, ("json.dumps", "json.loads", "csv.reader",
                                      "serialization", "json serializable"),
       (), module="json"),
    _c("packages and imports", INTERMEDIATE, ("package", "relative import",
                                              "__all__", "sys.path",
                                              "site-packages"),
       ("Import", "ImportFrom")),
    _c("virtual environments", INTERMEDIATE, ("venv", "virtualenv",
                                              "pip install",
                                              "requirements.txt", "poetry",
                                              "uv")),
    _c("packaging basics", INTERMEDIATE, ("pyproject.toml", "setup.py",
                                          "build wheel", "sdist",
                                          "python -m build", "twine")),
    _c("typing fundamentals", INTERMEDIATE, ("type hint", "type annotation",
                                            "from typing", "int | str",
                                            "list[int]", "mypy"),
       ("AnnAssign",)),
    _c("testing", INTERMEDIATE, ("unittest", "pytest", "assert ",
                                 "test case", "fixture", "mock",
                                 "test coverage"), ("Assert",),
       module="unittest"),
    _c("debugging and logging", INTERMEDIATE, ("pdb", "breakpoint(",
                                               "logging.getLogger",
                                               "log level", "traceback"),
       module="logging"),
    _c("standard library", INTERMEDIATE, ("standard library", "built-in "
                                          "module", "collections", "itertools",
                                          "functools", "datetime", "re module",
                                          "os module"), ("Import",)),
    # -------------------------------------------------------------- ADVANCED
    _c("descriptor protocol", ADVANCED, ("descriptor", "__get__", "__set__",
                                         "__set_name__", "non-data descriptor"),
       (), prereq=("properties",)),
    _c("metaclasses", ADVANCED, ("metaclass", "type(name,", "__init_subclass__",
                                 "__new__ of a metaclass"), ("ClassDef",),
       prereq=("inheritance and composition",)),
    _c("mro and data model", ADVANCED, ("method resolution order", "mro",
                                        "dunder", "data model",
                                        "__slots__", "__getattr__"),
       (), prereq=("object-oriented programming",)),
    _c("advanced generators", ADVANCED, ("yield from", "coroutine via generator",
                                         "generator.send", "delegating "
                                         "generators"),
       ("YieldFrom",), prereq=("iterators and generators",)),
    _c("async and await", ADVANCED, ("async def", "await ", "asyncio",
                                     "event loop", "coroutine", "gather(",
                                     "create_task"),
       ("AsyncFunctionDef", "Await"),
       prereq=("iterators and generators",)),
    _c("threading and multiprocessing", ADVANCED,
       ("threading", "lock", "race condition", "multiprocessing",
        "thread pool", "process pool", "queue"), ("Call",),
       module="threading"),
    _c("concurrent futures", ADVANCED, ("concurrent.futures",
                                        "ThreadPoolExecutor",
                                        "ProcessPoolExecutor", "executor.map",
                                        "as_completed"), (),
       module="concurrent.futures"),
    _c("gil and runtime behaviour", ADVANCED, ("global interpreter lock",
                                              "gil", "bytecode", "pypy",
                                              "reference counting",
                                              "free-threaded"), ()),
    _c("advanced typing", ADVANCED, ("generic", "typevar", "protocol",
                                     "overload", "type narrowing", "cast(",
                                     "parametric", "TypedDict", "Literal["),
       ("Subscript",), prereq=("typing fundamentals",)),
    _c("memory model and gc", ADVANCED, ("garbage collection", "__del__",
                                         "weakref", "memory leak", "sys.getrefcount",
                                         "tracemalloc", "interning"),
       module="gc"),
    _c("profiling and performance", ADVANCED, ("profiler", "cProfile",
                                               "big-o", "optimization",
                                               "benchmark", "timeit",
                                               "performance"),
       module="cProfile"),
    _c("import hooks and metapath", ADVANCED, ("import hook", "meta path",
                                               "finder", "loader",
                                               "sys.meta_path"), ()),
    _c("ast and bytecode", ADVANCED, ("abstract syntax tree", "ast.parse",
                                      "compile(", "dis module", "bytecode",
                                      "__code__"), (), module="ast"),
    _c("introspection", ADVANCED, ("introspection", "getattr(", "hasattr",
                                   "dir(", "inspect module", "__dict__"), ()),
    _c("distribution and deployment", ADVANCED, ("build backend",
                                                 "distribution package",
                                                 "entry point", "console_scripts",
                                                 "ci publish", "deployment")),
)

BY_NAME = {c.name: c for c in CURRICULUM}
LEVELS = (BEGINNER, INTERMEDIATE, ADVANCED)

_CONSTRUCT_RE = re.compile(r"\b([A-Z][A-Za-z]+)\b")


def _body_of(record: Any) -> str:
    for attr in ("text", "content", "body"):
        val = getattr(record, attr, None) if not isinstance(record, dict) \
            else record.get(attr)
        if isinstance(val, str) and val:
            return val
    fields = (getattr(record, "fields", None) if not isinstance(record, dict)
              else record.get("fields")) or {}
    parts = [str(v) for v in fields.values() if isinstance(v, str)]
    return "\n".join(parts)


def _title_of(record: Any) -> str:
    val = (record.get("title") if isinstance(record, dict)
           else getattr(record, "title", ""))
    return str(val or "")


def _code_of(record: Any) -> str:
    val = (record.get("code") if isinstance(record, dict)
           else None)
    if val:
        return str(val)
    fields = (record.get("fields") if isinstance(record, dict)
              else getattr(record, "fields", None)) or {}
    return str(fields.get("code") or "")


def ast_constructs(code: str) -> set[str]:
    """AST node type names present in ``code`` (empty on parse failure)."""
    if not code:
        return set()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    return {type(node).__name__ for node in ast.walk(tree)}


def concept_evidence(record: Any) -> dict[str, dict[str, Any]]:
    """Per-concept evidence for one record: mentions, title-only, constructs."""
    body = _body_of(record)
    title = _title_of(record)
    code = _code_of(record)
    body_low = body.lower()
    title_low = title.lower()
    constructs = ast_constructs(code)
    out: dict[str, dict[str, Any]] = {}
    for concept in CURRICULUM:
        mentions = sum(body_low.count(a) for a in concept.aliases)
        title_hits = sum(1 for a in concept.aliases if a in title_low)
        construct_hit = bool(set(concept.constructs) & constructs)
        if not (mentions or title_hits or construct_hit):
            continue
        substantive = (mentions >= concept.min_mentions) or \
            (construct_hit and mentions >= 1)
        out[concept.name] = {
            "level": concept.level,
            "mentions": mentions,
            "title_hits": title_hits,
            "construct_hit": construct_hit,
            "substantive": bool(substantive),
            "title_only": bool(not substantive and title_hits
                               and mentions == 0),
        }
    return out


def difficulty_from_concepts(record: Any) -> tuple[str, float, list[str]]:
    """Estimate a level from curriculum evidence, honest when mixed.

    Returns ``(level, confidence, reasons)``.  Level is ``""`` when the
    strongest evidence is only title-level or when levels genuinely tie — a
    fabricated label is worse than an honest unknown.
    """
    ev = concept_evidence(record)
    if not ev:
        return "", 0.0, ["no_curriculum_evidence"]
    per_level: dict[str, list[str]] = {}
    for name, info in ev.items():
        if info["substantive"]:
            per_level.setdefault(info["level"], []).append(name)
    if not per_level:
        return "", 0.2, ["title_only_or_construct_only"]
    strongest = max(per_level, key=lambda lv: LEVELS.index(lv)
                    * 10 + len(per_level[lv]))
    counts = {lv: len(v) for lv, v in per_level.items()}
    total = sum(counts.values())
    share = counts[strongest] / total
    reasons = [f"{lv}:{','.join(sorted(v)[:3])}"
               for lv, v in sorted(per_level.items())]
    if share < 0.5 and len(per_level) > 1:
        return "", round(max(0.3, share), 2), reasons + ["mixed_levels"]
    return strongest, round(0.5 + 0.5 * share, 2), reasons


def build_coverage(records: Iterable[Any], *,
                   require_substantive: bool = True) -> dict[str, Any]:
    """Topic x difficulty x content-type coverage plus explicit gaps."""
    cells: dict[tuple[str, str, str], int] = {}
    concept_cells: dict[str, dict[str, Any]] = {}
    total = 0
    for rec in records:
        total += 1
        topic = str((rec.get("topic") if isinstance(rec, dict)
                     else getattr(rec, "topic", "")) or "general")
        ctype = str((rec.get("record_type") if isinstance(rec, dict)
                     else getattr(rec, "record_type", "")) or "document")
        diff = str((rec.get("difficulty") if isinstance(rec, dict)
                    else getattr(rec, "difficulty", "")) or "unlabeled")
        ev = concept_evidence(rec)
        covered = {n: i for n, i in ev.items()
                   if (i["substantive"] if require_substantive else True)}
        for name, info in ev.items():
            slot = concept_cells.setdefault(
                name, {"level": info["level"], "substantive": 0,
                       "title_only": 0, "content_types": {}, "topics": {}})
            if info["substantive"]:
                slot["substantive"] += 1
            elif info["title_only"]:
                slot["title_only"] += 1
            slot["content_types"][ctype] = slot["content_types"].get(
                ctype, 0) + 1
            slot["topics"][topic] = slot["topics"].get(topic, 0) + 1
        for name in covered:
            level = BY_NAME[name].level
            key = (topic, level, ctype)
            cells[key] = cells.get(key, 0) + 1

    by_level = {lv: {"concepts": 0, "records": 0} for lv in LEVELS}
    concepts_covered: dict[str, list[str]] = {lv: [] for lv in LEVELS}
    gaps: list[dict[str, Any]] = []
    for concept in CURRICULUM:
        info = concept_cells.get(concept.name)
        n = info["substantive"] if info else 0
        if n:
            by_level[concept.level]["concepts"] += 1
            by_level[concept.level]["records"] += n
            concepts_covered[concept.level].append(concept.name)
        else:
            gaps.append({"concept": concept.name, "level": concept.level,
                         "reason": ("title_only_mentions" if info
                                    else "no_substantive_evidence"),
                         "title_only_records": (info["title_only"]
                                                if info else 0)})
    expected = {lv: sum(1 for c in CURRICULUM if c.level == lv)
                for lv in LEVELS}
    return {
        "curriculum_version": CURRICULUM_VERSION,
        "records_analyzed": total,
        "require_substantive_evidence": require_substantive,
        "matrix": [{"topic": t, "level": lv, "content_type": ct, "records": n}
                   for (t, lv, ct), n in sorted(cells.items(),
                                                key=lambda kv: -kv[1])],
        "levels": {
            lv: {
                "expected_concepts": expected[lv],
                "covered_concepts": by_level[lv]["concepts"],
                "coverage_pct": round(100.0 * by_level[lv]["concepts"]
                                      / expected[lv], 1) if expected[lv] else 0,
                "substantive_records": by_level[lv]["records"],
                "covered": sorted(concepts_covered[lv]),
            } for lv in LEVELS
        },
        "concepts": concept_cells,
        "gaps": gaps,
        "note": ("a concept is covered only by substantive body evidence "
                 "(or a matching AST construct plus a body mention); title or "
                 "filename mentions are reported as gaps, not coverage"),
    }
