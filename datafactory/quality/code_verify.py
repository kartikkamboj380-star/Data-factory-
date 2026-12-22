"""Multi-language code verification.

Capabilities, honestly labeled:
* **Python** — full syntax check via ``ast.parse`` (in-process, safe: parsing
  never executes code) plus conservative static checks for undefined names.
  Optional sandboxed *execution* in a resource-limited subprocess
  (RLIMIT_CPU / RLIMIT_AS / RLIMIT_NPROC, isolated interpreter ``-I -S``,
  wall-clock kill).  Untrusted code NEVER runs inside the host process.
* **Other languages** — no parser shipped by default; the check is recorded as
  ``NOT_RUN`` (never silently skipped).  If the optional ``tree_sitter`` extra
  is installed, a best-effort parse is attempted.
* **Secrets scanning** — API keys / tokens / private keys found in code are
  redacted before export and the record is flagged.

Evidence entries are appended to ``record.verification_evidence`` with status
PASS | FAIL | NOT_RUN | WARN; verdicts only ever *lower* confidence on failure.
"""

from __future__ import annotations

import ast
import builtins
import doctest
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("datafactory.codeverify")

# languages we can syntax-check out of the box
PARSEABLE = {"python"}
# syntax newer than the interpreter doing the check is reported as an error
_CHECKER = f"Python {sys.version_info[0]}.{sys.version_info[1]}"

_LANG_HINTS: list[tuple[str, re.Pattern[str]]] = [
    ("python", re.compile(r"^\s*(def |class |import |from \S+ import |print\()",
                          re.MULTILINE)),
    ("javascript", re.compile(r"\b(const|let|var|function|console\.log)\b")),
    ("typescript", re.compile(r"\b(interface |type \w+ =|: (string|number|"
                              r"boolean)\b|<T>)")),
    ("java", re.compile(r"\b(public\s+(static\s+)?(class|void)|System\.out)"
                        r"\b")),
    ("csharp", re.compile(r"\b(using System|public class|Console\.Write"
                          r"Line|namespace \w+)\b")),
    ("cpp", re.compile(r"\b(#include\s*<(iostream|vector|string)>|std::)")),
    ("c", re.compile(r"\b(#include\s*<stdio\.h>|printf\()")),
    ("go", re.compile(r"\b(func main\(\)|package main|fmt\.)\b")),
    ("rust", re.compile(r"\b(fn\s+main\(\)|let\s+mut\s|println!|impl\s)")),
    ("ruby", re.compile(r"\b(def \w+|puts |require ')")),
    ("php", re.compile(r"<\?php|\$\w+\s*=|\becho\b")),
    ("shell", re.compile(r"^#!\s*/bin/(ba)?sh|\becho\b |\bfi\b|\bdone\b")),
    ("sql", re.compile(r"\b(SELECT|INSERT INTO|CREATE TABLE|UPDATE)\b", re.IGNORECASE)),
    ("html", re.compile(r"</?(html|div|p|span|body)\b", re.IGNORECASE)),
    ("css", re.compile(r"[.#\w-]+\s*\{[^}]*:[^}]*;")),
]


def detect_code_language(code: str, hint: str = "") -> str:
    """Best-effort language detection (fence hint wins over heuristics)."""
    hint = (hint or "").strip().lower()
    if hint:
        aliases = {"py": "python", "py3": "python", "js": "javascript",
                   "ts": "typescript", "c++": "cpp", "cxx": "cpp",
                   "cs": "csharp", "c#": "csharp", "sh": "shell",
                   "bash": "shell", "yml": "yaml", "rb": "ruby",
                   "golang": "go", "node": "javascript"}
        return aliases.get(hint, hint)
    if not code or not code.strip():
        return ""
    for lang, pattern in _LANG_HINTS:
        if pattern.search(code):
            return lang
    return ""


@dataclass
class CodeCheckResult:
    status: str = "NOT_RUN"            # PASS | FAIL | WARN | NOT_RUN
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    language: str = ""

    def evidence(self, validator: str = "syntax_check") -> dict[str, Any]:
        return {"validator": validator,
                "status": self.status,
                "details": "; ".join(self.errors[:5] or self.warnings[:5]
                                     or [f"language={self.language or 'unknown'}"])
                [:500]}


# ------------------------------------------------------------------ python
_BUILTINS = set(dir(builtins)) | {"__name__", "__file__", "__doc__",
                                  "__builtins__", "_", "__"}


_PROMPT_RE = re.compile(r"^[ \t]*>>>(?: |$)", re.MULTILINE)


def python_sources(code: str) -> list[str]:
    """The source to check: ``code`` itself or, for an interpreter session,
    any leading source and each statement typed at a ``>>>`` prompt (output
    lines are not code).  Raises ValueError for a malformed session."""
    m = _PROMPT_RE.search(code)
    if not m:
        return [textwrap.dedent(code)]
    head = textwrap.dedent(code[:m.start()])
    examples = doctest.DocTestParser().get_examples(code[m.start():])
    return ([head] if head.strip() else []) + [e.source for e in examples]


def check_python_syntax(code: str) -> CodeCheckResult:
    """Parse Python source.  Returns FAIL with the SyntaxError message."""
    res = CodeCheckResult(language="python")
    if not code or not code.strip():
        res.status = "FAIL"
        res.errors.append("empty_code")
        return res
    try:
        sources = python_sources(code)
        for source in sources:
            ast.parse(source)
        tree = ast.parse("\n".join(sources))
    except (SyntaxError, ValueError) as exc:
        res.status = "FAIL"
        line = f" (line {exc.lineno})" if getattr(exc, "lineno", None) else ""
        res.errors.append(
            f"syntax_error{line}: {getattr(exc, 'msg', None) or exc} "
            f"[{_CHECKER}]")
        return res
    res.status = "PASS"
    undefined = _find_undefined_names(tree)
    if undefined:
        res.status = "WARN"
        res.warnings.append(
            "undefined_names: " + ", ".join(sorted(undefined)[:8]))
    return res


def _find_undefined_names(tree: ast.AST) -> set[str]:
    """Conservative undefined-name scan (module level only).

    A name is flagged only when it is *loaded* somewhere in the module and is
    neither a builtin, nor defined anywhere (import/def/class/assign/loop
    target/with target/function param/comprehension target).  Snippets that
    reference outer scope variables cannot exist at module level, so this is
    safe for complete files; results are WARN, never FAIL.
    """
    defined: set[str] = set(_BUILTINS)
    loaded: set[str] = set()

    def visit(node: ast.AST, in_func: bool) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".")[0])
            if isinstance(node, ast.ImportFrom) and node.module:
                defined.add(node.module.split(".")[0])
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            defined.add(node.name)
            for arg in getattr(node.args, "args", []) if hasattr(
                    node, "args") else []:
                defined.add(getattr(arg, "arg", ""))
            if isinstance(node, ast.ClassDef):
                return
            for stmt in node.body:
                visit(stmt, True)
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
            else:
                defined.add(node.id)
            return
        if isinstance(node, ast.Attribute):
            visit(node.value, in_func)
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            defined.update(node.names)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, in_func)

    visit(tree, False)
    return {n for n in loaded if n not in defined}


def run_python_sandbox(code: str, timeout_s: float = 10.0,
                       mem_mb: int = 256) -> dict[str, Any]:
    """Execute Python in an isolated, resource-limited subprocess.

    Returns ``{"status": "PASS"|"FAIL"|"NOT_RUN", "details": str}``.
    Never executes inside the host process; sandbox unavailability (non-POSIX,
    restricted environments) is reported as NOT_RUN, never as PASS.
    """
    if os.name != "posix":
        return {"status": "NOT_RUN", "details": "sandbox_unavailable_nonposix"}
    try:
        import resource
    except ImportError:  # pragma: no cover
        return {"status": "NOT_RUN", "details": "sandbox_unavailable_no_resource"}

    limits = {
        "RLIMIT_CPU": (int(timeout_s) + 2, int(timeout_s) + 4),
        "RLIMIT_AS": (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024),
        "RLIMIT_FSIZE": (1 * 1024 * 1024, 1 * 1024 * 1024),
        "RLIMIT_NPROC": (64, 128),
    }

    def _apply_limits() -> None:  # runs in the child, before exec
        for name, (soft, hard) in limits.items():
            with_ = getattr(resource, name, None)
            if with_ is not None:
                try:
                    resource.setrlimit(with_, (soft, hard))
                except (ValueError, OSError):
                    pass

    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                      encoding="utf-8")
    try:
        tmp.write(code)
        tmp.close()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", tmp.name],
                capture_output=True, timeout=timeout_s,
                preexec_fn=_apply_limits,
                env={"PATH": os.environ.get("PATH", ""),
                     "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired:
            return {"status": "FAIL", "details": "execution_timeout"}
        if proc.returncode == 0:
            return {"status": "PASS", "details": "executed_clean"}
        err = (proc.stderr or b"").decode("utf-8", "replace")[:400]
        return {"status": "FAIL", "details": f"exit_{proc.returncode}: {err}"}
    except OSError as exc:
        return {"status": "NOT_RUN", "details": f"sandbox_error:{exc}"[:300]}
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _tree_sitter_check(code: str, language: str) -> dict[str, Any] | None:
    """Optional tree-sitter parse; None when the extra is not installed."""
    try:
        from tree_sitter_languages import get_parser  # type: ignore
    except Exception:  # noqa: BLE001 - optional extra
        return None
    ts_names = {"cpp": "cpp", "csharp": "c_sharp", "javascript": "javascript"}
    try:
        parser = get_parser(ts_names.get(language, language))
        tree = parser.parse(code.encode("utf-8"))
        errs = [n for n in
                (tree.root_node.children if tree.root_node else [])
                if getattr(n, "is_error", False)]
        if not errs and tree.root_node is not None and \
                not tree.root_node.has_error:
            return {"status": "PASS", "details": "tree_sitter_parse_ok"}
        return {"status": "FAIL", "details": "tree_sitter_parse_error"}
    except Exception:  # noqa: BLE001 - unsupported grammar
        return {"status": "NOT_RUN",
                "details": f"no_tree_sitter_grammar:{language}"}


# ------------------------------------------------------------- top-level API
def verify_code_record(rec: Any, allow_execution: bool = False) -> list[dict]:
    """Verify a code-bearing record; returns evidence entries (appended).

    Statuses:
      * Python: PASS/WARN/FAIL from AST analysis (always available).
      * Others: tree-sitter if installed, else NOT_RUN (honest gap).
      * Execution: only when ``allow_execution`` is True; otherwise NOT_RUN.
    """
    from ..records import Record  # local import to avoid a cycle
    if not isinstance(rec, Record):
        return []
    code = str(rec.fields.get("code", "") or "")
    if not code:
        code = rec.text or ""
    if not code.strip():
        return []
    language = (rec.fields.get("code_language") or
                detect_code_language(code)).lower()
    evidence: list[dict] = []

    if language in PARSEABLE:
        res = check_python_syntax(code)
        evidence.append(res.evidence())
    else:
        ts = _tree_sitter_check(code, language)
        if ts is None:
            evidence.append({
                "validator": "syntax_check", "status": "NOT_RUN",
                "details": f"no_parser_available:{language or 'unknown'}"})
        else:
            evidence.append({"validator": "syntax_check", **ts})

    if allow_execution and language == "python":
        evidence.append({"validator": "sandbox_execution",
                         **run_python_sandbox(code)})
    else:
        evidence.append({"validator": "sandbox_execution",
                         "status": "NOT_RUN",
                         "details": "execution_disabled_by_policy"})
    rec.verification_evidence.extend(evidence)
    return evidence


# ------------------------------------------------------------- secret scan
_SECRET_PATTERNS = [
    re.compile(r"(?i)\b(sk-[a-z0-9]{20,}|ghp_[A-Za-z0-9]{36,}|"
               r"github_pat_[A-Za-z0-9_]{40,})"),
    re.compile(r"(?i)\b(AKIA[0-9A-Z]{16})\b"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(xox[baprs]-[A-Za-z0-9-]{10,})\b"),
    re.compile(r"(?i)\b(AIza[0-9A-Za-z_-]{35})\b"),
    re.compile(r"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password)"
               r"\s*[:=]\s*['\"]([A-Za-z0-9+/_=-]{16,})['\"]"),
]
_REDACT = "[REDACTED]"


def scan_and_redact_secrets(text: str) -> tuple[str, int]:
    """Redact credential-looking strings; returns (redacted_text, count).

    Conservative: only high-entropy assignment values and well-known token
    shapes are touched — ordinary words are never rewritten.
    """
    if not text:
        return text, 0
    count = 0
    out = text
    for pattern in _SECRET_PATTERNS:
        def _sub(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            groups = m.groups()
            idx = len(groups)
            if idx and groups[idx - 1] and \
                    groups[idx - 1] != m.group(0):
                prefix = m.group(0)[:m.start(idx) - m.start(0)]
                return prefix + _REDACT
            return _REDACT
        out = pattern.sub(_sub, out)
    return out, count
