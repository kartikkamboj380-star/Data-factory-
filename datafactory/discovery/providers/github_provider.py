"""GitHub provider — READMEs AND actual source files (spec §3).

Uses the GitHub REST API (real search, real READMEs) plus codeload
tarballs for real code:

  * repo discovery   GET /search/repositories?q=...
  * README content   GET /repos/{owner}/{repo}/readme  (raw markdown)
  * source files     GET https://codeload.github.com/{full}/tar.gz/{branch}
                     -> selective extraction of relevant files (.cs for C#
                     datasets, tests, docs, examples) with exclusions for
                     binaries, build output, vendored dependencies and
                     secret-looking paths.

Supports authenticated requests via the GITHUB_TOKEN / GH_TOKEN environment
variables (5000 req/h instead of 60).  Never touches private data.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tarfile
from typing import AsyncIterator

from ..base import (DiscoveryContext, RawItem, SourceProvider,
                    register_provider, relevance_score, topic_keywords)

log = logging.getLogger("datafactory.provider.github")

API = "https://api.github.com"
CODELOAD = "https://codeload.github.com"

DEFAULT_FILE_EXTENSIONS = (
    ".cs", ".py", ".js", ".ts", ".tsx", ".java", ".go", ".rb", ".rs",
    ".cpp", ".cc", ".c", ".h", ".hpp", ".php", ".swift", ".kt", ".md",
    ".rst",
)
DEFAULT_EXCLUDE_SEGMENTS = frozenset({
    "node_modules", "vendor", "dist", "build", "bin", "obj", "target",
    "venv", ".venv", "__pycache__", ".git", "packages", "coverage",
    ".next", "third_party", ".idea", ".vscode", "site-packages", "out",
})
_SECRET_BASENAMES = frozenset({
    "id_rsa", "id_ed25519", "id_dsa", ".env", "credentials.json",
    "credentials.yml", "credentials.yaml", "secrets.json",
})
_SECRET_SUFFIXES = (".pem", ".pfx", ".p12", ".key", ".jks", ".keystore")
_EXT_LANG = {
    ".cs": "csharp", ".py": "python", ".js": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".java": "java", ".go": "go",
    ".rb": "ruby", ".rs": "rust", ".cpp": "cpp", ".cc": "cpp", ".c": "c",
    ".h": "c", ".hpp": "cpp", ".php": "php", ".swift": "swift",
    ".kt": "kotlin", ".md": "markdown", ".rst": "rst",
}


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def ext_language(path: str) -> str:
    low = path.lower()
    for ext, lang in _EXT_LANG.items():
        if low.endswith(ext):
            return lang
    return ""


def is_secret_path(path: str) -> bool:
    """Never collect credential-looking files (spec §10)."""
    base = path.rsplit("/", 1)[-1].lower()
    if base in _SECRET_BASENAMES or base.startswith(".env"):
        return True
    return base.endswith(_SECRET_SUFFIXES)


def select_source_files(entries: list[tuple[str, int]],
                        extensions: tuple[str, ...] = DEFAULT_FILE_EXTENSIONS,
                        exclude_segments: frozenset[str] | set[str] =
                        DEFAULT_EXCLUDE_SEGMENTS,
                        max_files: int = 15,
                        max_file_bytes: int = 262_144) -> list[str]:
    """Pure selection: relevant, non-secret, non-binary-size files."""
    out: list[str] = []
    for path, size in sorted(entries):
        if len(out) >= max_files:
            break
        if size <= 0 or size > max_file_bytes:
            continue
        low = path.lower()
        if any(seg in exclude_segments for seg in low.split("/")):
            continue
        if low.endswith(".min.js") or low.endswith(".min.css") \
                or low.endswith(".map"):
            continue
        if not low.endswith(tuple(extensions)):
            continue
        if is_secret_path(path):
            continue
        out.append(path)
    return out


def iter_tarball_files(data: bytes, extensions: tuple[str, ...],
                       exclude_segments: frozenset[str] | set[str],
                       max_files: int,
                       max_file_bytes: int) -> list[tuple[str, bytes]]:
    """Extract selected source files from a .tar.gz repo archive.

    Streaming-bounded: the archive itself is capped by the fetcher's
    ``max_bytes``; extraction stops at ``max_files``.  Binaries (NUL in
    the first 2 KB) and secret-looking paths are skipped.
    """
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
    except Exception as exc:  # noqa: BLE001 - truncated/invalid archive
        log.debug("tarball open failed: %s", exc)
        return []
    out: list[tuple[str, bytes]] = []
    with tf:
        candidates: list[tuple[str, int, tarfile.TarInfo]] = []
        for m in tf.getmembers():
            if not m.isfile():
                continue
            parts = m.name.split("/", 1)
            rel = parts[1] if len(parts) > 1 else m.name
            candidates.append((rel, m.size, m))
        for rel, size, member in sorted(candidates):
            if len(out) >= max_files:
                break
            if size <= 0 or size > max_file_bytes:
                continue
            low = rel.lower()
            if any(seg in exclude_segments for seg in low.split("/")):
                continue
            if low.endswith(".min.js") or low.endswith(".map"):
                continue
            if not low.endswith(tuple(extensions)):
                continue
            if is_secret_path(rel):
                continue
            try:
                fh = tf.extractfile(member)
                content = fh.read() if fh else b""
            except Exception:  # noqa: BLE001
                continue
            if not content or b"\x00" in content[:2048]:
                continue          # binary / compiled artifact
            out.append((rel, content))
    return out


@register_provider("github")
class GithubProvider(SourceProvider):
    name = "github"
    description = ("GitHub search API: repository READMEs plus actual "
                   "source files (.cs and configured extensions), tests "
                   "and docs (stars-ranked, license-aware)")
    tags = {"api", "search", "docs", "code"}

    async def discover(self, ctx: DiscoveryContext) -> AsyncIterator[RawItem]:
        opts = ctx.options
        keywords = topic_keywords(ctx.topic, ctx.dataset_type)
        max_results = int(opts.get("max_results", 300))
        per_page = min(100, int(opts.get("per_page", 100)))
        sort = str(opts.get("sort", "stars"))
        concurrency = int(opts.get("concurrency", 4))
        query = opts.get("query") or self._build_query(keywords)
        api = str(opts.get("api_endpoint") or API).rstrip("/")
        codeload = str(opts.get("codeload_endpoint") or CODELOAD).rstrip("/")
        fetch_files = bool(opts.get("fetch_files", True))
        extensions = tuple(str(e).lower() for e in
                           (opts.get("file_extensions")
                            or list(DEFAULT_FILE_EXTENSIONS)))
        exclude_segments = set(DEFAULT_EXCLUDE_SEGMENTS) | {
            str(s).lower() for s in (opts.get("exclude_paths") or [])}
        max_files = int(opts.get("max_files_per_repo", 15))
        max_file_bytes = int(opts.get("max_file_bytes", 262_144))
        max_tarball_bytes = int(opts.get("max_tarball_bytes",
                                         30 * 1024 * 1024))

        results: list[dict] = []
        page = 1
        while len(results) < max_results and not ctx.should_stop():
            url = (f"{api}/search/repositories?q={query}"
                   f"&sort={sort}&order=desc&per_page={per_page}&page={page}")
            res = await ctx.fetcher.fetch(url, headers=_headers(),
                                          check_robots=False)
            if not res.ok:
                log.warning("github search failed: %s (status=%s)",
                            res.error or "http", res.status)
                break
            try:
                payload = json.loads(res.body)
            except json.JSONDecodeError:
                break
            items = payload.get("items") or []
            if not items:
                break
            results.extend(items)
            if page * per_page >= int(payload.get("total_count", 0)):
                break
            page += 1
            if page > 10:  # search API caps deep pagination at ~1000 results
                break

        log.info("github: %d repositories matched", len(results))
        sem = asyncio.Semaphore(concurrency)

        def _done(url: str) -> bool:
            return bool(ctx.state is not None
                        and getattr(ctx.state, "url_processed", None)
                        and ctx.state.url_processed(url))

        async def one(repo: dict) -> list[RawItem]:
            async with sem:
                if ctx.should_stop():
                    return []
                full = repo.get("full_name", "")
                if not full:
                    return []
                readme_url = f"{api}/repos/{full}/readme"
                html_url = repo.get("html_url",
                                    f"https://github.com/{full}")
                if _done(html_url):
                    return []             # resume: skip without refetching
                out: list[RawItem] = []
                license_info = (repo.get("license") or {}).get(
                    "spdx_id") or ""
                if license_info == "NOASSERTION":
                    license_info = ""
                base_meta = {
                    "source_id": full,
                    "license": license_info,
                    "relevance": relevance_score(
                        f"{repo.get('name','')} "
                        f"{' '.join(repo.get('topics') or [])} "
                        f"{repo.get('description') or ''}", keywords),
                    "stars": repo.get("stargazers_count", 0),
                }

                # ------------------------------------------------ README
                res = await ctx.fetcher.fetch(
                    readme_url,
                    headers={**_headers(),
                             "Accept": "application/vnd.github.raw+json"},
                    check_robots=False)
                if res.ok and res.body:
                    body = res.body
                else:
                    desc = repo.get("description") or ""
                    if not desc:
                        return []
                    body = desc.encode("utf-8")
                out.append(RawItem(
                    url=html_url,
                    provider=self.name, body=body,
                    content_type="text/markdown",
                    meta={**base_meta,
                          "title": (repo.get("name") or "")[:200],
                          "language": repo.get("language") or "",
                          "kind": "repo_readme"},
                ))

                # ------------------------------------------- source files
                if fetch_files and not ctx.should_stop():
                    branch = str(repo.get("default_branch") or "main")
                    tar_url = f"{codeload}/{full}/tar.gz/{branch}"
                    if not _done(tar_url):
                        tres = await ctx.fetcher.fetch(
                            tar_url, check_robots=False,
                            max_bytes=max_tarball_bytes)
                        if tres.ok and tres.body:
                            files = iter_tarball_files(
                                tres.body, extensions, exclude_segments,
                                max_files, max_file_bytes)
                            for path, content in files:
                                file_url = (f"{html_url}/blob/{branch}/"
                                            f"{path}")
                                if _done(file_url):
                                    continue
                                lang = ext_language(path)
                                ctype = ("text/markdown"
                                         if path.lower().endswith((".md",
                                                                   ".rst"))
                                         else "code")
                                out.append(RawItem(
                                    url=file_url,
                                    provider=self.name,
                                    body=content,
                                    content_type=ctype,
                                    meta={**base_meta,
                                          "source_id": f"{full}:{path}",
                                          "title": f"{full}/{path}"[:300],
                                          "language": lang,
                                          "path": path,
                                          "kind": "source_file"},
                                ))
                            if files:
                                log.info("github %s: %d source files",
                                         full, len(files))
                        elif not tres.ok:
                            log.debug("github tarball %s failed: %s",
                                      full, tres.error or tres.status)
                return out

        tasks = [asyncio.create_task(one(r)) for r in results[:max_results]]
        try:
            for coro in asyncio.as_completed(tasks):
                batch = await coro
                for item in batch:
                    if item is not None:
                        yield item
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    @staticmethod
    def _build_query(keywords: list[str]) -> str:
        # Topic search first, keyword-in-name fallback; language filter left
        # to the keywords so multi-language topics work.
        if not keywords:
            return "stars:>100"
        terms = " ".join(f'"{k}"' if " " in k else k for k in keywords[:4])
        return f"{terms} in:name,description,readme stars:>5"
