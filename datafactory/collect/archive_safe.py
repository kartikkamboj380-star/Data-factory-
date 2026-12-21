"""Streaming archive download + safe extraction.

Fixes the historical GitHub provider failure
(``EOFError: Compressed file ended before the end-of-stream marker was
reached``) caused by trusting incomplete gzip archives:

* downloads stream to disk in bounded chunks (never a full archive in RAM)
* completeness is *verified*: streamed gzip CRC/size trailer validation and
  tar member streaming — a truncated archive is reported as
  ``truncated_archive`` instead of crashing with EOFError
* extraction is sandboxed: absolute paths, ``..`` traversal, symlinks/devices,
  file-count and total-byte caps are all rejected
* optional SHA-256 checksum verification and atomic cleanup of partial files
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("datafactory.archive")

MAX_FILE_BYTES = 2 * 1024 * 1024        # per extracted file
MAX_TOTAL_BYTES = 64 * 1024 * 1024      # per archive
MAX_FILES = 5000
CHUNK = 65536


@dataclass
class DownloadResult:
    ok: bool = False
    status: int = 0
    error: str = ""
    path: str = ""
    bytes_written: int = 0
    sha256: str = ""
    truncated: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractResult:
    ok: bool = False
    error: str = ""
    files: list[str] = field(default_factory=list)
    total_bytes: int = 0


# ------------------------------------------------------------ validation
def validate_gzip_stream(path: str | Path, max_bytes: int = 256
                         * 1024 * 1024) -> tuple[bool, str]:
    """Stream-decompress a gzip file; returns (ok, error_code).

    Detects truncation (missing end-of-stream marker / CRC mismatch) without
    ever raising EOFError into the caller.
    """
    dec = None
    consumed = 0
    try:
        with open(path, "rb") as fh:
            header = fh.read(2)
            fh.seek(0)
            if header != b"\x1f\x8b":
                return False, "not_gzip"
            dec = gzip.GzipFile(fileobj=fh, mode="rb")
            while True:
                chunk = dec.read(CHUNK)
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > max_bytes:
                    return False, "decompressed_too_large"
    except (EOFError, OSError, gzip.BadGzipFile) as exc:
        # truncated stream / damaged trailer — the historical failure mode
        return False, f"truncated_archive:{type(exc).__name__}"
    return True, ""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------- download
async def download_stream(client: httpx.AsyncClient, url: str,
                          dest_dir: str | Path,
                          max_bytes: int = 64 * 1024 * 1024,
                          headers: dict[str, str] | None = None,
                          expect_sha256: str = "") -> DownloadResult:
    """Stream a URL to ``dest_dir/download.bin`` with integrity checks.

    Partial/invalid downloads never remain on disk (atomic rename only after
    validation).
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_path = dest_dir / "download.bin"
    tmp_path = dest_dir / ".download.part"
    result = DownloadResult()
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass

    total = 0
    try:
        async with client.stream("GET", url, headers=headers or {},
                                 follow_redirects=True) as resp:
            result.status = resp.status_code
            if resp.status_code != 200:
                result.error = f"http_{resp.status_code}"
                return result
            with open(tmp_path, "wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=CHUNK):
                    total += len(chunk)
                    if total > max_bytes:
                        result.error = "download_too_large"
                        result.truncated = True
                        break
                    fh.write(chunk)
    except httpx.HTTPError as exc:
        result.error = f"network:{type(exc).__name__}"
        result.truncated = True
    except OSError as exc:
        result.error = f"io:{type(exc).__name__}"
        result.truncated = True

    if result.error:
        tmp_path.unlink(missing_ok=True)
        return result

    size = tmp_path.stat().st_size if tmp_path.exists() else 0
    if size == 0:
        result.error = "empty_download"
        tmp_path.unlink(missing_ok=True)
        return result

    digest = sha256_file(tmp_path)
    if expect_sha256 and digest != expect_sha256:
        result.error = "checksum_mismatch"
        result.sha256 = digest
        tmp_path.unlink(missing_ok=True)
        return result

    if url.endswith((".gz", ".tgz")) or "tar.gz" in url:
        ok, err = validate_gzip_stream(tmp_path)
        if not ok:
            result.error = err or "truncated_archive"
            result.truncated = True
            result.sha256 = digest
            tmp_path.unlink(missing_ok=True)     # no partial file survives
            return result

    os.replace(tmp_path, final_path)
    result.ok = True
    result.path = str(final_path)
    result.bytes_written = size
    result.sha256 = digest
    return result


# ------------------------------------------------------------ extraction
def extract_tar_safe(archive: str | Path, dest_dir: str | Path,
                     allowed_suffixes: set[str] | None = None,
                     max_files: int = MAX_FILES,
                     max_total: int = MAX_TOTAL_BYTES,
                     max_file: int = MAX_FILE_BYTES,
                     preserve_dirs: bool = True) -> ExtractResult:
    """Extract selected members of a tar/tar.gz with full path safety.

    Rejects absolute paths, ``..`` traversal, symlinks/devices, and anything
    exceeding the file-count / byte caps.  Returns an ExtractResult with the
    extracted relative paths (never raises for invalid archives).
    """
    res = ExtractResult()
    dest_dir = Path(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    allowed_suffixes = {s.lower() for s in (allowed_suffixes or set())}
    total = 0
    count = 0
    try:
        with tarfile.open(archive, "r:*") as tf:
            root_parts: list[str] | None = None
            for member in tf:
                name = member.name
                # ---- path safety
                if name.startswith(("/", "\\")) or ":" in name.split("/")[0]:
                    res.error = "absolute_path_in_archive"
                    break
                parts = Path(name).parts
                if any(p == ".." for p in parts):
                    res.error = "path_traversal_attempt"
                    break
                if not preserve_dirs:
                    parts = parts[-1:]
                # normalize a shared root folder (github tarballs have one)
                if root_parts is None and parts:
                    root_parts = [parts[0]] if len(parts) > 1 else []
                if root_parts and len(parts) > 1 and parts[0] == root_parts[0]:
                    parts = parts[1:]
                if not parts:
                    continue
                rel = Path(*parts)
                if member.isdir():
                    continue
                if member.issym() or member.islnk() or not member.isfile():
                    res.error = "unsupported_member_type"
                    break
                if allowed_suffixes and rel.suffix.lower() not in allowed_suffixes:
                    continue
                if member.size > max_file:
                    continue
                count += 1
                if count > max_files:
                    res.error = "too_many_files"
                    break
                total += member.size
                if total > max_total:
                    res.error = "extracted_too_large"
                    break
                out_path = dest_dir / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with open(out_path, "wb") as fh:
                    remaining = member.size
                    for chunk in iter(lambda: src.read(CHUNK), b""):
                        remaining -= len(chunk)
                        if remaining < 0:
                            fh.write(chunk[:len(chunk) + remaining])
                            break
                        fh.write(chunk)
                res.files.append(str(rel))
                res.total_bytes = total
    except (tarfile.TarError, EOFError, OSError) as exc:
        res.error = res.error or f"archive_invalid:{type(exc).__name__}"
        return res
    if res.error:
        # never leave a partially-extracted tree behind
        for rel in res.files:
            try:
                (dest_dir / rel).unlink(missing_ok=True)
            except OSError:
                pass
        res.files = []
        res.total_bytes = 0
        return res
    res.ok = bool(res.files)
    if not res.ok and not res.error:
        res.error = "no_matching_files"
    return res
