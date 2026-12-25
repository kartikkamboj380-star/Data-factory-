"""Atomic writes, resumability, and interruption safety (mission §6).

A crash mid-write must never leave a truncated manifest, plan cache, or
export side file at its final path.
"""

from __future__ import annotations

import json
from pathlib import Path

from datafactory.util import atomic_write_json, atomic_write_text


def test_atomic_text_write_roundtrip(tmp_path):
    p = tmp_path / "data" / "out.txt"
    atomic_write_text(p, "hello world\n")
    assert p.read_text() == "hello world\n"
    assert p.parent.is_dir()


def test_atomic_write_replaces_existing_file(tmp_path):
    p = tmp_path / "m.json"
    atomic_write_json(p, {"v": 1})
    atomic_write_json(p, {"v": 2})
    assert json.loads(p.read_text()) == {"v": 2}


def test_no_tmp_files_left_behind(tmp_path):
    p = tmp_path / "x.json"
    for i in range(5):
        atomic_write_json(p, {"i": i})
    leftovers = [f.name for f in tmp_path.iterdir() if f.name != "x.json"]
    assert leftovers == [], f"temp files leaked: {leftovers}"


def test_manifest_write_is_atomic_on_crash(tmp_path, monkeypatch):
    """If serialization dies, the previous manifest survives untouched."""
    from datafactory.export.manifest import write_manifest
    out = tmp_path / "export"
    write_manifest({"v": "first"}, out)
    before = (out / "manifest.json").read_text()

    import datafactory.util as util
    real = util.atomic_write_text

    def crash_write(path, text):
        if Path(path).name == "manifest.json":
            raise OSError("disk full")
        return real(path, text)

    monkeypatch.setattr(util, "atomic_write_text", crash_write)
    import pytest
    with pytest.raises(OSError):
        write_manifest({"v": "second"}, out)
    assert json.loads((out / "manifest.json").read_text()) == {"v": "first"}
    assert (out / "manifest.json").read_text() == before
