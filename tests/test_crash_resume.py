"""A hard-killed run (SIGKILL / OOM) must lose nothing after ``resume``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# runs the real CLI, killing the process (no cleanup, as SIGKILL/OOM would)
# after the Nth call of the step named by KILL_AT
_DRIVER = """
import os, sys
from datafactory.agent import orchestrator as orch
from datafactory.export import writers

kill_after = int(os.environ["KILL_AFTER"])
seen = [0]

def count():
    seen[0] += 1
    if seen[0] >= kill_after:
        os._exit(9)

step = os.environ["KILL_AT"]
if step == "collect":
    original = orch.Orchestrator._consume_item

    async def consume(self, item):
        await original(self, item)
        count()

    orch.Orchestrator._consume_item = consume
else:
    owner, name = {"verify": (orch.Orchestrator, "_verify_write_batch"),
                   "export": (writers.ShardWriter, "write")}[step]
    original = getattr(owner, name)

    def call(*args, **kwargs):
        result = original(*args, **kwargs)
        count()
        return result

    setattr(owner, name, call)
from datafactory.cli import main
sys.exit(main())
"""

_TOPICS = ["sorting", "parsing", "caching", "logging", "testing", "retries",
           "iterators", "decorators", "generators", "queues", "sets",
           "tuples", "slicing", "closures", "typing", "asyncio", "sockets",
           "hashing", "pickling", "unicode", "regexes", "paths", "dates",
           "decimals", "enums", "dataclasses", "protocols", "locks",
           "threads", "processes"]


def _write_corpus(src: Path) -> None:
    src.mkdir()
    for i, topic in enumerate(_TOPICS):
        body = " ".join(
            f"Sentence {j} about {topic} explains detail {topic}{j}x{i} of "
            f"the Python feature with its own example number {i * 100 + j}."
            for j in range(8))
        (src / f"{i:02d}-{topic}.md").write_text(
            f"# Working with {topic} in Python\n\n{body}\n", encoding="utf-8")


def _config(path: Path, src: Path) -> Path:
    path.write_text(
        "provider_options:\n"
        "  local:\n"
        f"    paths: [{json.dumps(str(src))}]\n"
        "    license: MIT\n"
        "collect:\n"
        "  batch_size: 10\n",
        encoding="utf-8")
    return path


def _run(args: list[str], kill_after: int = 0,
         kill_at: str = "collect") -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    if kill_after:
        env["KILL_AFTER"] = str(kill_after)
        env["KILL_AT"] = kill_at
        cmd = [sys.executable, "-c", _DRIVER, *args]
    else:
        cmd = [sys.executable, "-m", "datafactory.cli", *args]
    return subprocess.run(cmd, env=env, capture_output=True,
                          timeout=300, check=False).returncode


def _exported_urls(workdir: Path) -> list[str]:
    """Provenance URLs from the source sidecar (dataset rows carry none)."""
    urls = []
    for part in sorted(workdir.glob("export/*/source-*.jsonl")):
        with open(part, encoding="utf-8") as fh:
            for line in fh:
                sources = json.loads(line).get("sources") or []
                if sources:
                    urls.append(sources[0]["url"])
    return sorted(urls)


# collect: 25 items = two committed batches of 10 and 5 still in memory
# verify: two of the three batches are on disk
# export: half of the rows are written to the staging directory
@pytest.mark.parametrize("step,kill_after",
                         [("collect", 25), ("verify", 2), ("export", 15)])
def test_killed_run_resumes_without_losing_records(tmp_path, step,
                                                   kill_after):
    src = tmp_path / "src"
    _write_corpus(src)
    cfg = _config(tmp_path / "cfg.yaml", src)
    job = ["run", "Create a Python programming dataset", "--provider",
           "local", "--config", str(cfg), "--workdir"]

    assert _run([*job, str(tmp_path / "full")]) == 0
    expected = _exported_urls(tmp_path / "full")
    assert len(expected) == len(_TOPICS)

    crashed = tmp_path / "crash"
    assert _run([*job, str(crashed)], kill_after, step) == 9
    assert _run(["resume", "--workdir", str(crashed), "--config",
                 str(cfg)]) == 0
    assert _exported_urls(crashed) == expected
    assert not (crashed / ".export-staging").exists()
