"""A hard-killed run (SIGKILL / OOM) must lose nothing after ``resume``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# runs the real CLI, killing the process after N consumed items
_DRIVER = """
import os, sys
from datafactory.agent import orchestrator as orch

kill_after = int(os.environ["KILL_AFTER"])
original = orch.Orchestrator._consume_item
seen = [0]

async def consume(self, item):
    await original(self, item)
    seen[0] += 1
    if seen[0] >= kill_after:
        os._exit(9)

orch.Orchestrator._consume_item = consume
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


def _run(args: list[str], kill_after: int = 0) -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    if kill_after:
        env["KILL_AFTER"] = str(kill_after)
        cmd = [sys.executable, "-c", _DRIVER, *args]
    else:
        cmd = [sys.executable, "-m", "datafactory.cli", *args]
    return subprocess.run(cmd, env=env, capture_output=True,
                          timeout=300, check=False).returncode


def _exported_urls(workdir: Path) -> list[str]:
    urls = []
    for part in sorted(workdir.glob("export/*/data-*.jsonl")):
        with open(part, encoding="utf-8") as fh:
            urls.extend(json.loads(line)["source_url"] for line in fh)
    return sorted(urls)


def test_killed_run_resumes_without_losing_records(tmp_path):
    src = tmp_path / "src"
    _write_corpus(src)
    cfg = _config(tmp_path / "cfg.yaml", src)
    job = ["run", "Create a Python programming dataset", "--provider",
           "local", "--config", str(cfg), "--workdir"]

    assert _run([*job, str(tmp_path / "full")]) == 0
    expected = _exported_urls(tmp_path / "full")
    assert len(expected) == len(_TOPICS)

    crashed = tmp_path / "crash"
    # 25 consumed items = two committed batches of 10 and 5 still in memory
    assert _run([*job, str(crashed)], kill_after=25) == 9
    assert _run(["resume", "--workdir", str(crashed), "--config",
                 str(cfg)]) == 0
    assert _exported_urls(crashed) == expected
