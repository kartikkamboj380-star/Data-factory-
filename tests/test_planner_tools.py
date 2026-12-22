"""Planner (instruction understanding) and agent tool-calling tests."""

from __future__ import annotations

import json

import pytest

from datafactory.agent.planner import build_plan, parse_instruction
from datafactory.agent.tools import TOOL_SCHEMAS, ToolExecutor
from datafactory.config import Config
from datafactory.discovery import load_all_providers


class TestParseInstruction:
    def test_size_extraction(self):
        p = parse_instruction("Create a 10 GB C# programming dataset")
        assert p.target_bytes == 10_000_000_000
        assert p.target_size.startswith("10")

    def test_typed_instruction(self):
        p = parse_instruction(
            "Create a 100 GB Python dataset containing beginner-to-advanced "
            "programming knowledge, source code, tutorials, questions and "
            "answers and examples")
        assert p.dataset_type in ("qa", "programming", "educational")
        assert p.language == "python"
        assert "pypi" in [x.name for x in p.providers]

    def test_language_provider_mapping(self):
        p = parse_instruction("Create a 1 GB JavaScript dataset")
        names = [x.name for x in p.providers]
        assert names[0] == "npm"

        p2 = parse_instruction("Create a 1 GB C# programming dataset")
        names2 = [x.name for x in p2.providers]
        assert "github" in names2 and "pypi" not in names2

    @pytest.mark.parametrize("instruction, config, languages", [
        ("Create a 10 MB Python programming dataset", "", "en"),
        ("Create a Hindi GK dataset", "", "hi"),
        ("Create a multilingual Python dataset", "", ""),
        ("Create a Python dataset", "any", ""),
        ("Create a Python dataset", "es", "es"),
        ("Crea un dataset de programación", "", ""),
    ])
    def test_natural_language_scope(self, instruction, config, languages):
        assert build_plan(instruction,
                          Config(languages=config)).languages == languages

    def test_archive_trigger(self):
        p = parse_instruction("Build a 2 GB dataset from Common Crawl about history")
        assert "commoncrawl" in [x.name for x in p.providers]

    def test_dataset_types(self):
        assert parse_instruction("make a math dataset").dataset_type == \
            "math_science"
        assert parse_instruction("instruction following prompts").dataset_type == \
            "instruction"
        assert parse_instruction("conversational chat dataset").dataset_type == \
            "conversational"

    def test_no_size_falls_back(self):
        p = parse_instruction("make me something")
        assert p.target_bytes == Config().target_bytes

    def test_export_format_scales(self):
        p = parse_instruction("Create a 50 GB dataset of documentation")
        assert "parquet" in p.export_formats


class TestBuildPlan:
    def test_provider_options_from_config(self):
        cfg = Config()
        cfg.providers = ["pypi"]
        cfg.provider_options = {"pypi": {"max_results": 7}}
        cfg.target_size = "3 GB"
        p = build_plan("Create a dataset about databases", cfg)
        assert [x.name for x in p.providers] == ["pypi"]
        assert p.providers[0].options["max_results"] == 7
        assert p.target_bytes == 3_000_000_000

    def test_plan_serialization_roundtrip(self):
        p = parse_instruction("Create a 500 MB Python dataset")
        d = p.to_dict()
        from datafactory.agent.planner import Plan
        p2 = Plan.from_dict(d)
        assert p2.target_bytes == p.target_bytes
        assert [x.name for x in p2.providers] == [x.name for x in p.providers]


class TestTools:
    @pytest.fixture
    def executor(self):
        load_all_providers()
        plan = parse_instruction("Create a 100 MB Python dataset")
        return ToolExecutor(plan, state=None)

    def test_tool_schemas_complete(self):
        names = {t["function"]["name"] for t in TOOL_SCHEMAS}
        assert names == {"list_providers", "set_providers",
                         "set_provider_option", "set_export_formats",
                         "get_progress", "finish"}

    async def test_list_providers(self, executor):
        res = json.loads(await executor.execute("list_providers", {}))
        names = {p["name"] for p in res["providers"]}
        assert {"pypi", "npm", "github", "web"} <= names

    async def test_set_providers_filters_unknown(self, executor):
        res = json.loads(await executor.execute(
            "set_providers", {"providers": ["npm", "bogus"],
                              "reason": "test"}))
        assert res["providers"] == ["npm"]
        assert res["unknown"] == ["bogus"]

    async def test_set_provider_option_creates_entry(self, executor):
        res = json.loads(await executor.execute(
            "set_provider_option",
            {"provider": "docs", "key": "max_pages", "value": 42}))
        assert res["ok"]
        opts = [p for p in executor.plan.providers if p.name == "docs"]
        assert opts and opts[0].options["max_pages"] == 42

    async def test_set_export_formats(self, executor):
        res = json.loads(await executor.execute(
            "set_export_formats", {"formats": ["parquet", "xml"]}))
        assert res["formats"] == ["parquet"]
        assert res["rejected"] == ["xml"]

    async def test_finish_flag(self, executor):
        assert executor.finished is False
        res = json.loads(await executor.execute("finish", {"summary": "go"}))
        assert res["ok"] and executor.finished

    async def test_unknown_tool_is_error(self, executor):
        res = json.loads(await executor.execute("destroy_world", {}))
        assert "error" in res

    async def test_get_progress_without_state(self, executor):
        res = json.loads(await executor.execute("get_progress", {}))
        assert "error" in res  # no state attached
