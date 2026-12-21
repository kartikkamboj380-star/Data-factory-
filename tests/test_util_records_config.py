
import pytest

from datafactory.config import Config, load_config
from datafactory.records import Record, Stage, Verdict
from datafactory.util import (human_size, parse_size, RateTracker,
                              sha256_text)


class TestParseSize:
    @pytest.mark.parametrize("text,expected", [
        ("100 B", 100),
        ("100 MB", 100_000_000),
        ("10 GB", 10_000_000_000),
        ("1 TB", 1_000_000_000_000),
        ("1.5 GiB", int(1.5 * 1024**3)),
        ("500mb", 500_000_000),
        ("2g", 2 * 1024**3),
        (1234, 1234),
        ("0 MB", 0),
    ])
    def test_valid(self, text, expected):
        assert parse_size(text) == expected

    @pytest.mark.parametrize("bad", ["", "abc", "-5 MB", "10 XB", "GB"])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            parse_size(bad)


def test_human_size():
    assert human_size(999) == "999 B"
    assert human_size(1_000_000) == "1.00 MB"
    assert human_size(5_000_000_000) == "5.00 GB"


def test_sha256_stable():
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")


def test_rate_tracker():
    r = RateTracker(window=60)
    for _ in range(10):
        r.tick()
    assert r.rate > 0
    assert r.eta_seconds(remaining=100) is not None


class TestRecord:
    def test_finalize_and_id_stable(self):
        a = Record(text="hello", source_url="http://x").finalize()
        b = Record(text="hello", source_url="http://x").finalize()
        assert a.id and a.id == b.id

    def test_json_roundtrip(self):
        r = Record(text="body", source_url="http://x",
                   verdict=Verdict.VERIFIED.value).finalize()
        from datafactory.records import record_from_json
        r2 = record_from_json(r.to_json())
        assert r2.text == r.text and r2.id == r.id
        assert r2.verdict == "VERIFIED"

    def test_stage_enum(self):
        assert Stage.RAW.value == "raw"
        assert Stage.VERIFIED.value == "verified"


class TestConfig:
    def test_defaults(self):
        cfg = Config()
        assert cfg.target_bytes == parse_size("100 MB")
        assert cfg.network.respect_robots is True
        assert cfg.export.formats == ["jsonl"]

    def test_load_with_overrides(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("target_size: 5 GB\nnetwork:\n  per_host_rps: 9.5\n")
        cfg = load_config(p)
        assert cfg.target_bytes == 5_000_000_000
        assert cfg.network.per_host_rps == 9.5
        # untouched defaults survive
        assert cfg.network.respect_robots is True

    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("DATAFACTORY_TARGET_SIZE", "2 GB")
        monkeypatch.setenv("DATAFACTORY_NETWORK__PER_HOST_RPS", "7.5")
        cfg = load_config(None)
        # default config file may exist in repo; env wins
        assert cfg.target_bytes == 2_000_000_000
        assert cfg.network.per_host_rps == 7.5

    def test_unknown_key_rejected(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("nonsense_key: 1\n")
        with pytest.raises(KeyError):
            load_config(p)
