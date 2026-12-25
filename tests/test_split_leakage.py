"""Project/domain-level split leakage (Phase 2.1)."""
from __future__ import annotations

from datafactory.export.splits import (SPLITS, group_key, project_name,
                                       registrable_host, split_for,
                                       split_leakage)
from datafactory.records import Record


def _rec(rid, provider, sid="", url=""):
    return Record(id=rid, source_provider=provider, source_id=sid,
                  source_url=url, text="x")


def test_all_pages_of_one_repository_share_a_split():
    recs = [_rec(f"g{i}", "github", "python/cpython",
                 f"https://github.com/python/cpython/blob/{i}.py")
            for i in range(40)]
    splits = {split_for(r, [0.8, 0.1, 0.1], seed=7) for r in recs}
    assert len(splits) == 1, splits


def test_all_pages_of_one_domain_share_a_split():
    """The defect being fixed: per-URL grouping let one site span splits."""
    recs = [_rec(f"w{i}", "web", "",
                 f"https://realpython.com/article-{i}.html")
            for i in range(40)]
    assert len({split_for(r, [0.8, 0.1, 0.1], 7) for r in recs}) == 1
    assert len({group_key(r) for r in recs}) == 1


def test_grouping_is_stable_across_runs_and_resumes():
    a = _rec("a", "github", "pypa/packaging.python.org")
    assert split_for(a, [0.8, 0.1, 0.1], 7) == split_for(a, [0.8, 0.1, 0.1], 7)


def test_project_name_normalises_registry_mirrors():
    assert project_name("owner/My_Tool") == project_name("my-tool")
    # same project via PyPI and GitHub lands in one group
    assert group_key(_rec("1", "pypi", "byte-of-python")) == \
        group_key(_rec("2", "github", "swaroopch/byte-of-python"))


def test_curated_documents_group_per_document():
    a = _rec("1", "reference", "", "https://docs.python.org/3/tutorial/x.html")
    b = _rec("2", "reference", "", "https://docs.python.org/3/library/y.html")
    assert group_key(a) != group_key(b)


def test_registrable_host_handles_public_suffixes():
    assert registrable_host("https://blog.example.co.uk/p") == \
        "example.co.uk"
    assert registrable_host("https://a.b.example.com/x") == "example.com"


def test_leakage_checker_flags_real_overlap():
    rows = [{"group_key": "domain:python.org", "split": "train"},
            {"group_key": "domain:python.org", "split": "test"},
            {"group_key": "cpython", "split": "train"}]
    out = split_leakage(rows)
    assert not out["leak_free"] and out["leaked_group_count"] == 1
    assert out["leaked_groups"]["domain:python.org"] == ["test", "train"]


def test_leakage_checker_passes_on_grouped_assignment():
    recs = ([_rec(f"w{i}", "web", "", f"https://a.example/{i}")
             for i in range(20)] +
            [_rec(f"g{i}", "github", "owner/repo2", f"https://x/{i}")
             for i in range(20)])
    rows = [{"group_key": group_key(r), "split": split_for(r, [0.8, 0.1, 0.1],
                                                            3)} for r in recs]
    out = split_leakage(rows)
    assert out["leak_free"], out["leaked_groups"]
    assert out["groups"] == 2
    assert set(out["groups_per_split"]) == set(SPLITS)


def test_exported_splits_json_is_leak_free(tmp_path):
    """End-to-end: the file we publish must carry leak_free: true."""
    import json
    from datafactory.report.splits_audit import splits_audit
    ids = {"train": ["t1", "t2"], "test": ["x1"]}
    rows = [{"id": "t1", "group_key": "domain:a.example", "split": "train"},
            {"id": "t2", "group_key": "domain:a.example", "split": "train"},
            {"id": "x1", "group_key": "domain:b.example", "split": "test"}]
    (tmp_path / "splits.json").write_text(json.dumps(
        {"counts": {k: len(v) for k, v in ids.items()}, "records": rows}))
    audit = splits_audit(tmp_path)
    assert audit["leak_free"] and audit["leaked_group_count"] == 0


def test_exported_splits_json_reports_leak(tmp_path):
    import json
    from datafactory.report.splits_audit import splits_audit
    (tmp_path / "splits.json").write_text(json.dumps({"records": [
        {"id": "1", "group_key": "domain:python.org", "split": "train"},
        {"id": "2", "group_key": "domain:python.org", "split": "validation"},
    ]}))
    audit = splits_audit(tmp_path)
    assert not audit["leak_free"] and audit["leaked_group_count"] == 1
