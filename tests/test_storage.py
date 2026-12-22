"""Storage layer tests: stage writers, dedup index, job state/frontier."""

from __future__ import annotations

from datafactory.records import Record, Stage
from datafactory.storage import (DedupIndex, JobState, Phase, StageWriter,
                                 iter_stage_records, stage_bytes,
                                 stage_record_count, stage_stats)


def _rec(i: int) -> Record:
    return Record(text=f"document {i} " + "content " * 30,
                  source_url=f"http://x/{i}").finalize()


def test_stage_writer_rotation(tmp_path):
    from datafactory.storage.chunkstore import stage_dir
    w = StageWriter(stage_dir(tmp_path, Stage.RAW), shard_bytes=2000)
    for i in range(50):
        w.write_record(_rec(i))
    w.close()
    parts = list(stage_dir(tmp_path, Stage.RAW).glob("part-*.jsonl"))
    assert len(parts) > 1
    assert stage_record_count(tmp_path, Stage.RAW) == 50
    assert stage_bytes(tmp_path, Stage.RAW) > 0
    stats = stage_stats(tmp_path)
    assert stats["raw"]["records"] == 50


def test_stage_writer_appends_on_reopen(tmp_path):
    from datafactory.storage.chunkstore import stage_dir
    w = StageWriter(stage_dir(tmp_path, Stage.RAW))
    w.write_record(_rec(1))
    w.close()
    w2 = StageWriter(stage_dir(tmp_path, Stage.RAW))  # resume: append
    w2.write_record(_rec(2))
    w2.close()
    assert stage_record_count(tmp_path, Stage.RAW) == 2
    urls = [r.source_url for r in iter_stage_records(tmp_path, Stage.RAW)]
    assert urls == ["http://x/1", "http://x/2"]


def test_dedup_index_exact_and_near(tmp_path):
    idx = DedupIndex(tmp_path / "d.db")
    assert idx.seen_exact("k1") is None
    idx.add_exact("k1", "rec1")
    assert idx.seen_exact("k1") == "rec1"

    hashes = {1, 2, 3, 2**32 - 1}
    idx.set_tokens("rec1", hashes)
    assert set(idx.get_tokens("rec1")) == hashes
    assert idx.get_tokens("zz") is None
    idx.add_bands(["b1", "b2"], "rec1")
    assert idx.lookup_bands(["b1"]) == ["rec1"]
    assert idx.lookup_bands(["zz"]) == []
    counts = idx.counts()
    assert counts["exact"] == 1
    idx.close()


def test_job_state_lifecycle(tmp_path):
    st = JobState(tmp_path / "job.sqlite")
    st.init_job("do it", "{}")
    assert st.get_phase() == Phase.INIT
    st.set_phase(Phase.COLLECTING)
    assert st.get_phase() == Phase.COLLECTING

    # counters
    st.add_counters({"a": 2, "b": 1})
    st.add_counters({"a": 3})
    assert st.get_counter("a") == 5
    assert st.counters()["b"] == 1

    # frontier
    added = st.frontier_add([("http://a", "web", 0, {}),
                             ("http://b", "web", 1, {})])
    assert added == 2
    item = st.frontier_claim()
    assert item["url"] == "http://a"
    # claim marks processing; simulate crash then resume
    assert st.frontier_requeue_processing() == 1
    item = st.frontier_claim()
    st.frontier_complete(item["url"])
    counts = st.frontier_counts()
    assert counts["done"] == 1 and counts["pending"] == 1
    st.frontier_fail("http://b", "boom")
    assert st.frontier_counts()["pending"] == 1  # retried
    st.frontier_fail("http://b", "boom", retry=False)
    assert st.frontier_counts()["failed"] == 1

    # url_seen / url_mark idempotency (resume support)
    assert st.url_seen("http://a") is True
    assert st.url_mark("http://a") is False      # already done
    assert st.url_mark("http://new") is True
    assert st.url_seen("http://new") is True

    # provider state
    st.set_provider_state("pypi", {"cursor": 10}, done=True)
    ps = st.get_provider_state("pypi")
    assert ps["cursor"] == 10 and ps["_done"] is True

    st.log_event("INFO", "hello")
    assert st.recent_events(5)[-1][2] == "hello"
    st.close()
