"""Offline tests for the embedding throughput runner."""

from types import SimpleNamespace

from chunking_core import ParallelEmbedder


class FakeEmbeddings:
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


def test_throughput_measure_returns_timings(tmp_path, monkeypatch):
    from benchmark.throughput import ThroughputRunner

    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "handbook.md").write_text("alpha beta gamma delta", encoding="utf-8")
    (tmp_path / "queries.json").write_text('{"queries": []}', encoding="utf-8")
    monkeypatch.setenv("CHUNKING_DATASET", str(tmp_path))

    runner = ThroughputRunner(batch_size=2, embedding_factory=FakeEmbeddings, kinds=["markdown"])
    assert runner.texts
    result = runner.measure(workers=1)
    assert result["workers"] == 1.0
    assert result["seconds"] >= 0.0
    assert result["chunks_per_s"] > 0.0
    assert result["cosine_checksum"] > 0.0


def test_throughput_parallel_matches_sequential_checksum(tmp_path, monkeypatch):
    from benchmark.throughput import ThroughputRunner

    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "handbook.md").write_text("one two three four five six", encoding="utf-8")
    (tmp_path / "queries.json").write_text('{"queries": []}', encoding="utf-8")
    monkeypatch.setenv("CHUNKING_DATASET", str(tmp_path))
    runner = ThroughputRunner(batch_size=1, embedding_factory=FakeEmbeddings, kinds=["markdown"])
    seq = runner.measure(1)
    par = runner.measure(2)
    assert round(seq["cosine_checksum"], 6) == round(par["cosine_checksum"], 6)


def test_throughput_cli_defaults():
    from benchmark.throughput import ThroughputCli

    args = ThroughputCli()._parser.parse_args([])
    assert args.workers == [1, 2, 4]
    assert args.batch_size == 16
    assert args.kinds is None
