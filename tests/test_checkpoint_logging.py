"""Unit tests for checkpointing and structured logging."""

import logging

from chunking_core import RunCheckpoint, StructuredLogger
from chunking_core.logging import KeyValueFormatter


def test_checkpoint_records_and_reads_back(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint = RunCheckpoint(path)
    assert not checkpoint.has("A")
    checkpoint.record("A", {"report": {"queries": 1}, "details": []})
    assert checkpoint.has("A")
    assert checkpoint.get("A") == {"report": {"queries": 1}, "details": []}
    assert checkpoint.keys() == ["A"]


def test_checkpoint_survives_restart(tmp_path):
    path = tmp_path / "ckpt.json"
    RunCheckpoint(path).record("A", {"x": 1})
    reloaded = RunCheckpoint(path)
    assert reloaded.has("A")
    assert reloaded.get("A") == {"x": 1}


def test_checkpoint_clear_removes_file(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint = RunCheckpoint(path)
    checkpoint.record("A", 1)
    checkpoint.clear()
    assert not checkpoint.has("A")
    assert not path.exists()


def test_checkpoint_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "ckpt.json"
    RunCheckpoint(path).record("A", 1)
    assert path.is_file()


def test_key_value_formatter_includes_fields():
    record = logging.LogRecord(
        "chunking", logging.INFO, __file__, 1, "strategy_done", (), None
    )
    record.fields = {"strategy": "02 Recursive", "queries": 11}
    formatted = KeyValueFormatter().format(record)
    assert formatted == "INFO strategy_done strategy=02 Recursive queries=11"


def test_key_value_formatter_without_fields():
    record = logging.LogRecord("chunking", logging.WARNING, __file__, 1, "plain message", (), None)
    assert KeyValueFormatter().format(record) == "WARNING plain message"


def test_structured_logger_writes_formatted_line(capsys):
    logger = StructuredLogger("chunking.test")
    logger.info("strategy_done", strategy="A")
    err = capsys.readouterr().err
    assert "INFO strategy_done strategy=A" in err
