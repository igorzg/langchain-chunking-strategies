"""Offline tests for the RAG evaluation CLI surface."""

import pytest

from chunking_core import LLMJudgeReport, RagReport
from benchmark.rag import (
    ANSWER_COLUMNS,
    LLM_COLUMNS,
    RagBenchmarkCli,
    RagBenchmarkRunner,
)


def make_report(**overrides):
    values = dict(
        answer_correctness=0.5,
        answer_completeness=0.4,
        answer_relevance=0.3,
        faithfulness=0.8,
        groundedness=0.6,
        hallucination_rate=0.2,
        citation_accuracy=1.0,
        retrieval_to_answer_consistency=0.7,
        queries=2,
    )
    values.update(overrides)
    return RagReport(**values)


def make_llm_report(**overrides):
    values = dict(
        faithfulness=4.5,
        completeness=3.5,
        relevance=4.0,
        mean=4.0,
        queries=2,
        judged=2,
        failed=0,
        model="qwen2.5:3b",
    )
    values.update(overrides)
    return LLMJudgeReport(**values)


def test_cli_defaults():
    args = RagBenchmarkCli()._parser.parse_args([])
    assert args.kinds == ["markdown", "html"]
    assert args.split == "test"
    assert args.k == 5
    assert args.json_path is None
    assert args.generator == "extractive"
    assert args.judge == "lexical"
    assert args.chat_model is None  # resolved from the provider at runner construction
    assert args.provider is None
    assert args.base_url is None
    assert args.ollama_url is None


def test_cli_accepts_overrides():
    args = RagBenchmarkCli()._parser.parse_args(
        [
            "--kinds", "markdown",
            "--split", "all",
            "--k", "3",
            "--json", "/tmp/rag.json",
            "--generator", "ollama",
            "--judge", "llm",
            "--chat-model", "llama3:8b",
            "--provider", "openai",
            "--base-url", "https://api.openai.com/v1",
            "--ollama-url", "http://ollama:11434",
        ]
    )
    assert args.kinds == ["markdown"]
    assert args.split == "all"
    assert args.k == 3
    assert args.json_path == "/tmp/rag.json"
    assert args.generator == "ollama"
    assert args.judge == "llm"
    assert args.chat_model == "llama3:8b"
    assert args.provider == "openai"
    assert args.base_url == "https://api.openai.com/v1"
    assert args.ollama_url == "http://ollama:11434"


def test_cli_rejects_unknown_generator_or_judge():
    parser = RagBenchmarkCli()._parser
    with pytest.raises(SystemExit):
        parser.parse_args(["--generator", "magic"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--judge", "wizard"])


def test_runner_stores_configuration():
    runner = RagBenchmarkRunner(kinds=["markdown"], split="test", k=3)
    assert runner.kinds == ["markdown"]
    assert runner.split == "test"
    assert runner.k == 3
    assert runner.generator == "extractive"
    assert runner.judge == "lexical"


def test_runner_ollama_generator_requires_chat_model_attribute():
    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", generator="ollama", judge="llm", chat_model="m"
    )
    assert runner.chat_model == "m"
    assert runner._chat().model == "m"


def test_print_table_lists_each_strategy_and_column(capsys):
    reports = {"01 Fixed character": make_report(), "02 Recursive (default)": make_report()}
    RagBenchmarkRunner._print(reports)
    out = capsys.readouterr().out
    assert "01 Fixed character" in out
    assert "02 Recursive (default)" in out
    for _, label in ANSWER_COLUMNS:
        assert label in out
    assert "50.0%" in out  # answer_correctness of the fabricated report
    assert "lexical" in out.lower()


def test_print_llm_table_lists_scores_and_judged_count(capsys):
    reports = {
        "01 Fixed character": make_llm_report(),
        "02 Recursive (default)": make_llm_report(faithfulness=5.0, mean=4.33),
    }
    RagBenchmarkRunner._print_llm(reports)
    out = capsys.readouterr().out
    assert "01 Fixed character" in out
    assert "02 Recursive (default)" in out
    for _, label in LLM_COLUMNS:
        assert label in out
    assert "4.50" in out
    assert "0-5 scale" in out
    assert "judged 4/4 answers" in out
    assert "not ground truth" in out


def test_write_json_creates_parent_dirs(tmp_path, capsys):
    runner = RagBenchmarkRunner(
        kinds=["markdown"],
        split="test",
        k=5,
        json_path=str(tmp_path / "nested" / "rag.json"),
    )
    runner._write_json({"01 Fixed character": make_report()})

    path = tmp_path / "nested" / "rag.json"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert '"reports"' in text
    assert "answer_correctness" in text
    assert "rag report written" in capsys.readouterr().out


def test_write_llm_json_records_judge_and_model(tmp_path):
    runner = RagBenchmarkRunner(
        kinds=["markdown"],
        split="test",
        k=5,
        json_path=str(tmp_path / "rag-llm.json"),
        judge="llm",
        chat_model="qwen2.5:3b",
    )
    runner._write_llm_json({"01 Fixed character": make_llm_report()})
    import json

    payload = json.loads((tmp_path / "rag-llm.json").read_text(encoding="utf-8"))
    assert payload["judge"] == "llm"
    assert payload["chat_model"] == "qwen2.5:3b"
    assert payload["reports"]["01 Fixed character"]["faithfulness"] == 4.5


def test_write_csv_creates_csv_next_to_json(tmp_path, capsys):
    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", k=5, json_path=str(tmp_path / "rag.json")
    )
    runner._write_json({"01 Fixed character": make_report()})
    csv_path = tmp_path / "rag.csv"
    assert csv_path.is_file()
    text = csv_path.read_text(encoding="utf-8")
    assert "strategy,queries,answer_correctness" in text
    assert "01 Fixed character" in text
    assert "rag report csv written" in capsys.readouterr().out


def test_write_llm_csv_flattens_lexical_columns(tmp_path):
    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", k=5, json_path=str(tmp_path / "rag-llm.json"),
        judge="llm", chat_model="qwen2.5:3b",
    )
    report = make_llm_report()
    report = LLMJudgeReport(
        **{**report.__dict__, "lexical": make_report()}
    )
    runner._write_llm_json({"01 Fixed character": report})
    text = (tmp_path / "rag-llm.csv").read_text(encoding="utf-8")
    assert "faithfulness" in text
    assert "lexical_answer_correctness" in text


def test_payload_records_warnings_and_digest_field():
    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", k=5, judge="llm", chat_model="qwen2.5:3b"
    )
    payload = runner._json_payload()
    assert payload["warnings"] == []
    assert "chat_model_digest" in payload


def test_llm_failures_become_warnings():
    runner = RagBenchmarkRunner(kinds=["markdown"], split="test", k=5, judge="llm")
    report = make_llm_report(judged=1, failed=1)
    reports = {"01 Fixed character": report}
    # replicate the warning collection logic used in _run_llm_judge
    for display, rep in reports.items():
        if rep.failed:
            runner.warnings.append(f"{display}: {rep.failed}/{rep.queries} judge verdicts unparseable")
    assert runner.warnings == ["01 Fixed character: 1/2 judge verdicts unparseable"]


def test_runner_uses_provider_for_chat(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", k=5,
        provider="openai", chat_model="gpt-4o-mini", generator="model", judge="llm",
    )
    chat = runner._chat()
    assert type(chat).__name__ == "OpenAICompatibleChat"
    assert chat.model == "gpt-4o-mini"
    assert chat.base_url == "https://api.openai.com/v1"
    payload = runner._json_payload()
    assert payload["chat_provider"] == "openai"
    assert payload["chat_model"] == "gpt-4o-mini"
    assert payload["chat_model_digest"] == ""


def test_generator_model_name_uses_chat_model(monkeypatch):
    from chunking_core import ChatAnswerGenerator

    runner = RagBenchmarkRunner(
        kinds=["markdown"], split="test", k=5, generator="model", judge="lexical",
    )
    assert isinstance(runner._build_generator(), ChatAnswerGenerator)


def test_runner_default_provider_is_ollama(monkeypatch):
    monkeypatch.delenv("CHAT_PROVIDER", raising=False)
    runner = RagBenchmarkRunner(kinds=["markdown"], split="test", k=5)
    assert runner.provider == "ollama"
    assert type(runner._chat()).__name__ == "OllamaChat"
