"""End-to-end RAG evaluation CLI across the eight chunking strategies.

For each strategy this retrieves the top-``k`` chunks for every question, generates
an answer, and scores it. The answer generator and the judge are selectable:

- ``--generator extractive`` (default): the deterministic extractive baseline
  picks the best-matching retrieved sentence. No model, offline.
- ``--generator model`` (``ollama`` is a legacy alias): a real chat model
  answers, grounded on the retrieved evidence and citing chunk numbers
  (``[1]``).
- ``--judge lexical`` (default): deterministic token-overlap metrics.
- ``--judge llm``: an LLM-as-judge scores faithfulness, completeness and
  relevance on a 0-5 scale; the lexical report is computed on the same answers
  so the two views can be compared.

The LLM-as-judge is a *secondary* signal — prompt-sensitive and self-reported
by a model; it is not ground truth.

The chat model comes from ``--provider``: ``openai``, ``openai-compatible``,
``vllm``, ``lmstudio``, ``gemini``, ``qwen``, ``deepseek``, ``anthropic`` or
``ollama``. Providers with an OpenAI-compatible API share one client;
``--base-url`` overrides the endpoint and API keys come from environment
variables (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ...).

Usage::

    uv run chunking-rag-eval                              # offline extractive + lexical
    uv run chunking-rag-eval --generator model --judge llm --provider ollama --chat-model qwen2.5:3b
    uv run chunking-rag-eval --generator model --judge llm --provider openai --chat-model gpt-4o-mini
    uv run chunking-rag-eval --split test --k 5 --json runs/rag.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from chunking_core import (
    BenchmarkDataset,
    DatasetInfo,
    DatasetRegistry,
    DeterministicAnswerGenerator,
    DeterministicAnswerJudge,
    EnvironmentInfo,
    Evaluator,
    LLMAnswerJudge,
    LLMJudgeEvaluator,
    LLMJudgeReport,
    OllamaAnswerGenerator,
    ProviderRegistry,
    RagEvaluator,
    RagReport,
    RunCheckpoint,
    Settings,
    StructuredLogger,
)
from chunking_core.chat import ollama_model_digest
from chunking_core.dataset import scope_lines
from benchmark.main import DEFAULT_KINDS, STRATEGIES

# Answer metrics shown in the table, in display order.
ANSWER_COLUMNS: tuple[tuple[str, str], ...] = (
    ("answer_correctness", "correct"),
    ("answer_completeness", "complete"),
    ("answer_relevance", "relevant"),
    ("faithfulness", "faithful"),
    ("groundedness", "grounded"),
    ("hallucination_rate", "halluc"),
    ("citation_accuracy", "citation"),
    ("retrieval_to_answer_consistency", "consist"),
)

# LLM judge verdict columns, in display order.
LLM_COLUMNS: tuple[tuple[str, str], ...] = (
    ("faithfulness", "faithfulness"),
    ("completeness", "completeness"),
    ("relevance", "relevance"),
    ("mean", "mean"),
)


class RagBenchmarkRunner:
    """Runs the end-to-end RAG evaluation across all registered strategies."""

    def __init__(
        self,
        *,
        kinds: list[str],
        split: str | None,
        k: int = 5,
        evaluator: RagEvaluator | None = None,
        json_path: str | None = None,
        generator: str = "extractive",
        judge: str = "lexical",
        chat_model: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        ollama_url: str | None = None,
        checkpoint_path: str | None = None,
        dataset: str | None = None,
        profile: str | None = None,
    ) -> None:
        self.kinds = kinds
        self.split = split
        self.k = k
        self.rag = evaluator or RagEvaluator()
        self.json_path = json_path
        self.generator = generator
        self.judge = judge
        self.provider = provider or os.environ.get("CHAT_PROVIDER") or "ollama"
        self.chat_model = chat_model or ProviderRegistry.resolve_chat_model(
            ProviderRegistry.chat_spec(self.provider)
        )
        self.base_url = base_url or ollama_url
        self.ollama_url = self.base_url
        self.checkpoint = RunCheckpoint(checkpoint_path) if checkpoint_path else None
        self.dataset_spec = dataset
        self.dataset = BenchmarkDataset.open(dataset)
        self.profile = DatasetRegistry.profile(profile)
        self.log = StructuredLogger("benchmark.rag")
        self._dataset: DatasetInfo | None = None
        self.warnings: list[str] = []

    def _chat(self):
        """Build the chat model for the configured provider."""
        return ProviderRegistry.create_chat(
            provider=self.provider, model=self.chat_model, base_url=self.base_url
        )

    def _uses_chat_model(self) -> bool:
        """True when the run needs a chat model (model generator or LLM judge)."""
        return self.judge == "llm" or self.generator in ("ollama", "model")

    def _build_generator(self):
        if self.generator in ("ollama", "model"):
            return OllamaAnswerGenerator(self._chat())
        return DeterministicAnswerGenerator()

    def _strategies(self):
        """Yield (display name, retriever) for each strategy, cleaning up after."""
        for module, class_name, display in STRATEGIES:
            cls = getattr(importlib.import_module(module), class_name)
            strategy = cls(
                Settings(
                    mode="index",
                    kinds=self.kinds,
                    split=self.split,
                    k=self.k,
                    reset=True,
                    dataset=self.dataset_spec,
                )
            )
            retriever, _note = strategy.benchmark_retriever(self.k)
            try:
                yield display, retriever
            finally:
                strategy.cleanup_benchmark()

    def run(self) -> dict[str, RagReport] | dict[str, LLMJudgeReport]:
        """Evaluate every strategy and print a summary table."""
        evaluator = Evaluator(dataset=self.dataset)
        cases = evaluator.load(kinds=self.kinds, split=self.split)
        self._dataset = DatasetInfo.from_dataset(self.dataset, query_count=len(cases))
        for line in scope_lines(
            self.profile,
            self.dataset.metadata(),
            queries=len(cases),
            split=self.split if isinstance(self.split, str) else "all",
            k=self.k,
            kinds=self.kinds,
        ):
            print(line)
        print(
            f"rag eval: kinds={self.kinds}  split={self.split or 'all'}  "
            f"k={self.k}  n={len(cases)}  generator={self.generator}  judge={self.judge}\n"
        )

        if self.judge == "llm":
            return self._run_llm_judge(cases)
        return self._run_lexical(cases)

    def _run_lexical(self, cases) -> dict[str, RagReport]:
        generator = self._build_generator()
        rag = RagEvaluator(generator=generator, judge=DeterministicAnswerJudge())
        reports: dict[str, RagReport] = {}
        for display, retriever in self._strategies():
            resumed = self._resume(display, RagReport.from_dict)
            if resumed is not None:
                reports[display] = resumed
                continue
            report = rag.evaluate(retriever, cases, k=self.k)
            self._record(display, report)
            self.log.info("strategy_done", strategy=display, queries=report.queries)
            reports[display] = report
        self._print(reports)
        if self.json_path:
            self._write_json(reports)
        return reports

    def _run_llm_judge(self, cases) -> dict[str, LLMJudgeReport]:
        chat = self._chat()
        generator = (
            OllamaAnswerGenerator(chat)
            if self.generator in ("ollama", "model")
            else DeterministicAnswerGenerator()
        )
        llm_evaluator = LLMJudgeEvaluator(
            generator=generator,
            judge=LLMAnswerJudge(chat),
            model=self.chat_model,
            lexical_judge=DeterministicAnswerJudge(),
        )
        reports: dict[str, LLMJudgeReport] = {}
        for display, retriever in self._strategies():
            resumed = self._resume(display, LLMJudgeReport.from_dict)
            if resumed is not None:
                reports[display] = resumed
                continue
            report = llm_evaluator.evaluate(retriever, cases, k=self.k)
            self._record(display, report)
            self.log.info(
                "strategy_done",
                strategy=display,
                queries=report.queries,
                faithfulness=round(report.faithfulness, 2),
            )
            reports[display] = report
        for display, report in reports.items():
            if report.failed:
                self.warnings.append(
                    f"{display}: {report.failed}/{report.queries} judge verdicts unparseable"
                )
        self._print_llm(reports)
        lexical = {d: r.lexical for d, r in reports.items() if r.lexical is not None}
        if lexical:
            self._print(lexical)
        if self.json_path:
            self._write_llm_json(reports)
        return reports

    def _resume(self, display: str, reconstruct):
        """Return a stored report when checkpointed, else None."""
        if self.checkpoint is None or not self.checkpoint.has(display):
            return None
        payload = self.checkpoint.get(display)
        self.log.info("strategy_resumed", strategy=display)
        return reconstruct(payload["report"], payload.get("details"))

    def _record(self, display: str, report) -> None:
        """Persist one finished strategy to the checkpoint, when enabled."""
        if self.checkpoint is None:
            return
        self.checkpoint.record(
            display, {"report": report.to_dict(), "details": report.details}
        )

    @staticmethod
    def _print(reports: dict[str, RagReport]) -> None:
        header = f"  {'strategy':22} " + " ".join(f"{label:>9}" for _, label in ANSWER_COLUMNS)
        print("Answer metrics (lexical judge):\n")
        print(header)
        for display, report in reports.items():
            values = " ".join(
                f"{getattr(report, key):>9.1%}" for key, _ in ANSWER_COLUMNS
            )
            print(f"  {display:22} {values}")
        print()
        print("  Deterministic lexical overlap metrics (token F1, grounding, citations).")

    @staticmethod
    def _print_llm(reports: dict[str, LLMJudgeReport]) -> None:
        model = next(iter(reports.values())).model if reports else ""
        header = f"  {'strategy':22} " + " ".join(f"{label:>13}" for _, label in LLM_COLUMNS)
        print(f"LLM judge (0-5 scale, model={model}):\n")
        print(header)
        for display, report in reports.items():
            values = " ".join(f"{getattr(report, key):>13.2f}" for key, _ in LLM_COLUMNS)
            print(f"  {display:22} {values}")
        print()
        judged = sum(report.judged for report in reports.values())
        failed = sum(report.failed for report in reports.values())
        print(
            f"  judged {judged}/{judged + failed} answers"
            + (f" ({failed} verdicts unparseable, excluded)" if failed else "")
        )
        print(
            "  LLM-as-judge is prompt-sensitive and self-reported by a model; it is not ground truth."
        )

    def _json_payload(self) -> dict:
        environment = EnvironmentInfo.capture()
        return {
            "schema": "chunking-rag-report",
            "version": "1.0.0",
            "generator": self.generator,
            "judge": self.judge,
            "chat_provider": self.provider,
            "chat_model": self.chat_model if self.chat_model else "",
            "profile": self.profile.name,
            "chat_model_digest": (
                ollama_model_digest(self.chat_model, self.base_url)
                if self.provider == "ollama" and self.chat_model and self._uses_chat_model()
                else ""
            ),
            "warnings": list(self.warnings),
            "kinds": self.kinds,
            "split": self.split,
            "k": self.k,
            "dataset": (
                {
                    "path": self._dataset.path,
                    "version": self._dataset.version,
                    "sha256": self._dataset.sha256,
                    "queries": self._dataset.queries,
                    "name": self._dataset.name,
                    "purpose": self._dataset.purpose,
                }
                if self._dataset
                else {}
            ),
            "environment": {
                "python": environment.python,
                "platform": environment.platform,
                "packages": environment.packages,
                "git_commit": environment.git_commit,
                "git_dirty": environment.git_dirty,
            },
        }

    def _write_csv(self, path: Path, rows: dict[str, dict]) -> None:
        """Write one CSV row per strategy next to the JSON report."""
        import csv

        csv_path = path.with_suffix(".csv")
        if not rows:
            csv_path.write_text("", encoding="utf-8")
            return
        columns = list(next(iter(rows.values())).keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["strategy", *columns])
            for name, values in rows.items():
                writer.writerow([name, *[values.get(col, "") for col in columns]])
        print(f"rag report csv written: {csv_path}")

    def _write_json(self, reports: dict[str, RagReport]) -> None:
        path = Path(self.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._json_payload()
        payload["reports"] = {display: report.to_dict() for display, report in reports.items()}
        payload["details"] = {display: report.details for display, report in reports.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nrag report written: {path}")
        self._write_csv(path, {display: report.to_dict() for display, report in reports.items()})

    def _write_llm_json(self, reports: dict[str, LLMJudgeReport]) -> None:
        path = Path(self.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._json_payload()
        payload["reports"] = {display: report.to_dict() for display, report in reports.items()}
        payload["details"] = {display: report.details for display, report in reports.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nrag report written: {path}")
        rows: dict[str, dict] = {}
        for display, report in reports.items():
            row = report.to_dict()
            lexical = row.pop("lexical", None)
            if lexical:
                row.update({f"lexical_{key}": value for key, value in lexical.items()})
            rows[display] = row
        self._write_csv(path, rows)


class RagBenchmarkCli:
    """Parses the RAG evaluation command line and runs a ``RagBenchmarkRunner``."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="End-to-end RAG evaluation: retrieval + answer generation + answer metrics.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument(
            "--kinds", nargs="*", default=DEFAULT_KINDS, help="corpus kinds to evaluate"
        )
        self._parser.add_argument(
            "--dataset",
            default=None,
            help="benchmark dataset name or path (default CHUNKING_DATASET or demo)",
        )
        self._parser.add_argument(
            "--profile",
            choices=sorted(DatasetRegistry.PROFILES),
            default=None,
            help="benchmark profile: demo (illustrative), development (tuning), research (comparative)",
        )
        self._parser.add_argument(
            "--split",
            choices=["dev", "test", "all"],
            default="test",
            help="evaluation split to score; 'all' scores both",
        )
        self._parser.add_argument("--k", type=int, default=5, help="chunks retrieved per query")
        self._parser.add_argument(
            "--json", dest="json_path", default=None, help="optional path to write the full report"
        )
        self._parser.add_argument(
            "--generator",
            choices=["extractive", "model", "ollama"],
            default="extractive",
            help="answer generator: extractive baseline, or a real chat model (ollama is a legacy alias for model)",
        )
        self._parser.add_argument(
            "--judge",
            choices=["lexical", "llm"],
            default="lexical",
            help="answer judge: deterministic lexical metrics, or an LLM-as-judge (0-5)",
        )
        self._parser.add_argument(
            "--provider",
            choices=list(ProviderRegistry.names()),
            default=None,
            help="chat provider; default CHAT_PROVIDER or ollama",
        )
        self._parser.add_argument(
            "--chat-model",
            default=None,
            help="chat model; default is the provider's default (e.g. qwen2.5:3b for ollama)",
        )
        self._parser.add_argument(
            "--base-url",
            default=None,
            help="base URL override for the chat provider",
        )
        self._parser.add_argument(
            "--ollama-url",
            default=None,
            help="deprecated alias for --base-url (Ollama endpoint)",
        )
        self._parser.add_argument(
            "--checkpoint",
            default=None,
            help="resume/save checkpoint file: finished strategies are skipped on resume",
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        split = None if args.split == "all" else args.split
        RagBenchmarkRunner(
            kinds=args.kinds,
            split=split,
            k=args.k,
            json_path=args.json_path,
            generator=args.generator,
            judge=args.judge,
            provider=args.provider,
            chat_model=args.chat_model,
            base_url=args.base_url,
            ollama_url=args.ollama_url,
            checkpoint_path=args.checkpoint,
            dataset=args.dataset,
            profile=args.profile,
        ).run()
