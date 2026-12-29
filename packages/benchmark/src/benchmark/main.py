"""Common retrieval benchmark — all eight strategies.

Every strategy is scored on an **identical** set of documents, questions,
retrieval depth and (for the Qdrant-backed ones) embedding model. The common
corpus is ``markdown`` and ``html`` because those are the only kinds every
strategy can process: the format-specific splitters (structured, structure-aware)
require Markdown/HTML, while the generic ones handle anything.

Three rows carry caveats, printed next to their names:

- *parent document* returns parent chunks rather than children. Several matched
  children collapse onto one parent, so its retrieved-token total can be
  *lower* than the chunk strategies even though each unit is larger — the token
  column reports the actual budget.
- *late chunking* retrieves in-memory over precomputed late vectors and uses a
  local transformer (all-MiniLM-L6-v2) rather than Ollama's nomic-embed-text,
  because Ollama cannot supply token embeddings.
- *structured* and *structure-aware* are format-specific but fully comparable
  on this Markdown+HTML corpus.

Every metric is reported with a 95% bootstrap confidence interval, and each
strategy is compared pairwise against the recommended default (recursive), so a
difference is only treated as real when its paired interval excludes zero.

Each run is also persisted with full provenance — dataset fingerprint,
dependency versions, embedding model, configuration and the raw per-query
results — under ``data/runs/<run_id>.json`` and ``.csv``. Use ``chunking-compare``
to diff two saved runs; it refuses to compare runs that measured different
things.
"""

from __future__ import annotations

import argparse
import importlib
import os
import time

from chunking_core import (
    Corpus,
    DatasetInfo,
    EnvironmentInfo,
    Evaluator,
    ExperimentConfig,
    ExperimentRun,
    OllamaEmbeddingProvider,
    OperationalMetrics,
    OperationalProfiler,
    RunRecorder,
    Settings,
    Stopwatch,
    StrategyResult,
    TimedRetriever,
)
from chunking_core.bootstrap import PER_QUERY_METRICS, Bootstrap
from chunking_core.chat import ollama_model_digest
from chunking_core.vectorstore import DEFAULT_PREFIX, DEFAULT_URL

# (module, class, display name)
STRATEGIES = [
    ("strategy_01_fixed.strategy", "FixedCharacterStrategy", "01 Fixed character"),
    ("strategy_02_recursive.strategy", "RecursiveStrategy", "02 Recursive (default)"),
    ("strategy_03_structured.strategy", "StructuredStrategy", "03 Structured"),
    ("strategy_04_token_based.strategy", "TokenBasedStrategy", "04 Token-based"),
    ("strategy_05_structure_aware.strategy", "StructureAwareStrategy", "05 Structure-aware"),
    ("strategy_06_semantic.strategy", "SemanticStrategy", "06 Semantic"),
    ("strategy_07_parent_document.strategy", "ParentDocumentStrategy", "07 Parent document"),
    ("strategy_08_late_chunking.strategy", "LateChunkingStrategy", "08 Late chunking"),
]

# Every strategy can split these; see the module docstring.
DEFAULT_KINDS = ["markdown", "html"]

# Metrics compared pairwise against the baseline; the rest are per-strategy only.
# Keys are the evaluator's per-query detail names, not the display names.
PAIRWISE_KEYS = ("hit", "rr", "ndcg", "ap", "retrieved_tokens")

DEFAULT_RUNS_DIR = "data/runs"


class BenchmarkRunner:
    """Runs all eight strategies on one shared evaluation set."""

    def __init__(
        self,
        *,
        kinds: list[str],
        split: str | None,
        ks: list[int],
        seed: int,
        resamples: int,
        save: bool = True,
        runs_dir: str = DEFAULT_RUNS_DIR,
    ) -> None:
        self.kinds = kinds
        self.split = split
        self.ks = ks
        self.k = ks[0] if ks else 5
        self.seed = seed
        self.resamples = resamples
        self.save = save
        self.runs_dir = runs_dir

    def run(self) -> ExperimentRun | None:
        evaluator = Evaluator()
        cases = evaluator.load(kinds=self.kinds, split=self.split)
        bootstrap = Bootstrap(seed=self.seed, resamples=self.resamples)
        start = time.perf_counter()
        print(
            f"common benchmark: kinds={self.kinds}  split={self.split or 'all'}  "
            f"ks={self.ks}  n={len(cases)}  resamples={self.resamples}  seed={self.seed}\n"
        )

        rows: list[tuple[str, dict[int, object], str]] = []
        results: list[StrategyResult] = []
        operational_rows: list[tuple[str, OperationalMetrics]] = []
        profiler = OperationalProfiler()

        for module, class_name, display in STRATEGIES:
            cls = getattr(importlib.import_module(module), class_name)
            strategy = cls(
                Settings(
                    mode="index",
                    kinds=self.kinds,
                    split=self.split,
                    k=max(self.ks),
                    reset=True,
                )
            )
            with Stopwatch() as index_watch:
                retriever, note = strategy.benchmark_retriever(max(self.ks))
            timed = TimedRetriever(retriever)
            metrics_by_k = evaluator.score_at(timed, cases, ks=self.ks)
            storage = strategy.benchmark_store_stats()
            operational = profiler.build(
                chunks=list(getattr(strategy, "_benchmark_chunks", []) or []),
                index_seconds=index_watch.elapsed,
                latencies=timed.latencies,
                storage_points=storage.get("points", 0),
                storage_vector_bytes=storage.get("vector_bytes", 0),
                chunk_seconds=getattr(strategy, "_benchmark_chunk_seconds", 0.0),
            )
            params = strategy.chunking_config()
            strategy.cleanup_benchmark()
            rows.append((display, metrics_by_k, note))
            operational_rows.append((display, operational))
            results.append(
                StrategyResult(
                    strategy=display,
                    note=note,
                    metrics={k: m.to_dict() for k, m in metrics_by_k.items()},
                    details={k: m.details for k, m in metrics_by_k.items()},
                    operational=operational.to_dict(),
                    params=params,
                )
            )

        self._print_headline(rows)
        self._print_table(rows, bootstrap)
        self._print_operational(operational_rows)
        self._print_pairs(rows, bootstrap)

        warnings = [f"{display}: {note}" for display, _by_k, note in rows if note]
        return self._record(
            evaluator, results, len(cases), duration=time.perf_counter() - start,
            warnings=warnings,
        )

    def _record(
        self,
        evaluator: Evaluator,
        results: list[StrategyResult],
        query_count: int,
        duration: float = 0.0,
        warnings: list[str] | None = None,
    ) -> ExperimentRun | None:
        if not self.save:
            return None

        embeddings = OllamaEmbeddingProvider()
        config = ExperimentConfig(
            kinds=list(self.kinds),
            split=self.split,
            ks=list(self.ks),
            seed=self.seed,
            resamples=self.resamples,
            embedding_model=embeddings.model,
            embedding_base_url=embeddings.base_url,
            qdrant_url=os.environ.get("QDRANT_URL", DEFAULT_URL),
            collection_prefix=os.environ.get("QDRANT_COLLECTION_PREFIX", DEFAULT_PREFIX),
            embedding_model_digest=ollama_model_digest(embeddings.model, embeddings.base_url),
        )
        dataset = DatasetInfo.from_file(evaluator.resolve_path(), query_count=query_count)
        recorder = RunRecorder(self.runs_dir)
        run = recorder.record(
            dataset=dataset,
            config=config,
            results=results,
            environment=EnvironmentInfo.capture(),
            duration_seconds=duration,
            documents=len(Corpus().load(kinds=self.kinds)),
            warnings=warnings,
        )
        path = recorder.save(run)
        print(f"\nrun saved: {run.run_id}")
        print(f"  json: {path}")
        print(f"  csv : {path.with_suffix('.csv')}")
        return run

    def _print_headline(self, rows: list[tuple[str, dict[int, object], str]]) -> None:
        if len(self.ks) < 2:
            return
        print("Headline metrics at several retrieval depths (point estimates):\n")
        for display, metrics_by_k, _ in rows:
            cells = "  ".join(
                f"k={k}: hit={m.hit_rate:.0%} mrr={m.mrr:.2f} ndcg={m.ndcg:.2f} map={m.map:.2f}"
                for k, m in sorted(metrics_by_k.items())
            )
            print(f"  {display}")
            print(f"      {cells}")
        print()

    def _print_table(self, rows: list[tuple[str, dict[int, object], str]], bootstrap: Bootstrap) -> None:
        print(
            f"Per-strategy metrics at k={self.k} with 95% bootstrap confidence intervals:\n"
        )
        for display, metrics_by_k, note in rows:
            metrics = metrics_by_k[self.k]
            suffix = f"  [{note}]" if note else ""
            print(f"  {display}{suffix}  (n={metrics.queries})")
            for key, label, kind in PER_QUERY_METRICS:
                interval = bootstrap.interval(Bootstrap.per_query_values(metrics.details, key))
                print(f"    {label:<17}: {interval.format(kind)}")
            print()

    def _print_operational(self, rows: list[tuple[str, OperationalMetrics]]) -> None:
        print("Operational profile (wall-clock; memory is process peak RSS):\n")
        header = (
            f"  {'strategy':22} {'chunks':>6} {'tok_avg':>8} {'index_s':>8} "
            f"{'chunks/s':>9} {'q_mean_ms':>10} {'q_p95_ms':>9} {'rss_mb':>7} {'points':>6}"
        )
        print(header)
        for display, op in rows:
            print(
                f"  {display:22} {op.chunks:>6} {op.tokens_avg:>8.1f} {op.index_seconds:>8.2f} "
                f"{op.index_chunks_per_s:>9.1f} {op.query_latency_mean_ms:>10.1f} "
                f"{op.query_latency_p95_ms:>9.1f} {op.peak_rss_mb:>7.0f} {op.storage_points:>6}"
            )
        print()
        print("  index_seconds covers chunk + embed + index. query latency is one invoke per query.")
        print("  peak_rss_mb is the process high-water mark, not a per-strategy delta.")
        print()

    def _print_pairs(self, rows: list[tuple[str, dict[int, object], str]], bootstrap: Bootstrap) -> None:
        baseline_index = next(
            (i for i, (_, _, _) in enumerate(rows) if "recursive" in rows[i][0].lower()), 0
        )
        baseline_display, baseline_by_k, _ = rows[baseline_index]
        baseline_details = baseline_by_k[self.k].details
        print(
            f"Pairwise vs baseline '{baseline_display}' at k={self.k} "
            "(95% CI of the mean paired difference; * = excludes 0):\n"
        )
        for i, (display, metrics_by_k, _) in enumerate(rows):
            if i == baseline_index:
                continue
            details = metrics_by_k[self.k].details
            print(f"  {display}  vs  {baseline_display}")
            for key, label, kind in PER_QUERY_METRICS:
                if key not in PAIRWISE_KEYS:
                    continue
                a, b = Bootstrap.aligned_values(details, baseline_details, key)
                interval = bootstrap.paired(a, b)
                marker = " *" if interval.significant else ""
                print(
                    f"    {label:<17}: {interval.mean:+.3f} "
                    f"[{interval.low:+.3f}, {interval.high:+.3f}]{marker}"
                )
            print()

        n = len(rows[0][1][self.k].details) if rows else 0
        print(
            f"n={n} questions. With a sample this small the intervals are wide by design; "
            "treat a non-significant difference as 'cannot tell', not 'equal'."
        )
        print("All rows share the same documents, questions, split and k.")
        print(
            "Parent-document returns larger parents and late chunking uses an in-memory "
            "index with a different embedding model — see the notes next to each row."
        )


class BenchmarkCli:
    """Parses the benchmark command line and runs a ``BenchmarkRunner``."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Compare all strategies on an identical evaluation set, with confidence intervals.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument(
            "--kinds",
            nargs="*",
            default=DEFAULT_KINDS,
            help="common corpus kinds every strategy can split",
        )
        self._parser.add_argument(
            "--split",
            choices=["dev", "test", "all"],
            default="test",
            help="evaluation split to score; 'all' scores both",
        )
        self._parser.add_argument(
            "--ks",
            nargs="*",
            type=int,
            default=[5],
            help="retrieval depths to score, e.g. 1 3 5 10 20",
        )
        self._parser.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples")
        self._parser.add_argument("--seed", type=int, default=42, help="bootstrap RNG seed")
        self._parser.add_argument(
            "--runs-dir",
            default=DEFAULT_RUNS_DIR,
            help="directory the run record (json + csv) is written to",
        )
        self._parser.add_argument(
            "--no-save", action="store_true", help="print only; do not persist the run"
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        split = None if args.split == "all" else args.split
        BenchmarkRunner(
            kinds=args.kinds,
            split=split,
            ks=args.ks,
            seed=args.seed,
            resamples=args.resamples,
            save=not args.no_save,
            runs_dir=args.runs_dir,
        ).run()
