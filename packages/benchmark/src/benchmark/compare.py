"""Compare two saved benchmark runs.

``chunking-compare`` loads persisted :class:`ExperimentRun` records, checks they
are comparable (:class:`CompatibilityGuard`) and prints the per-strategy metric
deltas. An incompatible pair — different dataset, kinds or split — is refused
rather than silently diffed.

Usage::

    chunking-compare --list
    chunking-compare                       # latest two runs
    chunking-compare <base> <target>
    chunking-compare <base> <target> --force  # compare despite differences
"""

from __future__ import annotations

import argparse

from chunking_core import CompatibilityGuard, ExperimentRun, RunStore
from chunking_core.provenance import METRIC_COLUMNS

DEFAULT_RUNS_DIR = "data/runs"

# Metrics shown in the delta table (the identifiers stored in a run record).
DELTA_COLUMNS: tuple[str, ...] = (
    "hit_rate",
    "recall",
    "precision",
    "mrr",
    "ndcg",
    "map",
    "mean_rank",
    "retrieved_tokens",
)

# Operational columns compared between runs, when both carry them.
OPERATIONAL_DELTA_COLUMNS: tuple[str, ...] = (
    "chunks",
    "tokens_avg",
    "index_seconds",
    "query_latency_mean_ms",
    "query_latency_p95_ms",
    "peak_rss_mb",
    "storage_points",
)


class CompareCli:
    """Parses the compare command line and prints the differences."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Compare two saved benchmark runs.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("base", nargs="?", help="run id to compare from (older)")
        self._parser.add_argument("target", nargs="?", help="run id to compare to (newer)")
        self._parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
        self._parser.add_argument("--list", action="store_true", help="list saved runs and exit")
        self._parser.add_argument(
            "--force", action="store_true", help="compare even when runs are incompatible"
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        store = RunStore(args.runs_dir)

        if args.list:
            self._list(store)
            return

        base, target = self._resolve(store, args.base, args.target)
        self._compare(base, target, force=args.force)

    @staticmethod
    def _list(store: RunStore) -> None:
        run_ids = store.list_ids()
        if not run_ids:
            print(f"no runs in {store.runs_dir}")
            return
        print(f"{'run_id':32} {'created':22} {'dataset':10} {'split':6} {'kinds'}")
        for run_id in run_ids:
            run = store.load(run_id)
            print(
                f"{run.run_id:32} {run.created_at:22} {run.dataset.version:10} "
                f"{str(run.config.split):6} {','.join(run.config.kinds)}"
            )

    @staticmethod
    def _resolve(store: RunStore, base: str | None, target: str | None) -> tuple[ExperimentRun, ExperimentRun]:
        if base and target:
            return store.load(base), store.load(target)

        runs = store.latest(2)
        if len(runs) < 2:
            raise SystemExit("need two runs to compare; pass <base> <target> or run the benchmark twice")
        # latest() is newest-first: runs[0] is the target, runs[1] the base.
        return runs[1], runs[0]

    @staticmethod
    def _compare(base: ExperimentRun, target: ExperimentRun, *, force: bool) -> None:
        problems = CompatibilityGuard.issues(base, target)
        if problems and not force:
            print("REFUSED: runs are not comparable:")
            for problem in problems:
                print(f"  - {problem}")
            print("\nUse --force to compare anyway.")
            return

        print(f"base  : {base.run_id}  ({base.created_at})")
        print(f"target: {target.run_id}  ({target.created_at})")
        if problems:
            print("\nWARNING: comparing incompatible runs (forced):")
            for problem in problems:
                print(f"  - {problem}")
        print()

        base_results = {r.strategy: r for r in base.results}
        for result in target.results:
            other = base_results.get(result.strategy)
            if other is None:
                print(f"{result.strategy}: not present in base run")
                continue
            common_k = sorted(set(result.metrics) & set(other.metrics))
            for k in common_k:
                print(f"== {result.strategy}  (k={k}) ==")
                print(f"  {'metric':18} {'base':>10} {'target':>10} {'delta':>10}")
                for column in DELTA_COLUMNS:
                    before = other.metrics[k].get(column)
                    after = result.metrics[k].get(column)
                    if before is None or after is None:
                        continue
                    delta = after - before
                    flag = "  *" if abs(delta) > 0.0 else ""
                    print(
                        f"  {column:18} {before:>10.4f} {after:>10.4f} {delta:>+10.4f}{flag}"
                    )
                print()

            CompareCli._print_operational_delta(result, other)

    @staticmethod
    def _print_operational_delta(result, other) -> None:
        """Print the operational metrics side by side when both runs have them."""
        if not result.operational or not other.operational:
            return
        print(f"== {result.strategy}  (operational) ==")
        print(f"  {'metric':22} {'base':>12} {'target':>12} {'delta':>12}")
        for column in OPERATIONAL_DELTA_COLUMNS:
            before = other.operational.get(column)
            after = result.operational.get(column)
            if before is None or after is None:
                continue
            delta = after - before
            flag = "  *" if abs(delta) > 0.0 else ""
            print(f"  {column:22} {before:>12.3f} {after:>12.3f} {delta:>+12.3f}{flag}")
        print()


if __name__ == "__main__":
    CompareCli.main()
