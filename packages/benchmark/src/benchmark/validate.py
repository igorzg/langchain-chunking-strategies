"""Validate LLM judge scores against human labels and apply human grades.

``chunking-validate`` reads a RAG evaluation report (``chunking-rag-eval --judge
llm --json ...``) and a human labels file (see ``chunking_core.annotation``),
then prints agreement per dimension (n, MAE, exact-match rate, Pearson r).
It can also write the dataset with human relevance grades applied.

Usage::

    uv run chunking-validate --rag-report runs/rag-llm.json --labels datasets/demo/annotations/human_labels.yaml
    uv run chunking-validate --apply-grades --dataset datasets/demo/queries.yaml --labels datasets/demo/annotations/human_labels.yaml --out /tmp/annotated.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chunking_core.configfile import ConfigFile

from chunking_core.annotation import (
    AnnotationStore,
    JudgeAgreement,
    LabelDrafts,
    RelevanceApplier,
    llm_verdicts_from_report,
)


class ValidateCli:
    """Parses the validate command line and prints agreement / applies grades."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="Compare LLM judge verdicts with human labels; apply human relevance grades.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("--rag-report", default=None, help="RAG evaluation JSON with LLM verdicts")
        self._parser.add_argument("--labels", default=None, help="human labels JSON (AnnotationStore)")
        self._parser.add_argument("--apply-grades", action="store_true", help="write the dataset with human grades")
        self._parser.add_argument(
            "--write-draft",
            default=None,
            help="write a model-drafted labels file to this path (not human labels)",
        )
        self._parser.add_argument("--dataset", default=None, help="dataset name or path (default demo)")
        self._parser.add_argument("--out", default=None, help="where to write the grade-applied dataset")

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()

        if args.write_draft:
            dataset_path = self._dataset_path(args.dataset)
            payload = LabelDrafts.write(args.write_draft, dataset_path, args.rag_report)
            print(
                f"model-drafted labels written: {args.write_draft} "
                f"({len(payload['grades'])} queries graded, {len(payload['verdicts'])} verdicts) — "
                "NOT human labels"
            )
            return

        if not args.labels:
            self._parser.error("--labels is required unless --write-draft is used")
        store = AnnotationStore(args.labels)
        if args.rag_report:
            self._report_agreement(args.rag_report, store)
        if args.apply_grades:
            self._apply(self._dataset_path(args.dataset), store, args.out)

    @staticmethod
    def _dataset_path(spec: str | None) -> str:
        """Resolve a dataset name/path (default demo) to its queries file."""
        from chunking_core import BenchmarkDataset

        return str(BenchmarkDataset.open(spec).queries_path)

    @staticmethod
    def _report_agreement(report_path: str, store: AnnotationStore) -> None:
        if store.source != "human":
            print(
                f"WARNING: the labels file is {store.source!r}, not human labels; "
                "agreement against a model draft is circular and not validation."
            )
        llm_verdicts = llm_verdicts_from_report(report_path)
        human = store.verdicts
        if not human:
            print("no human verdicts in the labels file; nothing to compare")
            return
        print(f"Judge vs human agreement ({len(llm_verdicts)} LLM verdicts, {len(human)} human):\n")
        print(f"  {'dimension':14} {'n':>3} {'MAE':>7} {'exact':>7} {'pearson':>8}")
        for agreement in JudgeAgreement.compare(llm_verdicts, human):
            pearson = f"{agreement.pearson:8.3f}" if agreement.pearson is not None else f"{'n/a':>8}"
            print(
                f"  {agreement.dimension:14} {agreement.n:>3} {agreement.mae:>7.3f} "
                f"{agreement.exact:>7.1%} {pearson}"
            )
        if sum(a.n for a in JudgeAgreement.compare(llm_verdicts, human)) == 0:
            print("\n  no overlapping query ids between the report and the labels")

    @staticmethod
    def _apply(dataset_path: str, store: AnnotationStore, out: str | None) -> None:
        dataset, counts = RelevanceApplier.apply(dataset_path, store)
        target = Path(out) if out else Path(dataset_path).with_suffix(".annotated.yaml")
        ConfigFile.write(dataset, target)
        print(
            f"\nhuman grades applied: {counts['graded']} of {counts['total']} passages "
            f"in {counts['queries']} queries -> {target}"
        )
