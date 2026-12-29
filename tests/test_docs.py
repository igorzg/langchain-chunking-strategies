"""Tests for documentation consistency and generated artifacts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_checks_pass():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_docs.py")],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dataset_stats_generated_file_is_current():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_stats.py"), "--check", "docs/DATASET_STATS.md"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_makefile_declares_documented_targets_and_pipefail():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    for target in (
        "help", "deps", "setup", "up", "test", "chunk", "sweep", "benchmark",
        "compare", "rag-eval", "rag-eval-llm", "report", "ablation", "validate",
        "throughput", "coverage", "test-unit", "test-integration", "datasets",
        "dataset-stats", "docs-check", "late", "down", "clean",
    ):
        assert f"{target}:" in makefile, f"Makefile is missing target {target}"
    assert ".SHELLFLAGS := -o pipefail -c" in makefile


def test_env_example_variables_are_documented():
    import re

    example = set(
        re.findall(
            r"^#?\s*([A-Z][A-Z0-9_]+)\s*=",
            (ROOT / ".env.example").read_text(encoding="utf-8"),
            re.M,
        )
    )
    deployment = (ROOT / "docs/DEPLOYMENT.md").read_text(encoding="utf-8")
    missing = sorted(name for name in example if name not in deployment)
    assert not missing, f"not documented in docs/DEPLOYMENT.md: {missing}"
