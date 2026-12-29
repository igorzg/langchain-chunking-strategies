"""Experiment provenance: versioned, reproducible benchmark runs.

A benchmark result is only meaningful next to the conditions that produced it.
``ExperimentRun`` captures those conditions — dataset fingerprint, dependency
versions, embedding model, retrieval configuration — and the raw per-query
results, so two runs can be compared months apart and an incompatible comparison
is refused rather than silently mixed.

Pieces:

- :class:`DatasetInfo` — version and SHA-256 of the evaluation dataset.
- :class:`EnvironmentInfo` — Python, platform and package versions.
- :class:`ExperimentConfig` — the knobs: kinds, split, ks, seed, resamples,
  embedding model, Qdrant endpoint.
- :class:`StrategyResult` — one strategy's metrics and raw per-query details
  at each ``k``.
- :class:`ExperimentRun` — the whole thing, with a deterministic ``run_id``.
- :class:`RunRecorder` — builds and writes a run (JSON + CSV).
- :class:`RunStore` — lists and loads saved runs.
- :class:`CompatibilityGuard` — says whether two runs may be compared.
"""

from __future__ import annotations

import csv
import hashlib
import re
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from .configfile import ConfigFile

# Packages whose versions affect a benchmark result.
TRACKED_PACKAGES: tuple[str, ...] = (
    "chunking-core",
    "langchain-core",
    "langchain-text-splitters",
    "langchain-qdrant",
    "langchain-ollama",
    "qdrant-client",
    "tiktoken",
    "tokenizers",
)

_RUN_ID = re.compile(r"^\d{8}T\d{6}Z-[0-9a-f]{8}(-r\d+)?$")

METRIC_COLUMNS: tuple[str, ...] = (
    "queries",
    "hit_rate",
    "recall",
    "precision",
    "mrr",
    "ndcg",
    "map",
    "mean_rank",
    "retrieved_tokens",
)

OPERATIONAL_COLUMNS: tuple[str, ...] = (
    "chunks",
    "tokens_avg",
    "index_seconds",
    "index_chunks_per_s",
    "query_latency_mean_ms",
    "query_latency_p95_ms",
    "peak_rss_mb",
    "storage_points",
)


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_versions() -> dict[str, str]:
    """Read installed versions for the tracked packages."""
    versions: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


@dataclass(frozen=True)
class DatasetInfo:
    """Fingerprint of the evaluation dataset used by a run.

    Attributes:
        path: Dataset file path, relative to the repository root when possible.
        version: The dataset's declared version.
        sha256: SHA-256 of the dataset file, so an edited dataset is detected.
        queries: Number of queries in the dataset.
        name: Dataset name (e.g. ``demo``).
        purpose: Dataset purpose (``demo``, ``development``, ``research``).
    """

    path: str
    version: str
    sha256: str
    queries: int
    name: str = ""
    purpose: str = ""

    @classmethod
    def from_file(
        cls, path: str | Path, query_count: int | None = None, *, name: str = "", purpose: str = ""
    ) -> "DatasetInfo":
        """Build a fingerprint from the queries file."""
        resolved = Path(path).resolve()
        raw = ConfigFile.read(resolved)
        if isinstance(raw, dict):
            version = str(raw.get("version", "unknown"))
            entries = raw.get("queries", [])
            name = name or str(raw.get("name", ""))
        else:
            version = "unknown"
            entries = raw
        return cls(
            path=resolved.name,
            version=version,
            sha256=_sha256_of(resolved),
            queries=query_count if query_count is not None else len(entries),
            name=name,
            purpose=purpose,
        )

    @classmethod
    def from_dataset(cls, dataset, query_count: int | None = None) -> "DatasetInfo":
        """Fingerprint a :class:`~chunking_core.dataset.BenchmarkDataset`."""
        meta = dataset.metadata()
        return cls.from_file(
            dataset.queries_path, query_count=query_count, name=meta.name, purpose=meta.purpose
        )


@dataclass(frozen=True)
class EnvironmentInfo:
    """Execution environment of a run.

    Attributes:
        python: The Python version.
        platform: ``platform.platform()`` string.
        packages: Tracked package versions at run time.
        git_commit: Repository HEAD commit SHA when known, else empty.
        git_dirty: Whether the working tree had uncommitted changes.
    """

    python: str
    platform: str
    packages: dict[str, str]
    git_commit: str = ""
    git_dirty: bool = False

    @staticmethod
    def _git_state() -> tuple[str, bool]:
        """Return ``(HEAD SHA, dirty)`` without importing git tooling."""
        import subprocess

        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            return commit, bool(status)
        except Exception:
            return "", False

    @classmethod
    def capture(cls) -> "EnvironmentInfo":
        """Snapshot the current environment."""
        commit, dirty = cls._git_state()
        return cls(
            python=sys.version.split()[0],
            platform=platform.platform(),
            packages=_package_versions(),
            git_commit=commit,
            git_dirty=dirty,
        )


@dataclass(frozen=True)
class ExperimentConfig:
    """The knobs that define what a run measured.

    Attributes:
        kinds: Corpus kinds included in the benchmark.
        split: Evaluation split, or ``None`` for all.
        ks: Retrieval depths scored.
        seed: Bootstrap RNG seed.
        resamples: Bootstrap resampling count.
        embedding_model: Embedding model identifier.
        embedding_provider: Provider kind that served the embeddings (ollama, openai-compatible).
        embedding_model_digest: Ollama digest of the embedding model, when known.
        embedding_provider: Provider kind that served the embeddings.
        embedding_base_url: Embedding service endpoint.
        profile: Benchmark profile name (demo, development, research).
        qdrant_url: Vector store endpoint.
        collection_prefix: Collection name prefix.
    """

    kinds: list[str]
    split: str | None
    ks: list[int]
    seed: int
    resamples: int
    embedding_model: str
    embedding_base_url: str
    qdrant_url: str
    collection_prefix: str
    embedding_model_digest: str = ""
    embedding_provider: str = ""
    profile: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain dict."""
        return {
            "kinds": list(self.kinds),
            "split": self.split,
            "ks": list(self.ks),
            "seed": self.seed,
            "resamples": self.resamples,
            "embedding_model": self.embedding_model,
            "embedding_base_url": self.embedding_base_url,
            "qdrant_url": self.qdrant_url,
            "collection_prefix": self.collection_prefix,
            "embedding_model_digest": self.embedding_model_digest,
            "embedding_provider": self.embedding_provider,
            "profile": self.profile,
        }


@dataclass
class StrategyResult:
    """One strategy's results at every scored depth.

    Attributes:
        strategy: Display name.
        note: Caveat shown next to the strategy, if any.
        metrics: Mapping of ``k`` to the aggregate metric dict.
        details: Mapping of ``k`` to the raw per-query detail list.
        operational: The strategy's operational metrics (``OperationalMetrics.to_dict()``),
            an empty dict when not measured.
        params: The strategy's chunking parameters (chunk size, overlap, extras).
    """

    strategy: str
    note: str = ""
    metrics: dict[int, dict[str, Any]] = field(default_factory=dict)
    details: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    operational: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "strategy": self.strategy,
            "note": self.note,
            "metrics": {str(k): v for k, v in sorted(self.metrics.items())},
            "details": {str(k): v for k, v in sorted(self.details.items())},
            "operational": dict(self.operational),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyResult":
        """Rebuild a result from its serialised form."""
        return cls(
            strategy=data["strategy"],
            note=data.get("note", ""),
            metrics={int(k): v for k, v in data.get("metrics", {}).items()},
            details={int(k): v for k, v in data.get("details", {}).items()},
            operational=data.get("operational", {}),
            params=data.get("params", {}),
        )


@dataclass
class ExperimentRun:
    """A complete, reproducible benchmark run.

    Attributes:
        run_id: Deterministic identifier: UTC timestamp plus a hash of the
            dataset fingerprint and configuration, so identical conditions
            produce the same suffix.
        created_at: UTC timestamp of the run.
        dataset: Dataset fingerprint.
        environment: Environment snapshot.
        config: Experiment configuration.
        results: One :class:`StrategyResult` per strategy.
    """

    run_id: str
    created_at: str
    dataset: DatasetInfo
    environment: EnvironmentInfo
    config: ExperimentConfig
    results: list[StrategyResult] = field(default_factory=list)
    finished_at: str = ""
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    documents: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the whole run as a JSON-serialisable dict."""
        return {
            "schema": "chunking-run",
            "version": "1.0.0",
            "run_id": self.run_id,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "warnings": list(self.warnings),
            "documents": self.documents,
            "dataset": {
                "path": self.dataset.path,
                "version": self.dataset.version,
                "sha256": self.dataset.sha256,
                "queries": self.dataset.queries,
                "name": self.dataset.name,
                "purpose": self.dataset.purpose,
            },
            "environment": {
                "python": self.environment.python,
                "platform": self.environment.platform,
                "packages": dict(self.environment.packages),
                "git_commit": self.environment.git_commit,
                "git_dirty": self.environment.git_dirty,
            },
            "config": self.config.to_dict(),
            "results": [result.to_dict() for result in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentRun":
        """Rebuild a run from :meth:`to_dict` output."""
        dataset = data["dataset"]
        env = data["environment"]
        cfg = data["config"]
        return cls(
            run_id=data["run_id"],
            created_at=data["created_at"],
            dataset=DatasetInfo(**dataset),
            environment=EnvironmentInfo(
                python=env["python"],
                platform=env["platform"],
                packages=env.get("packages", {}),
                git_commit=env.get("git_commit", ""),
                git_dirty=bool(env.get("git_dirty", False)),
            ),
            config=ExperimentConfig(**cfg),
            results=[StrategyResult.from_dict(r) for r in data.get("results", [])],
            finished_at=data.get("finished_at", ""),
            duration_seconds=float(data.get("duration_seconds", 0.0)),
            warnings=list(data.get("warnings", [])),
            documents=int(data.get("documents", 0)),
        )


class RunRecorder:
    """Builds an :class:`ExperimentRun` and writes it to disk.

    Writes two files per run: ``<run_id>.json`` holding the full record
    (including raw per-query details), and ``<run_id>.csv`` holding one flat
    row per strategy and depth for spreadsheets.
    """

    def __init__(self, runs_dir: str | Path) -> None:
        """Initialise the recorder.

        Args:
            runs_dir: Directory the run files are written to. Created on save.
        """
        self.runs_dir = Path(runs_dir)

    @staticmethod
    def make_run_id(
        dataset: DatasetInfo, config: ExperimentConfig, suffix: str = ""
    ) -> str:
        """Derive a deterministic run identifier.

        Args:
            dataset: Dataset fingerprint.
            config: Experiment configuration.
            suffix: Optional disambiguator, e.g. ``"-r1"`` for the second of
                several repeated runs. Empty for a single run.

        Returns:
            ``<UTC timestamp>-<8-char hash><suffix>`` where the hash covers the
            dataset fingerprint and the configuration, so two runs with
            identical conditions share the same hash.
        """
        payload = json.dumps(
            {"dataset": dataset.sha256, "config": config.to_dict()}, sort_keys=True
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
        return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{digest}{suffix}"

    def record(
        self,
        *,
        dataset: DatasetInfo,
        config: ExperimentConfig,
        results: list[StrategyResult],
        environment: EnvironmentInfo | None = None,
        duration_seconds: float = 0.0,
        warnings: list[str] | None = None,
        documents: int = 0,
        suffix: str = "",
    ) -> ExperimentRun:
        """Assemble a run record (without writing it).

        Args:
            dataset: Dataset fingerprint.
            config: Experiment configuration.
            results: Per-strategy results.
            environment: Environment snapshot; captured when omitted.
            duration_seconds: Total wall time of the run, when known.
            warnings: Non-fatal warnings raised during the run.
            documents: Number of corpus documents.
            suffix: Optional run-id disambiguator (repeated runs).
        """
        env = environment or EnvironmentInfo.capture()
        now = _utc_now()
        return ExperimentRun(
            run_id=self.make_run_id(dataset, config, suffix),
            created_at=now,
            dataset=dataset,
            environment=env,
            config=config,
            results=results,
            finished_at=now,
            duration_seconds=duration_seconds,
            warnings=list(warnings or []),
            documents=documents,
        )

    def save(self, run: ExperimentRun) -> Path:
        """Write the run's JSON and CSV files; return the JSON path."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.runs_dir / f"{run.run_id}.json"
        json_path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")

        csv_path = self.runs_dir / f"{run.run_id}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["run_id", "strategy", "k", *METRIC_COLUMNS, *OPERATIONAL_COLUMNS, "note"]
            )
            for result in run.results:
                for k, metrics in sorted(result.metrics.items()):
                    writer.writerow(
                        [
                            run.run_id,
                            result.strategy,
                            k,
                            *[metrics.get(col, "") for col in METRIC_COLUMNS],
                            *[result.operational.get(col, "") for col in OPERATIONAL_COLUMNS],
                            result.note,
                        ]
                    )
        return json_path


class RunStore:
    """Lists and loads persisted experiment runs."""

    def __init__(self, runs_dir: str | Path) -> None:
        """Initialise the store.

        Args:
            runs_dir: Directory holding ``<run_id>.json`` files.
        """
        self.runs_dir = Path(runs_dir)

    def list_ids(self) -> list[str]:
        """Return run IDs, newest first.

        Only files whose name matches the run-id pattern are returned, so
        other JSON (such as a RAG evaluation report) in the same directory is
        not mistaken for a run record.
        """
        if not self.runs_dir.is_dir():
            return []
        return sorted(
            (path.stem for path in self.runs_dir.glob("*.json") if _RUN_ID.match(path.stem)),
            reverse=True,
        )

    def load(self, run_id: str) -> ExperimentRun:
        """Load a run by ID.

        Args:
            run_id: The run identifier (file stem).

        Returns:
            The decoded :class:`ExperimentRun`.

        Raises:
            FileNotFoundError: If no such run exists.
        """
        path = self.runs_dir / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"run not found: {run_id}")
        return ExperimentRun.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def latest(self, n: int = 1) -> list[ExperimentRun]:
        """Load the newest ``n`` runs."""
        return [self.load(run_id) for run_id in self.list_ids()[:n]]


class CompatibilityGuard:
    """Refuses comparisons between runs that measured different things."""

    @staticmethod
    def issues(a: ExperimentRun, b: ExperimentRun) -> list[str]:
        """Return why two runs are not comparable (empty when they are).

        Runs are comparable when they use the same dataset (version and
        checksum), the same corpus kinds and the same evaluation split. A
        different seed or resample count is allowed — it changes precision of
        intervals, not what was measured — and so is a different ``k`` as long
        as they share at least one depth.
        """
        problems: list[str] = []
        if a.dataset.version != b.dataset.version:
            problems.append(
                f"dataset version differs: {a.dataset.version} vs {b.dataset.version}"
            )
        if a.dataset.sha256 != b.dataset.sha256:
            problems.append("dataset content differs (sha256 mismatch)")
        if sorted(a.config.kinds) != sorted(b.config.kinds):
            problems.append(
                f"corpus kinds differ: {sorted(a.config.kinds)} vs {sorted(b.config.kinds)}"
            )
        if a.config.split != b.config.split:
            problems.append(f"split differs: {a.config.split} vs {b.config.split}")
        if not set(a.config.ks) & set(b.config.ks):
            problems.append(
                f"no common retrieval depth: {a.config.ks} vs {b.config.ks}"
            )
        return problems

    @staticmethod
    def require_compatible(a: ExperimentRun, b: ExperimentRun) -> None:
        """Raise if two runs may not be compared.

        Raises:
            ValueError: With the reasons the comparison is refused.
        """
        problems = CompatibilityGuard.issues(a, b)
        if problems:
            raise ValueError(
                "runs are not comparable:\n  " + "\n  ".join(problems)
            )
