"""Benchmark datasets as a first-class, switchable abstraction.

Every dataset — including the built-in demo — uses one directory layout::

    datasets/<name>/
      manifest.yaml        name, version, license, provenance, purpose, kinds
      documents/           corpus files (md, py, html, json, yaml, csv, xml, pdf, docx, ...)
      queries.yaml         queries with graded relevant passages
      relevance.yaml       optional external relevance grades
      annotations/         optional human label files (human_labels.yaml)

Configuration is YAML (``.json`` is still read as a fallback); the files under
``documents/`` are content and keep their own format.

``BenchmarkDataset`` is the only way documents and queries are loaded; the same
benchmark engine runs on any dataset directory without code changes::

    dataset = BenchmarkDataset.open("demo")     # or open() for datasets/<CHUNKING_DATASET>
    dataset.load_documents()
    dataset.load_queries(split="test")
    dataset.validate()

Profiles (:data:`PROFILES`) set how a dataset is used and what a report may
claim: ``demo`` is illustrative, ``development`` is for tuning, ``research`` is
for comparative evaluation.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from langchain_core.documents import Document

from .configfile import ConfigFile
from .evaluate import EvaluationCase, RelevantPassage
from .parsers import ParserRegistry

_WHITESPACE = re.compile(r"\s+")

#: file suffix -> kind tag for datasets that do not declare a kind map in the manifest.
#: Binary formats (pdf, docx) are parsed by ParserRegistry; structured text
#: formats (csv, json, yaml, xml) get their own kind; unknown suffixes are "text".
SUFFIX_KINDS: dict[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".log": "text",
    ".py": "python",
    ".js": "code",
    ".jsx": "code",
    ".ts": "code",
    ".tsx": "code",
    ".java": "code",
    ".go": "code",
    ".rs": "code",
    ".rb": "code",
    ".c": "code",
    ".h": "code",
    ".cpp": "code",
    ".hpp": "code",
    ".sh": "code",
    ".sql": "code",
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    ".json": "json",
    ".jsonl": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".csv": "csv",
    ".tsv": "csv",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".tex": "tex",
    ".org": "org",
    ".pdf": "pdf",
    ".docx": "docx",
}


@dataclass(frozen=True)
class DatasetMetadata:
    """What a dataset says about itself.

    Attributes:
        name: Dataset name, e.g. ``demo``.
        version: Dataset version string.
        schema: Schema tag from the queries file (e.g. ``chunking-eval``).
        license: Licence for the dataset content; ``"unspecified"`` when unknown.
        provenance: How the data and its relevance labels were produced.
        purpose: ``demo``, ``development`` or ``research``.
        description: One-line summary.
        kinds: Kind tag per document filename, when declared.
    """

    name: str
    version: str
    schema: str = "chunking-eval"
    license: str = "unspecified"
    provenance: str = ""
    purpose: str = "demo"
    description: str = ""
    kinds: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the metadata as a plain dict."""
        return {
            "name": self.name,
            "version": self.version,
            "schema": self.schema,
            "license": self.license,
            "provenance": self.provenance,
            "purpose": self.purpose,
            "description": self.description,
            "kinds": dict(self.kinds),
        }


@dataclass(frozen=True)
class DatasetValidation:
    """Result of validating a dataset: blocking errors and non-blocking warnings.

    Attributes:
        errors: Problems that make the dataset unusable (missing file,
            duplicate ids, a passage found in no document).
        warnings: Suspicious but valid conditions (missing expected answer,
            a query whose kind has no documents).
    """

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when there are no blocking errors."""
        return not self.errors

    def summary(self) -> str:
        """One-line description of the validation result."""
        if self.ok:
            return f"ok ({len(self.warnings)} warning(s))"
        return f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"


@dataclass(frozen=True)
class BenchmarkProfile:
    """How a dataset is being used, and what a report may claim from it.

    Attributes:
        name: Profile key.
        label: Heading printed on reports.
        purpose: What the run is for.
        split: Default evaluation split for this profile.
        claim: What the results may conclude.
        repetition: Default repeats hint (demo 1, development 1, research 3).
    """

    name: str
    label: str
    purpose: str
    split: str
    claim: str
    repetition: int = 1


#: The three benchmark profiles: demo (fast, illustrative), development
#: (tuning), research (comparative, multiple repeats).
PROFILES: dict[str, BenchmarkProfile] = {
    "demo": BenchmarkProfile(
        name="demo",
        label="Demo benchmark",
        purpose="functional validation and demonstration",
        split="test",
        claim="Results: illustrative. Generalization: not established.",
    ),
    "development": BenchmarkProfile(
        name="development",
        label="Development benchmark",
        purpose="tuning and comparing strategies on a development split",
        split="dev",
        claim="Results: for tuning only; not a final claim.",
    ),
    "research": BenchmarkProfile(
        name="research",
        label="Research benchmark",
        purpose="comparative evaluation on an independently validated dataset",
        split="test",
        claim="Results: statistical comparison; generalization depends on dataset coverage.",
        repetition=3,
    ),
}


class BenchmarkDataset:
    """One benchmark dataset: documents, queries, optional relevance and manifest.

    Layout: ``<root>/documents``, ``<root>/queries.json``, optional
    ``manifest.json`` and ``relevance.json``.

    Args:
        root: Dataset directory.
        documents_dir: Directory name holding the documents (under ``root``).
        queries_file: Queries file name (under ``root``); ``queries.yaml`` by
            default, falling back to ``queries.yml`` and ``queries.json``.
        manifest_file: Manifest file name (under ``root``), same resolution.
        relevance_file: Optional external relevance file name, same resolution.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        documents_dir: str = "documents",
        queries_file: str = "queries.yaml",
        manifest_file: str = "manifest.yaml",
        relevance_file: str = "relevance.yaml",
    ) -> None:
        self.root = Path(root).resolve()
        self._documents_dir = documents_dir
        self._queries_file = queries_file
        self._manifest_file = manifest_file
        self._relevance_file = relevance_file

    # ---- construction -------------------------------------------------------

    @classmethod
    def open(cls, spec: str | None = None) -> "BenchmarkDataset":
        """Resolve a dataset by name, path, or the environment default.

        Resolution: explicit ``spec`` (a path, or a name in ``datasets/``),
        then ``CHUNKING_DATASET``, then the built-in ``datasets/demo``.

        Args:
            spec: Dataset name or path. ``None`` uses the environment.

        Returns:
            A :class:`BenchmarkDataset`.

        Raises:
            FileNotFoundError: If the dataset cannot be found.
        """
        name = spec or os.environ.get("CHUNKING_DATASET") or "demo"
        candidate = Path(name).expanduser()
        if candidate.exists():
            return cls._from_path(candidate)
        found = _find_dataset_dir(name)
        if found is not None:
            return cls(found)
        raise FileNotFoundError(
            f"dataset {name!r} not found (looked for a path and datasets/{name})"
        )

    @classmethod
    def default(cls) -> "BenchmarkDataset":
        """Return the built-in ``datasets/demo`` dataset."""
        return cls.open("demo")

    @classmethod
    def _from_path(cls, path: Path) -> "BenchmarkDataset":
        if path.is_file():
            return cls(path.parent, queries_file=path.name)
        return cls(path)

    # ---- paths --------------------------------------------------------------

    @property
    def documents_directory(self) -> Path:
        """Directory holding the dataset documents."""
        return self.root / self._documents_dir

    def _resolved(self, filename: str) -> Path:
        """Resolve a config file name to ``.yaml``/``.yml``/``.json``."""
        explicit = self.root / filename
        if explicit.is_file():
            return explicit
        return ConfigFile.resolve(self.root, Path(filename).stem)

    @property
    def queries_path(self) -> Path:
        """Path to the queries file (``.yaml``, ``.yml`` or ``.json``)."""
        return self._resolved(self._queries_file)

    @property
    def relevance_path(self) -> Path:
        """Path to the optional external relevance file."""
        return self._resolved(self._relevance_file)

    @property
    def manifest_path(self) -> Path:
        """Path to the optional manifest file."""
        return self._resolved(self._manifest_file)

    # ---- metadata -----------------------------------------------------------

    def metadata(self) -> DatasetMetadata:
        """Read the dataset's self-description (manifest, else queries header)."""
        manifest: dict[str, Any] = {}
        if self.manifest_path.is_file():
            manifest = ConfigFile.read(self.manifest_path) or {}
        header: dict[str, Any] = {}
        if self.queries_path.is_file():
            raw = ConfigFile.read(self.queries_path)
            if isinstance(raw, dict):
                header = {k: v for k, v in raw.items() if k != "queries"}
        return DatasetMetadata(
            name=str(manifest.get("name") or header.get("name") or self.root.name),
            version=str(manifest.get("version") or header.get("version") or "unknown"),
            schema=str(manifest.get("schema") or header.get("schema") or "chunking-eval"),
            license=str(manifest.get("license") or "unspecified"),
            provenance=str(manifest.get("provenance") or header.get("provenance") or ""),
            purpose=str(manifest.get("purpose") or "demo"),
            description=str(manifest.get("description") or ""),
            kinds=dict(manifest.get("kinds") or {}),
        )

    # ---- loading ------------------------------------------------------------

    def load_documents(self, kinds: list[str] | None = None) -> list[Document]:
        """Parse the dataset documents, tagged with ``source`` and ``kind``.

        Kinds come from the manifest's ``kinds`` map when present, otherwise
        from the file suffix (:data:`SUFFIX_KINDS`). Documents are read through
        :class:`ParserRegistry` so PDF and text files both work.

        Args:
            kinds: Restrict to these kinds, case-insensitively. ``None`` loads all.

        Returns:
            One document per file.
        """
        directory = self.documents_directory
        if not directory.is_dir():
            return []
        metadata = self.metadata()
        registry = ParserRegistry.default()
        wanted = {kind.lower() for kind in kinds} if kinds else None

        documents: list[Document] = []
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            kind = metadata.kinds.get(path.name) or SUFFIX_KINDS.get(path.suffix.lower(), "text")
            if wanted and kind not in wanted:
                continue
            documents.append(
                Document(
                    page_content=registry.parse(path),
                    metadata={
                        "source": path.name,
                        "kind": kind,
                        "parser": registry.parser_name(path),
                    },
                )
            )
        return documents

    def load_queries(self, split: str | None = None, kinds: list[str] | None = None) -> list[EvaluationCase]:
        """Load evaluation cases from ``queries.yaml``.

        Accepts the current schema (``relevant_passages`` with ``text``/``grade``/``id``)
        and the legacy flat list / ``passage(s)`` form.

        When an external ``relevance.yaml`` is present, its grades override the
        grades embedded in ``queries.yaml`` for the same ``(query_id, passage_id)``
        pairs — so scoring (graded NDCG) uses the external labels.

        Args:
            split: Restrict to one split (``train``/``dev``/``test``). ``None`` loads all.
            kinds: Restrict to these corpus kinds. ``None`` loads all.

        Returns:
            The cases, in file order.
        """
        raw = ConfigFile.read(self.queries_path)
        entries = raw.get("queries", []) if isinstance(raw, dict) else raw
        cases = [_case_from_item(item, index) for index, item in enumerate(entries, 1)]
        cases = self._apply_external_relevance(cases)
        if kinds:
            wanted = {kind.lower() for kind in kinds}
            cases = [case for case in cases if case.kind in wanted]
        if split:
            cases = [case for case in cases if case.split == split]
        return cases

    def _external_relevance(self) -> dict[str, dict[str, int]]:
        """Read ``relevance.yaml`` as ``query_id -> passage_id -> grade``, or {}."""
        if not self.relevance_path.is_file():
            return {}
        external = ConfigFile.read(self.relevance_path) or {}
        return {
            str(query_id): {str(passage_id): int(grade) for passage_id, grade in grades.items()}
            for query_id, grades in external.items()
        }

    def _apply_external_relevance(self, cases: list[EvaluationCase]) -> list[EvaluationCase]:
        """Override passage grades with the external relevance file, by passage id."""
        external = self._external_relevance()
        if not external:
            return cases
        merged: list[EvaluationCase] = []
        for case in cases:
            overrides = external.get(case.query_id)
            if not overrides or not case.passages:
                merged.append(case)
                continue
            passages = tuple(
                replace(passage, grade=overrides.get(passage.id, passage.grade))
                if passage.id in overrides
                else passage
                for passage in case.passages
            )
            merged.append(replace(case, passages=passages))
        return merged

    def load_relevance(self) -> dict[str, dict[str, int]]:
        """Return graded relevance: ``query_id -> passage_id -> grade``.

        Starts from the grades embedded in ``queries.json`` and lets an external
        ``relevance.json`` (same shape) override them, so a dataset can carry
        human labels separately from the query file.

        Returns:
            Relevance grades per query and passage.
        """
        grades: dict[str, dict[str, int]] = {}
        if self.queries_path.is_file():
            raw = ConfigFile.read(self.queries_path)
            entries = raw.get("queries", []) if isinstance(raw, dict) else raw
            for item in entries:
                qid = item.get("query_id", "")
                passages = item.get("relevant_passages") or []
                if not qid or not passages:
                    continue
                grades[qid] = {
                    str(passage.get("id", "")): int(passage.get("grade", 2))
                    for passage in passages
                    if passage.get("id")
                }
        if self.relevance_path.is_file():
            external = ConfigFile.read(self.relevance_path) or {}
            for qid, passage_grades in external.items():
                grades.setdefault(qid, {}).update(
                    {str(pid): int(grade) for pid, grade in passage_grades.items()}
                )
        return grades

    # ---- validation ---------------------------------------------------------

    def validate(self) -> DatasetValidation:
        """Check the dataset is coherent and usable.

        Errors: missing queries or documents, duplicate query ids or questions,
        a query without passages, duplicate passage ids, a passage that appears
        in no document of its kind, unknown split.

        Warnings: a query with no expected answer, a query kind with no
        documents, a missing manifest, a ``relevance.yaml`` entry naming an
        unknown query or passage id.
        """
        errors: list[str] = []
        warnings: list[str] = []

        if not self.queries_path.is_file():
            return DatasetValidation(errors=(f"queries file missing: {self.queries_path}",))
        if not self.documents_directory.is_dir():
            errors.append(f"documents directory missing: {self.documents_directory}")
        if not self.manifest_path.is_file():
            warnings.append("no manifest.yaml: licence and provenance come from the queries header")

        documents = self.load_documents()
        if not documents:
            errors.append("no documents found")

        by_kind: dict[str, str] = {}
        by_source: dict[str, str] = {}
        for document in documents:
            kind = document.metadata.get("kind", "")
            source = document.metadata.get("source", "")
            normalized = _WHITESPACE.sub(" ", document.page_content)
            by_kind[kind] = by_kind.get(kind, "") + " " + normalized
            if source:
                by_source[source] = normalized

        raw = ConfigFile.read(self.queries_path)
        entries = raw.get("queries", []) if isinstance(raw, dict) else raw
        if not entries:
            errors.append("no queries in queries file")

        seen_ids: set[str] = set()
        seen_questions: set[str] = set()
        seen_passage_ids: set[str] = set()
        for index, item in enumerate(entries):
            qid = item.get("query_id", f"#{index}")
            if qid in seen_ids:
                errors.append(f"duplicate query_id: {qid}")
            seen_ids.add(qid)
            question = item.get("question", "").strip()
            if not question:
                errors.append(f"{qid}: empty question")
            elif question in seen_questions:
                errors.append(f"duplicate question: {question!r}")
            seen_questions.add(question)

            if item.get("split", "dev") not in ("train", "dev", "test"):
                errors.append(f"{qid}: unknown split {item.get('split')!r}")
            if not item.get("expected_answer"):
                warnings.append(f"{qid}: no expected_answer")
            kind = item.get("kind", "")
            if kind and by_kind and kind not in by_kind:
                warnings.append(f"{qid}: kind {kind!r} has no documents")
            # A query may name the documents its answer draws on (cross-document
            # queries); its passages are checked against those, else its kind.
            sources = list(item.get("source_document_ids") or item.get("answer_sources") or [])
            haystack = (
                " ".join(by_source.get(source, "") for source in sources)
                if sources
                else by_kind.get(kind, "")
            )

            passages = item.get("relevant_passages") or (
                [{"text": item["passage"]}] if "passage" in item else item.get("passages", [])
            )
            if not passages:
                errors.append(f"{qid}: no relevant passages")
            for passage in passages:
                text = passage["text"] if isinstance(passage, dict) else str(passage)
                pid = passage.get("id", "") if isinstance(passage, dict) else ""
                if pid:
                    if pid in seen_passage_ids:
                        errors.append(f"duplicate passage id: {pid}")
                    seen_passage_ids.add(pid)
                normalized = _WHITESPACE.sub(" ", text).strip()
                if haystack and normalized and normalized not in haystack:
                    where = ", ".join(sources) if sources else f"{kind} documents"
                    errors.append(f"{qid}: passage not found in {where}: {text[:60]!r}")

        external = self._external_relevance()
        if external:
            known_ids = {passage.get("id") for item in entries for passage in (item.get("relevant_passages") or []) if isinstance(passage, dict)}
            known_queries = {item.get("query_id") for item in entries}
            for query_id, grades in external.items():
                if query_id not in known_queries:
                    warnings.append(f"relevance.yaml: unknown query_id {query_id!r}")
                    continue
                for passage_id in grades:
                    if passage_id not in known_ids:
                        warnings.append(
                            f"relevance.yaml: {query_id}: unknown passage id {passage_id!r}"
                        )

        return DatasetValidation(errors=tuple(errors), warnings=tuple(warnings))


# ---- helpers ---------------------------------------------------------------


def _case_from_item(item: dict, index: int) -> EvaluationCase:
    """Build an :class:`EvaluationCase` from one raw query entry."""
    kind = item.get("kind", "")
    if "relevant_passages" in item:
        passages = tuple(
            RelevantPassage(
                text=entry["text"],
                grade=int(entry.get("grade", 2)),
                id=str(entry.get("id", "")),
            )
            for entry in item["relevant_passages"]
        )
    elif "passages" in item:
        passages = tuple(RelevantPassage(text=text) for text in item["passages"])
    elif "passage" in item:
        passages = (RelevantPassage(text=item["passage"]),)
    else:
        passages = ()
    return EvaluationCase(
        query_id=item.get("query_id", f"q-{index}"),
        question=item["question"],
        passages=passages,
        kind=kind,
        document_type=item.get("document_type", kind),
        difficulty=item.get("difficulty", ""),
        category=item.get("category", item.get("type", "factual")),
        split=item.get("split", "dev"),
        expected_answer=item.get("expected_answer", ""),
        answer_sources=tuple(item.get("answer_sources", ())),
        relevant_passage_ids=tuple(item.get("relevant_passage_ids", ())),
        source_document_ids=tuple(item.get("source_document_ids", ())),
    )


def _find_dataset_dir(name: str) -> Path | None:
    """Locate ``datasets/<name>`` by searching upwards for a ``datasets`` dir."""
    for start in (Path.cwd(), Path(__file__).resolve()):
        anchor = start if start.is_dir() else start.parent
        for parent in (anchor, *anchor.parents):
            candidate = parent / "datasets" / name
            if _has_queries(candidate):
                return candidate
    return None


def _has_queries(directory: Path) -> bool:
    """True when a dataset directory has a queries file (yaml, yml or json)."""
    for suffix in (".yaml", ".yml", ".json"):
        if (directory / f"queries{suffix}").is_file():
            return True
    return False


class DatasetRegistry:
    """Lists and opens the datasets known to the repository."""

    PROFILES = PROFILES

    @staticmethod
    def datasets_root() -> Path | None:
        """The repository ``datasets`` directory, when it exists."""
        for start in (Path.cwd(), Path(__file__).resolve()):
            anchor = start if start.is_dir() else start.parent
            for parent in (anchor, *anchor.parents):
                candidate = parent / "datasets"
                if candidate.is_dir():
                    return candidate
        return None

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Dataset names: every ``datasets/<name>`` containing queries."""
        root = cls.datasets_root()
        if root is None:
            return ()
        return tuple(
            sorted(
                candidate.name
                for candidate in root.iterdir()
                if candidate.is_dir() and _has_queries(candidate)
            )
        )

    @classmethod
    def open(cls, spec: str | None = None) -> BenchmarkDataset:
        """Open a dataset by name or path (delegates to :meth:`BenchmarkDataset.open`)."""
        return BenchmarkDataset.open(spec)

    @classmethod
    def profile(cls, name: str | None = None) -> BenchmarkProfile:
        """Return a benchmark profile by name (default ``demo``)."""
        key = (name or os.environ.get("BENCHMARK_PROFILE") or "demo").lower()
        if key not in PROFILES:
            raise ValueError(
                f"unknown profile {name!r}; choose from: {', '.join(PROFILES)}"
            )
        return PROFILES[key]


def scope_lines(
    profile: BenchmarkProfile,
    metadata: DatasetMetadata,
    *,
    queries: int,
    split: str | None = None,
    k: int | None = None,
    kinds: list[str] | None = None,
) -> list[str]:
    """Format the dataset/profile scope header printed by reports and runners.

    Args:
        profile: The benchmark profile in use.
        metadata: The dataset's metadata.
        queries: Number of queries scored.
        split: Evaluation split, or ``None`` for all.
        k: Retrieval depth, when relevant.
        kinds: Corpus kinds included, when relevant.

    Returns:
        Lines of text naming the dataset, profile and what the result may claim.
    """
    details = [f"{metadata.name} v{metadata.version}", f"{queries} queries"]
    if split:
        details.append(f"split={split}")
    if k is not None:
        details.append(f"k={k}")
    if kinds:
        details.append("kinds=" + ",".join(kinds))
    return [
        f"scope: {profile.label} — dataset {details[0]} ({', '.join(details[1:])})",
        f"  purpose: {profile.purpose}",
        f"  {profile.claim}",
    ]
