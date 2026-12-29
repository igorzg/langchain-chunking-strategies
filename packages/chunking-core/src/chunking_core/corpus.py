"""The demo corpus, loaded as LangChain documents.

``Corpus`` reads ``data/corpus`` and tags every document with the file it
came from and a kind, which is how strategies and evaluation cases stay
aligned: a Markdown-only example loads ``markdown`` documents and is scored
only on ``markdown`` cases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from langchain_core.documents import Document

from .parsers import ParserRegistry


class Corpus:
    """Reads the shared demo corpus from data/corpus.

    Constructing a Corpus is cheap: it only holds a path and resolves the
    directory lazily, so a strategy can own one without touching the disk.
    """

    # filename -> kind tag, used to filter documents and evaluation cases
    FILES: dict[str, str] = {
        "handbook.md": "markdown",
        "billing.py": "python",
        "page.html": "html",
        "records.json": "json",
        "support_notes.txt": "prose",
        "contract.txt": "longform",
        "platform_faq.pdf": "pdf",
        "retrieval_guide.pdf": "guide",
    }
    """Corpus files by name, mapped to the kind tag they carry.

    The kinds are what ``--kinds`` filters on and what evaluation cases are
    tagged with, so adding a file here and matching cases makes it available
    to every example at once.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        """Initialise the corpus.

        Args:
            directory: Explicit corpus directory. When omitted, discovery
                applies at ``resolve_directory`` time.
        """
        self._directory = directory

    @property
    def kinds(self) -> tuple[str, ...]:
        """Every kind present in the corpus, in declaration order."""
        return tuple(self.FILES.values())

    def resolve_directory(self) -> Path:
        """Locate the corpus directory.

        Resolution order: the directory given to the constructor, then
        ``CHUNKING_CORPUS_DIR``, then a search upwards from the working
        directory and from this module for ``data/corpus``.

        Returns:
            The resolved directory.

        Raises:
            FileNotFoundError: If no corpus directory can be found.
        """
        override = self._directory or os.environ.get("CHUNKING_CORPUS_DIR")
        if override:
            return Path(override).expanduser().resolve()

        for start in (Path.cwd(), Path(__file__).resolve()):
            anchor = start if start.is_dir() else start.parent
            for parent in (anchor, *anchor.parents):
                candidate = parent / "data" / "corpus"
                if candidate.is_dir():
                    return candidate

        raise FileNotFoundError(
            "could not find data/corpus; set CHUNKING_CORPUS_DIR or run from the repo root"
        )

    def load(self, kinds: list[str] | None = None) -> list[Document]:
        """Read the corpus files as documents.

        Files listed in ``FILES`` but absent from the directory are
        skipped rather than raising, so a trimmed corpus still loads.

        Args:
            kinds: Restrict to these kinds, case-insensitively. ``None`` loads
                everything present.

        Returns:
            One document per file, carrying ``source``, ``kind`` and ``parser``
            metadata. Binary formats (PDF) are read through
            :class:`ParserRegistry`; text files are read as UTF-8.
        """
        directory = self.resolve_directory()
        wanted = {kind.lower() for kind in kinds} if kinds else None
        registry = ParserRegistry.default()

        documents: list[Document] = []
        for filename, kind in self.FILES.items():
            if wanted and kind not in wanted:
                continue
            path = directory / filename
            if not path.exists():
                continue
            documents.append(
                Document(
                    page_content=registry.parse(path),
                    metadata={
                        "source": filename,
                        "kind": kind,
                        "parser": registry.parser_name(path),
                    },
                )
            )
        return documents

    def load_json(self, filename: str = "records.json") -> dict:
        """Read a corpus file as parsed JSON.

        Needed because ``RecursiveJsonSplitter`` walks a dict rather than
        splitting text.

        Args:
            filename: File to read, relative to the corpus directory.

        Returns:
            The parsed JSON.

        Raises:
            json.JSONDecodeError: If the file is not valid JSON.
        """
        return json.loads((self.resolve_directory() / filename).read_text(encoding="utf-8"))