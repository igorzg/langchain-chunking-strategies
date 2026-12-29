"""Recursive splitting for structured formats.

The same idea as the recursive splitter, but with separators matched to the
syntax: headings and code fences for Markdown, class and def boundaries for
Python, tags for HTML.

JSON is the odd one out. ``RecursiveJsonSplitter`` walks nested objects and
keeps each piece valid, but it is a separate class with its own size options
and no overlap at all.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)

FORMATS: dict[str, Language] = {
    "markdown": Language.MARKDOWN,
    "python": Language.PYTHON,
    "html": Language.HTML,
}
"""Corpus kind to the language whose separators should be used.

``from_language`` covers more than twenty formats beyond these three; JSON is
handled separately because it needs a different splitter class.
"""


class StructuredStrategy(ChunkingStrategy):
    """Splits each structured document with separators matched to its syntax.

    Class attributes:
        name: ``strategy-03-structured``.
        title: ``03 Structured formats``.
        description: Shown in ``--help``.
        default_chunk_size: 800 characters, or ``max_chunk_size`` for JSON.
        default_overlap: 120 characters. Ignored for JSON, which has no
            overlap.
        default_kinds: markdown, python, html and json.
    """

    name: ClassVar[str] = "strategy-03-structured"
    title: ClassVar[str] = "03 Structured formats"
    description: ClassVar[str] = (
        "Recursive splitting with separators matched to Markdown, Python, HTML and JSON."
    )

    default_chunk_size: ClassVar[int] = 800
    default_overlap: ClassVar[int] = 120
    default_kinds: ClassVar[tuple[str, ...]] = ("markdown", "python", "html", "json")

    def split(self, documents: list[Document]) -> list[Document]:
        """Split each document using its format's separators.

        Markdown, Python and HTML go through ``from_language``. JSON is read
        from the corpus as a dict and split by ``RecursiveJsonSplitter``, whose
        output pieces are re-wrapped as documents tagged with ``json``.

        Args:
            documents: Corpus documents to split. Documents whose kind is not
                in ``FORMATS`` and is not json are skipped.

        Returns:
            Chunks grouped by source document, then by position within it.
        """
        chunks: list[Document] = []
        by_kind = {doc.metadata["kind"]: doc for doc in documents}

        for kind, language in FORMATS.items():
            doc = by_kind.get(kind)
            if doc is None:
                continue
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=language,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.overlap,
            )
            chunks.extend(splitter.split_documents([doc]))

        if "json" in by_kind:
            # RecursiveJsonSplitter takes a dict and returns JSON strings;
            # --overlap does not apply to it.
            splitter = RecursiveJsonSplitter(max_chunk_size=self.settings.chunk_size)
            pieces = splitter.split_text(self.corpus.load_json())
            chunks.extend(
                Document(page_content=piece, metadata={"source": "records.json", "kind": "json"})
                for piece in pieces
            )

        return chunks