"""Structure-aware splitting.

MarkdownHeaderTextSplitter and HTMLHeaderTextSplitter split on headings and
store the heading path as metadata on every chunk, so you can filter by section
and cite the source.

Long sections are then run through a recursive splitter; the metadata carries
through. Two details matter: headings are removed from the chunk text by
default (set ``strip_headers=False`` to embed them), and irregular HTML can
miss headings entirely.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy
from langchain_core.documents import Document
from langchain_text_splitters import (
    HTMLHeaderTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

MARKDOWN_HEADERS = [("#", "h1"), ("##", "h2")]
"""Markdown markers to split on, mapped to the metadata key each becomes."""

HTML_HEADERS = [("h1", "h1"), ("h2", "h2")]
"""HTML tags to split on, mapped to the metadata key each becomes."""


class StructureAwareStrategy(ChunkingStrategy):
    """Splits on headings, keeps the heading path as metadata.

    Best for documentation, wikis, knowledge bases and policies — anywhere the
    document already has structure worth preserving.

    Class attributes:
        name: ``strategy-05-structure-aware``.
        title: ``05 Structure-aware``.
        description: Shown in ``--help``.
        default_chunk_size: 800 characters for the size pass.
        default_overlap: 120 characters.
        default_kinds: markdown and html only.
    """

    name: ClassVar[str] = "strategy-05-structure-aware"
    title: ClassVar[str] = "05 Structure-aware"
    description: ClassVar[str] = (
        "Split on headings, keep the heading path as metadata, then respect chunk size."
    )

    default_chunk_size: ClassVar[int] = 800
    default_overlap: ClassVar[int] = 120
    default_kinds: ClassVar[tuple[str, ...]] = ("markdown", "html")

    def split(self, documents: list[Document]) -> list[Document]:
        """Split by heading first, then by size.

        Each document is cut into sections on its headings, with the heading
        path recorded as metadata. Because the header splitters build fresh
        documents, ``source`` and ``kind`` are copied back onto each section so
        chunks stay citable. The sections are then passed through a recursive
        splitter to respect the size limit.

        Args:
            documents: Corpus documents. Documents of other kinds are skipped.

        Returns:
            Chunks carrying their heading path as metadata.
        """
        sections: list[Document] = []
        for doc in documents:
            kind = doc.metadata["kind"]
            if kind == "markdown":
                produced = MarkdownHeaderTextSplitter(
                    headers_to_split_on=MARKDOWN_HEADERS
                ).split_text(doc.page_content)
            elif kind == "html":
                produced = HTMLHeaderTextSplitter(
                    headers_to_split_on=HTML_HEADERS
                ).split_text(doc.page_content)
            else:
                continue

            # The header splitters build fresh documents, so carry the source
            # over to keep chunks citable.
            for section in produced:
                section.metadata.setdefault("source", doc.metadata.get("source"))
                section.metadata.setdefault("kind", kind)
            sections.extend(produced)

        by_size = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
        )
        return by_size.split_documents(sections)

    def describe(self, chunks: list[Document]) -> None:
        """Print the heading metadata of the reported chunks.

        Args:
            chunks: Chunks that were reported. Only the first ``--show`` of
                them are inspected.
        """
        for chunk in chunks[: self.settings.show]:
            heading = {key: value for key, value in chunk.metadata.items() if key.startswith("h")}
            if heading:
                print(f"      metadata: {heading}")