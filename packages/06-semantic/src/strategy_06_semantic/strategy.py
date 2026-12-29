"""Semantic chunking.

SemanticChunker uses embeddings to find topic shifts instead of counting
characters. It splits the text into sentences, embeds each one together with
its neighbours, compares consecutive embeddings, and starts a new chunk where
similarity drops sharply.

The benefit is that chunks follow topics, which helps prose with no headings.
The cost is real: the whole document is embedded once to split it, then again
to index the chunks.

Maintenance warning: this lives in ``langchain-experimental``, whose repository
was archived. LangChain now advises recursive or structure-aware splitting for
new work. Pin the version if you depend on it.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy, ProviderRegistry, SettingsParser
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker


class SemanticStrategy(ChunkingStrategy):
    """Chunks at topic boundaries found by embedding similarity.

    Takes no ``--chunk-size`` or ``--overlap``: where chunks break is controlled
    entirely by the breakpoint threshold. The default breaks at the 95th
    percentile of distance; lower it for more, smaller chunks.

    Class attributes:
        name: ``strategy-06-semantic``.
        title: ``06 Semantic``.
        description: Shown in ``--help``.
        default_kinds: prose, longform and markdown — the kinds with no
            reliable structure to split on.
    """

    name: ClassVar[str] = "strategy-06-semantic"
    title: ClassVar[str] = "06 Semantic"
    description: ClassVar[str] = (
        "Semantic chunking. Chunk size is set by the breakpoint threshold, not by a size flag."
    )

    # No --chunk-size/--overlap: the threshold controls where chunks break.
    default_chunk_size: ClassVar[None] = None
    default_overlap: ClassVar[None] = None
    default_kinds: ClassVar[tuple[str, ...]] = ("prose", "longform", "markdown")

    def configure(self, parser: SettingsParser) -> None:
        """Add the breakpoint threshold options.

        Args:
            parser: Parser to add ``--threshold`` and ``--threshold-type`` to.
                Their values arrive in ``settings.extras``.
        """
        parser.add_argument(
            "--threshold", type=float, default=95.0, help="breakpoint threshold amount"
        )
        parser.add_argument(
            "--threshold-type",
            default="percentile",
            choices=["percentile", "standard_deviation", "interquartile", "gradient"],
            help="how the breakpoint threshold is computed",
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split at semantic breakpoints.

        Embeds every sentence through Ollama to locate topic shifts. This is
        the first of the two embedding passes the strategy costs, so it needs a
        reachable Ollama even in chunk-only mode.

        Args:
            documents: Corpus documents to split.

        Returns:
            Chunks aligned to topic boundaries. Sizes vary with the text rather
            than with ``chunk_size``.
        """
        splitter = SemanticChunker(
            ProviderRegistry.create_embedding().embeddings(),
            breakpoint_threshold_type=self.settings.extras.get("threshold_type", "percentile"),
            breakpoint_threshold_amount=self.settings.extras.get("threshold", 95.0),
        )
        return splitter.split_documents(documents)