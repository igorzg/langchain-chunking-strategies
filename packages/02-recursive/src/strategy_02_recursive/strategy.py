"""Recursive character splitting: the recommended default.

Tries the largest natural boundary first and only moves to a smaller one when
a piece is still too long, so related text stays together whenever it fits.

The separator priority is ``SEPARATORS`` on the base class: paragraph, line,
sentence, word, then character as the last resort.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy, SettingsParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RecursiveStrategy(ChunkingStrategy):
    """The splitter LangChain recommends for generic text.

    Start every project here and move down the strategy list only when an
    evaluation shows a problem the next strategy solves.

    Class attributes:
        name: ``strategy-02-recursive``.
        title: ``02 Recursive (recommended default)``.
        description: Shown in ``--help``.
        default_chunk_size: 800 characters.
        default_overlap: 120 characters, about 15% of the size.
    """

    name: ClassVar[str] = "strategy-02-recursive"
    title: ClassVar[str] = "02 Recursive (recommended default)"
    description: ClassVar[str] = "Recursive character splitting, the recommended starting point."

    default_chunk_size: ClassVar[int] = 800
    default_overlap: ClassVar[int] = 120

    def configure(self, parser: SettingsParser) -> None:
        """Add the separator override option.

        Args:
            parser: Parser to add ``--separators`` to. The value arrives in
                ``settings.extras`` and overrides the class default.
        """
        parser.add_argument(
            "--separators",
            nargs="*",
            default=None,
            help="separator priority for recursive splitting (overrides the class default)",
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split recursively through the separator priority list.

        Args:
            documents: Corpus documents to split.

        Returns:
            Chunks that respect ``chunk_size`` wherever a separator allows it.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.separators,
            keep_separator="end",
        )
        return splitter.split_documents(documents)