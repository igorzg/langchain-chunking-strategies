"""Fixed character splitting.

CharacterTextSplitter splits on one separator, then merges the pieces back
together up to chunk_size. It is simple and fast but ignores meaning, so it
can cut mid-sentence or mid-word.

Two properties are worth knowing before reaching for it:

* ``chunk_size`` is not a hard limit. A paragraph longer than the limit stays
  whole and only logs a warning, because the splitter has no smaller separator
  to fall back on.
* With a space or empty-string separator it can cut mid-word.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter


class FixedCharacterStrategy(ChunkingStrategy):
    """Splits on blank lines, then merges pieces up to the size limit.

    Class attributes:
        name: ``strategy-01-fixed``.
        title: ``01 Fixed character``.
        description: Shown in ``--help``.
        default_chunk_size: 1000 characters.
        default_overlap: 150 characters.
    """

    name: ClassVar[str] = "strategy-01-fixed"
    title: ClassVar[str] = "01 Fixed character"
    description: ClassVar[str] = "Fixed character splitting on a single separator."

    default_chunk_size: ClassVar[int] = 1000
    default_overlap: ClassVar[int] = 150

    def split(self, documents: list[Document]) -> list[Document]:
        """Split on paragraph boundaries.

        Args:
            documents: Corpus documents to split.

        Returns:
            Chunks merged back up to ``chunk_size``, separated by blank lines.
        """
        splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
        )
        return splitter.split_documents(documents)