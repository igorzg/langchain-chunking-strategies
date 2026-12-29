"""Token-based splitting.

Models count tokens, not characters, and embedding models limit input by the
token. ``from_tiktoken_encoder`` keeps the recursive separators and changes
only how length is measured, so oversized pieces are split again and the limit
holds.

Two caveats from the guide:

* The default encoding is ``gpt2``. Pass ``cl100k_base`` for
  ``text-embedding-3-small``, which is what this example does.
* ``TokenTextSplitter`` cuts raw token sequences and can produce malformed
  characters in languages such as Chinese and Japanese. The encoder-based
  form used here avoids that.

Rule of thumb: one token is roughly four characters of English.
"""

from __future__ import annotations

from typing import ClassVar

from chunking_core import ChunkingStrategy, SettingsParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TokenBasedStrategy(ChunkingStrategy):
    """Measures chunk length in tokens instead of characters.

    Use it when chunks sit near a model limit, content is multilingual, or
    cost needs to be predictable.

    Class attributes:
        name: ``strategy-04-token``.
        title: ``04 Token-based (cl100k_base)``.
        description: Shown in ``--help``.
        default_chunk_size: 256 **tokens**, not characters.
        default_overlap: 32 tokens.
    """

    name: ClassVar[str] = "strategy-04-token"
    title: ClassVar[str] = "04 Token-based (cl100k_base)"
    description: ClassVar[str] = (
        "Token-based splitting. chunk-size and overlap are counted in TOKENS here."
    )

    default_chunk_size: ClassVar[int] = 256
    default_overlap: ClassVar[int] = 32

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
        """Split recursively, measuring length in tokens.

        Args:
            documents: Corpus documents to split.

        Returns:
            Chunks whose token count stays within ``chunk_size``.
        """
        splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.separators,
            keep_separator="end",
        )
        return splitter.split_documents(documents)