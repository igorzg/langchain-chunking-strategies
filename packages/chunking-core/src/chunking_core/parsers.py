"""Document parsers: file on disk -> text for the chunkers.

The corpus mixes Markdown, Python, HTML, JSON, plain text and PDF. Almost all
of those are UTF-8 text and need no parsing; PDF is binary and does. This module
gives that boundary a name so a new format is one class plus one registry entry.

Pieces:

- :class:`DocumentParser` — abstract: turns a path into text.
- :class:`TextFileParser` — reads a UTF-8 text file (the default).
- :class:`PdfFileParser` — extracts text from a PDF with ``pypdf`` (one page per
  line group, separated by a blank line).
- :class:`ParserRegistry` — maps a file suffix to the parser that reads it.

``Corpus.load`` routes every corpus file through :meth:`ParserRegistry.default`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class DocumentParser(ABC):
    """Turns a file on disk into the text a chunker operates on."""

    @abstractmethod
    def parse(self, path: Path) -> str:
        """Return the document text.

        Args:
            path: File to read.

        Returns:
            The extracted text.
        """

    @property
    def name(self) -> str:
        """Short identifier for the parser, stamped into document metadata."""
        return type(self).__name__


class TextFileParser(DocumentParser):
    """Reads a UTF-8 text file."""

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def parse(self, path: Path) -> str:
        """Return the file's text.

        Args:
            path: File to read.

        Returns:
            The decoded text.
        """
        return Path(path).read_text(encoding=self.encoding)


class PdfFileParser(DocumentParser):
    """Extracts text from a PDF using ``pypdf``.

    Pages are joined with a blank line, so the chunkers see the page structure.
    Pages without text (images) contribute an empty string and are skipped.
    """

    def parse(self, path: Path) -> str:
        """Return the joined text of every page.

        Args:
            path: PDF file to read.

        Returns:
            The extracted text.

        Raises:
            ImportError: If ``pypdf`` is not installed.
        """
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(page for page in pages if page)


class ParserRegistry:
    """Maps a file suffix to the parser that reads it.

    Args:
        parsers: Suffix -> parser mapping, e.g. ``{".pdf": PdfFileParser()}``.
            When omitted, the default registry is used: PDF via pypdf, every
            other file as UTF-8 text.
    """

    def __init__(self, parsers: dict[str, DocumentParser] | None = None) -> None:
        self._parsers = dict(parsers or {})

    @classmethod
    def default(cls) -> "ParserRegistry":
        """Return the registry used by the corpus: PDF plus text fallback."""
        return cls({".pdf": PdfFileParser()})

    def for_path(self, path: Path) -> DocumentParser:
        """Return the parser for a path, falling back to the text parser."""
        suffix = Path(path).suffix.lower()
        return self._parsers.get(suffix, TextFileParser())

    def parse(self, path: Path) -> str:
        """Parse a path with the right parser.

        Args:
            path: File to read.

        Returns:
            The extracted text.
        """
        return self.for_path(path).parse(path)

    def parser_name(self, path: Path) -> str:
        """Name of the parser that would read a path."""
        return self.for_path(path).name
