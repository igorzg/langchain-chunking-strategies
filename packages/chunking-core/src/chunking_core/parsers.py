"""Document parsers: file on disk -> text for the chunkers.

Most document formats are UTF-8 text (Markdown, Python, HTML, JSON, YAML, XML,
RST, TOML, ...) and need no parsing. Three need work:

- PDF is binary — :class:`PdfFileParser` extracts text with ``pypdf``.
- DOCX is a zip of XML — :class:`DocxFileParser` reads ``word/document.xml``
  with the standard library (no extra dependency).
- CSV/TSV are tabular — :class:`CsvFileParser` turns each row into a readable
  ``column: value`` record so records, not stray fields, become chunks.

Pieces:

- :class:`DocumentParser` — abstract: turns a path into text.
- :class:`TextFileParser` — reads a UTF-8 text file (the default).
- :class:`PdfFileParser` — PDF via ``pypdf``.
- :class:`DocxFileParser` — DOCX via ``zipfile`` + ``ElementTree``.
- :class:`CsvFileParser` — CSV/TSV rows as ``column: value`` records.
- :class:`ParserRegistry` — maps a file suffix to the parser that reads it.

``BenchmarkDataset.load_documents`` routes every document through
:meth:`ParserRegistry.default`.
"""

from __future__ import annotations

import csv
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from xml.etree import ElementTree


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


class DocxFileParser(DocumentParser):
    """Extracts the text of a ``.docx`` with the standard library.

    A DOCX is a zip archive whose ``word/document.xml`` holds the paragraphs
    (``w:p``) and text runs (``w:t``). Each paragraph becomes one line; table
    cell paragraphs are included because they are ``w:p`` elements too.
    """

    _WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def parse(self, path: Path) -> str:
        """Return the paragraph text of the document.

        Args:
            path: DOCX file to read.

        Returns:
            One line per paragraph.

        Raises:
            ValueError: If the archive has no ``word/document.xml``.
        """
        with zipfile.ZipFile(path) as archive:
            try:
                xml = archive.read("word/document.xml")
            except KeyError as error:
                raise ValueError(f"not a docx archive: {path}") from error
        root = ElementTree.fromstring(xml)
        lines = []
        for paragraph in root.iter(f"{self._WORD}p"):
            text = "".join(node.text or "" for node in paragraph.iter(f"{self._WORD}t"))
            if text.strip():
                lines.append(text)
        return "\n".join(lines)


class CsvFileParser(DocumentParser):
    """Turns CSV or TSV rows into ``column: value; column: value`` records.

    Each data row becomes one paragraph, so a chunker sees whole records. A
    ``# header`` line carrying the file name opens the text, and the column
    names come from the first row (otherwise ``col1``, ``col2``, ...).

    Args:
        delimiter: Field separator. ``None`` sniffs it (``,`` or ``;``), except
            for ``.tsv`` where a tab is used.
    """

    def __init__(self, delimiter: str | None = None) -> None:
        self.delimiter = delimiter

    def parse(self, path: Path) -> str:
        """Return the rows as paragraphs.

        Args:
            path: CSV/TSV file to read.

        Returns:
            A header line followed by one paragraph per row.
        """
        path = Path(path)
        delimiter = self.delimiter
        if delimiter is None:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle, delimiter=delimiter) if any(row)]
        if not rows:
            return ""
        header, *data = rows
        names = [name.strip() or f"col{i + 1}" for i, name in enumerate(header)]
        paragraphs = [f"# {path.name}"]
        for row in data:
            pairs = []
            for i, value in enumerate(row):
                name = names[i] if i < len(names) else f"col{i + 1}"
                pairs.append(f"{name}: {value.strip()}")
            paragraphs.append("; ".join(pairs))
        return "\n\n".join(paragraphs)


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
        """Return the registry used for documents: PDF, DOCX, CSV/TSV, else text."""
        return cls(
            {
                ".pdf": PdfFileParser(),
                ".docx": DocxFileParser(),
                ".csv": CsvFileParser(),
                ".tsv": CsvFileParser(delimiter="\t"),
            }
        )

    def for_path(self, path: Path) -> DocumentParser:
        """Return the parser for a path, falling back to the text parser.

        Text formats (md, rst, txt, yaml, xml, json, toml, code, ...) all use
        :class:`TextFileParser`; only binary and tabular formats need a
        dedicated class.
        """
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
