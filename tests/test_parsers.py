"""Unit tests for document parsers (text, PDF, registry)."""

import pytest

from chunking_core import DocumentParser, ParserRegistry, PdfFileParser, TextFileParser


def test_document_parser_is_abstract():
    with pytest.raises(TypeError):
        DocumentParser()  # type: ignore[abstract]


def test_text_parser_reads_utf8(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("héllo wörld", encoding="utf-8")
    parser = TextFileParser()
    assert parser.parse(path) == "héllo wörld"
    assert parser.name == "TextFileParser"


def test_registry_picks_text_parser_for_text_files(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Title", encoding="utf-8")
    registry = ParserRegistry.default()
    assert isinstance(registry.for_path(path), TextFileParser)
    assert registry.parse(path) == "# Title"
    assert registry.parser_name(path) == "TextFileParser"


def test_registry_picks_pdf_parser_for_pdf(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4\n")
    registry = ParserRegistry.default()
    assert isinstance(registry.for_path(path), PdfFileParser)
    assert registry.parser_name(path) == "PdfFileParser"


def test_registry_uses_custom_suffix_mapping(tmp_path):
    class UpperParser(DocumentParser):
        def parse(self, path):
            return "custom"

    registry = ParserRegistry({".foo": UpperParser()})
    path = tmp_path / "x.foo"
    path.write_text("irrelevant", encoding="utf-8")
    assert registry.parse(path) == "custom"


def test_pdf_parser_extracts_text_from_corpus_pdf():
    from chunking_core import Corpus

    corpus = Corpus()
    docs = corpus.load(kinds=["pdf"])
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["source"] == "platform_faq.pdf"
    assert doc.metadata["kind"] == "pdf"
    assert doc.metadata["parser"] == "PdfFileParser"
    assert "Acme Metrics Support SLA" in doc.page_content
    assert "one hour" in doc.page_content
