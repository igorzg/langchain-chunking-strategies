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


def test_registry_picks_csv_parser_for_csv_and_tsv(tmp_path):
    from chunking_core import CsvFileParser

    registry = ParserRegistry.default()
    assert isinstance(registry.for_path(tmp_path / "a.csv"), CsvFileParser)
    assert isinstance(registry.for_path(tmp_path / "a.tsv"), CsvFileParser)


def test_registry_picks_docx_parser_for_docx(tmp_path):
    from chunking_core import DocxFileParser

    registry = ParserRegistry.default()
    assert isinstance(registry.for_path(tmp_path / "a.docx"), DocxFileParser)


def test_csv_parser_turns_rows_into_records(tmp_path):
    from chunking_core import CsvFileParser

    path = tmp_path / "events.csv"
    path.write_text("id,customer,event\n1001,Acme,invoice.created\n1002,Globex,refund.issued\n", encoding="utf-8")
    text = CsvFileParser().parse(path)
    assert "# events.csv" in text
    assert "id: 1001; customer: Acme; event: invoice.created" in text
    assert "id: 1002; customer: Globex; event: refund.issued" in text


def test_csv_parser_tsv_uses_tab(tmp_path):
    from chunking_core import CsvFileParser

    path = tmp_path / "data.tsv"
    path.write_text("name\tstock\nPrinter\t37\n", encoding="utf-8")
    text = CsvFileParser(delimiter="\t").parse(path)
    assert "name: Printer; stock: 37" in text


def test_csv_parser_handles_empty_file(tmp_path):
    from chunking_core import CsvFileParser

    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    assert CsvFileParser().parse(path) == ""


def test_docx_parser_reads_paragraphs():
    from chunking_core import BenchmarkDataset, Corpus

    docs = Corpus(BenchmarkDataset.open("formats")).load(kinds=["docx"])
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["parser"] == "DocxFileParser"
    assert "Severity one incidents are acknowledged within fifteen minutes." in doc.page_content


def test_docx_parser_rejects_non_zip(tmp_path):
    from chunking_core import DocxFileParser

    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    import pytest as _pytest

    with _pytest.raises(Exception):
        DocxFileParser().parse(path)
