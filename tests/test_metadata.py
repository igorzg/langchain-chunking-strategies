"""Unit tests for metadata enrichment (stable IDs, offsets, hash, hierarchy)."""

from langchain_core.documents import Document

from chunking_core import MetadataEnricher


class WordCounter:
    name = "words (test)"

    @staticmethod
    def count(text: str) -> int:
        return len(text.split())


def make_enricher(strategy="demo", config=None, counter=None):
    return MetadataEnricher(strategy=strategy, config=config, token_counter=counter or WordCounter())


def source_doc(filename="handbook.md", content="alpha beta gamma delta"):
    return Document(page_content=content, metadata={"source": filename, "kind": "markdown"})


def test_content_hash_is_sha256_and_stable():
    assert MetadataEnricher.content_hash("abc") == MetadataEnricher.content_hash("abc")
    assert MetadataEnricher.content_hash("abc") != MetadataEnricher.content_hash("abd")
    assert len(MetadataEnricher.content_hash("abc")) == 64


def test_locate_finds_substring_offsets():
    assert MetadataEnricher.locate("beta", "alpha beta gamma") == (6, 10)
    assert MetadataEnricher.locate("missing", "alpha beta") == (-1, -1)
    assert MetadataEnricher.locate("", "alpha") == (0, 0)


def test_section_hierarchy_collects_heading_keys():
    metadata = {"h1": "Billing", "h2": "Refunds", "source": "handbook.md", "x": 1}
    assert MetadataEnricher.section_hierarchy(metadata) == {"h1": "Billing", "h2": "Refunds"}


def test_enrich_assigns_stable_ids_and_integrity_fields():
    doc = source_doc(content="alpha beta gamma delta epsilon zeta")
    chunks = [
        Document(page_content="alpha beta", metadata={"source": "handbook.md", "kind": "markdown"}),
        Document(page_content="gamma delta", metadata={"source": "handbook.md", "kind": "markdown"}),
    ]
    enricher = make_enricher(strategy="strategy-02-recursive", config={"chunk_size": 8, "overlap": 2})
    enriched = enricher.enrich(chunks, [doc])

    assert enriched is chunks  # mutated in place
    first, second = chunks

    assert first.metadata["doc_id"] == "handbook.md"
    assert first.metadata["chunk_index"] == 0
    assert second.metadata["chunk_index"] == 1
    assert first.metadata["chunk_id"].startswith("handbook.md:00000:")
    assert second.metadata["chunk_id"].startswith("handbook.md:00001:")
    assert first.metadata["parent_id"] is None
    assert first.metadata["strategy"] == "strategy-02-recursive"
    assert first.metadata["config"] == {"chunk_size": 8, "overlap": 2}
    assert first.metadata["content_hash"] == MetadataEnricher.content_hash("alpha beta")
    assert first.metadata["token_count"] == 2
    assert first.metadata["start_char"] == 0
    assert first.metadata["end_char"] == 10
    assert second.metadata["start_char"] == 11  # "gamma delta" starts after "alpha beta "
    assert second.metadata["end_char"] == 22
    # existing metadata preserved
    assert first.metadata["kind"] == "markdown"


def test_enrich_is_idempotent():
    doc = source_doc(content="alpha beta gamma")
    chunks = [Document(page_content="alpha", metadata={"source": "handbook.md"})]
    enricher = make_enricher()

    first_ids = [c.metadata["chunk_id"] for c in enricher.enrich(chunks, [doc])]
    # Re-running on the same (already-enriched) chunks must reproduce IDs,
    # because the index is recomputed from scratch each call.
    second_ids = [c.metadata["chunk_id"] for c in enricher.enrich(chunks, [doc])]
    assert first_ids == second_ids


def test_enrich_records_unknown_offsets_honestly():
    doc = source_doc(content="totally different text")
    chunks = [Document(page_content="not present", metadata={"source": "handbook.md"})]
    enriched = make_enricher().enrich(chunks, [doc])[0]
    assert enriched.metadata["start_char"] == -1
    assert enriched.metadata["end_char"] == -1
    assert enriched.metadata["chunk_id"].startswith("handbook.md:00000:")


def test_enrich_handles_missing_source():
    chunks = [Document(page_content="alpha", metadata={})]
    enriched = make_enricher().enrich(chunks, [])
    assert enriched[0].metadata["doc_id"] == "unknown"
    assert enriched[0].metadata["chunk_id"].startswith("unknown:00000:")
    assert enriched[0].metadata["start_char"] == -1


def test_enrich_counts_chunks_per_document():
    doc_a = source_doc("a.md", "a one a two a three")
    doc_b = source_doc("b.md", "b one b two")
    chunks = [
        Document(page_content="a one", metadata={"source": "a.md"}),
        Document(page_content="a two", metadata={"source": "a.md"}),
        Document(page_content="b one", metadata={"source": "b.md"}),
        Document(page_content="a three", metadata={"source": "a.md"}),
        Document(page_content="b two", metadata={"source": "b.md"}),
    ]
    enriched = make_enricher().enrich(chunks, [doc_a, doc_b])
    indices = [c.metadata["chunk_index"] for c in enriched]
    assert indices == [0, 1, 0, 2, 1]


def test_config_is_copied_not_shared():
    config = {"chunk_size": 8}
    enricher = make_enricher(config=config)
    config["chunk_size"] = 999
    chunks = [Document(page_content="x", metadata={"source": "d.md"})]
    enriched = enricher.enrich(chunks, [source_doc("d.md", "x")])
    assert enriched[0].metadata["config"] == {"chunk_size": 8}


def test_enrich_sets_created_at_from_clock():
    doc = source_doc("handbook.md", "alpha beta")
    chunks = [Document(page_content="alpha", metadata={"source": "handbook.md"})]
    enricher = MetadataEnricher(
        strategy="demo",
        token_counter=WordCounter(),
        clock=lambda: "2026-12-29T00:00:00Z",
    )
    enriched = enricher.enrich(chunks, [doc])
    assert enriched[0].metadata["created_at"] == "2026-12-29T00:00:00Z"
