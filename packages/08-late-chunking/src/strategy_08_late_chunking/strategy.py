"""Late chunking: embed first, split second.

Normal chunking embeds each piece alone, so "it" or "the company" loses its
meaning. Late chunking runs the whole text through the embedding model once,
then pools the token embeddings chunk by chunk, so every chunk vector carries
context from the full document.

Reported gain: about 3% relative improvement on average over naive chunking,
across three models and four datasets.

Two constraints shape this example:

* LangChain has no splitter for it, because it happens inside the embedding
  step rather than in text splitting. Look for support in your embedding
  provider.
* It needs a long-context embedding model that exposes **token** embeddings.
  Ollama's embed endpoint returns only pooled vectors, so this example runs a
  small local transformer directly instead.

The comparison is the point: a chunk embedded alone versus the same chunk
pooled out of the whole-document embedding. Where the two diverge, the chunk
depends on context it would have lost under normal chunking.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import torch
from chunking_core import ChunkingStrategy, SettingsParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
"""Local model used to produce token embeddings.

Downloaded from the Hugging Face hub on first run. A small mean-pooled model
is enough to demonstrate the mechanics; production late chunking wants a
long-context model.
"""


class LateChunkingStrategy(ChunkingStrategy):
    """Demonstrates late chunking by comparing pooled and standalone vectors.

    This strategy overrides ``run`` and needs no vector store: the
    demonstration is a per-chunk cosine comparison, not a retrieval run.

    Class attributes:
        name: ``strategy-08-late-chunking``.
        title: ``08 Late chunking``.
        description: Shown in ``--help``.
        default_chunk_size: 400 characters.
        default_overlap: 80 characters.
        default_kinds: prose and longform — the kinds full of pronouns and
            earlier definitions.
    """

    name: ClassVar[str] = "strategy-08-late-chunking"
    title: ClassVar[str] = "08 Late chunking"
    description: ClassVar[str] = (
        "Late chunking: pool token embeddings from a whole-document embedding."
    )

    default_chunk_size: ClassVar[int] = 400
    default_overlap: ClassVar[int] = 80
    default_kinds: ClassVar[tuple[str, ...]] = ("prose", "longform")

    def configure(self, parser: SettingsParser) -> None:
        """Add the separator override option.

        Args:
            parser: Parser to add ``--separators`` to.
        """
        parser.add_argument(
            "--separators",
            nargs="*",
            default=None,
            help="separator priority for recursive splitting (overrides the class default)",
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """Split into chunks whose spans are later pooled.

        Required by the base class even though ``run`` does its own
        splitting, because the span lookup works on these chunks.

        Args:
            documents: Corpus documents to split.

        Returns:
            Chunks at ``chunk_size`` with ``chunk_overlap``.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.separators,
            keep_separator="end",
        )
        return splitter.split_documents(documents)

    def encode_with_offsets(self, model, tokenizer, text: str):
        """Encode text and return its token offsets alongside the vectors.

        The offsets are what let a chunk's character span be mapped back onto
        the tokens the model produced for a *different* string, which is the
        whole trick behind late chunking.

        Documents longer than the model's position limit (512 tokens for
        all-MiniLM-L6-v2) are encoded in windows that each fit, and the
        window-local offsets are shifted back to document coordinates so a
        chunk span still maps onto the right token vectors.

        Args:
            model: The transformer model.
            tokenizer: Its matching tokenizer.
            text: Text to encode.

        Returns:
            A tuple of ``(offsets, vectors)`` where ``offsets`` is an
            ``(n_tokens, 2)`` array of character start/end pairs and
            ``vectors`` is ``(n_tokens, dim)``. Special and padding tokens,
            which carry a zero-width offset, are removed from both.
        """
        max_length = int(getattr(model.config, "max_position_embeddings", 512))
        window = max(1, max_length - 2)  # leave room for [CLS] and [SEP]

        tokenized = tokenizer(
            text, return_offsets_mapping=True, add_special_tokens=False, truncation=False
        )
        all_offsets = tokenized["offset_mapping"]
        if not all_offsets:
            return np.empty((0, 2), dtype=np.int64), np.empty((0, 0), dtype=np.float32)

        offsets_parts: list[np.ndarray] = []
        vectors_parts: list[np.ndarray] = []
        for start in range(0, len(all_offsets), window):
            piece_offsets = all_offsets[start : start + window]
            char_start = piece_offsets[0][0]
            char_end = piece_offsets[-1][1]
            piece = text[char_start:char_end]
            encoded = tokenizer(
                piece,
                return_offsets_mapping=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            )
            offsets = encoded.pop("offset_mapping")[0].numpy() + char_start
            with torch.no_grad():
                outputs = model(**encoded)
            vectors = outputs.last_hidden_state[0].numpy()
            real = offsets[:, 1] > offsets[:, 0]
            offsets_parts.append(offsets[real])
            vectors_parts.append(vectors[real])

        return np.concatenate(offsets_parts), np.concatenate(vectors_parts)

    @staticmethod
    def mean_pool(vectors: np.ndarray) -> np.ndarray:
        """Reduce token vectors to a single sentence vector.

        Args:
            vectors: Token vectors to pool.

        Returns:
            Their element-wise mean.
        """
        return vectors.mean(axis=0)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            Similarity in ``[-1, 1]``.
        """
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def locate_spans(self, text: str, chunks: list[Document]) -> list[tuple[int, int]]:
        """Find each chunk's character span in the source text.

        Splitters report chunk text, not positions, so the spans are recovered
        by searching forward from a moving cursor. Chunks are contiguous and
        ordered, which makes this exact; the fallback search handles an
        overlapping chunk that starts before the cursor.

        Args:
            text: The source document.
            chunks: Chunks produced from it, in order.

        Returns:
            One ``(start, end)`` pair per chunk, or ``(-1, -1)`` when a chunk
            could not be located.
        """
        spans: list[tuple[int, int]] = []
        cursor = 0
        for chunk in chunks:
            index = text.find(chunk.page_content, cursor)
            if index < 0:
                index = text.find(chunk.page_content)
            if index < 0:
                spans.append((-1, -1))
                continue
            spans.append((index, index + len(chunk.page_content)))
            cursor = index + len(chunk.page_content)
        return spans

    def _late_vectors(self, model, tokenizer, documents: list[Document]):
        """Compute one late chunk vector per chunk across all documents.

        Late chunking pools the token embeddings of the *whole* document over
        each chunk's character span, so every chunk vector carries document
        context. The vectors are unit-normalised for cosine ranking.

        Args:
            model: The transformer model.
            tokenizer: Its matching tokenizer.
            documents: Corpus documents to encode.

        Returns:
            A ``(chunks, matrix)`` tuple where ``matrix`` is ``(n, dim)`` and
            each row is the unit-norm late vector for the corresponding chunk.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.separators,
            keep_separator="end",
        )
        chunks: list[Document] = []
        vectors: list[np.ndarray] = []
        for doc in documents:
            text = doc.page_content
            doc_chunks = splitter.split_documents([doc])
            spans = self.locate_spans(text, doc_chunks)
            offsets, doc_vectors = self.encode_with_offsets(model, tokenizer, text)
            for chunk, (start, end) in zip(doc_chunks, spans):
                if start < 0:
                    continue
                mask = (offsets[:, 1] > start) & (offsets[:, 0] < end)
                if not mask.any():
                    continue
                chunks.append(chunk)
                vectors.append(self.mean_pool(doc_vectors[mask]))

        matrix = np.array(vectors) if vectors else np.empty((0, 0))
        if matrix.size:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms

        chunks = self._enrich(chunks, documents)
        return chunks, matrix

    def _encode_query(self, model, tokenizer, query: str) -> np.ndarray:
        """Mean-pool a query and unit-normalise it, matching the chunk vectors."""
        encoded = tokenizer(query, return_tensors="pt", truncation=False)
        with torch.no_grad():
            outputs = model(**encoded)
        vector = outputs.last_hidden_state[0].numpy().mean(axis=0)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def benchmark_retriever(self, k: int, mode: str = "late"):
        """Build an in-memory retriever for the common benchmark.

        Late chunking cannot go through Qdrant's embedding interface because
        the vectors are precomputed from a whole-document pass rather than from
        a ``embed_documents`` call, so retrieval is an in-memory cosine search.
        Queries are embedded normally; chunks are scored against their vectors.

        Args:
            k: How many chunks to return per query.
            mode: ``"late"`` (default) scores chunks by their late, document-
                contextualised vectors; ``"standard"`` scores each chunk by a
                vector pooled from encoding the chunk on its own. The standard
                mode is the conventional-embedding baseline for the ablation.

        Returns:
            A ``(retriever, note)`` tuple flagging the in-memory index and the
            different embedding model.
        """
        documents = self.corpus.load(kinds=self.settings.kinds)
        if not documents:
            return _EmptyRetriever(), "no documents for the selected kinds"

        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModel.from_pretrained(MODEL)
        model.eval()
        chunks, late_matrix = self._late_vectors(model, tokenizer, documents)
        if not chunks:
            return _EmptyRetriever(), "no chunks produced"

        self._benchmark_chunks = chunks
        if mode == "standard":
            matrix = self._standard_vectors(model, tokenizer, chunks)
            return _LateRetriever(chunks, matrix, model, tokenizer, k), (
                "in-memory standard chunk vectors (all-MiniLM-L6-v2, not nomic)"
            )
        return _LateRetriever(chunks, late_matrix, model, tokenizer, k), (
            "in-memory late vectors (all-MiniLM-L6-v2, not nomic)"
        )

    def _standard_vectors(self, model, tokenizer, chunks: list[Document]) -> np.ndarray:
        """Mean-pool each chunk from encoding it alone, unit-normalised.

        The conventional-embedding baseline for the late-vs-standard ablation.
        """
        rows = []
        for chunk in chunks:
            encoded = tokenizer(chunk.page_content, return_tensors="pt", truncation=True)
            with torch.no_grad():
                outputs = model(**encoded)
            vector = outputs.last_hidden_state[0].numpy().mean(axis=0)
            norm = np.linalg.norm(vector)
            rows.append(vector / norm if norm else vector)
        return np.array(rows) if rows else np.empty((0, 0))

    def run(self) -> None:
        """Compare late and standard chunk vectors for every document.

        For each document the whole text is encoded once, then each chunk is
        represented twice: pooled from the document-level tokens covering its
        span (late), and pooled from encoding the chunk on its own (standard).
        The cosine between the two is printed per document.

        Exits when the selected kinds match no documents.
        """
        documents = self.corpus.load(kinds=self.settings.kinds)
        if not documents:
            raise SystemExit("no documents for the selected kinds")

        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModel.from_pretrained(MODEL)
        model.eval()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.overlap,
            separators=self.separators,
            keep_separator="end",
        )

        for doc in documents:
            text = doc.page_content
            chunks = splitter.split_documents([doc])
            spans = self.locate_spans(text, chunks)
            doc_offsets, doc_vectors = self.encode_with_offsets(model, tokenizer, text)

            print()
            print(f"== 08 Late chunking: {doc.metadata['source']} ==")
            print(f"chunks: {len(chunks)}   document tokens: {len(doc_offsets)}")

            similarities = []
            for chunk, (start, end) in zip(chunks, spans):
                if start < 0:
                    continue
                mask = (doc_offsets[:, 1] > start) & (doc_offsets[:, 0] < end)
                if not mask.any():
                    continue
                late = self.mean_pool(doc_vectors[mask])
                _, chunk_vectors = self.encode_with_offsets(model, tokenizer, chunk.page_content)
                standard = self.mean_pool(chunk_vectors)
                similarities.append(self.cosine(late, standard))

            if similarities:
                array = np.array(similarities)
                print(
                    f"cosine(late, standard): mean {array.mean():.3f}  "
                    f"min {array.min():.3f}  max {array.max():.3f}"
                )
                print("Chunks scoring low are the ones whose meaning depends on surrounding text,")
                print("which is exactly what late chunking preserves and normal chunking drops.")


class _LateRetriever:
    """Cosine retrieval over precomputed late chunk vectors.

    The chunk vectors are computed once from a whole-document pass; a query is
    encoded with the same model and ranked by cosine similarity. The index is
    a plain matrix, which is fine for a corpus this small.
    """

    def __init__(self, chunks: list[Document], matrix: np.ndarray, model, tokenizer, k: int) -> None:
        self._chunks = chunks
        self._matrix = matrix
        self._model = model
        self._tokenizer = tokenizer
        self._k = k

    def _encode_query(self, query: str) -> np.ndarray:
        encoded = self._tokenizer(query, return_tensors="pt", truncation=False)
        with torch.no_grad():
            outputs = self._model(**encoded)
        vector = outputs.last_hidden_state[0].numpy().mean(axis=0)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def invoke(self, query: str) -> list[Document]:
        if not self._chunks:
            return []
        q = self._encode_query(query)
        scores = self._matrix @ q
        order = np.argsort(-scores)[: self._k]
        return [self._chunks[int(i)] for i in order]


class _EmptyRetriever:
    """Returns nothing, used when a strategy produced no chunks."""

    def invoke(self, query: str) -> list[Document]:
        return []