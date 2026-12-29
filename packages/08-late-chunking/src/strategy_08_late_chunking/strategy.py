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
from chunking_core import ChunkingStrategy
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
            separators=self.SEPARATORS,
            keep_separator="end",
        )
        return splitter.split_documents(documents)

    def encode_with_offsets(self, model, tokenizer, text: str):
        """Encode text and return its token offsets alongside the vectors.

        The offsets are what let a chunk's character span be mapped back onto
        the tokens the model produced for a *different* string, which is the
        whole trick behind late chunking.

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
        encoded = tokenizer(text, return_offsets_mapping=True, return_tensors="pt", truncation=False)
        offsets = encoded.pop("offset_mapping")[0].numpy()
        with torch.no_grad():
            outputs = model(**encoded)
        vectors = outputs.last_hidden_state[0].numpy()
        real = offsets[:, 1] > offsets[:, 0]
        return offsets[real], vectors[real]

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
            separators=self.SEPARATORS,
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