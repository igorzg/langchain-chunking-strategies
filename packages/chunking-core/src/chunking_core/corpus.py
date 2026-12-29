"""Document loading facade over a benchmark dataset.

Documents always come from a :class:`~chunking_core.dataset.BenchmarkDataset`
(by default the built-in ``datasets/demo``). ``Corpus`` is the small object a
strategy holds: it exposes ``load(kinds)`` and ``load_json(filename)`` and
delegates everything to the dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document


class Corpus:
    """Reads the documents of a benchmark dataset.

    Args:
        dataset: The dataset to read from. When omitted, the default dataset
            (``CHUNKING_DATASET`` or ``datasets/demo``) is opened.
    """

    def __init__(self, dataset: "BenchmarkDataset | None" = None) -> None:
        if dataset is None:
            from .dataset import BenchmarkDataset

            dataset = BenchmarkDataset.open()
        self._dataset = dataset

    @property
    def dataset(self) -> "BenchmarkDataset":
        """The underlying benchmark dataset."""
        return self._dataset

    def load(self, kinds: list[str] | None = None) -> list[Document]:
        """Read the dataset documents as LangChain documents.

        Args:
            kinds: Restrict to these kinds, case-insensitively. ``None`` loads
                everything.

        Returns:
            One document per file, carrying ``source``, ``kind`` and ``parser``
            metadata.
        """
        return self._dataset.load_documents(kinds=kinds)

    def load_json(self, filename: str = "records.json") -> dict:
        """Read a document as parsed JSON.

        Needed because ``RecursiveJsonSplitter`` walks a dict rather than
        splitting text.

        Args:
            filename: File name inside the dataset's documents directory.

        Returns:
            The parsed JSON.

        Raises:
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(self._dataset.documents_directory) / filename
        return json.loads(path.read_text(encoding="utf-8"))
