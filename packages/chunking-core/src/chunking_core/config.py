"""Command line configuration shared by every strategy example.

This module holds the two pieces every example needs to talk to the shell:
``SettingsParser``, which builds the shared argument surface, and
``Settings``, the immutable-ish result object strategies read their
options from.

Typical use inside a strategy::

    parser = SettingsParser(prog="strategy-02-recursive", description="...")
    settings = parser.parse(argv)
"""

from __future__ import annotations

import argparse
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODES: tuple[str, ...] = ("chunk", "index", "retrieve", "all")
"""The ``--mode`` choices every example accepts.

``chunk`` splits and reports only. The other three additionally embed and
index into Qdrant, and therefore need the compose services running.
"""

# Namespace keys owned by SettingsParser. Anything a strategy adds to the parser
# lands in Settings.extras instead.
_SHARED_KEYS = frozenset(
    {"mode", "chunk_size", "overlap", "kinds", "dataset", "collection", "k", "split", "show", "no_reset"}
)


class Settings(BaseModel):
    """Validated options for a single strategy run.

    A pydantic model: invalid values (bad mode, k < 1, overlap >= chunk_size,
    unknown split) raise :class:`pydantic.ValidationError` (a ``ValueError``)
    at construction time, before any work starts.

    Attributes:
        mode: Which stage to run. One of ``MODES``.
        chunk_size: Target maximum chunk size, in characters for the
            character-based strategies and in tokens for the token-based one.
            ``None`` when the strategy does not take a size.
        overlap: Amount of text repeated between neighbouring chunks. ``None``
            when the strategy does not take an overlap.
        kinds: Corpus document kinds to use, or ``None`` for all of them.
        dataset: Benchmark dataset name or path (``--dataset``). When set,
            documents and queries come from that dataset instead of the demo
            ``data/`` layout.
        collection: Qdrant collection name, overriding the derived default.
        k: How many chunks to retrieve per query.
        split: Which evaluation split to score, ``dev``, ``test`` or ``None``
            for both.
        show: How many chunks to print in the report.
        reset: Whether to recreate the collection instead of reusing it.
        extras: Strategy-specific options added through
            ``SettingsParser.add_argument``, keyed by their argparse
            destination name.
    """

    model_config = ConfigDict(validate_assignment=False)

    mode: Literal["chunk", "index", "retrieve", "all"] = "chunk"
    chunk_size: int | None = Field(default=None, gt=0)
    overlap: int | None = Field(default=None, ge=0)
    kinds: list[str] | None = None
    dataset: str | None = None
    collection: str | None = None
    k: int = Field(default=5, ge=1)
    split: Literal["train", "dev", "test"] | None = None
    show: int = Field(default=3, ge=0)
    reset: bool = True
    extras: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> "Settings":
        """Reject an overlap that is not smaller than the chunk size."""
        if (
            self.chunk_size is not None
            and self.overlap is not None
            and self.overlap >= self.chunk_size
        ):
            raise ValueError(
                f"overlap ({self.overlap}) must be smaller than chunk_size ({self.chunk_size})"
            )
        return self

    def validate(self) -> None:
        """Re-validate the current field values.

        Construction already validates; this exists for callers that mutate
        fields afterwards and want an explicit check.

        Raises:
            pydantic.ValidationError: If a value is now invalid.
        """
        type(self).model_validate(self.model_dump())


class SettingsParser:
    """Builds the shared command line surface and parses it into Settings.

    The parser owns every option common to all examples. Strategies that need
    options of their own call ``add_argument``, and those values come back
    in ``Settings.extras`` rather than as named fields.

    Args:
        prog: Program name shown in usage and help.
        description: One-line description shown under the usage line.
        chunk_size: Default for ``--chunk-size``. When ``None`` the option is
            not registered at all, which is how size-less strategies such as
            the semantic chunker opt out.
        overlap: Default for ``--overlap``. When ``None`` the option is not
            registered.
        kinds: Default for ``--kinds``, normally the strategy's
            ``default_kinds``.
    """

    def __init__(
        self,
        *,
        prog: str,
        description: str,
        chunk_size: int | None = None,
        overlap: int | None = None,
        kinds: list[str] | None = None,
    ) -> None:
        self._parser = argparse.ArgumentParser(
            prog=prog,
            description=description,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument(
            "--mode",
            choices=MODES,
            default="chunk",
            help="chunk: split and report only. index/retrieve/all: also need Qdrant and Ollama.",
        )
        if chunk_size is not None:
            self._parser.add_argument(
                "--chunk-size", type=int, default=chunk_size, help="target maximum chunk size"
            )
        if overlap is not None:
            self._parser.add_argument(
                "--overlap", type=int, default=overlap, help="text repeated between chunks"
            )
        self._parser.add_argument(
            "--kinds", nargs="*", default=kinds, help="corpus kinds to use"
        )
        self._parser.add_argument(
            "--dataset",
            default=None,
            help="benchmark dataset name or path (see `chunking-datasets`); default demo",
        )
        self._parser.add_argument("--collection", default=None, help="Qdrant collection name")
        self._parser.add_argument("--k", type=int, default=5, help="chunks retrieved per query")
        self._parser.add_argument(
            "--split", choices=["train", "dev", "test"], default=None, help="evaluation split (default: both)"
        )
        self._parser.add_argument("--show", type=int, default=3, help="how many chunks to print")
        self._parser.add_argument(
            "--no-reset", action="store_true", help="reuse an existing collection"
        )

    @property
    def parser(self) -> argparse.ArgumentParser:
        """The underlying argparse parser, for callers that need it directly."""
        return self._parser

    def add_argument(self, *args: Any, **kwargs: Any) -> None:
        """Register a strategy-specific option.

        Accepts the same arguments as
        ``argparse.ArgumentParser.add_argument``. Parsed values surface in
        ``Settings.extras`` under their destination name.
        """
        self._parser.add_argument(*args, **kwargs)

    def parse(self, argv: list[str] | None = None) -> Settings:
        """Parse the command line into a ``Settings``.

        Args:
            argv: Arguments to parse. ``None`` means ``sys.argv[1:]``.

        Returns:
            The parsed settings. Shared options become named fields; anything
            else the parser was given lands in ``Settings.extras``.
        """
        namespace = vars(self._parser.parse_args(argv))
        extras = {key: value for key, value in namespace.items() if key not in _SHARED_KEYS}
        settings = Settings(
            mode=namespace["mode"],
            chunk_size=namespace.get("chunk_size"),
            overlap=namespace.get("overlap"),
            kinds=namespace.get("kinds"),
            dataset=namespace.get("dataset"),
            collection=namespace.get("collection"),
            k=namespace["k"],
            split=namespace.get("split"),
            show=namespace["show"],
            reset=not namespace["no_reset"],
            extras=extras,
        )
        settings.validate()
        return settings