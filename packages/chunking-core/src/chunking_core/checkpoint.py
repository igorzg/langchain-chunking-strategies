"""Incremental checkpointing for long-running benchmark runs.

The end-to-end RAG evaluation runs a real chat model over every strategy and can
take many minutes. If it is interrupted, ``RunCheckpoint`` lets it resume: each
finished strategy is written to a JSON file, and a restarted run skips the
strategies already recorded.

The file is written atomically (temp file then replace) after every item, so an
interrupted write never leaves a half-written checkpoint.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunCheckpoint:
    """A resumable record of finished work keyed by a string id.

    Args:
        path: File the checkpoint is stored in. Created on first record.
    """

    path: Path
    _done: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.path.is_file():
            self._done = json.loads(self.path.read_text(encoding="utf-8")).get("done", {})

    def has(self, key: str) -> bool:
        """True when ``key`` has already been recorded."""
        return key in self._done

    def get(self, key: str) -> Any:
        """Return the recorded payload for ``key`` (or ``None``)."""
        return self._done.get(key)

    def keys(self) -> list[str]:
        """Keys recorded so far, in insertion order."""
        return list(self._done)

    def record(self, key: str, payload: Any) -> None:
        """Record ``payload`` for ``key`` and persist atomically."""
        self._done[key] = payload
        self._flush()

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(
            json.dumps({"done": self._done}, indent=2), encoding="utf-8"
        )
        os.replace(temp, self.path)

    def clear(self) -> None:
        """Forget everything and delete the checkpoint file."""
        self._done = {}
        if self.path.is_file():
            self.path.unlink()
