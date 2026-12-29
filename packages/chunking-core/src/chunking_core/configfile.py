"""Dataset configuration files: YAML first, JSON still accepted.

Dataset configuration — ``manifest``, ``queries``, ``relevance``, ``human_labels`` —
is YAML: nested queries read much better in block style than in JSON. JSON files
are still read so an existing dataset directory keeps working, and a document
file that happens to be JSON (``documents/records.json``) is a document, not
configuration, and is parsed by its own parser.

Pieces:

- :class:`ConfigFile` — ``read(path)``, ``write(data, path)`` and
  ``resolve(directory, base)`` (looks for ``<base>.yaml``, ``.yml``, then
  ``.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

YAML_SUFFIXES: tuple[str, ...] = (".yaml", ".yml")
JSON_SUFFIXES: tuple[str, ...] = (".json",)
#: Order tried by :meth:`ConfigFile.resolve`.
RESOLVE_ORDER: tuple[str, ...] = (".yaml", ".yml", ".json")

#: Output width for YAML dumps: wide enough that long passages stay on one line.
YAML_WIDTH = 4096


class ConfigFile:
    """Reads and writes dataset configuration as YAML (JSON accepted)."""

    @staticmethod
    def is_yaml(path: str | Path) -> bool:
        """True when ``path`` has a YAML suffix."""
        return Path(path).suffix.lower() in YAML_SUFFIXES

    @staticmethod
    def is_json(path: str | Path) -> bool:
        """True when ``path`` has a ``.json`` suffix."""
        return Path(path).suffix.lower() in JSON_SUFFIXES

    @classmethod
    def read(cls, path: str | Path) -> Any:
        """Load a configuration file.

        YAML files are parsed with ``yaml.safe_load``; ``.json`` files with
        ``json.loads``; any other suffix is tried as YAML (a JSON superset).

        Args:
            path: File to read.

        Returns:
            The decoded object.
        """
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if cls.is_json(path):
            return json.loads(text)
        return yaml.safe_load(text)

    @classmethod
    def write(cls, data: Any, path: str | Path) -> Path:
        """Write a configuration file, YAML unless the path ends in ``.json``.

        Args:
            data: JSON/YAML-serialisable object.
            path: Destination; parent directories are created.

        Returns:
            The written path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if cls.is_json(path):
            text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        else:
            text = yaml.safe_dump(
                data,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
                width=YAML_WIDTH,
            )
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def resolve(directory: str | Path, base: str) -> Path:
        """Find the configuration file for ``base``.

        Checks ``<base>.yaml``, ``<base>.yml`` then ``<base>.json``. When none
        exists, returns ``<base>.yaml`` so error messages name the YAML path.

        Args:
            directory: Directory to look in.
            base: File stem, e.g. ``queries``.

        Returns:
            The existing file, or the would-be ``.yaml`` path.
        """
        folder = Path(directory)
        for suffix in RESOLVE_ORDER:
            candidate = folder / f"{base}{suffix}"
            if candidate.is_file():
                return candidate
        return folder / f"{base}.yaml"

    @staticmethod
    def suffix_for(path: str | Path, default: str = ".yaml") -> str:
        """Suffix for writing next to ``path``: ``.json`` stays JSON, else ``default``."""
        suffix = Path(path).suffix.lower()
        return suffix if suffix in (".json", ".yaml", ".yml") else default
