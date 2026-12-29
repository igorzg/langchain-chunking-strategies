"""List and validate the datasets the benchmark knows about.

``chunking-datasets`` lists ``demo`` plus every ``datasets/<name>/`` directory
and, with ``--validate``, runs :meth:`BenchmarkDataset.validate` on each.

Usage::

    uv run chunking-datasets
    uv run chunking-datasets --validate
"""

from __future__ import annotations

import argparse

from chunking_core import DatasetRegistry


class DatasetsCli:
    """Parses the datasets command line and prints the registry."""

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            description="List benchmark datasets and validate them.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._parser.add_argument("name", nargs="?", default=None, help="show one dataset only")
        self._parser.add_argument(
            "--validate", action="store_true", help="run the dataset validation checks"
        )

    @classmethod
    def main(cls) -> None:
        """Console script entry point."""
        cls().run()

    def run(self) -> None:
        args = self._parser.parse_args()
        names = (args.name,) if args.name else DatasetRegistry.names()
        print(f"{'dataset':14} {'version':8} {'queries':>7} {'docs':>5} {'purpose':12} {'license':10}")
        for name in names:
            dataset = DatasetRegistry.open(name)
            metadata = dataset.metadata()
            print(
                f"{name:14} {metadata.version:8} {len(dataset.load_queries()):>7} "
                f"{len(dataset.load_documents()):>5} {metadata.purpose:12} {metadata.license:10}"
            )
            if args.validate:
                result = dataset.validate()
                for error in result.errors:
                    print(f"    ERROR: {error}")
                for warning in result.warnings[:5]:
                    print(f"    warning: {warning}")
                print(f"    validation: {result.summary()}")


if __name__ == "__main__":
    DatasetsCli.main()
