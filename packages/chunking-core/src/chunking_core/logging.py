"""Structured logging for the benchmark and evaluation runners.

Log records are emitted as ``event key=value ...`` lines, so a run's progress
can be grepped or parsed without a logging framework. The level is controlled
by ``CHUNKING_LOG_LEVEL`` (default ``INFO``).

Usage::

    from chunking_core.logging import StructuredLogger

    log = StructuredLogger("benchmark")
    log.info("strategy_start", strategy="02 Recursive", k=5)
"""

from __future__ import annotations

import logging
import os
from typing import Any

DEFAULT_LEVEL = "INFO"


class KeyValueFormatter(logging.Formatter):
    """Formats a record as ``LEVEL message key=value ...``."""

    def format(self, record: logging.LogRecord) -> str:
        """Render the record with its structured fields appended."""
        message = f"{record.levelname} {record.getMessage()}"
        fields = getattr(record, "fields", None) or {}
        if fields:
            message += " " + " ".join(f"{key}={value}" for key, value in fields.items())
        return message


def get_logger(name: str = "chunking") -> logging.Logger:
    """Return a configured logger with the structured formatter attached once."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(KeyValueFormatter())
        logger.addHandler(handler)
        logger.propagate = False
        level = os.environ.get("CHUNKING_LOG_LEVEL", DEFAULT_LEVEL).upper()
        logger.setLevel(getattr(logging, level, logging.INFO))
    return logger


class StructuredLogger:
    """Thin wrapper that logs events with structured key-value fields.

    Args:
        name: Logger name. Defaults to ``chunking``.
    """

    def __init__(self, name: str = "chunking") -> None:
        self._logger = get_logger(name)

    def info(self, event: str, **fields: Any) -> None:
        """Log an informational event."""
        self._logger.info(event, extra={"fields": fields})

    def warning(self, event: str, **fields: Any) -> None:
        """Log a warning event."""
        self._logger.warning(event, extra={"fields": fields})

    def error(self, event: str, **fields: Any) -> None:
        """Log an error event."""
        self._logger.error(event, extra={"fields": fields})

    def debug(self, event: str, **fields: Any) -> None:
        """Log a debug event."""
        self._logger.debug(event, extra={"fields": fields})
