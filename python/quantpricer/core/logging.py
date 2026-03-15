"""
Logging infrastructure for quantpricer.

This module provides standardized logging utilities for the quantpricer package.
It enables consistent logging across all modules with configurable verbosity levels.

Usage:
    >>> from quantpricer.core.logging import get_logger
    >>>
    >>> logger = get_logger(__name__)
    >>> logger.info("Bootstrapping USD curve")
    >>> logger.debug(f"Discount factor at 5Y: {df:.6f}")
    >>> logger.warning("Using fallback curve for projection")

Configuration:
    The logging level can be configured via:
    1. Environment variable: QUANTPRICER_LOG_LEVEL (DEBUG, INFO, WARNING, ERROR)
    2. Programmatically: configure_logging(level=logging.DEBUG)

    By default, logging is set to WARNING level to minimize noise.
"""

from __future__ import annotations

import logging
import os
import sys


# Package-level logger
_PACKAGE_LOGGER_NAME = "quantpricer"

# Default format for log messages
_DEFAULT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_SIMPLE_FORMAT = "%(levelname)s - %(name)s - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a quantpricer module.

    Args:
        name: Module name (typically __name__)

    Returns:
        Logger instance configured for quantpricer

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing bond cashflows")
    """
    # Ensure name is under quantpricer namespace
    if not name.startswith(_PACKAGE_LOGGER_NAME):
        # Extract module path after 'quantpricer.'
        if "quantpricer." in name:
            name = name
        else:
            name = f"{_PACKAGE_LOGGER_NAME}.{name}"

    return logging.getLogger(name)


def configure_logging(
    level: int = logging.WARNING,
    format_string: str | None = None,
    handler: logging.Handler | None = None,
) -> None:
    """
    Configure logging for the quantpricer package.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string for log messages
        handler: Custom handler (defaults to StreamHandler to stderr)

    Example:
        >>> import logging
        >>> configure_logging(level=logging.DEBUG)
        >>> configure_logging(level=logging.INFO, format_string="%(message)s")
    """
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Create handler
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)

    # Set format
    fmt = format_string or _SIMPLE_FORMAT
    handler.setFormatter(logging.Formatter(fmt))
    handler.setLevel(level)

    logger.addHandler(handler)

    # Prevent propagation to root logger
    logger.propagate = False


def configure_from_environment() -> None:
    """
    Configure logging based on environment variables.

    Environment variables:
        QUANTPRICER_LOG_LEVEL: One of DEBUG, INFO, WARNING, ERROR, CRITICAL
        QUANTPRICER_LOG_FORMAT: 'simple' or 'detailed'

    Example:
        $ export QUANTPRICER_LOG_LEVEL=DEBUG
        $ python my_script.py
    """
    level_name = os.environ.get("QUANTPRICER_LOG_LEVEL", "WARNING").upper()

    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    level = level_map.get(level_name, logging.WARNING)

    format_type = os.environ.get("QUANTPRICER_LOG_FORMAT", "simple").lower()
    format_string = _DEFAULT_FORMAT if format_type == "detailed" else _SIMPLE_FORMAT

    configure_logging(level=level, format_string=format_string)


def set_debug_mode(enabled: bool = True) -> None:
    """
    Enable or disable debug mode for quantpricer.

    Debug mode sets logging to DEBUG level for detailed output.

    Args:
        enabled: True to enable debug mode, False to restore WARNING level

    Example:
        >>> set_debug_mode(True)  # Enable debug logging
        >>> # ... run calculations ...
        >>> set_debug_mode(False)  # Restore normal logging
    """
    level = logging.DEBUG if enabled else logging.WARNING
    configure_logging(level=level)


class LogContext:
    """
    Context manager for temporary logging configuration.

    Useful for enabling debug logging for specific operations.

    Example:
        >>> with LogContext(level=logging.DEBUG):
        ...     # Debug logging enabled here
        ...     result = bootstrap_curve(quotes)
        >>> # Back to normal logging level
    """

    def __init__(
        self,
        level: int = logging.DEBUG,
        format_string: str | None = None,
    ):
        self.level = level
        self.format_string = format_string
        self._original_level: int | None = None
        self._original_handlers: list = []

    def __enter__(self) -> "LogContext":
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        self._original_level = logger.level
        self._original_handlers = logger.handlers.copy()

        configure_logging(level=self.level, format_string=self.format_string)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)

        # Restore original configuration
        logger.handlers.clear()
        for handler in self._original_handlers:
            logger.addHandler(handler)

        if self._original_level is not None:
            logger.setLevel(self._original_level)


# Module-level loggers for common categories
curves_logger = get_logger("curves")
pricing_logger = get_logger("pricing")
market_data_logger = get_logger("market_data")
calibration_logger = get_logger("calibration")
bootstrap_logger = get_logger("bootstrap")


# Initialize logging from environment on module load
configure_from_environment()
