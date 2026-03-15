"""Tests for quantpricer.core.logging module."""

import logging
import os
import pytest
from unittest.mock import patch

from quantpricer.core.logging import (
    get_logger,
    configure_logging,
    configure_from_environment,
    set_debug_mode,
    LogContext,
    _PACKAGE_LOGGER_NAME,
)


class TestGetLogger:
    """Tests for get_logger function."""

    def test_returns_logger(self):
        """Test that get_logger returns a Logger instance."""
        logger = get_logger("test_module")
        assert isinstance(logger, logging.Logger)

    def test_logger_name_with_quantpricer_prefix(self):
        """Test logger name when already has quantpricer prefix."""
        logger = get_logger("quantpricer.curves")
        assert logger.name == "quantpricer.curves"

    def test_logger_name_without_prefix(self):
        """Test logger name when missing quantpricer prefix."""
        logger = get_logger("my_module")
        assert logger.name == "quantpricer.my_module"

    def test_logger_name_with_nested_quantpricer(self):
        """Test logger name with nested quantpricer reference."""
        logger = get_logger("some.quantpricer.module")
        assert "quantpricer" in logger.name


class TestConfigureLogging:
    """Tests for configure_logging function."""

    def teardown_method(self):
        """Reset logging after each test."""
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)

    def test_sets_level(self):
        """Test that configure_logging sets the log level."""
        configure_logging(level=logging.DEBUG)
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.DEBUG

    def test_default_level(self):
        """Test default log level."""
        configure_logging()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_custom_format(self):
        """Test custom format string."""
        configure_logging(level=logging.INFO, format_string="%(message)s")
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert len(logger.handlers) == 1
        assert logger.handlers[0].formatter._fmt == "%(message)s"

    def test_custom_handler(self):
        """Test custom handler."""
        handler = logging.FileHandler("/dev/null")
        configure_logging(level=logging.INFO, handler=handler)
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert handler in logger.handlers

    def test_clears_existing_handlers(self):
        """Test that configure_logging clears existing handlers."""
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.addHandler(logging.StreamHandler())
        logger.addHandler(logging.StreamHandler())

        configure_logging(level=logging.INFO)

        assert len(logger.handlers) == 1

    def test_prevents_propagation(self):
        """Test that propagate is set to False."""
        configure_logging()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.propagate is False


class TestConfigureFromEnvironment:
    """Tests for configure_from_environment function."""

    def teardown_method(self):
        """Reset logging and environment after each test."""
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)
        os.environ.pop("QUANTPRICER_LOG_LEVEL", None)
        os.environ.pop("QUANTPRICER_LOG_FORMAT", None)

    def test_default_without_env_vars(self):
        """Test default configuration without environment variables."""
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_debug_level_from_env(self):
        """Test DEBUG level from environment."""
        os.environ["QUANTPRICER_LOG_LEVEL"] = "DEBUG"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.DEBUG

    def test_info_level_from_env(self):
        """Test INFO level from environment."""
        os.environ["QUANTPRICER_LOG_LEVEL"] = "INFO"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.INFO

    def test_error_level_from_env(self):
        """Test ERROR level from environment."""
        os.environ["QUANTPRICER_LOG_LEVEL"] = "ERROR"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.ERROR

    def test_critical_level_from_env(self):
        """Test CRITICAL level from environment."""
        os.environ["QUANTPRICER_LOG_LEVEL"] = "CRITICAL"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.CRITICAL

    def test_invalid_level_defaults_to_warning(self):
        """Test that invalid level defaults to WARNING."""
        os.environ["QUANTPRICER_LOG_LEVEL"] = "INVALID"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_detailed_format_from_env(self):
        """Test detailed format from environment."""
        os.environ["QUANTPRICER_LOG_FORMAT"] = "detailed"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert len(logger.handlers) == 1
        # Detailed format includes timestamp
        assert "asctime" in logger.handlers[0].formatter._fmt

    def test_simple_format_from_env(self):
        """Test simple format from environment."""
        os.environ["QUANTPRICER_LOG_FORMAT"] = "simple"
        configure_from_environment()
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert len(logger.handlers) == 1
        # Simple format doesn't include timestamp
        assert "asctime" not in logger.handlers[0].formatter._fmt


class TestSetDebugMode:
    """Tests for set_debug_mode function."""

    def teardown_method(self):
        """Reset logging after each test."""
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)

    def test_enable_debug(self):
        """Test enabling debug mode."""
        set_debug_mode(enabled=True)
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.DEBUG

    def test_disable_debug(self):
        """Test disabling debug mode."""
        set_debug_mode(enabled=True)
        set_debug_mode(enabled=False)
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_default_enables(self):
        """Test that default call enables debug."""
        set_debug_mode()  # Default is True
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.DEBUG


class TestLogContext:
    """Tests for LogContext context manager."""

    def teardown_method(self):
        """Reset logging after each test."""
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)

    def test_temporarily_sets_level(self):
        """Test that LogContext temporarily sets level."""
        configure_logging(level=logging.WARNING)

        with LogContext(level=logging.DEBUG):
            logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
            assert logger.level == logging.DEBUG

        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_restores_original_level(self):
        """Test that original level is restored."""
        configure_logging(level=logging.INFO)

        with LogContext(level=logging.DEBUG):
            pass

        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.INFO

    def test_restores_handlers(self):
        """Test that original handlers are restored."""
        configure_logging(level=logging.WARNING)
        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        original_handler_count = len(logger.handlers)

        with LogContext(level=logging.DEBUG):
            # Inside context, handlers may change
            pass

        assert len(logger.handlers) == original_handler_count

    def test_custom_format(self):
        """Test LogContext with custom format."""
        with LogContext(level=logging.DEBUG, format_string="%(message)s"):
            logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
            assert logger.handlers[0].formatter._fmt == "%(message)s"

    def test_exception_still_restores(self):
        """Test that exception doesn't prevent restoration."""
        configure_logging(level=logging.WARNING)

        try:
            with LogContext(level=logging.DEBUG):
                raise ValueError("Test error")
        except ValueError:
            pass

        logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
        assert logger.level == logging.WARNING

    def test_returns_self(self):
        """Test that context manager returns self."""
        with LogContext(level=logging.DEBUG) as ctx:
            assert isinstance(ctx, LogContext)
            assert ctx.level == logging.DEBUG


class TestModuleLevelLoggers:
    """Tests for pre-defined module-level loggers."""

    def test_curves_logger_exists(self):
        """Test curves_logger exists."""
        from quantpricer.core.logging import curves_logger
        assert isinstance(curves_logger, logging.Logger)

    def test_pricing_logger_exists(self):
        """Test pricing_logger exists."""
        from quantpricer.core.logging import pricing_logger
        assert isinstance(pricing_logger, logging.Logger)

    def test_market_data_logger_exists(self):
        """Test market_data_logger exists."""
        from quantpricer.core.logging import market_data_logger
        assert isinstance(market_data_logger, logging.Logger)

    def test_calibration_logger_exists(self):
        """Test calibration_logger exists."""
        from quantpricer.core.logging import calibration_logger
        assert isinstance(calibration_logger, logging.Logger)

    def test_bootstrap_logger_exists(self):
        """Test bootstrap_logger exists."""
        from quantpricer.core.logging import bootstrap_logger
        assert isinstance(bootstrap_logger, logging.Logger)


class TestLogContextExitWithoutEnter:
    """Test LogContext.__exit__ when __enter__ was never called (189->exit)."""

    def test_exit_without_enter_skips_set_level(self):
        """When __exit__ is called without __enter__, _original_level is None
        and setLevel is skipped (branch 189->exit)."""
        ctx = LogContext(level=logging.DEBUG)
        # _original_level is None since __enter__ was never called
        assert ctx._original_level is None
        # Call __exit__ directly — should not raise
        ctx.__exit__(None, None, None)
        # _original_level is still None
        assert ctx._original_level is None
