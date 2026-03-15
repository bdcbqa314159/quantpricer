"""Tests for quantpricer.core.exceptions module."""

import pytest

from quantpricer.core.exceptions import (
    QuantPricerError,
    ValidationError,
    DataError,
    CurveError,
    MarketDataError,
    NumericalError,
    CalibrationError,
    ConfigurationError,
    CurrencyMismatchError,
    InstrumentError,
    PricingError,
)


class TestQuantPricerError:
    """Tests for QuantPricerError base exception."""

    def test_basic_creation(self):
        """Test creating with message only."""
        error = QuantPricerError("Test error")
        assert error.message == "Test error"
        assert error.details == {}

    def test_creation_with_details(self):
        """Test creating with message and details."""
        error = QuantPricerError("Test error", {"key": "value", "num": 42})
        assert error.message == "Test error"
        assert error.details == {"key": "value", "num": 42}

    def test_str_without_details(self):
        """Test string representation without details."""
        error = QuantPricerError("Test error")
        assert str(error) == "Test error"

    def test_str_with_details(self):
        """Test string representation with details."""
        error = QuantPricerError("Test error", {"key": "value"})
        assert "Test error" in str(error)
        assert "key=value" in str(error)

    def test_is_exception(self):
        """Test it's a proper exception."""
        with pytest.raises(QuantPricerError):
            raise QuantPricerError("Test")


class TestValidationError:
    """Tests for ValidationError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = ValidationError("Invalid input")
        assert isinstance(error, QuantPricerError)

    def test_can_catch_as_base(self):
        """Test can catch as base class."""
        with pytest.raises(QuantPricerError):
            raise ValidationError("Invalid")


class TestDataError:
    """Tests for DataError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = DataError("Missing data")
        assert isinstance(error, QuantPricerError)


class TestCurveError:
    """Tests for CurveError."""

    def test_inherits_from_data_error(self):
        """Test inheritance hierarchy."""
        error = CurveError("No curve")
        assert isinstance(error, DataError)
        assert isinstance(error, QuantPricerError)

    def test_with_details(self):
        """Test with curve-specific details."""
        error = CurveError(
            "Discount factors not monotonic",
            {"times": [1, 2, 3], "dfs": [0.99, 0.98, 0.985]}
        )
        assert "times" in error.details
        assert "dfs" in error.details


class TestMarketDataError:
    """Tests for MarketDataError."""

    def test_inherits_from_data_error(self):
        """Test inheritance hierarchy."""
        error = MarketDataError("No FX rate")
        assert isinstance(error, DataError)
        assert isinstance(error, QuantPricerError)


class TestNumericalError:
    """Tests for NumericalError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = NumericalError("Failed to converge")
        assert isinstance(error, QuantPricerError)


class TestCalibrationError:
    """Tests for CalibrationError."""

    def test_inherits_from_numerical_error(self):
        """Test inheritance hierarchy."""
        error = CalibrationError("Calibration failed")
        assert isinstance(error, NumericalError)
        assert isinstance(error, QuantPricerError)

    def test_with_calibration_details(self):
        """Test with calibration-specific details."""
        error = CalibrationError(
            "Model calibration failed",
            {"iterations": 1000, "final_error": 0.05}
        )
        assert error.details["iterations"] == 1000


class TestConfigurationError:
    """Tests for ConfigurationError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = ConfigurationError("Invalid config")
        assert isinstance(error, QuantPricerError)


class TestCurrencyMismatchError:
    """Tests for CurrencyMismatchError."""

    def test_inherits_from_validation_error(self):
        """Test inheritance hierarchy."""
        error = CurrencyMismatchError("EUR", "USD")
        assert isinstance(error, ValidationError)
        assert isinstance(error, QuantPricerError)

    def test_stores_currencies(self):
        """Test currency attributes are stored."""
        error = CurrencyMismatchError("EUR", "USD")
        assert error.instrument_currency == "EUR"
        assert error.curve_currency == "USD"

    def test_auto_message(self):
        """Test automatic message generation."""
        error = CurrencyMismatchError("EUR", "USD")
        assert "EUR" in str(error)
        assert "USD" in str(error)
        assert "mismatch" in str(error).lower()

    def test_none_curve_currency(self):
        """Test message when curve currency is None."""
        error = CurrencyMismatchError("EUR", None)
        assert "EUR" in str(error)
        assert "no currency" in str(error).lower() or "None" in str(error)

    def test_custom_message(self):
        """Test custom message override."""
        error = CurrencyMismatchError("EUR", "USD", "Custom error message")
        assert error.message == "Custom error message"

    def test_details_populated(self):
        """Test details dict is populated."""
        error = CurrencyMismatchError("EUR", "USD")
        assert "instrument_currency" in error.details
        assert "curve_currency" in error.details


class TestInstrumentError:
    """Tests for InstrumentError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = InstrumentError("Invalid instrument")
        assert isinstance(error, QuantPricerError)


class TestPricingError:
    """Tests for PricingError."""

    def test_inherits_from_base(self):
        """Test inheritance hierarchy."""
        error = PricingError("Pricing failed")
        assert isinstance(error, QuantPricerError)


class TestExceptionHierarchy:
    """Tests for the exception hierarchy."""

    def test_catch_all_with_base(self):
        """Test catching all quantpricer errors with base class."""
        exceptions = [
            ValidationError("test"),
            DataError("test"),
            CurveError("test"),
            MarketDataError("test"),
            NumericalError("test"),
            CalibrationError("test"),
            ConfigurationError("test"),
            InstrumentError("test"),
            PricingError("test"),
        ]

        for exc in exceptions:
            with pytest.raises(QuantPricerError):
                raise exc

    def test_data_errors_catchable_together(self):
        """Test catching all data errors with DataError."""
        with pytest.raises(DataError):
            raise CurveError("test")

        with pytest.raises(DataError):
            raise MarketDataError("test")

    def test_numerical_errors_catchable_together(self):
        """Test catching all numerical errors with NumericalError."""
        with pytest.raises(NumericalError):
            raise CalibrationError("test")
