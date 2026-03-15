"""
Custom exceptions for quantpricer.

This module defines a hierarchy of exceptions that provide more specific
error information than built-in Python exceptions.

Exception Hierarchy:
    QuantPricerError (base)
    ├── ValidationError - Invalid inputs or parameters
    ├── DataError - Missing or invalid market data
    │   ├── CurveError - Curve-related errors
    │   └── MarketDataError - Market data lookup failures
    ├── NumericalError - Numerical computation failures
    │   └── CalibrationError - Model calibration failures
    └── ConfigurationError - Configuration or setup issues

Usage:
    >>> from quantpricer.core.exceptions import ValidationError, CurveError
    >>>
    >>> if rate < -0.10:
    ...     raise ValidationError(f"Rate {rate} below minimum bound -10%")
    >>>
    >>> if currency not in available_curves:
    ...     raise CurveError(f"No discount curve for {currency}")
"""

from __future__ import annotations

from typing import Any


class QuantPricerError(Exception):
    """
    Base exception for all quantpricer errors.

    All custom exceptions in quantpricer inherit from this class,
    making it easy to catch any quantpricer-specific error.

    Example:
        >>> try:
        ...     price_bond(bond, curve)
        ... except QuantPricerError as e:
        ...     logger.error(f"Pricing failed: {e}")
    """

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            detail_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            return f"{self.message} ({detail_str})"
        return self.message


class ValidationError(QuantPricerError):
    """
    Raised for invalid inputs or parameters.

    Use this exception when:
    - Input values are outside valid ranges
    - Required parameters are missing
    - Parameter combinations are invalid
    - Type constraints are violated

    Examples:
        >>> raise ValidationError("Notional must be positive", {"notional": -100})
        >>> raise ValidationError("Maturity must be after start date")
    """
    pass


class DataError(QuantPricerError):
    """
    Raised for missing or invalid market data.

    Base class for data-related errors. Use more specific subclasses
    when applicable (CurveError, MarketDataError).
    """
    pass


class CurveError(DataError):
    """
    Raised for curve-related errors.

    Use this exception when:
    - A required curve is not available
    - Curve data is invalid or inconsistent
    - Curve interpolation fails
    - Curve building/bootstrapping fails

    Examples:
        >>> raise CurveError("No discount curve for EUR")
        >>> raise CurveError(
        ...     "Discount factors not monotonically decreasing",
        ...     {"times": times, "dfs": dfs}
        ... )
    """
    pass


class MarketDataError(DataError):
    """
    Raised for market data lookup failures.

    Use this exception when:
    - FX spot rates are not available
    - Volatility surfaces are missing
    - Reference rates cannot be found

    Examples:
        >>> raise MarketDataError("No FX rate for EUR/JPY")
        >>> raise MarketDataError("Volatility surface not found", {"underlying": "AAPL"})
    """
    pass


class NumericalError(QuantPricerError):
    """
    Raised for numerical computation failures.

    Use this exception when:
    - Root finding fails to converge
    - Matrix operations fail (singular matrix)
    - Numerical overflow/underflow occurs
    - Invalid mathematical operations (log of negative)

    Examples:
        >>> raise NumericalError("Newton-Raphson failed to converge after 100 iterations")
        >>> raise NumericalError("Cannot compute log of non-positive value", {"value": -0.01})
    """
    pass


class CalibrationError(NumericalError):
    """
    Raised when model calibration fails to converge.

    Use this exception when:
    - Model calibration doesn't converge
    - Calibration produces invalid parameters
    - Optimization bounds are violated

    Examples:
        >>> raise CalibrationError(
        ...     "Vasicek calibration failed",
        ...     {"iterations": 1000, "final_error": 0.05}
        ... )
    """
    pass


class ConfigurationError(QuantPricerError):
    """
    Raised for configuration or setup issues.

    Use this exception when:
    - Required dependencies are missing
    - Configuration files are invalid
    - Environment is not properly set up

    Examples:
        >>> raise ConfigurationError("JAX not available for AAD calculations")
        >>> raise ConfigurationError("Invalid calendar configuration")
    """
    pass


class CurrencyMismatchError(ValidationError):
    """
    Raised when instrument and curve currencies don't match.

    This exception provides structured information about the mismatch.

    Attributes:
        instrument_currency: Currency of the instrument
        curve_currency: Currency of the curve

    Example:
        >>> raise CurrencyMismatchError(Currency.EUR, Currency.USD)
    """

    def __init__(
        self,
        instrument_currency: Any,
        curve_currency: Any | None,
        message: str | None = None,
    ):
        self.instrument_currency = instrument_currency
        self.curve_currency = curve_currency

        if message is None:
            if curve_currency is None:
                message = f"Curve has no currency specified for {instrument_currency} instrument"
            else:
                message = f"Currency mismatch: instrument={instrument_currency}, curve={curve_currency}"

        super().__init__(
            message,
            {
                "instrument_currency": str(instrument_currency),
                "curve_currency": str(curve_currency) if curve_currency else None,
            }
        )


class InstrumentError(QuantPricerError):
    """
    Raised for instrument-related errors.

    Use this exception when:
    - Instrument specification is invalid
    - Instrument state is inconsistent
    - Operations on expired instruments fail

    Examples:
        >>> raise InstrumentError("Bond has matured", {"maturity": date(2020, 1, 1)})
    """
    pass


class PricingError(QuantPricerError):
    """
    Raised when pricing calculations fail.

    Use this exception when:
    - Pricing model produces invalid results
    - Required inputs for pricing are missing
    - Pricing constraints are violated

    Examples:
        >>> raise PricingError("Cannot price expired option")
        >>> raise PricingError("Negative probability in tree model")
    """
    pass
