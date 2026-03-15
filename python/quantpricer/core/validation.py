"""
Central validation utilities for quantpricer.

This module provides standardized validation functions used throughout
the quantpricer library. Centralizing validation ensures consistent
error messages and behavior.

Usage:
    >>> from quantpricer.core.validation import Validator, validate_discount_factors
    >>>
    >>> Validator.positive(notional, "notional")
    >>> Validator.probability(recovery_rate, "recovery_rate")
    >>> Validator.date_order(start_date, end_date)
    >>>
    >>> validate_discount_factors(times, dfs)  # Comprehensive DF validation

Rate Bounds:
    The module defines configurable bounds for various rate types.
    These can be adjusted for different market conditions (e.g., negative rates).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, List, Sequence, Tuple

import numpy as np

from quantpricer.core.exceptions import ValidationError, CurveError, NumericalError
from quantpricer.core.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Rate Bounds Configuration
# =============================================================================

@dataclass
class RateBounds:
    """Configuration for rate validation bounds."""
    min_value: float
    max_value: float
    description: str
    allow_negative: bool = False


# =============================================================================
# Default Rate Bounds
# =============================================================================
# These bounds are based on historical market observations and practical limits.
# They are designed to catch data errors while accommodating extreme but valid scenarios.
#
# Rationale for each bound:
# - ytm: -10% seen in Swiss/German govies at peak negative rate era (2019-2021);
#        +100% catches data errors (even distressed debt rarely exceeds 50% YTM)
# - z_spread/i_spread/oas: Similar logic; spreads rarely exceed 5000bp even for CCC credits
# - discount_rate/zero_rate: -5% floor for negative rate environments (EUR, CHF, JPY);
#        +50% ceiling is generous for emerging market scenarios
# - forward_rate: Wider range than spot rates to accommodate curve shapes
# - coupon_rate: No negative coupons exist; 50% max handles PIK and distressed restructurings
# - repo_rate: Negative repo (special collateral) to modest positive
# - basis_spread: Cross-currency and tenor basis typically within ±500bp
# - volatility: 0-500% covers normal vol to extreme scenarios (VIX spike, etc.)
#
# These can be overridden for specific use cases via get_rate_bounds() or direct assignment.
# =============================================================================

RATE_BOUNDS = {
    "ytm": RateBounds(-0.10, 1.00, "Yield to maturity", allow_negative=True),
    "z_spread": RateBounds(-0.10, 0.50, "Z-spread", allow_negative=True),
    "i_spread": RateBounds(-0.10, 0.50, "I-spread", allow_negative=True),
    "oas": RateBounds(-0.10, 0.50, "Option-adjusted spread", allow_negative=True),
    "discount_rate": RateBounds(-0.05, 0.50, "Discount rate", allow_negative=True),
    "zero_rate": RateBounds(-0.05, 0.50, "Zero rate", allow_negative=True),
    "forward_rate": RateBounds(-0.10, 1.00, "Forward rate", allow_negative=True),
    "coupon_rate": RateBounds(0.0, 0.50, "Coupon rate", allow_negative=False),
    "repo_rate": RateBounds(-0.05, 0.30, "Repo rate", allow_negative=True),
    "basis_spread": RateBounds(-0.05, 0.05, "Basis spread", allow_negative=True),
    "volatility": RateBounds(0.0, 5.0, "Volatility", allow_negative=False),
}


def get_rate_bounds(rate_type: str) -> RateBounds:
    """
    Get bounds configuration for a rate type.

    Checks config overrides first, then falls back to default bounds.
    Config overrides can be set via:
        set_config(validation=ValidationConfig(rate_bound_overrides={'coupon_rate': (0, 1.0)}))
    """
    from quantpricer.core.config import get_config

    config = get_config()

    # Check for config overrides
    if rate_type in config.validation.rate_bound_overrides:
        min_val, max_val = config.validation.rate_bound_overrides[rate_type]
        default = RATE_BOUNDS.get(rate_type)
        return RateBounds(
            min_val,
            max_val,
            default.description if default else f"Custom: {rate_type}",
            allow_negative=min_val < 0,
        )

    # Apply config-level overrides for common bounds
    if rate_type == "coupon_rate":
        return RateBounds(
            0.0,
            config.validation.max_coupon_rate,
            "Coupon rate",
            allow_negative=False,
        )
    if rate_type == "zero_rate":
        return RateBounds(
            config.validation.min_zero_rate,
            0.50,
            "Zero rate",
            allow_negative=True,
        )
    if rate_type == "forward_rate":
        return RateBounds(
            -0.10,
            config.validation.max_forward_rate,
            "Forward rate",
            allow_negative=True,
        )

    return RATE_BOUNDS.get(
        rate_type,
        RateBounds(-1.0, 1.0, f"Unknown rate type: {rate_type}", allow_negative=True)
    )


def set_rate_bounds(rate_type: str, min_value: float, max_value: float) -> None:
    """
    Set custom bounds for a rate type via config.

    This is a convenience function for setting bounds programmatically.

    Args:
        rate_type: The rate type to configure
        min_value: Minimum allowed value
        max_value: Maximum allowed value

    Example:
        >>> set_rate_bounds('coupon_rate', 0.0, 1.0)  # Allow up to 100% coupon
    """
    from quantpricer.core.config import get_config

    config = get_config()
    config.validation.rate_bound_overrides[rate_type] = (min_value, max_value)


def validate_rate(
    rate: float,
    rate_type: str,
    clip: bool = False,
    raise_on_violation: bool = True,
) -> float:
    """
    Validate a rate against defined bounds.

    Args:
        rate: The rate value to validate
        rate_type: Type of rate (ytm, z_spread, etc.)
        clip: If True, clip rate to bounds instead of raising
        raise_on_violation: If True, raise ValidationError on violation

    Returns:
        The validated (and possibly clipped) rate

    Raises:
        ValidationError: If rate is out of bounds and raise_on_violation is True
    """
    bounds = get_rate_bounds(rate_type)

    if rate < bounds.min_value or rate > bounds.max_value:
        msg = (
            f"{bounds.description} {rate:.4%} outside bounds "
            f"[{bounds.min_value:.4%}, {bounds.max_value:.4%}]"
        )

        if clip:
            clipped_rate = max(bounds.min_value, min(bounds.max_value, rate))
            logger.warning(f"{msg}, clipping to {clipped_rate:.4%}")
            return clipped_rate
        elif raise_on_violation:
            raise ValidationError(msg, {"rate": rate, "type": rate_type})
        else:
            logger.warning(msg)

    return rate


# =============================================================================
# Core Validator Class
# =============================================================================

class Validator:
    """
    Central validation utilities.

    All methods are static and raise ValidationError on failure.

    Example:
        >>> Validator.positive(100.0, "notional")  # OK
        >>> Validator.positive(-100.0, "notional")  # Raises ValidationError
    """

    @staticmethod
    def positive(value: float, name: str) -> None:
        """Validate that value is strictly positive (> 0)."""
        if value <= 0:
            raise ValidationError(
                f"{name} must be positive, got {value}",
                {"field": name, "value": value}
            )

    @staticmethod
    def non_negative(value: float, name: str) -> None:
        """Validate that value is non-negative (>= 0)."""
        if value < 0:
            raise ValidationError(
                f"{name} must be non-negative, got {value}",
                {"field": name, "value": value}
            )

    @staticmethod
    def in_range(
        value: float,
        min_val: float,
        max_val: float,
        name: str,
        inclusive: bool = True,
    ) -> None:
        """Validate that value is within a range."""
        if inclusive:
            if not (min_val <= value <= max_val):
                raise ValidationError(
                    f"{name} must be in [{min_val}, {max_val}], got {value}",
                    {"field": name, "value": value, "min": min_val, "max": max_val}
                )
        else:
            if not (min_val < value < max_val):
                raise ValidationError(
                    f"{name} must be in ({min_val}, {max_val}), got {value}",
                    {"field": name, "value": value, "min": min_val, "max": max_val}
                )

    @staticmethod
    def probability(value: float, name: str) -> None:
        """Validate that value is a valid probability in [0, 1]."""
        Validator.in_range(value, 0.0, 1.0, name)

    @staticmethod
    def date_order(
        start: date,
        end: date,
        start_name: str = "start_date",
        end_name: str = "end_date",
        allow_equal: bool = False,
    ) -> None:
        """Validate that start date is before end date."""
        if allow_equal:
            if start > end:
                raise ValidationError(
                    f"{start_name} ({start}) must be on or before {end_name} ({end})",
                    {"start": str(start), "end": str(end)}
                )
        else:
            if start >= end:
                raise ValidationError(
                    f"{start_name} ({start}) must be before {end_name} ({end})",
                    {"start": str(start), "end": str(end)}
                )

    @staticmethod
    def not_empty(collection: Any, name: str) -> None:
        """Validate that collection is not empty."""
        if not collection:
            raise ValidationError(
                f"{name} cannot be empty",
                {"field": name}
            )

    @staticmethod
    def same_length(
        seq1: Sequence,
        seq2: Sequence,
        name1: str = "sequence1",
        name2: str = "sequence2",
    ) -> None:
        """Validate that two sequences have the same length."""
        if len(seq1) != len(seq2):
            raise ValidationError(
                f"{name1} and {name2} must have same length, "
                f"got {len(seq1)} and {len(seq2)}",
                {"len1": len(seq1), "len2": len(seq2)}
            )

    @staticmethod
    def is_finite(value: float, name: str) -> None:
        """Validate that value is finite (not NaN or infinity)."""
        if not np.isfinite(value):
            raise NumericalError(
                f"{name} must be finite, got {value}",
                {"field": name, "value": value}
            )

    @staticmethod
    def all_finite(values: Sequence[float], name: str) -> None:
        """Validate that all values in sequence are finite."""
        arr = np.asarray(values)
        if not np.all(np.isfinite(arr)):
            bad_indices = np.where(~np.isfinite(arr))[0]
            raise NumericalError(
                f"{name} contains non-finite values at indices {bad_indices.tolist()}",
                {"field": name, "bad_indices": bad_indices.tolist()}
            )


# =============================================================================
# Discount Factor Validation
# =============================================================================

def validate_discount_factors(
    times: Sequence[float],
    discount_factors: Sequence[float],
    strict: bool = True,
    allow_negative_times: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Comprehensive validation for discount factor curves.

    Checks:
    - Same length for times and discount factors
    - Times are non-negative (unless allow_negative_times)
    - Times are monotonically increasing
    - Discount factors are in (0, 1]
    - Discount factors are monotonically non-increasing
    - All values are finite

    Args:
        times: Array of time points
        discount_factors: Array of discount factors
        strict: If True, raise on violations. If False, log warnings.
        allow_negative_times: If True, allow negative time values

    Returns:
        Tuple of validated (times, discount_factors) as numpy arrays

    Raises:
        ValidationError: If validation fails and strict=True
        CurveError: For curve-specific violations
    """
    times = np.asarray(times, dtype=float)
    dfs = np.asarray(discount_factors, dtype=float)

    errors: List[str] = []

    # Length check
    if len(times) != len(dfs):
        errors.append(
            f"times ({len(times)}) and discount_factors ({len(dfs)}) must have same length"
        )

    # Finite check
    if not np.all(np.isfinite(times)):
        errors.append("times contains non-finite values")
    if not np.all(np.isfinite(dfs)):
        errors.append("discount_factors contains non-finite values")

    # Only continue with other checks if basic checks pass
    if errors:
        msg = "; ".join(errors)
        if strict:
            raise ValidationError(msg)
        logger.warning(f"Discount factor validation: {msg}")
        return times, dfs

    # Time checks
    if not allow_negative_times and np.any(times < 0):
        errors.append(f"times contains negative values: min={times.min():.4f}")

    if len(times) > 1:
        time_diffs = np.diff(times)
        if np.any(time_diffs <= 0):
            errors.append("times must be strictly increasing")

    # Discount factor range check
    if np.any(dfs <= 0):
        min_df = dfs.min()
        errors.append(f"discount_factors must be > 0, got min={min_df:.6f}")

    if np.any(dfs > 1):
        max_df = dfs.max()
        errors.append(f"discount_factors must be <= 1, got max={max_df:.6f}")

    # Monotonicity check (DFs should decrease with time)
    if len(dfs) > 1:
        df_diffs = np.diff(dfs)
        if np.any(df_diffs > 1e-10):  # Small tolerance for numerical noise
            violations = np.where(df_diffs > 1e-10)[0]
            errors.append(
                f"discount_factors must be monotonically non-increasing, "
                f"violations at indices {violations.tolist()}"
            )

    if errors:
        msg = "; ".join(errors)
        if strict:
            raise CurveError(msg, {"times": times.tolist(), "dfs": dfs.tolist()})
        logger.warning(f"Discount factor validation: {msg}")

    return times, dfs


def validate_survival_probabilities(
    times: Sequence[float],
    survival_probs: Sequence[float],
    strict: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validate survival probability curves.

    Similar to discount factor validation but with different semantics.

    Args:
        times: Array of time points
        survival_probs: Array of survival probabilities
        strict: If True, raise on violations

    Returns:
        Tuple of validated (times, survival_probs) as numpy arrays
    """
    return validate_discount_factors(
        times,
        survival_probs,
        strict=strict,
        allow_negative_times=False,
    )


# =============================================================================
# Safe Mathematical Operations
# =============================================================================

def safe_log(x: float, context: str = "") -> float:
    """
    Compute log with validation.

    Args:
        x: Value to compute log of
        context: Description for error message

    Returns:
        log(x)

    Raises:
        NumericalError: If x <= 0
    """
    if x <= 0:
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Cannot compute log of non-positive value{ctx}",
            {"value": x}
        )
    return np.log(x)


def safe_divide(
    numerator: float,
    denominator: float,
    context: str = "",
    tolerance: float = 1e-12,
) -> float:
    """
    Perform division with validation.

    Args:
        numerator: Numerator
        denominator: Denominator
        context: Description for error message
        tolerance: Minimum absolute value for denominator

    Returns:
        numerator / denominator

    Raises:
        NumericalError: If denominator is too close to zero
    """
    if abs(denominator) < tolerance:
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Division by near-zero value{ctx}",
            {"numerator": numerator, "denominator": denominator}
        )
    return numerator / denominator


def safe_exp(x: float, context: str = "", max_arg: float = 700.0) -> float:
    """
    Compute exp with overflow protection.

    Args:
        x: Value to compute exp of
        context: Description for error message
        max_arg: Maximum allowed argument (default 700.0, since exp(709) ~ float64 max)

    Returns:
        exp(x)

    Raises:
        NumericalError: If x > max_arg
    """
    if x > max_arg:
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Exp argument {x} exceeds maximum {max_arg}{ctx}",
            {"value": x, "max_arg": max_arg}
        )
    return np.exp(x)


def safe_power(
    base: float,
    exponent: float,
    context: str = "",
) -> float:
    """
    Compute base**exponent with validation.

    Args:
        base: Base value
        exponent: Exponent value
        context: Description for error message

    Returns:
        base ** exponent

    Raises:
        NumericalError: If base == 0 and exponent < 0 (division by zero)
        NumericalError: If base < 0 and exponent is not an integer (complex result)
    """
    if base == 0 and exponent < 0:
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Cannot raise zero to negative exponent{ctx}",
            {"base": base, "exponent": exponent}
        )
    if base < 0 and exponent != int(exponent):
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Cannot raise negative base to fractional exponent{ctx}",
            {"base": base, "exponent": exponent}
        )
    return base ** exponent


def safe_sqrt(x: float, context: str = "") -> float:
    """
    Compute sqrt with validation.

    Args:
        x: Value to compute sqrt of
        context: Description for error message

    Returns:
        sqrt(x)

    Raises:
        NumericalError: If x < 0
    """
    if x < 0:
        ctx = f": {context}" if context else ""
        raise NumericalError(
            f"Cannot compute sqrt of negative value{ctx}",
            {"value": x}
        )
    return np.sqrt(x)


# =============================================================================
# Convergence Validation
# =============================================================================

def validate_convergence(
    converged: bool,
    iterations: int,
    max_iterations: int,
    error: float,
    tolerance: float,
    context: str = "Numerical solver",
) -> None:
    """
    Validate that a numerical method converged.

    Args:
        converged: Whether convergence was achieved
        iterations: Number of iterations performed
        max_iterations: Maximum allowed iterations
        error: Final error/residual
        tolerance: Target tolerance
        context: Description for error message

    Raises:
        NumericalError: If convergence failed
    """
    if not converged:
        raise NumericalError(
            f"{context} failed to converge",
            {
                "iterations": iterations,
                "max_iterations": max_iterations,
                "error": error,
                "tolerance": tolerance,
            }
        )


# =============================================================================
# Curve Arbitrage Validation
# =============================================================================

@dataclass
class ArbitrageCheckResult:
    """Result of curve arbitrage check."""
    has_arbitrage: bool
    negative_forward_indices: list[int]
    negative_forward_rates: list[float]
    message: str


def check_curve_arbitrage(
    times: Sequence[float],
    discount_factors: Sequence[float],
    min_forward_rate: float = -0.10,
    raise_on_arbitrage: bool = False,
) -> ArbitrageCheckResult:
    """
    Check a discount curve for arbitrage (negative forward rates).

    A discount curve implies arbitrage if it has positive forward rates
    that would allow riskless profit. Specifically, we check for forward
    rates below a minimum threshold (typically deeply negative values
    that indicate data errors rather than valid negative rate environments).

    Forward rate calculation: F(t1, t2) = -ln(DF2/DF1) / (t2 - t1)

    Args:
        times: Array of time points (must be positive and increasing)
        discount_factors: Array of discount factors
        min_forward_rate: Minimum allowed forward rate (default -10%)
                         Rates below this are flagged as arbitrage
        raise_on_arbitrage: If True, raise CurveError on arbitrage detection

    Returns:
        ArbitrageCheckResult with details of any arbitrage found

    Raises:
        CurveError: If raise_on_arbitrage=True and arbitrage is detected

    Example:
        >>> times = [0.5, 1.0, 2.0, 3.0]
        >>> dfs = [0.98, 0.96, 0.97, 0.94]  # DF increasing at 2Y = arbitrage!
        >>> result = check_curve_arbitrage(times, dfs)
        >>> result.has_arbitrage
        True
    """
    times = np.asarray(times)
    dfs = np.asarray(discount_factors)

    if len(times) < 2:
        return ArbitrageCheckResult(
            has_arbitrage=False,
            negative_forward_indices=[],
            negative_forward_rates=[],
            message="Curve has fewer than 2 points, cannot check forwards"
        )

    negative_indices = []
    negative_rates = []

    # Check forward rates between consecutive points
    for i in range(len(times) - 1):
        t1, t2 = times[i], times[i + 1]
        df1, df2 = dfs[i], dfs[i + 1]

        dt = t2 - t1
        if dt <= 0:
            continue  # Skip invalid time intervals

        # Forward rate: F = -ln(DF2/DF1) / dt
        if df1 <= 0 or df2 <= 0:
            continue  # Already invalid DFs

        forward_rate = -np.log(df2 / df1) / dt

        if forward_rate < min_forward_rate:
            negative_indices.append(i)
            negative_rates.append(forward_rate)

    has_arbitrage = len(negative_indices) > 0

    if has_arbitrage:
        message = (
            f"Curve has {len(negative_indices)} segment(s) with forward rates "
            f"below {min_forward_rate:.2%}: indices {negative_indices}, "
            f"rates {[f'{r:.4f}' for r in negative_rates]}"
        )
    else:
        message = "No arbitrage detected"

    result = ArbitrageCheckResult(
        has_arbitrage=has_arbitrage,
        negative_forward_indices=negative_indices,
        negative_forward_rates=negative_rates,
        message=message,
    )

    if raise_on_arbitrage and has_arbitrage:
        raise CurveError(
            result.message,
            {
                "indices": negative_indices,
                "forward_rates": negative_rates,
                "min_allowed": min_forward_rate,
            }
        )

    return result


@dataclass
class CorrelationCheckResult:
    """Result of correlation matrix validation."""
    is_valid: bool
    issues: list[str]
    min_eigenvalue: float | None
    message: str


def validate_correlation_matrix(
    matrix: np.ndarray,
    strict: bool = True,
    tolerance: float = 1e-10,
) -> CorrelationCheckResult:
    """
    Validate a correlation matrix.

    Checks:
    1. Square matrix
    2. Diagonal = 1.0 (within tolerance)
    3. All entries in [-1, 1]
    4. Symmetric (matrix == matrix.T within tolerance)
    5. Positive semi-definite (min eigenvalue >= -tolerance)

    Args:
        matrix: Correlation matrix to validate
        strict: If True, raise ValidationError on failure. If False, log warning.
        tolerance: Numerical tolerance for checks

    Returns:
        CorrelationCheckResult with validation details

    Raises:
        ValidationError: If validation fails and strict=True
    """
    issues: list[str] = []
    min_eigenvalue: float | None = None

    matrix = np.asarray(matrix, dtype=float)

    # 1. Square matrix
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        issues.append(
            f"Correlation matrix must be square, got shape {matrix.shape}"
        )
    else:
        n = matrix.shape[0]

        # 2. Diagonal = 1.0
        diag = np.diag(matrix)
        if not np.allclose(diag, 1.0, atol=tolerance):
            bad = np.where(np.abs(diag - 1.0) > tolerance)[0]
            issues.append(
                f"Diagonal entries must be 1.0, violations at indices {bad.tolist()}"
            )

        # 3. All entries in [-1, 1]
        if np.any(matrix < -1.0 - tolerance) or np.any(matrix > 1.0 + tolerance):
            issues.append("All entries must be in [-1, 1]")

        # 4. Symmetric
        if not np.allclose(matrix, matrix.T, atol=tolerance):
            issues.append("Matrix must be symmetric")

        # 5. Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(matrix)
        min_eigenvalue = float(eigenvalues.min())
        if min_eigenvalue < -tolerance:
            issues.append(
                f"Matrix is not positive semi-definite, "
                f"min eigenvalue = {min_eigenvalue:.2e}"
            )

    is_valid = len(issues) == 0
    message = "Valid correlation matrix" if is_valid else "; ".join(issues)

    result = CorrelationCheckResult(
        is_valid=is_valid,
        issues=issues,
        min_eigenvalue=min_eigenvalue,
        message=message,
    )

    if not is_valid:
        if strict:
            raise ValidationError(message)
        logger.warning(f"Correlation matrix validation: {message}")

    return result


def validate_no_arbitrage(
    times: Sequence[float],
    discount_factors: Sequence[float],
    min_forward_rate: float = -0.10,
) -> None:
    """
    Validate that a discount curve has no arbitrage.

    This is a convenience wrapper around check_curve_arbitrage that raises
    an exception if arbitrage is detected.

    Args:
        times: Array of time points
        discount_factors: Array of discount factors
        min_forward_rate: Minimum allowed forward rate

    Raises:
        CurveError: If arbitrage (negative forward rates) is detected
    """
    check_curve_arbitrage(
        times, discount_factors,
        min_forward_rate=min_forward_rate,
        raise_on_arbitrage=True,
    )
