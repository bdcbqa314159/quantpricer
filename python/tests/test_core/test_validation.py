"""Tests for quantpricer.core.validation module."""

import pytest
import numpy as np

from quantpricer.core.validation import (
    RateBounds,
    RATE_BOUNDS,
    get_rate_bounds,
    set_rate_bounds,
    validate_rate,
    Validator,
    validate_discount_factors,
    validate_survival_probabilities,
    safe_log,
    safe_divide,
    safe_sqrt,
    validate_convergence,
    # Arbitrage checking
    ArbitrageCheckResult,
    check_curve_arbitrage,
    validate_no_arbitrage,
)
from quantpricer.core.exceptions import ValidationError, CurveError, NumericalError
from datetime import date


class TestRateBounds:
    """Tests for RateBounds dataclass."""

    def test_creation(self):
        """Test basic creation."""
        bounds = RateBounds(min_value=-0.05, max_value=0.50, description="Test rate")
        assert bounds.min_value == -0.05
        assert bounds.max_value == 0.50
        assert bounds.description == "Test rate"
        assert bounds.allow_negative is False

    def test_allow_negative(self):
        """Test allow_negative flag."""
        bounds = RateBounds(min_value=-0.10, max_value=0.50, description="Test", allow_negative=True)
        assert bounds.allow_negative is True


class TestRateBoundsConstants:
    """Tests for RATE_BOUNDS constants."""

    def test_ytm_bounds(self):
        """Test YTM bounds."""
        bounds = RATE_BOUNDS["ytm"]
        assert bounds.min_value == -0.10
        assert bounds.max_value == 1.00
        assert bounds.allow_negative is True

    def test_volatility_bounds(self):
        """Test volatility bounds."""
        bounds = RATE_BOUNDS["volatility"]
        assert bounds.min_value == 0.0
        assert bounds.max_value == 5.0
        assert bounds.allow_negative is False

    def test_coupon_rate_bounds(self):
        """Test coupon rate bounds."""
        bounds = RATE_BOUNDS["coupon_rate"]
        assert bounds.min_value == 0.0
        assert bounds.allow_negative is False


class TestGetRateBounds:
    """Tests for get_rate_bounds function."""

    def test_known_rate_type(self):
        """Test getting known rate type."""
        bounds = get_rate_bounds("z_spread")
        assert bounds.description == "Z-spread"

    def test_unknown_rate_type(self):
        """Test getting unknown rate type returns default."""
        bounds = get_rate_bounds("unknown_rate")
        assert bounds.min_value == -1.0
        assert bounds.max_value == 1.0


class TestConfigurableRateBounds:
    """Tests for configurable rate bounds via config."""

    def setup_method(self):
        """Reset config before each test."""
        from quantpricer.core.config import reset_config
        reset_config()

    def teardown_method(self):
        """Reset config after each test."""
        from quantpricer.core.config import reset_config
        reset_config()

    def test_config_coupon_rate_override(self):
        """Test overriding coupon rate max via config."""
        from quantpricer.core.config import get_config

        # Default should be 50%
        bounds = get_rate_bounds("coupon_rate")
        assert bounds.max_value == 0.50

        # Override to 100%
        config = get_config()
        config.validation.max_coupon_rate = 1.0

        bounds = get_rate_bounds("coupon_rate")
        assert bounds.max_value == 1.0

    def test_config_zero_rate_override(self):
        """Test overriding zero rate min via config."""
        from quantpricer.core.config import get_config

        # Default should be -5%
        bounds = get_rate_bounds("zero_rate")
        assert bounds.min_value == -0.05

        # Override to -10% for extreme negative rate scenario
        config = get_config()
        config.validation.min_zero_rate = -0.10

        bounds = get_rate_bounds("zero_rate")
        assert bounds.min_value == -0.10

    def test_config_rate_bound_overrides_dict(self):
        """Test custom rate bound overrides via config dict."""
        from quantpricer.core.config import get_config

        config = get_config()
        config.validation.rate_bound_overrides["custom_rate"] = (-0.20, 2.0)

        bounds = get_rate_bounds("custom_rate")
        assert bounds.min_value == -0.20
        assert bounds.max_value == 2.0
        assert bounds.allow_negative is True

    def test_set_rate_bounds_function(self):
        """Test set_rate_bounds convenience function."""
        from quantpricer.core.validation import set_rate_bounds

        set_rate_bounds("ytm", -0.20, 2.0)

        bounds = get_rate_bounds("ytm")
        assert bounds.min_value == -0.20
        assert bounds.max_value == 2.0


class TestValidateRate:
    """Tests for validate_rate function."""

    def test_valid_rate(self):
        """Test valid rate passes."""
        result = validate_rate(0.05, "ytm")
        assert result == 0.05

    def test_invalid_rate_raises(self):
        """Test invalid rate raises error."""
        with pytest.raises(ValidationError, match="outside bounds"):
            validate_rate(2.0, "ytm")  # > max of 1.0

    def test_clip_rate(self):
        """Test clipping rate to bounds."""
        result = validate_rate(2.0, "ytm", clip=True)
        assert result == 1.0  # Clipped to max

    def test_clip_negative(self):
        """Test clipping negative rate."""
        result = validate_rate(-0.50, "ytm", clip=True)
        assert result == -0.10  # Clipped to min

    def test_no_raise_logs_warning(self):
        """Test raise_on_violation=False logs but doesn't raise."""
        result = validate_rate(2.0, "ytm", raise_on_violation=False)
        assert result == 2.0  # Returns unchanged


class TestValidator:
    """Tests for Validator class."""

    def test_positive_valid(self):
        """Test positive with valid value."""
        Validator.positive(100.0, "notional")  # Should not raise

    def test_positive_zero_raises(self):
        """Test positive with zero raises."""
        with pytest.raises(ValidationError, match="must be positive"):
            Validator.positive(0.0, "notional")

    def test_positive_negative_raises(self):
        """Test positive with negative raises."""
        with pytest.raises(ValidationError, match="must be positive"):
            Validator.positive(-100.0, "notional")

    def test_non_negative_valid(self):
        """Test non_negative with valid value."""
        Validator.non_negative(0.0, "value")  # Should not raise
        Validator.non_negative(100.0, "value")  # Should not raise

    def test_non_negative_negative_raises(self):
        """Test non_negative with negative raises."""
        with pytest.raises(ValidationError, match="must be non-negative"):
            Validator.non_negative(-0.001, "value")

    def test_in_range_valid(self):
        """Test in_range with valid value."""
        Validator.in_range(0.5, 0.0, 1.0, "probability")  # Should not raise

    def test_in_range_boundary(self):
        """Test in_range at boundaries (inclusive)."""
        Validator.in_range(0.0, 0.0, 1.0, "probability")
        Validator.in_range(1.0, 0.0, 1.0, "probability")

    def test_in_range_out_of_bounds(self):
        """Test in_range with out of bounds value."""
        with pytest.raises(ValidationError, match="must be in"):
            Validator.in_range(1.5, 0.0, 1.0, "probability")

    def test_in_range_exclusive(self):
        """Test in_range with exclusive boundaries."""
        with pytest.raises(ValidationError, match="must be in"):
            Validator.in_range(0.0, 0.0, 1.0, "value", inclusive=False)

    def test_probability_valid(self):
        """Test probability with valid value."""
        Validator.probability(0.5, "pd")  # Should not raise

    def test_probability_invalid(self):
        """Test probability with invalid value."""
        with pytest.raises(ValidationError):
            Validator.probability(1.5, "pd")

    def test_date_order_valid(self):
        """Test date_order with valid dates."""
        Validator.date_order(date(2024, 1, 1), date(2024, 12, 31))

    def test_date_order_same_date(self):
        """Test date_order with same date raises."""
        with pytest.raises(ValidationError, match="must be before"):
            Validator.date_order(date(2024, 1, 1), date(2024, 1, 1))

    def test_date_order_same_date_allow_equal(self):
        """Test date_order with same date when allow_equal."""
        Validator.date_order(date(2024, 1, 1), date(2024, 1, 1), allow_equal=True)

    def test_date_order_reversed(self):
        """Test date_order with reversed dates raises."""
        with pytest.raises(ValidationError, match="must be before"):
            Validator.date_order(date(2024, 12, 31), date(2024, 1, 1))

    def test_not_empty_valid(self):
        """Test not_empty with non-empty collection."""
        Validator.not_empty([1, 2, 3], "items")

    def test_not_empty_raises(self):
        """Test not_empty with empty collection raises."""
        with pytest.raises(ValidationError, match="cannot be empty"):
            Validator.not_empty([], "items")

    def test_same_length_valid(self):
        """Test same_length with equal length sequences."""
        Validator.same_length([1, 2, 3], [4, 5, 6], "times", "values")

    def test_same_length_mismatch(self):
        """Test same_length with mismatched lengths raises."""
        with pytest.raises(ValidationError, match="must have same length"):
            Validator.same_length([1, 2], [1, 2, 3], "times", "values")

    def test_is_finite_valid(self):
        """Test is_finite with valid value."""
        Validator.is_finite(100.0, "result")

    def test_is_finite_nan(self):
        """Test is_finite with NaN raises."""
        with pytest.raises(NumericalError, match="must be finite"):
            Validator.is_finite(float('nan'), "result")

    def test_is_finite_inf(self):
        """Test is_finite with infinity raises."""
        with pytest.raises(NumericalError, match="must be finite"):
            Validator.is_finite(float('inf'), "result")

    def test_all_finite_valid(self):
        """Test all_finite with valid array."""
        Validator.all_finite([1.0, 2.0, 3.0], "values")

    def test_all_finite_contains_nan(self):
        """Test all_finite with NaN raises."""
        with pytest.raises(NumericalError, match="non-finite values"):
            Validator.all_finite([1.0, float('nan'), 3.0], "values")


class TestValidateDiscountFactors:
    """Tests for validate_discount_factors function."""

    def test_valid_curve(self):
        """Test valid discount factor curve."""
        times = [0.0, 0.5, 1.0, 2.0]
        dfs = [1.0, 0.98, 0.96, 0.92]
        t, d = validate_discount_factors(times, dfs)
        assert len(t) == 4
        assert len(d) == 4

    def test_length_mismatch(self):
        """Test length mismatch raises."""
        with pytest.raises(ValidationError, match="same length"):
            validate_discount_factors([0.0, 1.0], [1.0, 0.98, 0.96])

    def test_negative_times(self):
        """Test negative times raises."""
        with pytest.raises(CurveError, match="negative values"):
            validate_discount_factors([-0.5, 0.0, 1.0], [1.0, 0.99, 0.96])

    def test_negative_times_allowed(self):
        """Test negative times allowed when flag set."""
        times = [-0.5, 0.0, 1.0]
        dfs = [1.0, 0.99, 0.96]  # Valid DFs (all <= 1)
        t, d = validate_discount_factors(times, dfs, allow_negative_times=True)
        assert len(t) == 3

    def test_non_increasing_times(self):
        """Test non-increasing times raises."""
        with pytest.raises(CurveError, match="strictly increasing"):
            validate_discount_factors([0.0, 1.0, 0.5], [1.0, 0.96, 0.98])

    def test_dfs_greater_than_one(self):
        """Test DFs > 1 raises."""
        with pytest.raises(CurveError, match="<= 1"):
            validate_discount_factors([0.0, 1.0], [1.0, 1.05])

    def test_dfs_non_positive(self):
        """Test DFs <= 0 raises."""
        with pytest.raises(CurveError, match="> 0"):
            validate_discount_factors([0.0, 1.0], [1.0, 0.0])

    def test_dfs_increasing(self):
        """Test increasing DFs raises."""
        with pytest.raises(CurveError, match="monotonically non-increasing"):
            validate_discount_factors([0.0, 1.0, 2.0], [1.0, 0.95, 0.98])

    def test_non_strict_mode(self):
        """Test non-strict mode logs but doesn't raise."""
        times = [0.0, 1.0]
        dfs = [1.0, 1.05]  # Invalid: DF > 1
        t, d = validate_discount_factors(times, dfs, strict=False)
        assert len(t) == 2


class TestValidateSurvivalProbabilities:
    """Tests for validate_survival_probabilities function."""

    def test_valid_curve(self):
        """Test valid survival probability curve."""
        times = [0.0, 1.0, 2.0]
        probs = [1.0, 0.98, 0.95]
        t, p = validate_survival_probabilities(times, probs)
        assert len(t) == 3


class TestSafeLog:
    """Tests for safe_log function."""

    def test_valid_value(self):
        """Test with valid positive value."""
        result = safe_log(2.0)
        assert abs(result - np.log(2.0)) < 1e-10

    def test_zero_raises(self):
        """Test with zero raises."""
        with pytest.raises(NumericalError, match="non-positive"):
            safe_log(0.0)

    def test_negative_raises(self):
        """Test with negative raises."""
        with pytest.raises(NumericalError, match="non-positive"):
            safe_log(-1.0)

    def test_with_context(self):
        """Test error message includes context."""
        with pytest.raises(NumericalError, match="discount factor"):
            safe_log(-1.0, "discount factor")


class TestSafeDivide:
    """Tests for safe_divide function."""

    def test_valid_division(self):
        """Test valid division."""
        result = safe_divide(10.0, 2.0)
        assert result == 5.0

    def test_divide_by_zero_raises(self):
        """Test division by zero raises."""
        with pytest.raises(NumericalError, match="near-zero"):
            safe_divide(10.0, 0.0)

    def test_divide_by_small_value_raises(self):
        """Test division by very small value raises."""
        with pytest.raises(NumericalError, match="near-zero"):
            safe_divide(10.0, 1e-15)

    def test_custom_tolerance(self):
        """Test custom tolerance."""
        result = safe_divide(10.0, 0.001, tolerance=1e-5)
        assert result == 10000.0


class TestSafeSqrt:
    """Tests for safe_sqrt function."""

    def test_valid_value(self):
        """Test with valid positive value."""
        result = safe_sqrt(4.0)
        assert result == 2.0

    def test_zero_allowed(self):
        """Test with zero allowed."""
        result = safe_sqrt(0.0)
        assert result == 0.0

    def test_negative_raises(self):
        """Test with negative raises."""
        with pytest.raises(NumericalError, match="negative value"):
            safe_sqrt(-1.0)


class TestValidateConvergence:
    """Tests for validate_convergence function."""

    def test_converged(self):
        """Test successful convergence."""
        validate_convergence(
            converged=True,
            iterations=50,
            max_iterations=100,
            error=1e-8,
            tolerance=1e-6,
        )

    def test_not_converged_raises(self):
        """Test non-convergence raises."""
        with pytest.raises(NumericalError, match="failed to converge"):
            validate_convergence(
                converged=False,
                iterations=100,
                max_iterations=100,
                error=0.01,
                tolerance=1e-6,
            )

    def test_error_details(self):
        """Test error includes details."""
        with pytest.raises(NumericalError) as exc_info:
            validate_convergence(
                converged=False,
                iterations=50,
                max_iterations=100,
                error=0.05,
                tolerance=1e-6,
                context="Newton solver",
            )
        assert "Newton solver" in str(exc_info.value)


class TestArbitrageCheckResult:
    """Tests for ArbitrageCheckResult dataclass."""

    def test_creation(self):
        """Test basic creation."""
        result = ArbitrageCheckResult(
            has_arbitrage=True,
            negative_forward_indices=[1],
            negative_forward_rates=[-0.15],
            message="Test message"
        )
        assert result.has_arbitrage is True
        assert result.negative_forward_indices == [1]


class TestCheckCurveArbitrage:
    """Tests for check_curve_arbitrage function."""

    def test_no_arbitrage_normal_curve(self):
        """Test a normal upward-sloping curve has no arbitrage."""
        # Normal discount curve: DFs decreasing with time
        times = [0.5, 1.0, 2.0, 3.0, 5.0]
        dfs = [0.98, 0.96, 0.92, 0.88, 0.80]

        result = check_curve_arbitrage(times, dfs)

        assert result.has_arbitrage is False
        assert result.negative_forward_indices == []
        assert "No arbitrage" in result.message

    def test_arbitrage_df_increasing(self):
        """Test detection of arbitrage when DF increases significantly."""
        # Arbitrage: DF at 2Y much higher than DF at 1Y implies deeply negative forward
        # Forward rate = -ln(DF2/DF1)/dt = -ln(1.1/0.96)/1.0 ≈ -0.136 = -13.6%
        times = [0.5, 1.0, 2.0, 3.0]
        dfs = [0.98, 0.96, 1.10, 0.94]  # DF increases dramatically at 2Y!

        result = check_curve_arbitrage(times, dfs)

        assert result.has_arbitrage is True
        assert 1 in result.negative_forward_indices  # Between 1Y and 2Y
        assert len(result.negative_forward_rates) > 0
        assert result.negative_forward_rates[0] < -0.10  # Below threshold

    def test_slightly_negative_forward_allowed(self):
        """Test that small negative forwards are allowed (negative rate env)."""
        # In negative rate environments, forward rates can be slightly negative
        times = [1.0, 2.0]
        # DF increasing slightly (implying -2% forward rate)
        # DF2 = DF1 * exp(-F * dt) => DF2/DF1 = exp(-F * dt)
        # F = -ln(DF2/DF1)/dt = -ln(1.02)/1.0 ≈ -0.0198
        dfs = [0.98, 0.9996]  # Forward rate ≈ -0.02

        result = check_curve_arbitrage(times, dfs, min_forward_rate=-0.10)

        assert result.has_arbitrage is False

    def test_deeply_negative_forward_flagged(self):
        """Test that deeply negative forwards are flagged."""
        times = [1.0, 2.0]
        # Very extreme: DF more than doubles (impossible in practice)
        dfs = [0.5, 1.5]

        result = check_curve_arbitrage(times, dfs, min_forward_rate=-0.10)

        assert result.has_arbitrage is True
        assert result.negative_forward_rates[0] < -0.10

    def test_raise_on_arbitrage(self):
        """Test that raise_on_arbitrage raises CurveError."""
        times = [1.0, 2.0]
        # Forward rate = -ln(1.2/0.96)/1.0 = -ln(1.25) ≈ -0.223 = -22.3%
        dfs = [0.96, 1.2]  # Dramatic arbitrage!

        with pytest.raises(CurveError, match="forward rates"):
            check_curve_arbitrage(times, dfs, raise_on_arbitrage=True)

    def test_short_curve(self):
        """Test that single-point curve returns no arbitrage."""
        times = [1.0]
        dfs = [0.96]

        result = check_curve_arbitrage(times, dfs)

        assert result.has_arbitrage is False
        assert "fewer than 2 points" in result.message

    def test_multiple_arbitrage_segments(self):
        """Test detection of multiple arbitrage segments."""
        times = [0.5, 1.0, 1.5, 2.0, 2.5]
        # DFs increase dramatically at 1.0Y and again at 2.0Y
        # Each segment has forward rate below -10%
        dfs = [0.98, 1.15, 0.97, 1.15, 0.95]

        result = check_curve_arbitrage(times, dfs)

        assert result.has_arbitrage is True
        assert len(result.negative_forward_indices) >= 2


class TestValidateNoArbitrage:
    """Tests for validate_no_arbitrage function."""

    def test_valid_curve_passes(self):
        """Test that a valid curve passes without exception."""
        times = [0.5, 1.0, 2.0, 3.0]
        dfs = [0.98, 0.96, 0.92, 0.88]

        # Should not raise
        validate_no_arbitrage(times, dfs)

    def test_invalid_curve_raises(self):
        """Test that a curve with arbitrage raises CurveError."""
        times = [1.0, 2.0]
        # Forward rate = -ln(1.2/0.96)/1.0 ≈ -22.3%
        dfs = [0.96, 1.2]  # Dramatic arbitrage

        with pytest.raises(CurveError):
            validate_no_arbitrage(times, dfs)

    def test_custom_min_forward_rate(self):
        """Test custom minimum forward rate threshold."""
        times = [1.0, 2.0]
        # Forward rate ≈ -5%
        dfs = [0.98, 1.0298]

        # Should pass with -10% threshold
        validate_no_arbitrage(times, dfs, min_forward_rate=-0.10)

        # Should fail with -3% threshold
        with pytest.raises(CurveError):
            validate_no_arbitrage(times, dfs, min_forward_rate=-0.03)


class TestGetRateBoundsEdgeCases:
    """Tests for get_rate_bounds edge cases."""

    def test_forward_rate_bounds(self):
        """Test get_rate_bounds returns forward_rate bounds."""
        from quantpricer.core.validation import get_rate_bounds

        bounds = get_rate_bounds("forward_rate")
        assert bounds.allow_negative is True
        assert bounds.min_value == -0.10


class TestValidateDateOrderEdgeCases:
    """Tests for Validator.date_order edge cases."""

    def test_date_order_with_allow_equal_violation(self):
        """Test date_order raises when start > end with allow_equal=True."""
        from quantpricer.core.validation import Validator
        from quantpricer.core.exceptions import ValidationError

        start = date(2024, 6, 15)
        end = date(2024, 6, 10)  # End before start

        with pytest.raises(ValidationError) as exc_info:
            Validator.date_order(start, end, allow_equal=True)

        assert "must be on or before" in str(exc_info.value)


class TestValidateDiscountFactorsEdgeCases:
    """Tests for validate_discount_factors edge cases."""

    def test_non_finite_times(self):
        """Test validation catches non-finite times."""
        import numpy as np
        from quantpricer.core.validation import validate_discount_factors
        from quantpricer.core.exceptions import ValidationError

        times = np.array([0.5, np.inf, 2.0])  # Contains infinity
        dfs = np.array([0.98, 0.96, 0.92])

        with pytest.raises(ValidationError) as exc_info:
            validate_discount_factors(times, dfs, strict=True)

        assert "non-finite" in str(exc_info.value)

    def test_non_finite_dfs(self):
        """Test validation catches non-finite discount factors."""
        import numpy as np
        from quantpricer.core.validation import validate_discount_factors
        from quantpricer.core.exceptions import ValidationError

        times = np.array([0.5, 1.0, 2.0])
        dfs = np.array([0.98, np.nan, 0.92])  # Contains NaN

        with pytest.raises(ValidationError) as exc_info:
            validate_discount_factors(times, dfs, strict=True)

        assert "non-finite" in str(exc_info.value)

    def test_non_strict_validation_returns_arrays(self):
        """Test non-strict validation logs warning and returns arrays."""
        import numpy as np
        from quantpricer.core.validation import validate_discount_factors

        times = np.array([0.5, np.inf, 2.0])  # Contains infinity
        dfs = np.array([0.98, 0.96, 0.92])

        # Non-strict should return the arrays with a warning
        result_times, result_dfs = validate_discount_factors(times, dfs, strict=False)

        assert len(result_times) == 3
        assert len(result_dfs) == 3


class TestArbitrageCheckEdgeCases:
    """Tests for check_curve_arbitrage edge cases."""

    def test_arbitrage_check_with_invalid_time_interval(self):
        """Test arbitrage check handles zero/negative time intervals."""
        import numpy as np
        from quantpricer.core.validation import check_curve_arbitrage

        # Times with a zero interval (t1 == t2)
        times = np.array([0.5, 1.0, 1.0, 2.0])  # 1.0 repeated
        dfs = np.array([0.98, 0.96, 0.96, 0.92])

        # Should handle gracefully (skip invalid intervals)
        result = check_curve_arbitrage(times, dfs)
        # The curve is valid except for the repeated time
        assert isinstance(result.has_arbitrage, bool)

    def test_arbitrage_check_with_invalid_dfs(self):
        """Test arbitrage check skips invalid discount factors."""
        import numpy as np
        from quantpricer.core.validation import check_curve_arbitrage

        # DFs with a zero value
        times = np.array([0.5, 1.0, 1.5, 2.0])
        dfs = np.array([0.98, 0.0, 0.96, 0.92])  # Zero DF at 1.0Y

        # Should skip the invalid segment
        result = check_curve_arbitrage(times, dfs)
        assert isinstance(result.has_arbitrage, bool)


class TestValidateDiscountFactorsSingleElement:
    """Tests for validate_discount_factors with single-element arrays (388->394, 403->412)."""

    def test_single_element_valid(self):
        """Test single-element arrays skip monotonicity checks."""
        times = [0.5]
        dfs = [0.98]
        t, d = validate_discount_factors(times, dfs)
        assert len(t) == 1
        assert len(d) == 1

    def test_single_element_boundary(self):
        """Test single-element at time=0 with df=1."""
        times = [0.0]
        dfs = [1.0]
        t, d = validate_discount_factors(times, dfs)
        assert t[0] == 0.0
        assert d[0] == 1.0


class TestValidatorInRangeExclusiveValid:
    """Test Validator.in_range exclusive mode with valid value (247->exit)."""

    def test_in_range_exclusive_valid(self):
        """Test in_range with inclusive=False and a valid value that passes."""
        # Value 0.5 is strictly inside (0.0, 1.0)
        Validator.in_range(0.5, 0.0, 1.0, "test_val", inclusive=False)


# =============================================================================
# 5.1 Correlation matrix validation
# =============================================================================

from quantpricer.core.validation import (
    CorrelationCheckResult,
    validate_correlation_matrix,
    safe_exp,
    safe_power,
)


class TestValidateCorrelationMatrix:
    """Tests for validate_correlation_matrix function."""

    def test_valid_identity_matrix(self):
        """Test valid identity matrix."""
        matrix = np.eye(3)
        result = validate_correlation_matrix(matrix)
        assert result.is_valid is True
        assert result.issues == []
        assert result.min_eigenvalue is not None
        assert result.min_eigenvalue >= 0

    def test_valid_3x3_correlation_matrix(self):
        """Test valid 3x3 correlation matrix."""
        matrix = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.2],
            [0.3, 0.2, 1.0],
        ])
        result = validate_correlation_matrix(matrix)
        assert result.is_valid is True

    def test_non_square_raises(self):
        """Test non-square matrix raises ValidationError."""
        matrix = np.array([[1.0, 0.5], [0.5, 1.0], [0.3, 0.2]])
        with pytest.raises(ValidationError, match="square"):
            validate_correlation_matrix(matrix)

    def test_diagonal_not_one_raises(self):
        """Test diagonal != 1 raises ValidationError."""
        matrix = np.array([
            [0.9, 0.5],
            [0.5, 1.0],
        ])
        with pytest.raises(ValidationError, match="Diagonal"):
            validate_correlation_matrix(matrix)

    def test_entry_greater_than_one_raises(self):
        """Test entry > 1 raises ValidationError."""
        matrix = np.array([
            [1.0, 1.5],
            [1.5, 1.0],
        ])
        with pytest.raises(ValidationError, match="\\[-1, 1\\]"):
            validate_correlation_matrix(matrix)

    def test_asymmetric_raises(self):
        """Test asymmetric matrix raises ValidationError."""
        matrix = np.array([
            [1.0, 0.5],
            [0.3, 1.0],
        ])
        with pytest.raises(ValidationError, match="symmetric"):
            validate_correlation_matrix(matrix)

    def test_non_psd_raises(self):
        """Test non-positive semi-definite matrix raises ValidationError."""
        # Construct a matrix with a negative eigenvalue
        matrix = np.array([
            [1.0,  0.9, 0.9],
            [0.9,  1.0, -0.9],
            [0.9, -0.9,  1.0],
        ])
        with pytest.raises(ValidationError, match="positive semi-definite"):
            validate_correlation_matrix(matrix)

    def test_strict_false_returns_result(self):
        """Test strict=False returns result without raising."""
        matrix = np.array([
            [0.9, 0.5],
            [0.5, 1.0],
        ])
        result = validate_correlation_matrix(matrix, strict=False)
        assert result.is_valid is False
        assert len(result.issues) > 0

    def test_tolerance_edge_case(self):
        """Test tolerance edge case for diagonal check."""
        matrix = np.array([
            [1.0 + 1e-12, 0.5],
            [0.5, 1.0],
        ])
        # Within default tolerance of 1e-10
        result = validate_correlation_matrix(matrix)
        assert result.is_valid is True

    def test_1x1_matrix(self):
        """Test trivial 1x1 matrix."""
        matrix = np.array([[1.0]])
        result = validate_correlation_matrix(matrix)
        assert result.is_valid is True


# =============================================================================
# 5.2 Safe math: safe_exp, safe_power
# =============================================================================

class TestSafeExp:
    """Tests for safe_exp function."""

    def test_normal_value(self):
        """Test safe_exp with normal value."""
        result = safe_exp(1.0)
        assert abs(result - np.exp(1.0)) < 1e-10

    def test_overflow_raises(self):
        """Test safe_exp with overflow argument raises."""
        with pytest.raises(NumericalError, match="exceeds maximum"):
            safe_exp(800.0)

    def test_negative_arg_valid(self):
        """Test safe_exp with negative argument (valid)."""
        result = safe_exp(-10.0)
        assert abs(result - np.exp(-10.0)) < 1e-10

    def test_with_context_message(self):
        """Test safe_exp error message includes context."""
        with pytest.raises(NumericalError, match="discount factor"):
            safe_exp(800.0, context="discount factor")

    def test_zero_arg(self):
        """Test safe_exp with zero argument."""
        result = safe_exp(0.0)
        assert result == 1.0

    def test_custom_max_arg(self):
        """Test safe_exp with custom max_arg."""
        with pytest.raises(NumericalError):
            safe_exp(10.0, max_arg=5.0)

    def test_boundary_at_max_arg(self):
        """Test safe_exp at exactly max_arg passes."""
        result = safe_exp(700.0)
        assert np.isfinite(result)


class TestSafePower:
    """Tests for safe_power function."""

    def test_normal_case(self):
        """Test safe_power with normal values."""
        result = safe_power(2.0, 3.0)
        assert result == 8.0

    def test_zero_base_negative_exponent_raises(self):
        """Test 0**(-n) raises NumericalError."""
        with pytest.raises(NumericalError, match="negative exponent"):
            safe_power(0.0, -1.0)

    def test_negative_base_fractional_exponent_raises(self):
        """Test (-2)**0.5 raises NumericalError."""
        with pytest.raises(NumericalError, match="fractional exponent"):
            safe_power(-2.0, 0.5)

    def test_negative_base_integer_exponent_valid(self):
        """Test (-2)**3 is valid."""
        result = safe_power(-2.0, 3.0)
        assert result == -8.0

    def test_with_context(self):
        """Test error message includes context."""
        with pytest.raises(NumericalError, match="volatility"):
            safe_power(0.0, -2.0, context="volatility")

    def test_zero_exponent(self):
        """Test x**0 = 1."""
        result = safe_power(5.0, 0.0)
        assert result == 1.0

    def test_one_exponent(self):
        """Test x**1 = x."""
        result = safe_power(3.14, 1.0)
        assert result == 3.14
