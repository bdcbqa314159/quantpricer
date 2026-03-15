"""
Tests for SABR and SVI volatility models.

Tests cover:
- SABRParams and ShiftedSABRParams dataclasses
- SABR implied vol calculation (Hagan's approximation)
- SABR ATM vol
- SABR smile generation
- Shifted SABR for negative rates
- SABR calibration
- SVIParams dataclass
- SVI total variance and implied vol
- SVI calibration
- Variance interpolation utilities
"""

import numpy as np
import pytest

from quantpricer.numerics.volatility.sabr import (
    SABRParams,
    ShiftedSABRParams,
    sabr_implied_vol,
    sabr_atm_vol,
    sabr_smile,
    sabr_normal_vol,
    shifted_sabr_implied_vol,
    shifted_sabr_atm_vol,
    shifted_sabr_smile,
    compute_minimum_shift,
    shifted_to_normal_vol,
    normal_to_shifted_vol,
    calibrate_sabr,
)

from quantpricer.numerics.volatility.svi import (
    SVIParams,
    svi_total_variance,
    svi_implied_vol,
    svi_atm_vol,
    calibrate_svi,
    interpolate_variance,
    forward_variance,
    forward_volatility,
)


# =============================================================================
# SABR Parameters Tests
# =============================================================================

class TestSABRParams:
    """Tests for SABRParams dataclass."""

    def test_default_params(self):
        """Default parameters."""
        params = SABRParams()
        assert params.alpha == 0.3
        assert params.beta == 0.5
        assert params.rho == -0.2
        assert params.nu == 0.2

    def test_custom_params(self):
        """Custom parameters."""
        params = SABRParams(alpha=0.4, beta=0.7, rho=-0.3, nu=0.25)
        assert params.alpha == 0.4
        assert params.beta == 0.7
        assert params.rho == -0.3
        assert params.nu == 0.25

    def test_validate_valid_params(self):
        """Validate valid parameters."""
        params = SABRParams(alpha=0.3, beta=0.5, rho=-0.2, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is True
        assert msg == ""

    def test_validate_negative_alpha(self):
        """Negative alpha should be invalid."""
        params = SABRParams(alpha=-0.1, beta=0.5, rho=0.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "alpha" in msg

    def test_validate_beta_out_of_range(self):
        """Beta outside [0, 1] should be invalid."""
        params = SABRParams(alpha=0.3, beta=1.5, rho=0.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "beta" in msg

    def test_validate_rho_out_of_range(self):
        """Rho outside (-1, 1) should be invalid."""
        params = SABRParams(alpha=0.3, beta=0.5, rho=1.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "rho" in msg

    def test_validate_negative_nu(self):
        """Negative nu should be invalid."""
        params = SABRParams(alpha=0.3, beta=0.5, rho=0.0, nu=-0.1)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "nu" in msg

    def test_to_dict(self):
        """Convert to dictionary."""
        params = SABRParams(alpha=0.3, beta=0.5, rho=-0.2, nu=0.2)
        d = params.to_dict()
        assert d["alpha"] == 0.3
        assert d["beta"] == 0.5
        assert d["rho"] == -0.2
        assert d["nu"] == 0.2


class TestShiftedSABRParams:
    """Tests for ShiftedSABRParams dataclass."""

    def test_default_params(self):
        """Default parameters include shift."""
        params = ShiftedSABRParams()
        assert params.shift == 0.03

    def test_custom_shift(self):
        """Custom shift parameter."""
        params = ShiftedSABRParams(shift=0.05)
        assert params.shift == 0.05

    def test_validate_negative_shift(self):
        """Negative shift should be invalid."""
        params = ShiftedSABRParams(shift=-0.01)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "shift" in msg

    def test_to_dict_includes_shift(self):
        """to_dict includes shift."""
        params = ShiftedSABRParams(shift=0.04)
        d = params.to_dict()
        assert "shift" in d
        assert d["shift"] == 0.04

    def test_to_sabr_params(self):
        """Convert to standard SABRParams."""
        shifted = ShiftedSABRParams(alpha=0.4, beta=0.6, rho=-0.1, nu=0.3, shift=0.05)
        standard = shifted.to_sabr_params()
        assert isinstance(standard, SABRParams)
        assert standard.alpha == 0.4
        assert standard.beta == 0.6


# =============================================================================
# SABR Implied Vol Tests
# =============================================================================

class TestSABRImpliedVol:
    """Tests for SABR implied volatility calculation."""

    def test_atm_vol(self):
        """ATM case (F = K)."""
        vol = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0
        assert vol < 1.0  # Reasonable vol

    def test_otm_put(self):
        """OTM put (K < F)."""
        vol = sabr_implied_vol(
            F=100, K=90, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_otm_call(self):
        """OTM call (K > F)."""
        vol = sabr_implied_vol(
            F=100, K=110, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_negative_skew(self):
        """Negative rho creates downward skew."""
        # With negative rho, lower strikes have higher vol
        vol_low = sabr_implied_vol(
            F=100, K=80, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.5, nu=0.3
        )
        vol_high = sabr_implied_vol(
            F=100, K=120, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.5, nu=0.3
        )
        # Downward skew: low strike vol > high strike vol
        assert vol_low > vol_high

    def test_positive_skew(self):
        """Positive rho creates upward skew."""
        vol_low = sabr_implied_vol(
            F=100, K=80, T=1.0,
            alpha=0.3, beta=0.5, rho=0.5, nu=0.3
        )
        vol_high = sabr_implied_vol(
            F=100, K=120, T=1.0,
            alpha=0.3, beta=0.5, rho=0.5, nu=0.3
        )
        # Upward skew: high strike vol > low strike vol
        assert vol_high > vol_low

    def test_beta_zero_normal(self):
        """Beta = 0 gives normal SABR."""
        vol = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=0.0, rho=0.0, nu=0.2
        )
        assert vol > 0

    def test_beta_one_lognormal(self):
        """Beta = 1 gives lognormal SABR."""
        vol = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=1.0, rho=0.0, nu=0.2
        )
        assert vol > 0

    def test_short_expiry(self):
        """Short expiry."""
        vol = sabr_implied_vol(
            F=100, K=100, T=0.01,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_long_expiry(self):
        """Long expiry."""
        vol = sabr_implied_vol(
            F=100, K=100, T=10.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_normal_model_type(self):
        """Normal (Bachelier) model type."""
        vol = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            model_type="normal"
        )
        assert vol > 0
        # Normal vol should be larger than lognormal for ATM
        vol_ln = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            model_type="lognormal"
        )
        assert vol > vol_ln


class TestSABRATMVol:
    """Tests for SABR ATM volatility."""

    def test_atm_vol_basic(self):
        """Basic ATM vol calculation."""
        vol = sabr_atm_vol(
            F=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0
        assert vol < 1.0

    def test_atm_vol_matches_implied(self):
        """ATM vol should match implied vol at F=K."""
        atm = sabr_atm_vol(
            F=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        implied = sabr_implied_vol(
            F=100, K=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert atm == pytest.approx(implied, rel=0.01)

    def test_atm_vol_normal_type(self):
        """ATM vol with normal model."""
        vol = sabr_atm_vol(
            F=100, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            model_type="normal"
        )
        assert vol > 0


class TestSABRSmile:
    """Tests for SABR smile generation."""

    def test_smile_shape(self):
        """Smile output shape matches input strikes."""
        strikes = np.array([80, 90, 100, 110, 120], dtype=float)
        vols = sabr_smile(
            F=100, T=1.0, strikes=strikes,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vols.shape == strikes.shape

    def test_smile_all_positive(self):
        """All smile vols should be positive."""
        strikes = np.linspace(70, 130, 20)
        vols = sabr_smile(
            F=100, T=1.0, strikes=strikes,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert np.all(vols > 0)

    def test_smile_with_negative_rho(self):
        """Smile with negative skew."""
        strikes = np.linspace(80, 120, 9)
        vols = sabr_smile(
            F=100, T=1.0, strikes=strikes,
            alpha=0.3, beta=0.5, rho=-0.5, nu=0.3
        )
        # With negative rho, lower strikes have higher vol
        assert vols[0] > vols[-1]


class TestSABRNormalVol:
    """Tests for SABR normal (Bachelier) volatility."""

    def test_normal_vol_atm(self):
        """Normal vol at ATM."""
        vol = sabr_normal_vol(
            forward=100, strike=100, time_to_expiry=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_normal_vol_otm(self):
        """Normal vol OTM."""
        vol = sabr_normal_vol(
            forward=100, strike=90, time_to_expiry=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol > 0

    def test_normal_vol_zero_expiry(self):
        """Normal vol with zero expiry returns 0."""
        vol = sabr_normal_vol(
            forward=100, strike=100, time_to_expiry=0.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25
        )
        assert vol == 0.0


# =============================================================================
# Shifted SABR Tests
# =============================================================================

class TestShiftedSABR:
    """Tests for shifted SABR (negative rates)."""

    def test_shifted_vol_positive_rates(self):
        """Shifted SABR with positive rates."""
        vol = shifted_sabr_implied_vol(
            F=0.02, K=0.02, T=1.0,  # 2% forward/strike
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            shift=0.03
        )
        assert vol > 0

    def test_shifted_vol_negative_rates(self):
        """Shifted SABR with negative rates."""
        vol = shifted_sabr_implied_vol(
            F=-0.01, K=-0.005, T=1.0,  # -1% forward, -0.5% strike
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            shift=0.03  # Shift makes F+shift=2%, K+shift=2.5%
        )
        assert vol > 0

    def test_shifted_vol_insufficient_shift_raises(self):
        """Insufficient shift should raise ValueError."""
        with pytest.raises(ValueError, match="positive"):
            shifted_sabr_implied_vol(
                F=-0.05, K=-0.03, T=1.0,
                alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
                shift=0.02  # Not enough: -5% + 2% = -3%
            )

    def test_shifted_atm_vol(self):
        """Shifted ATM vol."""
        vol = shifted_sabr_atm_vol(
            F=0.01, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            shift=0.02
        )
        assert vol > 0

    def test_shifted_smile(self):
        """Shifted SABR smile."""
        strikes = np.array([-0.01, 0.0, 0.01, 0.02, 0.03])
        vols = shifted_sabr_smile(
            F=0.01, T=1.0, strikes=strikes,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.25,
            shift=0.03
        )
        assert len(vols) == len(strikes)
        assert np.all(vols > 0)


class TestComputeMinimumShift:
    """Tests for compute_minimum_shift."""

    def test_positive_rates_zero_shift(self):
        """Positive rates need no shift."""
        shift = compute_minimum_shift(
            F=0.02, strikes=np.array([0.01, 0.02, 0.03])
        )
        assert shift == 0.0

    def test_negative_forward(self):
        """Negative forward needs shift."""
        shift = compute_minimum_shift(
            F=-0.02, strikes=np.array([0.01, 0.02, 0.03])
        )
        assert shift > 0.02  # At least |F| + buffer

    def test_negative_strike(self):
        """Negative strike needs shift."""
        shift = compute_minimum_shift(
            F=0.01, strikes=np.array([-0.01, 0.0, 0.01])
        )
        assert shift > 0.01


class TestVolConversion:
    """Tests for vol type conversions."""

    def test_shifted_to_normal(self):
        """Convert shifted lognormal to normal vol."""
        normal_vol = shifted_to_normal_vol(
            shifted_lognormal_vol=0.3,
            F=0.02, K=0.02, T=1.0, shift=0.01
        )
        # Normal vol should be approximately vol * forward_level
        assert normal_vol > 0
        assert normal_vol < 0.1  # Reasonable for 2% rates

    def test_normal_to_shifted(self):
        """Convert normal to shifted lognormal vol."""
        shifted_vol = normal_to_shifted_vol(
            normal_vol=0.01,
            F=0.02, K=0.02, T=1.0, shift=0.01
        )
        assert shifted_vol > 0

    def test_round_trip_conversion(self):
        """Round-trip conversion."""
        original = 0.30
        normal = shifted_to_normal_vol(original, F=0.02, K=0.02, T=1.0, shift=0.01)
        recovered = normal_to_shifted_vol(normal, F=0.02, K=0.02, T=1.0, shift=0.01)
        assert recovered == pytest.approx(original, rel=0.01)


# =============================================================================
# SABR Calibration Tests
# =============================================================================

class TestSABRCalibration:
    """Tests for SABR calibration."""

    def test_calibrate_basic(self):
        """Basic calibration."""
        forward = 100
        strikes = np.array([80, 90, 100, 110, 120], dtype=float)

        # Generate target vols from known params
        true_params = (0.3, -0.2, 0.25)  # alpha, rho, nu
        beta = 0.5
        market_vols = sabr_smile(
            forward, 1.0, strikes,
            alpha=true_params[0], beta=beta, rho=true_params[1], nu=true_params[2]
        )

        # Calibrate
        result = calibrate_sabr(
            forward=forward,
            strikes=strikes,
            market_vols=market_vols,
            time_to_expiry=1.0,
            beta=beta,
        )

        assert isinstance(result, SABRParams)
        assert result.beta == beta
        # Parameters should be close to true values
        assert result.alpha == pytest.approx(true_params[0], rel=0.1)
        assert result.rho == pytest.approx(true_params[1], abs=0.1)
        assert result.nu == pytest.approx(true_params[2], rel=0.1)

    def test_calibrate_with_initial_guess(self):
        """Calibration with initial guess."""
        forward = 100
        strikes = np.array([90, 95, 100, 105, 110], dtype=float)
        market_vols = np.array([0.22, 0.21, 0.20, 0.205, 0.21])

        result = calibrate_sabr(
            forward=forward,
            strikes=strikes,
            market_vols=market_vols,
            time_to_expiry=1.0,
            beta=0.5,
            initial_guess=(0.2, -0.1, 0.3),
        )

        assert result.alpha > 0
        assert -1 < result.rho < 1
        assert result.nu > 0


# =============================================================================
# SVI Parameters Tests
# =============================================================================

class TestSVIParams:
    """Tests for SVIParams dataclass."""

    def test_valid_params(self):
        """Valid SVI parameters."""
        params = SVIParams(a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1)
        assert params.a == 0.04
        assert params.b == 0.1

    def test_negative_b_raises(self):
        """Negative b should raise."""
        with pytest.raises(ValueError, match="b must be non-negative"):
            SVIParams(a=0.04, b=-0.1, rho=0.0, m=0.0, sigma=0.1)

    def test_rho_out_of_range_raises(self):
        """Rho outside (-1, 1) should raise."""
        with pytest.raises(ValueError, match="rho"):
            SVIParams(a=0.04, b=0.1, rho=1.0, m=0.0, sigma=0.1)

    def test_negative_sigma_raises(self):
        """Negative sigma should raise."""
        with pytest.raises(ValueError, match="sigma"):
            SVIParams(a=0.04, b=0.1, rho=0.0, m=0.0, sigma=-0.1)

    def test_arbitrage_violation_raises(self):
        """Arbitrage-violating params should raise."""
        # min variance = a + b*sigma*sqrt(1-rho^2) < 0
        with pytest.raises(ValueError, match="arbitrage"):
            SVIParams(a=-0.1, b=0.05, rho=0.0, m=0.0, sigma=0.1)

    def test_to_dict(self):
        """Convert to dictionary."""
        params = SVIParams(a=0.04, b=0.1, rho=-0.2, m=0.0, sigma=0.1)
        d = params.to_dict()
        assert d["a"] == 0.04
        assert d["b"] == 0.1
        assert d["rho"] == -0.2


# =============================================================================
# SVI Functions Tests
# =============================================================================

class TestSVITotalVariance:
    """Tests for SVI total variance."""

    def test_atm_total_variance(self):
        """ATM total variance (k=0)."""
        w = svi_total_variance(
            log_moneyness=0.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        # w = a + b * (rho*0 + sqrt(0 + sigma^2)) = a + b*sigma
        expected = 0.04 + 0.1 * 0.1
        assert w == pytest.approx(expected)

    def test_otm_variance(self):
        """OTM total variance."""
        w = svi_total_variance(
            log_moneyness=0.1,
            a=0.04, b=0.1, rho=-0.2, m=0.0, sigma=0.1
        )
        assert w > 0


class TestSVIImpliedVol:
    """Tests for SVI implied volatility."""

    def test_atm_implied_vol(self):
        """ATM implied vol."""
        vol = svi_implied_vol(
            forward=100, strike=100, time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol > 0
        # vol = sqrt(w / T) = sqrt(0.05 / 1) ≈ 0.224
        expected = np.sqrt(0.04 + 0.1 * 0.1)
        assert vol == pytest.approx(expected, rel=0.01)

    def test_otm_implied_vol(self):
        """OTM implied vol."""
        vol = svi_implied_vol(
            forward=100, strike=120, time_to_expiry=1.0,
            a=0.04, b=0.1, rho=-0.2, m=0.0, sigma=0.1
        )
        assert vol > 0

    def test_zero_expiry_returns_zero(self):
        """Zero expiry returns zero vol."""
        vol = svi_implied_vol(
            forward=100, strike=100, time_to_expiry=0.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol == 0.0

    def test_negative_strike_returns_zero(self):
        """Negative strike returns zero vol."""
        vol = svi_implied_vol(
            forward=100, strike=-10, time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol == 0.0


class TestSVIATMVol:
    """Tests for SVI ATM volatility."""

    def test_svi_atm_vol(self):
        """SVI ATM vol (F=K, k=0)."""
        vol = svi_atm_vol(
            time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        # Same as implied vol at F=K
        implied = svi_implied_vol(1.0, 1.0, 1.0, a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1)
        assert vol == pytest.approx(implied, rel=0.001)


# =============================================================================
# SVI Calibration Tests
# =============================================================================

class TestSVICalibration:
    """Tests for SVI calibration."""

    def test_calibrate_basic(self):
        """Basic SVI calibration."""
        forward = 100
        strikes = np.array([80, 90, 100, 110, 120], dtype=float)

        # Generate market vols from known SVI params
        true_a, true_b, true_rho, true_m, true_sigma = 0.04, 0.1, -0.2, 0.0, 0.1
        market_vols = np.array([
            svi_implied_vol(forward, K, 1.0, true_a, true_b, true_rho, true_m, true_sigma)
            for K in strikes
        ])

        result = calibrate_svi(
            forward=forward,
            strikes=strikes,
            market_vols=market_vols,
            time_to_expiry=1.0,
        )

        assert isinstance(result, SVIParams)
        # Check calibrated smile matches market
        calibrated_vols = np.array([
            svi_implied_vol(forward, K, 1.0, result.a, result.b, result.rho, result.m, result.sigma)
            for K in strikes
        ])
        np.testing.assert_array_almost_equal(calibrated_vols, market_vols, decimal=3)


# =============================================================================
# Variance Interpolation Tests
# =============================================================================

class TestVarianceInterpolation:
    """Tests for variance interpolation utilities."""

    def test_interpolate_variance_basic(self):
        """Basic variance interpolation."""
        vol = interpolate_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22,
            target_expiry=0.75
        )
        assert vol > 0
        # Should be between the two vols
        assert 0.20 < vol < 0.22

    def test_interpolate_variance_at_endpoint(self):
        """Interpolation at endpoint."""
        vol = interpolate_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22,
            target_expiry=0.5
        )
        assert vol == pytest.approx(0.20, rel=0.01)

    def test_interpolate_variance_zero_expiry(self):
        """Zero target expiry returns zero."""
        vol = interpolate_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22,
            target_expiry=0.0
        )
        assert vol == 0.0


class TestForwardVariance:
    """Tests for forward variance calculation."""

    def test_forward_variance_basic(self):
        """Basic forward variance."""
        fwd_var = forward_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22
        )
        # σ²_fwd = (σ²₂*T₂ - σ²₁*T₁) / (T₂ - T₁)
        expected = (0.22**2 * 1.0 - 0.20**2 * 0.5) / 0.5
        assert fwd_var == pytest.approx(expected, rel=0.01)

    def test_forward_variance_same_vol(self):
        """Forward variance with same spot vol."""
        fwd_var = forward_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.20
        )
        # Forward variance should equal spot variance
        assert fwd_var == pytest.approx(0.04, rel=0.01)

    def test_forward_variance_calendar_arbitrage_raises(self):
        """Calendar arbitrage (negative fwd var) should raise."""
        with pytest.raises(ValueError, match="arbitrage"):
            forward_variance(
                expiry1=0.5, vol1=0.30,  # High short-term vol
                expiry2=1.0, vol2=0.15   # Low long-term vol
            )

    def test_forward_variance_wrong_order_raises(self):
        """expiry2 <= expiry1 should raise."""
        with pytest.raises(ValueError, match="greater"):
            forward_variance(
                expiry1=1.0, vol1=0.20,
                expiry2=0.5, vol2=0.22
            )


class TestForwardVolatility:
    """Tests for forward volatility."""

    def test_forward_volatility(self):
        """Forward volatility."""
        fwd_vol = forward_volatility(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22
        )
        fwd_var = forward_variance(0.5, 0.20, 1.0, 0.22)
        assert fwd_vol == pytest.approx(np.sqrt(fwd_var), rel=0.001)
