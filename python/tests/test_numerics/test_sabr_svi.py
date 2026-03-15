"""
Tests for SABR and SVI volatility models.

Covers:
- SABRParams and ShiftedSABRParams
- sabr_implied_vol, sabr_atm_vol, sabr_smile, sabr_normal_vol
- shifted_sabr functions
- SABR calibration
- SVIParams
- svi_total_variance, svi_implied_vol, svi_atm_vol
- SVI calibration
- Variance interpolation utilities
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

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
# SABRParams Tests
# =============================================================================


class TestSABRParams:

    def test_default_values(self):
        params = SABRParams()
        assert params.alpha == 0.3
        assert params.beta == 0.5
        assert params.rho == -0.2
        assert params.nu == 0.2

    def test_custom_values(self):
        params = SABRParams(alpha=0.4, beta=0.7, rho=-0.3, nu=0.25)
        assert params.alpha == 0.4
        assert params.beta == 0.7
        assert params.rho == -0.3
        assert params.nu == 0.25

    def test_validate_valid(self):
        params = SABRParams(alpha=0.3, beta=0.5, rho=-0.2, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is True
        assert msg == ""

    def test_validate_alpha_negative(self):
        params = SABRParams(alpha=-0.1, beta=0.5, rho=0.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "alpha" in msg

    def test_validate_beta_out_of_range(self):
        params = SABRParams(alpha=0.3, beta=1.5, rho=0.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "beta" in msg

    def test_validate_rho_out_of_range(self):
        params = SABRParams(alpha=0.3, beta=0.5, rho=1.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "rho" in msg

    def test_validate_nu_negative(self):
        params = SABRParams(alpha=0.3, beta=0.5, rho=0.0, nu=-0.1)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "nu" in msg

    def test_to_dict(self):
        params = SABRParams(alpha=0.3, beta=0.5, rho=-0.2, nu=0.2)
        d = params.to_dict()
        assert d == {"alpha": 0.3, "beta": 0.5, "rho": -0.2, "nu": 0.2}


class TestShiftedSABRParams:

    def test_default_values(self):
        params = ShiftedSABRParams()
        assert params.shift == 0.03

    def test_validate_shift_negative(self):
        params = ShiftedSABRParams(shift=-0.01)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "shift" in msg

    def test_to_dict(self):
        params = ShiftedSABRParams()
        d = params.to_dict()
        assert "shift" in d
        assert d["shift"] == 0.03

    def test_to_sabr_params(self):
        shifted = ShiftedSABRParams(alpha=0.4, beta=0.6, rho=-0.1, nu=0.25, shift=0.05)
        sabr = shifted.to_sabr_params()
        assert isinstance(sabr, SABRParams)
        assert sabr.alpha == 0.4
        assert sabr.beta == 0.6


# =============================================================================
# SABR Implied Vol Tests
# =============================================================================


class TestSABRImpliedVol:

    def test_atm_case(self):
        """ATM case should match sabr_atm_vol."""
        F = 100.0
        K = 100.0
        T = 1.0
        alpha, beta, rho, nu = 0.3, 0.5, -0.2, 0.2

        vol = sabr_implied_vol(F, K, T, alpha, beta, rho, nu)
        atm_vol = sabr_atm_vol(F, T, alpha, beta, rho, nu)
        assert_allclose(vol, atm_vol, rtol=1e-6)

    def test_positive_vol(self):
        """Vol should always be positive."""
        vol = sabr_implied_vol(100.0, 100.0, 1.0, 0.3, 0.5, -0.2, 0.2)
        assert vol > 0

    def test_smile_shape(self):
        """SABR with negative rho should produce downward skew."""
        F = 100.0
        T = 1.0
        alpha, beta, rho, nu = 0.3, 0.5, -0.5, 0.4

        vol_itm = sabr_implied_vol(F, 80.0, T, alpha, beta, rho, nu)
        vol_atm = sabr_implied_vol(F, 100.0, T, alpha, beta, rho, nu)
        vol_otm = sabr_implied_vol(F, 120.0, T, alpha, beta, rho, nu)

        # With negative rho, lower strikes should have higher vol
        assert vol_itm > vol_atm

    def test_normal_model_type(self):
        """Normal model type should return normal vol."""
        vol = sabr_implied_vol(100.0, 100.0, 1.0, 0.3, 0.5, -0.2, 0.2, model_type="normal")
        assert vol > 0

    def test_zero_expiry(self):
        """Zero expiry should handle gracefully."""
        vol = sabr_implied_vol(100.0, 100.0, 0.0, 0.3, 0.5, -0.2, 0.2)
        assert vol >= 0


class TestSABRSmile:

    def test_smile_shape(self):
        """Generate smile for multiple strikes."""
        F = 100.0
        T = 1.0
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        alpha, beta, rho, nu = 0.3, 0.5, -0.2, 0.2

        vols = sabr_smile(F, T, strikes, alpha, beta, rho, nu)
        assert len(vols) == len(strikes)
        assert all(v > 0 for v in vols)

    def test_smile_symmetry_with_zero_rho(self):
        """With rho=0 and beta=1, smile should be symmetric."""
        F = 100.0
        T = 1.0
        strikes = np.array([80.0, 120.0])
        alpha, beta, rho, nu = 0.3, 1.0, 0.0, 0.3

        vols = sabr_smile(F, T, strikes, alpha, beta, rho, nu)
        # Symmetric smile means OTM put and call have similar vols
        # (not exact due to log-moneyness asymmetry)
        assert abs(vols[0] - vols[1]) < 0.02


class TestSABRNormalVol:

    def test_positive(self):
        vol = sabr_normal_vol(0.02, 0.02, 1.0, 0.3, 0.5, -0.2, 0.2)
        assert vol > 0

    def test_atm_case(self):
        vol = sabr_normal_vol(0.02, 0.02, 1.0, 0.3, 0.5, -0.2, 0.2)
        assert vol > 0

    def test_zero_expiry(self):
        vol = sabr_normal_vol(0.02, 0.02, 0.0, 0.3, 0.5, -0.2, 0.2)
        assert vol == 0.0


# =============================================================================
# Shifted SABR Tests
# =============================================================================


class TestShiftedSABRImpliedVol:

    def test_negative_forward(self):
        """Should handle negative forward with sufficient shift."""
        vol = shifted_sabr_implied_vol(
            F=-0.01, K=0.0, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=0.05
        )
        assert vol > 0

    def test_insufficient_shift_raises(self):
        """Should raise when shift is too small."""
        with pytest.raises(ValueError, match="Shifted forward must be positive"):
            shifted_sabr_implied_vol(
                F=-0.05, K=0.0, T=1.0,
                alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                shift=0.01
            )

    def test_negative_strike_with_shift(self):
        vol = shifted_sabr_implied_vol(
            F=0.01, K=-0.01, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=0.05
        )
        assert vol > 0


class TestShiftedSABRAtmVol:

    def test_basic(self):
        vol = shifted_sabr_atm_vol(
            F=-0.01, T=1.0,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=0.05
        )
        assert vol > 0


class TestShiftedSABRSmile:

    def test_smile_with_negative_strikes(self):
        F = -0.01
        T = 1.0
        strikes = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
        shift = 0.05

        vols = shifted_sabr_smile(
            F, T, strikes,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=shift
        )
        assert len(vols) == len(strikes)
        assert all(v > 0 for v in vols)


class TestComputeMinimumShift:

    def test_positive_values(self):
        """No shift needed for positive values."""
        shift = compute_minimum_shift(F=0.02, strikes=np.array([0.01, 0.02, 0.03]))
        assert shift == 0.0

    def test_negative_forward(self):
        shift = compute_minimum_shift(F=-0.01, strikes=np.array([0.01, 0.02, 0.03]))
        assert shift > 0.01  # Must cover -0.01 + buffer

    def test_negative_strike(self):
        shift = compute_minimum_shift(F=0.02, strikes=np.array([-0.02, 0.01, 0.03]))
        assert shift > 0.02


# =============================================================================
# Vol Conversion Tests
# =============================================================================


class TestShiftedToNormalVol:

    def test_conversion(self):
        normal_vol = shifted_to_normal_vol(
            shifted_lognormal_vol=0.20,
            F=0.02, K=0.02, T=1.0, shift=0.03
        )
        assert normal_vol > 0

    def test_invalid_shift_raises(self):
        with pytest.raises(ValueError):
            shifted_to_normal_vol(
                shifted_lognormal_vol=0.20,
                F=-0.05, K=-0.05, T=1.0, shift=0.01
            )


class TestNormalToShiftedVol:

    def test_conversion(self):
        shifted_vol = normal_to_shifted_vol(
            normal_vol=0.005,
            F=0.02, K=0.02, T=1.0, shift=0.03
        )
        assert shifted_vol > 0


# =============================================================================
# SABR Calibration Tests
# =============================================================================


class TestCalibrateSABR:

    def test_calibrate_basic(self):
        """Calibrate to a simple smile."""
        forward = 100.0
        strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
        # Synthetic smile
        market_vols = np.array([0.22, 0.20, 0.19, 0.20, 0.22])
        T = 1.0

        params = calibrate_sabr(forward, strikes, market_vols, T, beta=0.5)
        assert isinstance(params, SABRParams)
        assert params.alpha > 0
        assert abs(params.rho) < 1
        assert params.nu > 0

    def test_calibrate_fit_quality(self):
        """Calibration should produce reasonable fit."""
        forward = 100.0
        strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
        market_vols = np.array([0.25, 0.22, 0.20, 0.21, 0.23])
        T = 1.0

        params = calibrate_sabr(forward, strikes, market_vols, T, beta=0.5)

        # Check fit
        model_vols = sabr_smile(forward, T, strikes, params.alpha, params.beta, params.rho, params.nu)
        rmse = np.sqrt(np.mean((model_vols - market_vols)**2))
        assert rmse < 0.02  # Reasonable fit


# =============================================================================
# SVIParams Tests
# =============================================================================


class TestSVIParams:

    def test_valid_params(self):
        params = SVIParams(a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1)
        assert params.a == 0.04
        assert params.b == 0.1

    def test_negative_b_raises(self):
        with pytest.raises(ValueError, match="b must be non-negative"):
            SVIParams(a=0.04, b=-0.1, rho=0.0, m=0.0, sigma=0.1)

    def test_rho_out_of_range_raises(self):
        with pytest.raises(ValueError, match="rho must be in"):
            SVIParams(a=0.04, b=0.1, rho=1.0, m=0.0, sigma=0.1)

    def test_sigma_negative_raises(self):
        with pytest.raises(ValueError, match="sigma must be positive"):
            SVIParams(a=0.04, b=0.1, rho=0.0, m=0.0, sigma=-0.1)

    def test_arbitrage_violation_raises(self):
        """No-arbitrage: a + b*sigma*sqrt(1-rho^2) >= 0."""
        with pytest.raises(ValueError, match="No-arbitrage violated"):
            SVIParams(a=-1.0, b=0.1, rho=0.0, m=0.0, sigma=0.1)

    def test_to_dict(self):
        params = SVIParams(a=0.04, b=0.1, rho=-0.2, m=0.01, sigma=0.1)
        d = params.to_dict()
        assert d["a"] == 0.04
        assert d["rho"] == -0.2


# =============================================================================
# SVI Functions Tests
# =============================================================================


class TestSVITotalVariance:

    def test_atm(self):
        """At k=m, total variance = a + b*sigma."""
        a, b, rho, m, sigma = 0.04, 0.1, 0.0, 0.0, 0.1
        w = svi_total_variance(0.0, a, b, rho, m, sigma)
        assert_allclose(w, a + b * sigma, rtol=1e-10)

    def test_symmetric_with_zero_rho(self):
        """With rho=0, should be symmetric around m."""
        a, b, rho, m, sigma = 0.04, 0.1, 0.0, 0.0, 0.1
        w_plus = svi_total_variance(0.1, a, b, rho, m, sigma)
        w_minus = svi_total_variance(-0.1, a, b, rho, m, sigma)
        assert_allclose(w_plus, w_minus, rtol=1e-10)


class TestSVIImpliedVol:

    def test_positive(self):
        vol = svi_implied_vol(
            forward=100.0, strike=100.0, time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol > 0

    def test_zero_strike_returns_zero(self):
        vol = svi_implied_vol(
            forward=100.0, strike=0.0, time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol == 0.0


class TestSVIAtmVol:

    def test_atm(self):
        vol = svi_atm_vol(
            time_to_expiry=1.0,
            a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1
        )
        assert vol > 0


# =============================================================================
# SVI Calibration Tests
# =============================================================================


class TestCalibrateSVI:

    def test_calibrate_basic(self):
        """Calibrate to synthetic smile."""
        forward = 100.0
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        # Symmetric smile for easier calibration
        market_vols = np.array([0.25, 0.21, 0.20, 0.21, 0.25])
        T = 1.0

        params = calibrate_svi(forward, strikes, market_vols, T)
        assert isinstance(params, SVIParams)

    def test_calibrate_fit_quality(self):
        """Calibration should produce reasonable fit."""
        forward = 100.0
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        market_vols = np.array([0.25, 0.21, 0.20, 0.21, 0.25])
        T = 1.0

        params = calibrate_svi(forward, strikes, market_vols, T)

        # Check fit
        model_vols = np.array([
            svi_implied_vol(forward, k, T, params.a, params.b, params.rho, params.m, params.sigma)
            for k in strikes
        ])
        rmse = np.sqrt(np.mean((model_vols - market_vols)**2))
        assert rmse < 0.02


# =============================================================================
# Variance Interpolation Tests
# =============================================================================


class TestInterpolateVariance:

    def test_linear_interpolation(self):
        """Should linearly interpolate in variance space."""
        vol = interpolate_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22,
            target_expiry=0.75
        )
        assert vol > 0

    def test_extrapolation(self):
        """Should handle extrapolation."""
        vol = interpolate_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22,
            target_expiry=1.5
        )
        assert vol > 0

    def test_zero_expiry(self):
        vol = interpolate_variance(0.5, 0.20, 1.0, 0.22, 0.0)
        assert vol == 0.0


class TestForwardVariance:

    def test_basic(self):
        """Forward variance = (var2 - var1) / (T2 - T1)."""
        fwd_var = forward_variance(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22
        )
        # var1 = 0.20^2 * 0.5 = 0.02
        # var2 = 0.22^2 * 1.0 = 0.0484
        # fwd_var = (0.0484 - 0.02) / 0.5 = 0.0568
        assert_allclose(fwd_var, 0.0568, rtol=1e-6)

    def test_invalid_order_raises(self):
        with pytest.raises(ValueError, match="expiry2 must be greater"):
            forward_variance(1.0, 0.22, 0.5, 0.20)

    def test_calendar_arbitrage_raises(self):
        """Negative forward variance indicates calendar arbitrage."""
        with pytest.raises(ValueError, match="calendar arbitrage"):
            forward_variance(0.5, 0.25, 1.0, 0.10)


class TestForwardVolatility:

    def test_basic(self):
        fwd_vol = forward_volatility(
            expiry1=0.5, vol1=0.20,
            expiry2=1.0, vol2=0.22
        )
        assert fwd_vol > 0
        assert_allclose(fwd_vol, np.sqrt(0.0568), rtol=1e-6)


# =============================================================================
# SABR Edge Cases
# =============================================================================


class TestSABREdgeCases:
    """Edge cases for SABR module coverage."""

    def test_implied_vol_negative_forward_lognormal(self):
        """Test sabr_implied_vol with negative/zero forward, lognormal model."""
        vol = sabr_implied_vol(F=0.0, K=100.0, T=1.0,
                               alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                               model_type="lognormal")
        assert vol >= 0

    def test_implied_vol_negative_strike(self):
        """Test sabr_implied_vol with zero strike."""
        vol = sabr_implied_vol(F=100.0, K=0.0, T=1.0,
                               alpha=0.3, beta=0.5, rho=-0.2, nu=0.2)
        assert vol >= 0

    def test_atm_vol_beta_zero(self):
        """Test sabr_atm_vol with beta=0 (normal model)."""
        vol = sabr_atm_vol(F=100.0, T=1.0,
                           alpha=0.3, beta=0.0, rho=-0.2, nu=0.2,
                           model_type="lognormal")
        assert vol > 0

    def test_atm_vol_normal_model_type(self):
        """Test sabr_atm_vol with normal model type."""
        vol = sabr_atm_vol(F=100.0, T=1.0,
                           alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                           model_type="normal")
        assert vol > 0

    def test_normal_vol_nu_near_zero(self):
        """Test sabr_normal_vol with nu close to zero."""
        vol = sabr_normal_vol(forward=0.02, strike=0.03, time_to_expiry=1.0,
                              alpha=0.3, beta=0.5, rho=-0.2, nu=1e-11)
        assert vol >= 0

    def test_shifted_sabr_atm_vol_insufficient_shift_raises(self):
        """Test shifted_sabr_atm_vol with insufficient shift."""
        with pytest.raises(ValueError, match="Shifted forward must be positive"):
            shifted_sabr_atm_vol(F=-0.10, T=1.0,
                                 alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                                 shift=0.05)

    def test_shifted_sabr_implied_vol_insufficient_strike_shift(self):
        """Test shifted_sabr_implied_vol when strike shift is insufficient."""
        with pytest.raises(ValueError, match="Shifted strike must be positive"):
            shifted_sabr_implied_vol(F=0.05, K=-0.10, T=1.0,
                                     alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                                     shift=0.05)

    def test_normal_to_shifted_vol_typical(self):
        """Test normal_to_shifted_vol with typical values."""
        shifted_vol = normal_to_shifted_vol(
            normal_vol=0.005,
            F=0.02, K=0.02, T=1.0, shift=0.03
        )
        # Conversion: shifted_vol = normal_vol / sqrt(FK_shifted)
        # FK_shifted = sqrt((0.02+0.03)*(0.02+0.03)) = 0.05
        expected = 0.005 / 0.05  # = 0.1
        assert shifted_vol == pytest.approx(expected, rel=0.01)

    def test_normal_to_shifted_vol_raises_on_invalid(self):
        """Test normal_to_shifted_vol raises on non-positive shifted values."""
        with pytest.raises(ValueError):
            normal_to_shifted_vol(
                normal_vol=0.005,
                F=-0.10, K=-0.10, T=1.0, shift=0.01
            )

    def test_calibrate_sabr_normal_vol_type(self):
        """Test SABR calibration with normal vol type."""
        forward = 0.02  # 2% rate
        strikes = np.array([0.01, 0.015, 0.02, 0.025, 0.03])
        # Normal vols (basis points)
        market_vols = np.array([0.005, 0.0045, 0.004, 0.0045, 0.005])
        T = 1.0

        params = calibrate_sabr(forward, strikes, market_vols, T,
                                beta=0.5, vol_type="normal")
        assert isinstance(params, SABRParams)
        assert params.alpha > 0

    def test_calibrate_sabr_with_initial_guess(self):
        """Test SABR calibration with explicit initial guess."""
        forward = 100.0
        strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
        market_vols = np.array([0.22, 0.20, 0.19, 0.20, 0.22])
        T = 1.0

        params = calibrate_sabr(forward, strikes, market_vols, T,
                                beta=0.5,
                                initial_guess=(0.19, -0.1, 0.25))
        assert isinstance(params, SABRParams)
        assert params.alpha > 0

    def test_sabr_implied_vol_x_z_near_zero(self):
        """Test when x(z) is very small in sabr_implied_vol."""
        # When z is small, x(z) ≈ z, so z/x(z) ≈ 1
        vol = sabr_implied_vol(F=100.0, K=100.001, T=0.001,
                               alpha=0.001, beta=0.5, rho=0.0, nu=0.2)
        assert vol > 0

    def test_shifted_sabr_smile_normal_type(self):
        """Test shifted SABR smile with normal model type."""
        F = -0.01
        T = 1.0
        strikes = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
        shift = 0.05

        vols = shifted_sabr_smile(
            F, T, strikes,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=shift, model_type="normal"
        )
        assert len(vols) == len(strikes)
        assert all(v > 0 for v in vols)

    def test_sabr_params_validate_beta_low(self):
        """Test SABRParams validation with beta < 0."""
        params = SABRParams(alpha=0.3, beta=-0.1, rho=0.0, nu=0.2)
        is_valid, msg = params.validate()
        assert is_valid is False
        assert "beta" in msg

    def test_shifted_sabr_params_validate_all(self):
        """Test ShiftedSABRParams validation of all fields."""
        # Valid params
        params = ShiftedSABRParams(alpha=0.3, beta=0.5, rho=0.0, nu=0.2, shift=0.03)
        is_valid, msg = params.validate()
        assert is_valid is True

        # Invalid alpha
        params = ShiftedSABRParams(alpha=0.0, beta=0.5, rho=0.0, nu=0.2, shift=0.03)
        is_valid, msg = params.validate()
        assert is_valid is False

        # Invalid beta
        params = ShiftedSABRParams(alpha=0.3, beta=2.0, rho=0.0, nu=0.2, shift=0.03)
        is_valid, msg = params.validate()
        assert is_valid is False

        # Invalid rho
        params = ShiftedSABRParams(alpha=0.3, beta=0.5, rho=-1.0, nu=0.2, shift=0.03)
        is_valid, msg = params.validate()
        assert is_valid is False

        # Invalid nu
        params = ShiftedSABRParams(alpha=0.3, beta=0.5, rho=0.0, nu=0.0, shift=0.03)
        is_valid, msg = params.validate()
        assert is_valid is False
