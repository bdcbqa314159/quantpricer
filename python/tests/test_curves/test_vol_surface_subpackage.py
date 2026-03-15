"""Tests for vol_surface subpackage (protocol, sabr_smile, svi, variance)."""

from typing import List, Optional

import numpy as np
import pytest

from quantpricer.curves.vol_surface.protocol import (
    VolSurfaceInterpolatorProtocol,
    LocalVolSurfaceProtocol,
    VolSurfaceInterpolator,
)
from quantpricer.curves.vol_surface.sabr_smile import (
    SABRSliceParams,
    SABRSmileInterpolator,
)
from quantpricer.curves.vol_surface.svi import (
    SVISliceParams,
    SVIInterpolator,
    calibrate_svi_slice,
)
from quantpricer.curves.vol_surface.variance import (
    VarianceInterpolator,
    LocalVolFromVariance,
    create_variance_surface,
)


# =============================================================================
# Protocol Tests
# =============================================================================

class ConcreteVolInterpolator(VolSurfaceInterpolator):
    """Concrete implementation for testing."""

    def __init__(self, flat_vol: float = 0.20):
        super().__init__(forward_curve=lambda t: 100.0)
        self._flat_vol = flat_vol
        self._expiry_min = 0.1
        self._expiry_max = 5.0

    @property
    def expiry_min(self) -> float:
        return self._expiry_min

    @property
    def expiry_max(self) -> float:
        return self._expiry_max

    def __call__(self, strike: float, expiry: float) -> float:
        return self._flat_vol

    def atm_vol(self, expiry: float) -> float:
        return self._flat_vol


class TestVolSurfaceInterpolatorProtocol:
    """Tests for VolSurfaceInterpolatorProtocol."""

    def test_concrete_implements_protocol(self):
        """Test that concrete implementation satisfies protocol."""
        interp = ConcreteVolInterpolator()
        assert isinstance(interp, VolSurfaceInterpolatorProtocol)

    def test_protocol_methods(self):
        """Test protocol method implementations."""
        interp = ConcreteVolInterpolator(flat_vol=0.25)

        assert interp.expiry_min == 0.1
        assert interp.expiry_max == 5.0
        assert interp(100, 1.0) == 0.25
        assert interp.atm_vol(1.0) == 0.25


class TestVolSurfaceInterpolator:
    """Tests for VolSurfaceInterpolator base class."""

    def test_forward_with_curve(self):
        """Test forward with curve."""
        interp = ConcreteVolInterpolator()
        assert interp.forward(1.0) == 100.0

    def test_forward_without_curve(self):
        """Test forward without curve defaults to 1."""
        class NoForwardInterp(ConcreteVolInterpolator):
            def __init__(self):
                VolSurfaceInterpolator.__init__(self, forward_curve=None)
                self._flat_vol = 0.20
                self._expiry_min = 0.1
                self._expiry_max = 5.0

        interp = NoForwardInterp()
        assert interp.forward(1.0) == 1.0

    def test_log_moneyness(self):
        """Test log moneyness calculation."""
        interp = ConcreteVolInterpolator()
        k = interp.log_moneyness(110.0, 1.0)  # Forward = 100
        expected = np.log(110.0 / 100.0)
        assert abs(k - expected) < 1e-10

    def test_log_moneyness_zero_values(self):
        """Test log moneyness with zero values."""
        interp = ConcreteVolInterpolator()
        assert interp.log_moneyness(0.0, 1.0) == 0.0

    def test_total_variance(self):
        """Test default total variance."""
        interp = ConcreteVolInterpolator(flat_vol=0.20)
        tv = interp.total_variance(100, 1.0)
        assert abs(tv - 0.04) < 1e-10  # 0.20^2 * 1.0

    def test_smile(self):
        """Test smile extraction."""
        interp = ConcreteVolInterpolator(flat_vol=0.25)
        smile = interp.smile(1.0, n_points=5)

        assert len(smile) == 5
        for strike, vol in smile.items():
            assert vol == 0.25

    def test_term_structure(self):
        """Test term structure extraction."""
        interp = ConcreteVolInterpolator(flat_vol=0.25)
        ts = interp.term_structure()

        assert len(ts) > 0
        for expiry, vol in ts.items():
            assert vol == 0.25


# =============================================================================
# SABR Smile Tests
# =============================================================================

class TestSABRSliceParams:
    """Tests for SABRSliceParams dataclass."""

    def test_creation(self):
        """Test valid parameter creation."""
        params = SABRSliceParams(
            expiry=1.0,
            forward=0.03,
            alpha=0.3,
            beta=0.5,
            rho=-0.2,
            nu=0.2,
        )

        assert params.expiry == 1.0
        assert params.forward == 0.03
        assert params.alpha == 0.3

    def test_with_shift(self):
        """Test creation with shift."""
        params = SABRSliceParams(
            expiry=1.0,
            forward=0.03,
            alpha=0.3,
            beta=0.5,
            rho=-0.2,
            nu=0.2,
            shift=0.02,
        )

        assert params.shift == 0.02

    def test_invalid_alpha(self):
        """Test invalid alpha raises error."""
        with pytest.raises(ValueError, match="alpha must be positive"):
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=-0.1, beta=0.5, rho=0.0, nu=0.2,
            )

    def test_invalid_beta(self):
        """Test invalid beta raises error."""
        with pytest.raises(ValueError, match="beta must be in"):
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=1.5, rho=0.0, nu=0.2,
            )

    def test_invalid_rho(self):
        """Test invalid rho raises error."""
        with pytest.raises(ValueError, match="rho must be in"):
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=0.5, rho=1.0, nu=0.2,
            )

    def test_invalid_nu(self):
        """Test invalid nu raises error."""
        with pytest.raises(ValueError, match="nu must be positive"):
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=0.5, rho=0.0, nu=0.0,
            )

    def test_invalid_shift(self):
        """Test invalid (negative) shift raises error."""
        with pytest.raises(ValueError, match="shift must be non-negative"):
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=0.5, rho=0.0, nu=0.2,
                shift=-0.01,
            )

    def test_implied_vol(self):
        """Test implied vol calculation."""
        params = SABRSliceParams(
            expiry=1.0, forward=0.03,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
        )

        vol = params.implied_vol(0.03)
        assert vol > 0

    def test_atm_vol(self):
        """Test ATM vol calculation."""
        params = SABRSliceParams(
            expiry=1.0, forward=0.03,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
        )

        atm = params.atm_vol()
        assert atm > 0

    def test_implied_vol_with_shift(self):
        """Test implied vol with shift uses shifted SABR."""
        params = SABRSliceParams(
            expiry=1.0, forward=0.03,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=0.02,
        )

        vol = params.implied_vol(0.03)
        assert vol > 0

    def test_atm_vol_with_shift(self):
        """Test ATM vol with shift uses shifted SABR."""
        params = SABRSliceParams(
            expiry=1.0, forward=0.03,
            alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            shift=0.02,
        )

        atm = params.atm_vol()
        assert atm > 0


class TestSABRSmileInterpolator:
    """Tests for SABRSmileInterpolator."""

    @pytest.fixture
    def sample_slices(self):
        """Create sample SABR slices."""
        return [
            SABRSliceParams(
                expiry=0.5, forward=0.03,
                alpha=0.35, beta=0.5, rho=-0.25, nu=0.3,
            ),
            SABRSliceParams(
                expiry=1.0, forward=0.032,
                alpha=0.30, beta=0.5, rho=-0.20, nu=0.25,
            ),
            SABRSliceParams(
                expiry=2.0, forward=0.035,
                alpha=0.25, beta=0.5, rho=-0.15, nu=0.20,
            ),
        ]

    def test_creation(self, sample_slices):
        """Test interpolator creation."""
        interp = SABRSmileInterpolator(sample_slices)

        assert interp.expiry_min == 0.5
        assert interp.expiry_max == 2.0
        assert len(interp.slices) == 3

    def test_empty_slices_error(self):
        """Test empty slices raises error."""
        with pytest.raises(ValueError, match="at least one"):
            SABRSmileInterpolator([])

    def test_get_vol_exact_expiry(self, sample_slices):
        """Test vol at exact expiry."""
        interp = SABRSmileInterpolator(sample_slices)
        vol = interp(0.03, 1.0)
        assert vol > 0

    def test_get_vol_interpolated_expiry(self, sample_slices):
        """Test vol at interpolated expiry."""
        interp = SABRSmileInterpolator(sample_slices)
        vol = interp(0.03, 0.75)
        assert vol > 0

    def test_atm_vol(self, sample_slices):
        """Test ATM vol."""
        interp = SABRSmileInterpolator(sample_slices)
        atm = interp.atm_vol(1.0)
        assert atm > 0

    def test_atm_vol_zero_expiry(self, sample_slices):
        """Test ATM vol at zero expiry."""
        interp = SABRSmileInterpolator(sample_slices)
        assert interp.atm_vol(0.0) == 0.0

    def test_forward(self, sample_slices):
        """Test forward interpolation."""
        interp = SABRSmileInterpolator(sample_slices)

        # Exact match
        assert interp.forward(1.0) == 0.032

        # Interpolated
        fwd = interp.forward(0.75)
        assert 0.03 < fwd < 0.032

    def test_smile_params(self, sample_slices):
        """Test getting smile params."""
        interp = SABRSmileInterpolator(sample_slices)
        params = interp.smile_params(1.0)

        assert params.expiry == 1.0

    def test_model_type_property(self, sample_slices):
        """Test model_type property returns correct value."""
        interp = SABRSmileInterpolator(sample_slices, model_type="normal")
        assert interp.model_type == "normal"

        interp2 = SABRSmileInterpolator(sample_slices, model_type="lognormal")
        assert interp2.model_type == "lognormal"

    def test_single_slice_forward(self):
        """Test forward interpolation with single slice."""
        single_slice = [
            SABRSliceParams(
                expiry=1.0, forward=0.032,
                alpha=0.30, beta=0.5, rho=-0.20, nu=0.25,
            ),
        ]
        interp = SABRSmileInterpolator(single_slice)

        # For any expiry, should return the single slice forward
        assert interp.forward(0.5) == 0.032
        assert interp.forward(2.0) == 0.032

    def test_single_slice_get_vol(self):
        """Test vol interpolation with single slice at different expiry."""
        single_slice = [
            SABRSliceParams(
                expiry=1.0, forward=0.032,
                alpha=0.30, beta=0.5, rho=-0.20, nu=0.25,
            ),
        ]
        interp = SABRSmileInterpolator(single_slice)

        # Should use the single slice params for any expiry
        vol = interp(0.03, 0.5)
        assert vol > 0

        vol2 = interp(0.03, 2.0)
        assert vol2 > 0

    def test_extrapolation_before_first_expiry(self, sample_slices):
        """Test vol calculation before first expiry uses first slice params."""
        interp = SABRSmileInterpolator(sample_slices)

        # First slice is at expiry 0.5, so 0.1 is before it
        vol = interp(0.03, 0.1)
        assert vol > 0

        # The params should come from first slice
        params = interp.smile_params(0.1)
        assert params.alpha == 0.35  # First slice alpha
        assert params.expiry == 0.1  # But with requested expiry

    def test_extrapolation_after_last_expiry(self, sample_slices):
        """Test vol calculation after last expiry uses last slice params."""
        interp = SABRSmileInterpolator(sample_slices)

        # Last slice is at expiry 2.0, so 5.0 is after it
        vol = interp(0.03, 5.0)
        assert vol > 0

        # The params should come from last slice
        params = interp.smile_params(5.0)
        assert params.alpha == 0.25  # Last slice alpha
        assert params.expiry == 5.0  # But with requested expiry

    def test_vol_at_zero_expiry(self, sample_slices):
        """Test vol at zero expiry returns 0."""
        interp = SABRSmileInterpolator(sample_slices)
        assert interp(0.03, 0.0) == 0.0

    def test_vol_at_negative_expiry(self, sample_slices):
        """Test vol at negative expiry returns 0."""
        interp = SABRSmileInterpolator(sample_slices)
        assert interp(0.03, -1.0) == 0.0


class TestSABRSmileCoverage:
    """Additional tests for SABRSmileInterpolator to improve coverage.

    Explicitly targets lines: 56, 70, 85, 167, 177, 195-196, 209-210, 220-221, 258
    """

    def test_negative_shift_raises_error_line_56(self):
        """Test that negative shift raises ValueError (line 56)."""
        with pytest.raises(ValueError, match="shift must be non-negative"):
            SABRSliceParams(
                expiry=1.0,
                forward=0.03,
                alpha=0.3,
                beta=0.5,
                rho=0.0,
                nu=0.2,
                shift=-0.05,
            )

    def test_shifted_sabr_implied_vol_line_70(self):
        """Test implied_vol uses shifted SABR when shift > 0 (line 70)."""
        # Create params with positive shift
        params = SABRSliceParams(
            expiry=1.0,
            forward=0.03,
            alpha=0.3,
            beta=0.5,
            rho=-0.2,
            nu=0.2,
            shift=0.03,  # Positive shift triggers line 70
        )

        # Call implied_vol which should trigger the shifted SABR branch
        vol = params.implied_vol(0.03)
        assert vol > 0
        assert isinstance(vol, float)

        # Also test with normal model type
        vol_normal = params.implied_vol(0.03, model_type="normal")
        assert vol_normal > 0

    def test_shifted_sabr_atm_vol_line_85(self):
        """Test atm_vol uses shifted SABR when shift > 0 (line 85)."""
        # Create params with positive shift
        params = SABRSliceParams(
            expiry=1.0,
            forward=0.03,
            alpha=0.3,
            beta=0.5,
            rho=-0.2,
            nu=0.2,
            shift=0.03,  # Positive shift triggers line 85
        )

        # Call atm_vol which should trigger the shifted SABR branch
        atm = params.atm_vol()
        assert atm > 0
        assert isinstance(atm, float)

        # Also test with normal model type
        atm_normal = params.atm_vol(model_type="normal")
        assert atm_normal > 0

    def test_model_type_property_line_167(self):
        """Test model_type property returns correct value (line 167)."""
        slices = [
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            ),
        ]

        # Test lognormal (default)
        interp_lognormal = SABRSmileInterpolator(slices, model_type="lognormal")
        result_lognormal = interp_lognormal.model_type  # Explicitly access property (line 167)
        assert result_lognormal == "lognormal"

        # Test normal
        interp_normal = SABRSmileInterpolator(slices, model_type="normal")
        result_normal = interp_normal.model_type  # Explicitly access property (line 167)
        assert result_normal == "normal"

    def test_single_slice_forward_interpolation_line_177(self):
        """Test forward() returns single slice forward when only one slice (line 177)."""
        single_slice = [
            SABRSliceParams(
                expiry=1.0,
                forward=0.045,
                alpha=0.3,
                beta=0.5,
                rho=-0.2,
                nu=0.2,
            ),
        ]
        interp = SABRSmileInterpolator(single_slice)

        # Forward at different expiry should return single slice's forward (line 177)
        fwd_early = interp.forward(0.25)
        assert fwd_early == 0.045

        fwd_late = interp.forward(5.0)
        assert fwd_late == 0.045

    def test_single_slice_get_slice_lines_195_196(self):
        """Test _get_slice with single slice at different expiry (lines 195-196)."""
        single_slice = [
            SABRSliceParams(
                expiry=1.0,
                forward=0.032,
                alpha=0.30,
                beta=0.5,
                rho=-0.20,
                nu=0.25,
            ),
        ]
        interp = SABRSmileInterpolator(single_slice)

        # Call with different expiry - should trigger lines 195-196
        vol_earlier = interp(0.03, 0.5)  # Earlier than slice expiry
        assert vol_earlier > 0

        vol_later = interp(0.03, 2.0)  # Later than slice expiry
        assert vol_later > 0

        # Verify smile_params returns new slice with different expiry
        params = interp.smile_params(0.5)
        assert params.expiry == 0.5  # New expiry
        assert params.forward == 0.032  # Same forward as original slice
        assert params.alpha == 0.30  # Same alpha as original slice

    def test_extrapolation_before_first_expiry_lines_209_210(self):
        """Test _get_slice extrapolates before first expiry (lines 209-210)."""
        slices = [
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.35, beta=0.5, rho=-0.25, nu=0.3,
            ),
            SABRSliceParams(
                expiry=2.0, forward=0.035,
                alpha=0.30, beta=0.5, rho=-0.20, nu=0.25,
            ),
        ]
        interp = SABRSmileInterpolator(slices)

        # Request expiry before first slice (0.1 < 1.0)
        # This triggers idx == 0 branch (lines 209-210)
        vol = interp(0.03, 0.1)
        assert vol > 0

        # Verify the params come from first slice
        params = interp.smile_params(0.1)
        assert params.expiry == 0.1  # Requested expiry
        assert params.alpha == 0.35  # From first slice
        assert params.rho == -0.25  # From first slice

    def test_extrapolation_after_last_expiry_lines_220_221(self):
        """Test _get_slice extrapolates after last expiry (lines 220-221)."""
        slices = [
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.35, beta=0.5, rho=-0.25, nu=0.3,
            ),
            SABRSliceParams(
                expiry=2.0, forward=0.035,
                alpha=0.30, beta=0.5, rho=-0.20, nu=0.25,
            ),
        ]
        interp = SABRSmileInterpolator(slices)

        # Request expiry after last slice (5.0 > 2.0)
        # This triggers idx >= len(self._slices) branch (lines 220-221)
        vol = interp(0.03, 5.0)
        assert vol > 0

        # Verify the params come from last slice
        params = interp.smile_params(5.0)
        assert params.expiry == 5.0  # Requested expiry
        assert params.alpha == 0.30  # From last slice
        assert params.rho == -0.20  # From last slice

    def test_vol_zero_and_negative_expiry_line_258(self):
        """Test __call__ returns 0 for zero or negative expiry (line 258)."""
        slices = [
            SABRSliceParams(
                expiry=1.0, forward=0.03,
                alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
            ),
        ]
        interp = SABRSmileInterpolator(slices)

        # Zero expiry should return 0.0 (line 258)
        vol_zero = interp(0.03, 0.0)
        assert vol_zero == 0.0

        # Negative expiry should return 0.0 (line 258)
        vol_neg = interp(0.03, -1.0)
        assert vol_neg == 0.0

        vol_very_neg = interp(0.03, -100.0)
        assert vol_very_neg == 0.0

    def test_shifted_sabr_interpolator_full_workflow(self):
        """Test full workflow with shifted SABR to ensure all shifted branches work."""
        # Create slices with shift for negative rate handling
        slices = [
            SABRSliceParams(
                expiry=1.0, forward=0.01,  # Low forward
                alpha=0.3, beta=0.5, rho=-0.2, nu=0.2,
                shift=0.03,  # Shift to handle negative rates
            ),
            SABRSliceParams(
                expiry=2.0, forward=0.015,
                alpha=0.25, beta=0.5, rho=-0.15, nu=0.18,
                shift=0.03,
            ),
        ]
        interp = SABRSmileInterpolator(slices)

        # Test various expiries and strikes
        vol_atm_1y = interp(0.01, 1.0)
        assert vol_atm_1y > 0

        vol_otm = interp(0.02, 1.5)  # Interpolated expiry, OTM strike
        assert vol_otm > 0

        # ATM vol should also work with shifted params
        atm_vol = interp.atm_vol(1.0)
        assert atm_vol > 0


# =============================================================================
# SVI Tests
# =============================================================================

class TestSVISliceParams:
    """Tests for SVISliceParams dataclass."""

    def test_creation(self):
        """Test valid parameter creation."""
        params = SVISliceParams(
            expiry=1.0,
            a=0.04,
            b=0.2,
            rho=-0.3,
            m=0.0,
            sigma=0.1,
        )

        assert params.expiry == 1.0
        assert params.a == 0.04
        assert params.b == 0.2

    def test_invalid_b(self):
        """Test invalid b raises error."""
        with pytest.raises(ValueError, match="b must be non-negative"):
            SVISliceParams(
                expiry=1.0, a=0.04, b=-0.1, rho=0.0, m=0.0, sigma=0.1,
            )

    def test_invalid_rho(self):
        """Test invalid rho raises error."""
        with pytest.raises(ValueError, match="rho must be in"):
            SVISliceParams(
                expiry=1.0, a=0.04, b=0.2, rho=1.5, m=0.0, sigma=0.1,
            )

    def test_invalid_sigma(self):
        """Test invalid sigma raises error."""
        with pytest.raises(ValueError, match="sigma must be positive"):
            SVISliceParams(
                expiry=1.0, a=0.04, b=0.2, rho=0.0, m=0.0, sigma=0.0,
            )

    def test_invalid_expiry(self):
        """Test invalid expiry raises error."""
        with pytest.raises(ValueError, match="expiry must be positive"):
            SVISliceParams(
                expiry=0.0, a=0.04, b=0.2, rho=0.0, m=0.0, sigma=0.1,
            )

    def test_total_variance(self):
        """Test total variance calculation."""
        params = SVISliceParams(
            expiry=1.0, a=0.04, b=0.2, rho=-0.3, m=0.0, sigma=0.1,
        )

        tv_atm = params.total_variance(0.0)
        assert tv_atm > 0

    def test_implied_vol(self):
        """Test implied vol calculation."""
        params = SVISliceParams(
            expiry=1.0, a=0.04, b=0.2, rho=-0.3, m=0.0, sigma=0.1,
        )

        vol = params.implied_vol(0.0)
        assert vol > 0

    def test_atm_vol(self):
        """Test ATM vol."""
        params = SVISliceParams(
            expiry=1.0, a=0.04, b=0.2, rho=-0.3, m=0.0, sigma=0.1,
        )

        atm = params.atm_vol()
        assert atm > 0


class TestSVIInterpolator:
    """Tests for SVIInterpolator."""

    @pytest.fixture
    def sample_slices(self):
        """Create sample SVI slices."""
        return [
            SVISliceParams(expiry=0.25, a=0.04, b=0.4, rho=-0.3, m=0.0, sigma=0.1),
            SVISliceParams(expiry=1.0, a=0.04, b=0.3, rho=-0.25, m=0.0, sigma=0.12),
            SVISliceParams(expiry=2.0, a=0.04, b=0.25, rho=-0.2, m=0.0, sigma=0.14),
        ]

    def test_creation(self, sample_slices):
        """Test interpolator creation."""
        interp = SVIInterpolator(sample_slices)

        assert interp.expiry_min == 0.25
        assert interp.expiry_max == 2.0

    def test_empty_slices_error(self):
        """Test empty slices raises error."""
        with pytest.raises(ValueError, match="at least one"):
            SVIInterpolator([])

    def test_get_vol(self, sample_slices):
        """Test getting vol."""
        interp = SVIInterpolator(sample_slices)
        vol = interp(100, 1.0)
        assert vol > 0

    def test_get_vol_zero_expiry(self, sample_slices):
        """Test vol at zero expiry."""
        interp = SVIInterpolator(sample_slices)
        assert interp(100, 0.0) == 0.0

    def test_total_variance(self, sample_slices):
        """Test total variance."""
        interp = SVIInterpolator(sample_slices)
        tv = interp.total_variance(100, 1.0)
        assert tv > 0

    def test_atm_vol(self, sample_slices):
        """Test ATM vol."""
        interp = SVIInterpolator(sample_slices)
        atm = interp.atm_vol(1.0)
        assert atm > 0

    def test_smile_params(self, sample_slices):
        """Test getting smile params."""
        interp = SVIInterpolator(sample_slices)
        params = interp.smile_params(1.0)

        assert params.expiry == 1.0


class TestCalibrateSVISlice:
    """Tests for SVI calibration."""

    def test_calibrate_from_smile(self):
        """Test calibrating SVI from market smile."""
        forward = 100.0
        strikes = np.array([90, 95, 100, 105, 110])
        # Typical skewed smile
        market_vols = np.array([0.25, 0.22, 0.20, 0.19, 0.18])
        expiry = 1.0

        params = calibrate_svi_slice(forward, strikes, market_vols, expiry)

        assert params.expiry == expiry
        # Check calibration is reasonable
        for strike, market_vol in zip(strikes, market_vols):
            k = np.log(strike / forward)
            model_vol = params.implied_vol(k)
            assert abs(model_vol - market_vol) < 0.05  # Within 5%


# =============================================================================
# Variance Interpolator Tests
# =============================================================================

class TestVarianceInterpolator:
    """Tests for VarianceInterpolator."""

    @pytest.fixture
    def sample_surface_data(self):
        """Create sample surface data."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        strikes = np.array([90, 95, 100, 105, 110])

        # Generate vols with typical skew
        vols = np.zeros((len(expiries), len(strikes)))
        for i, T in enumerate(expiries):
            for j, K in enumerate(strikes):
                moneyness = K / 100.0
                vols[i, j] = 0.20 - 0.02 * (moneyness - 1) - 0.01 * T

        return expiries, strikes, vols

    def test_creation(self, sample_surface_data):
        """Test interpolator creation."""
        expiries, strikes, vols = sample_surface_data
        interp = VarianceInterpolator(expiries, strikes, vols)

        assert interp.expiry_min == 0.25
        assert interp.expiry_max == 2.0

    def test_insufficient_expiries(self):
        """Test error with insufficient expiries."""
        with pytest.raises(ValueError, match="at least 2 expiries"):
            VarianceInterpolator(
                expiries=np.array([1.0]),
                strikes=np.array([90, 100, 110]),
                vols=np.array([[0.20, 0.19, 0.18]]),
            )

    def test_insufficient_strikes(self):
        """Test error with insufficient strikes."""
        with pytest.raises(ValueError, match="at least 2 strikes"):
            VarianceInterpolator(
                expiries=np.array([0.5, 1.0]),
                strikes=np.array([100]),
                vols=np.array([[0.20], [0.19]]),
            )

    def test_shape_mismatch(self):
        """Test error with shape mismatch."""
        with pytest.raises(ValueError, match="doesn't match"):
            VarianceInterpolator(
                expiries=np.array([0.5, 1.0]),
                strikes=np.array([90, 100, 110]),
                vols=np.array([[0.20, 0.19]]),  # Wrong shape
            )

    def test_get_vol(self, sample_surface_data):
        """Test getting vol."""
        expiries, strikes, vols = sample_surface_data
        interp = VarianceInterpolator(expiries, strikes, vols)

        vol = interp(100, 1.0)
        assert vol > 0

    def test_total_variance(self, sample_surface_data):
        """Test total variance."""
        expiries, strikes, vols = sample_surface_data
        interp = VarianceInterpolator(expiries, strikes, vols)

        tv = interp.total_variance(100, 1.0)
        assert tv > 0

    def test_atm_vol(self, sample_surface_data):
        """Test ATM vol."""
        expiries, strikes, vols = sample_surface_data

        def forward_curve(t):
            return 100.0

        interp = VarianceInterpolator(
            expiries, strikes, vols,
            forward_curve=forward_curve,
        )

        atm = interp.atm_vol(1.0)
        assert atm > 0

    def test_strike_type_moneyness(self, sample_surface_data):
        """Test with moneyness strike type."""
        expiries, _, vols = sample_surface_data
        moneyness = np.array([0.9, 0.95, 1.0, 1.05, 1.10])

        interp = VarianceInterpolator(
            expiries, moneyness, vols,
            strike_type="moneyness",
        )

        vol = interp(1.0, 1.0)  # ATM
        assert vol > 0


class TestLocalVolFromVariance:
    """Tests for LocalVolFromVariance."""

    @pytest.fixture
    def sample_surface(self):
        """Create sample surface."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        strikes = np.array([90, 95, 100, 105, 110])

        vols = np.zeros((len(expiries), len(strikes)))
        for i, T in enumerate(expiries):
            for j, K in enumerate(strikes):
                moneyness = K / 100.0
                vols[i, j] = 0.20 - 0.02 * (moneyness - 1)

        return LocalVolFromVariance(expiries, strikes, vols)

    def test_local_vol(self, sample_surface):
        """Test local vol computation."""
        local_vol = sample_surface.local_vol(100, 1.0)
        assert local_vol > 0

    def test_local_vol_zero_expiry(self, sample_surface):
        """Test local vol at zero expiry."""
        local_vol = sample_surface.local_vol(100, 0.0)
        assert local_vol == 0.0


class TestVarianceInterpolatorCoverage:
    """Additional tests for VarianceInterpolator to improve coverage."""

    def test_expiries_not_strictly_increasing(self):
        """Test error when expiries are not strictly increasing (line 98)."""
        expiries = np.array([0.5, 1.0, 0.75, 2.0])  # Not strictly increasing
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
            [0.19, 0.17, 0.16],
        ])

        with pytest.raises(ValueError, match="expiries must be strictly increasing"):
            VarianceInterpolator(expiries, strikes, vols)

    def test_log_moneyness_strike_type(self):
        """Test with log_moneyness strike type (lines 109, 159)."""
        expiries = np.array([0.5, 1.0, 2.0])
        # Log-moneyness values (log(K/F))
        log_moneyness = np.array([-0.1, 0.0, 0.1])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        interp = VarianceInterpolator(
            expiries, log_moneyness, vols,
            strike_type="log_moneyness",
        )

        # With log_moneyness, the strike param is already log_moneyness
        vol = interp(0.0, 1.0)  # ATM (log_moneyness = 0)
        assert vol > 0

    def test_calendar_arbitrage_warning(self):
        """Test surface with calendar arbitrage (variance not increasing in T) (line 121)."""
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([90, 100, 110])
        # Create vols where total variance decreases with time for some strikes
        # This triggers the calendar arbitrage check but should not raise
        vols = np.array([
            [0.30, 0.28, 0.26],  # High vols at short expiry
            [0.18, 0.16, 0.14],  # Lower vols - may cause variance decrease
            [0.15, 0.13, 0.11],  # Even lower
        ])

        # Should not raise, just passes through the warning
        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp is not None

    def test_strike_min_property(self):
        """Test strike_min property (line 144)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([85, 90, 100, 110])
        vols = np.array([
            [0.24, 0.22, 0.20, 0.19],
            [0.23, 0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.strike_min == 85.0

    def test_strike_max_property(self):
        """Test strike_max property (line 149)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([85, 90, 100, 115])
        vols = np.array([
            [0.24, 0.22, 0.20, 0.19],
            [0.23, 0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.strike_max == 115.0

    def test_total_variance_zero_expiry(self):
        """Test total_variance with expiry <= 0 (line 168)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.total_variance(100, 0.0) == 0.0
        assert interp.total_variance(100, -0.5) == 0.0

    def test_call_zero_expiry(self):
        """Test __call__ with expiry <= 0 (line 180)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp(100, 0.0) == 0.0
        assert interp(100, -1.0) == 0.0

    def test_call_with_zero_variance(self):
        """Test __call__ when total variance is zero or negative (line 184)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        # Create surface with zero vols
        vols = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp(100, 1.0) == 0.0


class TestLocalVolFromVarianceCoverage:
    """Additional tests for LocalVolFromVariance to improve coverage."""

    def test_local_vol_zero_variance(self):
        """Test local_vol when total variance is zero (line 220)."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])

        interp = LocalVolFromVariance(expiries, strikes, vols)
        assert interp.local_vol(100, 1.0) == 0.0

    def test_local_vol_non_absolute_strike_type(self):
        """Test local_vol with moneyness strike type (lines 239-240)."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        moneyness = np.array([0.9, 0.95, 1.0, 1.05, 1.10])
        vols = np.zeros((len(expiries), len(moneyness)))
        for i, T in enumerate(expiries):
            for j, m in enumerate(moneyness):
                vols[i, j] = 0.20 - 0.05 * (m - 1)

        interp = LocalVolFromVariance(
            expiries, moneyness, vols,
            strike_type="moneyness",
        )

        local_vol = interp.local_vol(1.0, 1.0)
        assert local_vol > 0

    def test_local_vol_log_moneyness_strike_type(self):
        """Test local_vol with log_moneyness strike type (lines 239-240)."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        log_moneyness = np.array([-0.1, -0.05, 0.0, 0.05, 0.10])
        vols = np.zeros((len(expiries), len(log_moneyness)))
        for i, T in enumerate(expiries):
            for j, k in enumerate(log_moneyness):
                vols[i, j] = 0.20 - 0.3 * k

        interp = LocalVolFromVariance(
            expiries, log_moneyness, vols,
            strike_type="log_moneyness",
        )

        local_vol = interp.local_vol(0.0, 1.0)  # ATM
        assert local_vol > 0

    def test_local_vol_small_denominator_fallback(self):
        """Test local_vol with small/non-positive denominator (line 259)."""
        # Create a surface that would lead to butterfly arbitrage
        # This is hard to trigger naturally, but we can create edge cases
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([90, 95, 100, 105, 110])

        # Create artificially constructed vols that might lead to denominator issues
        # Very flat term structure but steep smile
        vols = np.array([
            [0.40, 0.30, 0.20, 0.30, 0.40],  # Smile shape
            [0.40, 0.30, 0.20, 0.30, 0.40],
            [0.40, 0.30, 0.20, 0.30, 0.40],
        ])

        interp = LocalVolFromVariance(expiries, strikes, vols)

        # This should fallback to implied vol when denominator is problematic
        local_vol = interp.local_vol(100, 1.0)
        # The function should return something valid (either computed or fallback)
        assert local_vol >= 0

    def test_local_vol_invalid_result_fallback(self):
        """Test local_vol when result is invalid (line 264)."""
        # This is challenging to trigger - need negative local variance
        # Create a surface with extreme characteristics
        expiries = np.array([0.1, 0.5, 1.0, 2.0])
        strikes = np.array([80, 90, 100, 110, 120])

        # Declining total variance with time (calendar arbitrage)
        # This could lead to negative dw_dT
        vols = np.array([
            [0.50, 0.45, 0.40, 0.45, 0.50],
            [0.35, 0.30, 0.25, 0.30, 0.35],
            [0.25, 0.20, 0.15, 0.20, 0.25],
            [0.20, 0.15, 0.10, 0.15, 0.20],
        ])

        interp = LocalVolFromVariance(expiries, strikes, vols)

        # The local vol calculation should return something valid
        local_vol = interp.local_vol(100, 0.75)
        assert local_vol >= 0


class TestCreateVarianceSurface:
    """Tests for create_variance_surface function."""

    def test_create_without_local_vol(self):
        """Test creating surface without local vol."""
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([95, 100, 105])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        surface = create_variance_surface(
            expiries, strikes, vols,
            with_local_vol=False,
        )

        assert isinstance(surface, VarianceInterpolator)
        assert not isinstance(surface, LocalVolFromVariance)

    def test_create_with_local_vol(self):
        """Test creating surface with local vol."""
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([95, 100, 105])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        surface = create_variance_surface(
            expiries, strikes, vols,
            with_local_vol=True,
        )

        assert isinstance(surface, LocalVolFromVariance)


# =============================================================================
# Factory Function Tests (create_vol_interpolator)
# =============================================================================

class TestCreateVolInterpolator:
    """Tests for create_vol_interpolator factory function."""

    def test_create_svi_interpolator(self):
        """Test creating SVI interpolator via factory."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        slices = [
            SVISliceParams(expiry=0.25, a=0.04, b=0.4, rho=-0.3, m=0.0, sigma=0.1),
            SVISliceParams(expiry=1.0, a=0.04, b=0.3, rho=-0.25, m=0.0, sigma=0.15),
        ]

        interp = create_vol_interpolator("svi", slices=slices)
        assert isinstance(interp, SVIInterpolator)
        vol = interp(strike=100, expiry=0.5)
        assert vol > 0

    def test_create_sabr_interpolator(self):
        """Test creating SABR interpolator via factory."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        slices = [
            SABRSliceParams(expiry=1.0, forward=0.03, alpha=0.3, beta=0.5, rho=-0.2, nu=0.2),
            SABRSliceParams(expiry=5.0, forward=0.035, alpha=0.25, beta=0.5, rho=-0.15, nu=0.18),
        ]

        interp = create_vol_interpolator("sabr", slices=slices)
        assert isinstance(interp, SABRSmileInterpolator)
        vol = interp(strike=0.03, expiry=3.0)
        assert vol > 0

    def test_create_variance_interpolator(self):
        """Test creating variance interpolator via factory."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([95, 100, 105])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        interp = create_vol_interpolator("variance", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, VarianceInterpolator)
        vol = interp(strike=100, expiry=1.0)
        assert vol > 0

    def test_create_var_alias(self):
        """Test 'var' alias for variance method."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0])
        strikes = np.array([100, 105])
        vols = np.array([[0.20, 0.19], [0.19, 0.18]])

        interp = create_vol_interpolator("var", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, VarianceInterpolator)

    def test_create_local_vol_interpolator(self):
        """Test creating local vol interpolator via factory."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.array([95, 100, 105])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        interp = create_vol_interpolator("local_vol", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, LocalVolFromVariance)

    def test_create_localvol_alias(self):
        """Test 'localvol' alias."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0])
        strikes = np.array([100, 105])
        vols = np.array([[0.20, 0.19], [0.19, 0.18]])

        interp = create_vol_interpolator("localvol", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, LocalVolFromVariance)

    def test_create_dupire_alias(self):
        """Test 'dupire' alias for local vol."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0])
        strikes = np.array([100, 105])
        vols = np.array([[0.20, 0.19], [0.19, 0.18]])

        interp = create_vol_interpolator("dupire", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, LocalVolFromVariance)

    def test_svi_missing_slices_raises(self):
        """Test SVI without slices raises error."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        with pytest.raises(ValueError, match="SVI method requires 'slices'"):
            create_vol_interpolator("svi")

    def test_sabr_missing_slices_raises(self):
        """Test SABR without slices raises error."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        with pytest.raises(ValueError, match="SABR method requires 'slices'"):
            create_vol_interpolator("sabr")

    def test_variance_missing_data_raises(self):
        """Test variance without data raises error."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        with pytest.raises(ValueError, match="Variance method requires"):
            create_vol_interpolator("variance")

        with pytest.raises(ValueError, match="Variance method requires"):
            create_vol_interpolator("variance", expiries=np.array([1.0]))

    def test_local_vol_missing_data_raises(self):
        """Test local vol without data raises error."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        with pytest.raises(ValueError, match="Local vol method requires"):
            create_vol_interpolator("local_vol")

    def test_unknown_method_raises(self):
        """Test unknown method raises error."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        with pytest.raises(ValueError, match="Unknown vol interpolation method"):
            create_vol_interpolator("unknown_method")

    def test_method_case_insensitive(self):
        """Test method names are case insensitive."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        slices = [
            SVISliceParams(expiry=1.0, a=0.04, b=0.3, rho=-0.25, m=0.0, sigma=0.15),
        ]

        interp1 = create_vol_interpolator("SVI", slices=slices)
        interp2 = create_vol_interpolator("Svi", slices=slices)
        interp3 = create_vol_interpolator("svi", slices=slices)

        assert isinstance(interp1, SVIInterpolator)
        assert isinstance(interp2, SVIInterpolator)
        assert isinstance(interp3, SVIInterpolator)

    def test_method_with_hyphen(self):
        """Test method names with hyphens are converted."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        expiries = np.array([0.5, 1.0])
        strikes = np.array([100, 105])
        vols = np.array([[0.20, 0.19], [0.19, 0.18]])

        # "local-vol" should work same as "local_vol"
        interp = create_vol_interpolator("local-vol", expiries=expiries, strikes=strikes, vols=vols)
        assert isinstance(interp, LocalVolFromVariance)

    def test_with_forward_curve(self):
        """Test passing forward curve to factory."""
        from quantpricer.curves.vol_surface import create_vol_interpolator

        slices = [
            SVISliceParams(expiry=1.0, a=0.04, b=0.3, rho=-0.25, m=0.0, sigma=0.15),
        ]

        def fwd(t):
            return 100 * np.exp(0.05 * t)

        interp = create_vol_interpolator("svi", slices=slices, forward_curve=fwd)
        assert isinstance(interp, SVIInterpolator)
        # Check forward curve is used
        assert interp.forward(1.0) == pytest.approx(100 * np.exp(0.05), rel=1e-6)


# =============================================================================
# Additional coverage tests for variance.py missing lines
# =============================================================================

class TestVarianceInterpolatorMissingCoverage:
    """Targeted tests for specific missing coverage lines in variance.py."""

    def test_expiries_not_strictly_increasing_line98(self):
        """Line 98: expiries must be strictly increasing validation."""
        # Test with duplicate values
        expiries_dup = np.array([0.5, 0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
            [0.20, 0.18, 0.17],
        ])

        with pytest.raises(ValueError, match="expiries must be strictly increasing"):
            VarianceInterpolator(expiries_dup, strikes, vols)

        # Test with decreasing values
        expiries_dec = np.array([1.0, 0.5, 0.25])
        with pytest.raises(ValueError, match="expiries must be strictly increasing"):
            VarianceInterpolator(expiries_dec, strikes, vols)

    def test_log_moneyness_strike_type_line109(self):
        """Line 109: log_moneyness strike type in _build_variance_surface."""
        expiries = np.array([0.5, 1.0, 2.0])
        # Log-moneyness grid: log(K/F) values
        log_k = np.array([-0.15, -0.05, 0.0, 0.05, 0.15])
        vols = np.array([
            [0.25, 0.22, 0.20, 0.22, 0.25],
            [0.24, 0.21, 0.19, 0.21, 0.24],
            [0.23, 0.20, 0.18, 0.20, 0.23],
        ])

        interp = VarianceInterpolator(
            expiries, log_k, vols,
            strike_type="log_moneyness",
        )

        # Verify the interpolator was built correctly
        assert interp.expiry_min == 0.5
        assert interp.expiry_max == 2.0
        # Query at ATM (log_moneyness = 0)
        vol = interp(0.0, 1.0)
        assert vol > 0

    def test_calendar_arbitrage_path_line121(self):
        """Line 121: calendar arbitrage check passes without raising."""
        expiries = np.array([0.25, 0.5, 1.0])
        strikes = np.array([90, 100, 110])
        # Create vols that cause total variance to decrease
        # Total variance = vol^2 * T
        # At strike=100: T=0.25 -> 0.40^2 * 0.25 = 0.04
        #                T=0.5  -> 0.20^2 * 0.5  = 0.02 (decreasing!)
        #                T=1.0  -> 0.10^2 * 1.0  = 0.01 (still decreasing!)
        vols = np.array([
            [0.45, 0.40, 0.35],  # Short expiry, high vol
            [0.25, 0.20, 0.18],  # Medium expiry, lower vol
            [0.12, 0.10, 0.09],  # Long expiry, even lower vol
        ])

        # Should not raise, calendar arbitrage check is a soft check
        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp is not None

    def test_strike_min_property_line144(self):
        """Line 144: strike_min property returns first strike."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        vols = np.array([
            [0.24, 0.22, 0.20, 0.22, 0.24],
            [0.23, 0.21, 0.19, 0.21, 0.23],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.strike_min == 80.0

    def test_strike_max_property_line149(self):
        """Line 149: strike_max property returns last strike."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 125.0])
        vols = np.array([
            [0.24, 0.22, 0.20, 0.22, 0.24],
            [0.23, 0.21, 0.19, 0.21, 0.23],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.strike_max == 125.0

    def test_to_log_moneyness_log_moneyness_type_line159(self):
        """Line 159: _to_log_moneyness with log_moneyness strike type."""
        expiries = np.array([0.5, 1.0])
        log_k = np.array([-0.1, 0.0, 0.1])
        vols = np.array([
            [0.22, 0.20, 0.22],
            [0.21, 0.19, 0.21],
        ])

        interp = VarianceInterpolator(
            expiries, log_k, vols,
            strike_type="log_moneyness",
        )

        # When strike_type is log_moneyness, the strike input IS the log_moneyness
        # So querying with log_moneyness value should work
        tv = interp.total_variance(0.05, 1.0)
        assert tv > 0

    def test_total_variance_zero_expiry_line168(self):
        """Line 168: total_variance returns 0 when expiry <= 0."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp.total_variance(100, 0.0) == 0.0
        assert interp.total_variance(100, -0.1) == 0.0

    def test_call_zero_expiry_line180(self):
        """Line 180: __call__ returns 0 when expiry <= 0."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.array([
            [0.22, 0.20, 0.19],
            [0.21, 0.19, 0.18],
        ])

        interp = VarianceInterpolator(expiries, strikes, vols)
        assert interp(100, 0.0) == 0.0
        assert interp(100, -0.5) == 0.0

    def test_call_zero_variance_line184(self):
        """Line 184: __call__ returns 0 when variance <= 0."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        # All zero volatilities
        vols = np.zeros((2, 3))

        interp = VarianceInterpolator(expiries, strikes, vols)
        result = interp(100, 0.75)
        assert result == 0.0


class TestLocalVolFromVarianceMissingCoverage:
    """Targeted tests for LocalVolFromVariance missing coverage lines."""

    def test_local_vol_zero_variance_line220(self):
        """Line 220: local_vol returns 0 when w <= 0."""
        expiries = np.array([0.5, 1.0])
        strikes = np.array([90, 100, 110])
        vols = np.zeros((2, 3))

        interp = LocalVolFromVariance(expiries, strikes, vols)
        result = interp.local_vol(100, 0.75)
        assert result == 0.0

    def test_local_vol_moneyness_strike_type_lines239_240(self):
        """Lines 239-240: local_vol with moneyness strike type uses exp for strike shifts."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        moneyness = np.array([0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15])
        vols = np.zeros((len(expiries), len(moneyness)))
        for i, T in enumerate(expiries):
            for j, m in enumerate(moneyness):
                vols[i, j] = 0.25 - 0.15 * (m - 1)

        interp = LocalVolFromVariance(
            expiries, moneyness, vols,
            strike_type="moneyness",
        )

        # Query local vol - this exercises lines 239-240
        local_vol = interp.local_vol(1.0, 1.0)
        assert local_vol > 0

    def test_local_vol_log_moneyness_strike_type_lines239_240(self):
        """Lines 239-240: local_vol with log_moneyness strike type."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        log_k = np.array([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15])
        vols = np.zeros((len(expiries), len(log_k)))
        for i, T in enumerate(expiries):
            for j, k in enumerate(log_k):
                vols[i, j] = 0.22 - 0.4 * k  # Skew

        interp = LocalVolFromVariance(
            expiries, log_k, vols,
            strike_type="log_moneyness",
        )

        # Query local vol at ATM
        local_vol = interp.local_vol(0.0, 1.0)
        assert local_vol > 0

    def test_local_vol_denominator_fallback_line259(self):
        """Line 259: local_vol falls back to implied vol for bad denominator.

        When the Dupire denominator is non-positive (butterfly arbitrage),
        the code falls back to returning the implied vol.
        """
        # Create surface with very sharp V-shaped smile
        # This causes k/w * dw_dk to dominate, making denominator negative
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        strikes = np.array([85, 90, 95, 100, 105, 110, 115])

        # V-shaped smile: very low ATM, high wings
        vols = np.zeros((len(expiries), len(strikes)))
        for i, T in enumerate(expiries):
            for j, K in enumerate(strikes):
                m = (K - 100) / 100
                # Sharp V-shape with low center
                vols[i, j] = 0.05 + 3.0 * abs(m)

        interp = LocalVolFromVariance(expiries, strikes, vols)

        # Query at ATM - this should trigger negative denominator
        local_vol = interp.local_vol(100, 1.0)
        # Should fall back to implied vol (approx 0.05)
        assert local_vol >= 0
        assert local_vol == pytest.approx(0.05, rel=0.01)

    def test_local_vol_invalid_result_fallback_line264(self):
        """Line 264: local_vol falls back when result is invalid (nan/inf/negative).

        When calendar arbitrage causes negative dw_dT and positive denominator,
        local_var = dw_dT / denominator becomes negative, triggering fallback.
        """
        # Create surface with declining total variance (calendar arbitrage)
        # but relatively flat smile so denominator stays positive
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        strikes = np.array([90, 95, 100, 105, 110])

        # Vol declining sharply with time, but flat smile (no curvature)
        # This gives negative dw_dT but positive denominator (around 1)
        vols = np.array([
            [0.55, 0.50, 0.50, 0.50, 0.55],  # High at short expiry
            [0.35, 0.30, 0.30, 0.30, 0.35],
            [0.22, 0.18, 0.18, 0.18, 0.22],
            [0.15, 0.12, 0.12, 0.12, 0.15],
        ])

        interp = LocalVolFromVariance(expiries, strikes, vols)

        # Query at a point in the middle where dw_dT is negative
        local_vol = interp.local_vol(100, 0.75)
        # Should return implied vol as fallback since local_var < 0
        implied_vol = interp(100, 0.75)
        assert local_vol == pytest.approx(implied_vol, rel=0.01)
        assert local_vol >= 0
        assert np.isfinite(local_vol)
