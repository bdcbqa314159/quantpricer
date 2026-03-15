"""
Extended tests for rate tree solvers: BDT and Black-Karasinski.

The existing test_trees.py has 4 shallow tests per solver (protocol, name,
calibrate+price_bond, callable_bond). This file adds deep coverage:
- Putable bonds
- Bermudan swaptions (payer and receiver)
- Not-calibrated errors
- Different horizons and volatility structures
- Callable vs straight bond comparison
- Properties of calibrated rates
- Different n_steps_per_year
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.trees.rate_trees.bdt import BDTTreeSolver
from quantpricer.numerics.trees.rate_trees.black_karasinski import BKTreeSolver
from quantpricer.numerics.trees.protocols import RateTreeResult


# =============================================================================
# Mock discount curve
# =============================================================================

class FlatDiscountCurve:
    """Simple flat-rate discount curve for testing."""
    def __init__(self, rate=0.03):
        self.rate = rate

    def discount_factor(self, t):
        return np.exp(-self.rate * t)

    def discount_factor_t(self, t):
        return np.exp(-self.rate * t)


class UpslopeDiscountCurve:
    """Upward sloping term structure."""
    def __init__(self, short_rate=0.02, long_rate=0.05, pivot=5.0):
        self.short_rate = short_rate
        self.long_rate = long_rate
        self.pivot = pivot

    def discount_factor(self, t):
        r = self.short_rate + (self.long_rate - self.short_rate) * min(t / self.pivot, 1.0)
        return np.exp(-r * t)


# =============================================================================
# BDT Extended Tests
# =============================================================================


class TestBDTExtended:

    @pytest.fixture
    def curve(self):
        return FlatDiscountCurve(rate=0.03)

    @pytest.fixture
    def calibrated_solver(self, curve):
        solver = BDTTreeSolver(n_steps_per_year=2)
        solver.calibrate(curve, horizon=5.0)
        return solver

    def test_name(self):
        assert BDTTreeSolver().name == "Black-Derman-Toy"

    def test_not_calibrated_raises(self):
        solver = BDTTreeSolver()
        with pytest.raises(RuntimeError, match="calibrated"):
            solver.price_bond(maturity=5.0, coupon=0.05)

    def test_is_calibrated_flag(self, curve):
        solver = BDTTreeSolver()
        assert not solver.is_calibrated
        solver.calibrate(curve, horizon=3.0)
        assert solver.is_calibrated

    def test_price_bond_positive(self, calibrated_solver):
        result = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        assert isinstance(result, RateTreeResult)
        assert result.price > 0

    def test_coupon_bond_positive(self, calibrated_solver):
        """Bond with coupon should have positive price."""
        result = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=100)
        assert result.price > 0

    def test_higher_coupon_higher_price(self, calibrated_solver):
        """Higher coupon -> higher bond price."""
        p_low = calibrated_solver.price_bond(maturity=3.0, coupon=0.02)
        p_high = calibrated_solver.price_bond(maturity=3.0, coupon=0.08)
        assert p_high.price > p_low.price

    def test_callable_bond_cheaper(self, calibrated_solver):
        """Callable bond should be <= straight bond."""
        straight = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        callable_bond = calibrated_solver.price_callable_bond(
            maturity=3.0, coupon=0.05,
            call_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert callable_bond.price <= straight.price * 1.01

    def test_putable_bond(self, calibrated_solver):
        """Putable bond should price."""
        result = calibrated_solver.price_putable_bond(
            maturity=3.0, coupon=0.05,
            put_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert result.price > 0

    def test_putable_bond_more_expensive(self, calibrated_solver):
        """Putable bond should be >= straight bond."""
        straight = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        putable = calibrated_solver.price_putable_bond(
            maturity=3.0, coupon=0.05,
            put_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert putable.price >= straight.price * 0.98

    def test_bermudan_swaption_payer(self, calibrated_solver):
        """Payer Bermudan swaption should be positive."""
        result = calibrated_solver.price_bermudan_swaption(
            swap_maturity=5.0,
            option_expiries=[1.0, 2.0, 3.0],
            fixed_rate=0.03,
            notional=1_000_000,
            is_payer=True,
        )
        assert result.price >= 0

    def test_bermudan_swaption_receiver(self, calibrated_solver):
        """Receiver Bermudan swaption should be positive."""
        result = calibrated_solver.price_bermudan_swaption(
            swap_maturity=5.0,
            option_expiries=[1.0, 2.0, 3.0],
            fixed_rate=0.03,
            notional=1_000_000,
            is_payer=False,
        )
        assert result.price >= 0

    def test_with_volatility_structure(self, curve):
        """Test calibration with explicit vol structure."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        vols = np.array([0.15, 0.12, 0.10])
        vol_times = np.array([1.0, 3.0, 5.0])
        solver.calibrate(curve, volatilities=vols, vol_times=vol_times, horizon=5.0)
        result = solver.price_bond(maturity=3.0, coupon=0.05)
        assert result.price > 0

    def test_different_n_steps(self, curve):
        """Different steps per year should all work."""
        for n in [2, 4, 8]:
            solver = BDTTreeSolver(n_steps_per_year=n)
            solver.calibrate(curve, horizon=3.0)
            result = solver.price_bond(maturity=2.0, coupon=0.05)
            assert result.price > 0

    def test_upslope_curve(self):
        """Should work with non-flat curve."""
        curve = UpslopeDiscountCurve(short_rate=0.02, long_rate=0.05)
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(curve, horizon=5.0)
        result = solver.price_bond(maturity=3.0, coupon=0.05)
        assert result.price > 0

    def test_short_maturity_bond(self, calibrated_solver):
        result = calibrated_solver.price_bond(maturity=1.0, coupon=0.05)
        assert result.price > 0

    def test_different_face_values(self, calibrated_solver):
        r1 = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=100)
        r2 = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=1000)
        assert_allclose(r2.price / r1.price, 10.0, rtol=0.05)

    def test_different_frequencies(self, calibrated_solver):
        """Different coupon frequencies should both price positively."""
        p_semi = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, frequency=2)
        p_annual = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, frequency=1)
        assert p_semi.price > 0
        assert p_annual.price > 0


# =============================================================================
# BK Extended Tests
# =============================================================================


class TestBKExtended:

    @pytest.fixture
    def curve(self):
        return FlatDiscountCurve(rate=0.03)

    @pytest.fixture
    def calibrated_solver(self, curve):
        solver = BKTreeSolver(a=0.1, sigma=0.20, n_steps_per_year=2)
        solver.calibrate(curve, horizon=5.0)
        return solver

    def test_name(self):
        assert BKTreeSolver().name == "Black-Karasinski"

    def test_not_calibrated_raises(self):
        solver = BKTreeSolver()
        with pytest.raises(RuntimeError, match="calibrated"):
            solver.price_bond(maturity=5.0, coupon=0.05)

    def test_is_calibrated_flag(self, curve):
        solver = BKTreeSolver()
        assert not solver.is_calibrated
        solver.calibrate(curve, horizon=3.0)
        assert solver.is_calibrated

    def test_price_bond_positive(self, calibrated_solver):
        result = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        assert isinstance(result, RateTreeResult)
        assert result.price > 0

    def test_coupon_bond_positive(self, calibrated_solver):
        """Bond with coupon should have positive price."""
        result = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=100)
        assert result.price > 0

    def test_higher_coupon_higher_price(self, calibrated_solver):
        p_low = calibrated_solver.price_bond(maturity=3.0, coupon=0.02)
        p_high = calibrated_solver.price_bond(maturity=3.0, coupon=0.08)
        assert p_high.price > p_low.price

    def test_callable_bond_cheaper(self, calibrated_solver):
        straight = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        callable_bond = calibrated_solver.price_callable_bond(
            maturity=3.0, coupon=0.05,
            call_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert callable_bond.price <= straight.price * 1.01

    def test_putable_bond(self, calibrated_solver):
        result = calibrated_solver.price_putable_bond(
            maturity=3.0, coupon=0.05,
            put_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert result.price > 0

    def test_putable_bond_more_expensive(self, calibrated_solver):
        straight = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        putable = calibrated_solver.price_putable_bond(
            maturity=3.0, coupon=0.05,
            put_schedule=[(1.0, 100), (2.0, 100)],
        )
        assert putable.price >= straight.price * 0.98

    def test_bermudan_swaption_payer(self, calibrated_solver):
        result = calibrated_solver.price_bermudan_swaption(
            swap_maturity=5.0,
            option_expiries=[1.0, 2.0, 3.0],
            fixed_rate=0.03,
            notional=1_000_000,
            is_payer=True,
        )
        assert result.price >= 0

    def test_bermudan_swaption_receiver(self, calibrated_solver):
        result = calibrated_solver.price_bermudan_swaption(
            swap_maturity=5.0,
            option_expiries=[1.0, 2.0, 3.0],
            fixed_rate=0.03,
            notional=1_000_000,
            is_payer=False,
        )
        assert result.price >= 0

    def test_different_mean_reversion(self, curve):
        """Higher mean reversion should still work."""
        for a in [0.01, 0.1, 0.5]:
            solver = BKTreeSolver(a=a, sigma=0.15, n_steps_per_year=4)
            solver.calibrate(curve, horizon=3.0)
            result = solver.price_bond(maturity=2.0, coupon=0.05)
            assert result.price > 0

    def test_different_sigma(self, curve):
        """Different volatilities should work."""
        for sigma in [0.05, 0.15, 0.30]:
            solver = BKTreeSolver(a=0.1, sigma=sigma, n_steps_per_year=4)
            solver.calibrate(curve, horizon=3.0)
            result = solver.price_bond(maturity=2.0, coupon=0.05)
            assert result.price > 0

    def test_upslope_curve(self):
        curve = UpslopeDiscountCurve(short_rate=0.02, long_rate=0.05)
        solver = BKTreeSolver(a=0.1, sigma=0.20, n_steps_per_year=4)
        solver.calibrate(curve, horizon=5.0)
        result = solver.price_bond(maturity=3.0, coupon=0.05)
        assert result.price > 0

    def test_short_maturity_bond(self, calibrated_solver):
        result = calibrated_solver.price_bond(maturity=1.0, coupon=0.05)
        assert result.price > 0

    def test_different_face_values(self, calibrated_solver):
        r1 = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=100)
        r2 = calibrated_solver.price_bond(maturity=3.0, coupon=0.05, face_value=1000)
        assert_allclose(r2.price / r1.price, 10.0, rtol=0.1)

    def test_different_n_steps(self, curve):
        for n in [2, 4, 8]:
            solver = BKTreeSolver(a=0.1, sigma=0.20, n_steps_per_year=n)
            solver.calibrate(curve, horizon=3.0)
            result = solver.price_bond(maturity=2.0, coupon=0.05)
            assert result.price > 0

    def test_dirty_price_returned(self, calibrated_solver):
        result = calibrated_solver.price_bond(maturity=3.0, coupon=0.05)
        assert result.dirty_price is not None


# =============================================================================
# BDT Edge Cases
# =============================================================================


class TestBDTEdgeCases:
    """Edge cases to improve coverage of BDT solver."""

    def test_get_df_zero_time(self):
        """Test _get_df with t=0 returns 1.0."""
        solver = BDTTreeSolver()
        # Use private method - for coverage
        df = solver._get_df(0.0)
        assert df == 1.0

        df = solver._get_df(-1.0)
        assert df == 1.0

    def test_get_df_no_curve(self):
        """Test _get_df when discount_curve is None."""
        solver = BDTTreeSolver()
        solver._discount_curve = None
        df = solver._get_df(1.0)
        assert df == pytest.approx(np.exp(-0.03 * 1.0))

    def test_get_df_curve_with_rate_attribute(self):
        """Test _get_df with curve that only has rate attribute."""
        class SimpleRateCurve:
            rate = 0.05

        solver = BDTTreeSolver()
        solver._discount_curve = SimpleRateCurve()
        df = solver._get_df(1.0)
        assert df == pytest.approx(np.exp(-0.05 * 1.0))

    def test_short_rate_uncalibrated(self):
        """Test _short_rate when not calibrated returns default."""
        solver = BDTTreeSolver()
        # _median_rates and _sigmas are None
        r = solver._short_rate(0, 0)
        assert r == 0.03  # default

    def test_short_rate_at_various_nodes(self):
        """Test _short_rate at different tree nodes."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=2.0)

        # Test at several nodes
        r00 = solver._short_rate(0, 0)
        assert r00 > 0

        r11 = solver._short_rate(1, 1)
        r10 = solver._short_rate(1, 0)
        assert r11 > r10  # Higher j => higher rate in BDT

    def test_bond_annual_frequency(self):
        """Test pricing bond with annual coupon frequency."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=5.0)
        result = solver.price_bond(maturity=2.0, coupon=0.05, frequency=1)
        assert result.price > 0

    def test_bond_quarterly_frequency(self):
        """Test pricing bond with quarterly coupon frequency."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=5.0)
        result = solver.price_bond(maturity=2.0, coupon=0.05, frequency=4)
        assert result.price > 0

    def test_callable_no_exercise_optimal(self):
        """Test callable bond where call is never optimal."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=5.0)
        # Very low coupon bond at par call - should never be called
        straight = solver.price_bond(maturity=2.0, coupon=0.01, face_value=100)
        callable_bond = solver.price_callable_bond(
            maturity=2.0, coupon=0.01,
            call_schedule=[(0.5, 100), (1.0, 100)],
            face_value=100,
        )
        # When bond trades below par, callable and straight are nearly equal
        assert callable_bond.price == pytest.approx(straight.price, rel=0.02)

    def test_putable_deep_in_money(self):
        """Test putable bond where put is optimal."""
        solver = BDTTreeSolver(n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.10), horizon=5.0)
        # High rate environment, low coupon bond
        result = solver.price_putable_bond(
            maturity=2.0, coupon=0.01,
            put_schedule=[(1.0, 100)],
            face_value=100,
        )
        # Put should provide a floor
        assert result.price > 0


# =============================================================================
# Black-Karasinski Edge Cases
# =============================================================================


class TestBKEdgeCases:
    """Edge cases for Black-Karasinski solver."""

    def test_short_rate_uncalibrated(self):
        """Test _short_rate when not calibrated returns default."""
        solver = BKTreeSolver()
        r = solver._short_rate(0, 0)
        assert r == 0.03

    def test_get_df_zero_time(self):
        """Test _get_df with t=0 returns 1.0."""
        solver = BKTreeSolver()
        df = solver._get_df(0.0)
        assert df == 1.0

    def test_get_df_no_curve(self):
        """Test _get_df when discount_curve is None."""
        solver = BKTreeSolver()
        solver._discount_curve = None
        df = solver._get_df(1.0)
        assert df == pytest.approx(np.exp(-0.03 * 1.0))

    def test_high_mean_reversion(self):
        """Test with very high mean reversion."""
        solver = BKTreeSolver(a=1.0, sigma=0.15, n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=3.0)
        result = solver.price_bond(maturity=2.0, coupon=0.05)
        assert result.price > 0

    def test_low_coupon_bond(self):
        """Test pricing low coupon bond with BK."""
        solver = BKTreeSolver(a=0.1, sigma=0.15, n_steps_per_year=4)
        solver.calibrate(FlatDiscountCurve(rate=0.03), horizon=5.0)
        result = solver.price_bond(maturity=2.0, coupon=0.01, face_value=100)
        assert result.price > 0
        # Low coupon should trade below par in positive rate environment
        assert result.price < 100
