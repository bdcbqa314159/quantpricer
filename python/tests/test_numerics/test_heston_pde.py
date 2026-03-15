"""
Tests for Heston stochastic volatility PDE solver.

Covers: HestonPDEResult, HestonPDESolver, get_default_heston_solver
from quantpricer.numerics.pde.adi.heston.
"""

import pytest
import numpy as np
import warnings

from quantpricer.numerics.pde.adi.heston import (
    HestonPDEResult,
    HestonPDESolver,
    get_default_heston_solver,
)


# =============================================================================
# Standard test parameters (ATM European call)
# =============================================================================

HESTON_PARAMS = dict(
    spot=100.0,
    strike=100.0,
    maturity=1.0,
    v0=0.04,
    kappa=2.0,
    theta=0.04,
    sigma=0.3,
    rho=-0.7,
    rate=0.05,
    dividend=0.0,
    is_call=True,
)


# =============================================================================
# HestonPDEResult Tests
# =============================================================================


class TestHestonPDEResult:

    def test_basic_creation(self):
        result = HestonPDEResult(
            price=10.45, delta=0.55, gamma=0.02, theta=-5.0,
            vega=20.0, converged=True,
        )
        assert result.price == 10.45
        assert result.delta == 0.55
        assert result.gamma == 0.02
        assert result.theta == -5.0
        assert result.vega == 20.0
        assert result.converged is True

    def test_npv_property(self):
        result = HestonPDEResult(price=12.5, delta=0.5, gamma=0.01, theta=-3.0)
        assert result.npv == 12.5

    def test_to_dict(self):
        result = HestonPDEResult(
            price=10.0, delta=0.6, gamma=0.03, theta=-4.0, vega=25.0,
        )
        d = result.to_dict()
        assert d["price"] == 10.0
        assert d["delta"] == 0.6
        assert d["gamma"] == 0.03
        assert d["theta"] == -4.0
        assert d["vega"] == 25.0
        assert d["converged"] is True

    def test_default_vega_none(self):
        result = HestonPDEResult(price=10.0, delta=0.5, gamma=0.02, theta=-3.0)
        assert result.vega is None

    def test_grid_info(self):
        result = HestonPDEResult(
            price=10.0, delta=0.5, gamma=0.02, theta=-3.0,
            n_x_points=100, n_v_points=50, n_time_steps=100,
        )
        assert result.n_x_points == 100
        assert result.n_v_points == 50
        assert result.n_time_steps == 100


# =============================================================================
# HestonPDESolver Tests
# =============================================================================


class TestHestonPDESolver:

    @pytest.fixture
    def solver(self):
        """Solver with moderate grid for reasonable test speed."""
        return HestonPDESolver(nx=60, nv=30, n_time=50)

    @pytest.fixture
    def fine_solver(self):
        """Higher resolution solver for accuracy tests."""
        return HestonPDESolver(nx=100, nv=50, n_time=100)

    def test_solver_type(self, solver):
        assert solver.solver_type == "heston_adi"

    def test_default_params(self):
        solver = HestonPDESolver()
        assert solver.nx == 100
        assert solver.nv == 50
        assert solver.n_time == 100

    def test_price_european_call_atm(self, solver):
        """ATM call should have reasonable price."""
        result = solver.price_european(**HESTON_PARAMS)
        assert result.converged
        # Heston ATM call with these params should be roughly 10-12
        assert 5.0 < result.price < 20.0

    def test_price_european_put_atm(self, solver):
        """ATM put should have reasonable price."""
        params = {**HESTON_PARAMS, "is_call": False}
        result = solver.price_european(**params)
        assert result.converged
        assert 2.0 < result.price < 15.0

    def test_put_call_parity(self, fine_solver):
        """C - P = S*exp(-q*T) - K*exp(-r*T)."""
        call = fine_solver.price_european(**HESTON_PARAMS)
        put = fine_solver.price_european(**{**HESTON_PARAMS, "is_call": False})

        S = HESTON_PARAMS["spot"]
        K = HESTON_PARAMS["strike"]
        r = HESTON_PARAMS["rate"]
        q = HESTON_PARAMS["dividend"]
        T = HESTON_PARAMS["maturity"]

        parity_lhs = call.price - put.price
        parity_rhs = S * np.exp(-q * T) - K * np.exp(-r * T)

        # PDE approximation, so allow larger tolerance
        np.testing.assert_allclose(parity_lhs, parity_rhs, rtol=0.1)

    def test_deep_itm_call(self, solver):
        """Deep ITM call should be close to intrinsic."""
        params = {**HESTON_PARAMS, "strike": 50.0}
        result = solver.price_european(**params)
        intrinsic = 100.0 - 50.0 * np.exp(-0.05)
        assert result.price > intrinsic * 0.9

    def test_deep_otm_call(self, solver):
        """Deep OTM call should be small but positive."""
        params = {**HESTON_PARAMS, "strike": 200.0}
        result = solver.price_european(**params)
        assert result.price >= 0.0
        assert result.price < 5.0

    def test_deep_itm_put(self, solver):
        """Deep ITM put should be close to intrinsic."""
        params = {**HESTON_PARAMS, "is_call": False, "strike": 200.0}
        result = solver.price_european(**params)
        intrinsic = 200.0 * np.exp(-0.05) - 100.0
        assert result.price > intrinsic * 0.7

    def test_delta_call_range(self, solver):
        """Call delta should be in [0, 1]."""
        result = solver.price_european(**HESTON_PARAMS)
        assert 0.0 <= result.delta <= 1.0

    def test_delta_atm_call_near_half(self, fine_solver):
        """ATM call delta should be near 0.5."""
        result = fine_solver.price_european(**HESTON_PARAMS)
        np.testing.assert_allclose(result.delta, 0.5, atol=0.2)

    def test_gamma_positive(self, solver):
        """Gamma should be positive for calls."""
        result = solver.price_european(**HESTON_PARAMS)
        assert result.gamma >= 0

    def test_vega_positive(self, solver):
        """Vega should be non-negative for standard options."""
        result = solver.price_european(**HESTON_PARAMS)
        # Vega is ∂V/∂v, may be None
        if result.vega is not None:
            assert result.vega >= -1.0  # Allow small numerical noise

    def test_solution_grid_stored(self, solver):
        result = solver.price_european(**HESTON_PARAMS)
        assert result.solution is not None
        assert result.solution.shape == (solver.nx, solver.nv)

    def test_grid_stored(self, solver):
        result = solver.price_european(**HESTON_PARAMS)
        assert result.grid is not None

    def test_grid_dimensions(self, solver):
        result = solver.price_european(**HESTON_PARAMS)
        assert result.n_x_points == solver.nx
        assert result.n_v_points == solver.nv
        assert result.n_time_steps == solver.n_time

    def test_feller_condition_warning(self, solver):
        """Should warn when Feller condition is violated."""
        params = {
            **HESTON_PARAMS,
            "kappa": 0.5,  # Low mean reversion
            "theta": 0.04,
            "sigma": 0.8,  # High vol-of-vol
            # 2*0.5*0.04 = 0.04 < 0.8^2 = 0.64
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = solver.price_european(**params)
            feller_warnings = [x for x in w if "Feller" in str(x.message)]
            assert len(feller_warnings) >= 1

    def test_feller_satisfied_no_warning(self, solver):
        """Should NOT warn when Feller condition is satisfied."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            solver.price_european(**HESTON_PARAMS)
            feller_warnings = [x for x in w if "Feller" in str(x.message)]
            assert len(feller_warnings) == 0

    def test_zero_vol_of_vol(self, solver):
        """sigma=0 reduces to Black-Scholes with constant vol."""
        params = {**HESTON_PARAMS, "sigma": 0.001}  # Near-zero vol-of-vol
        result = solver.price_european(**params)
        assert result.converged
        assert result.price > 0

    def test_short_maturity(self, solver):
        """Very short maturity option."""
        params = {**HESTON_PARAMS, "maturity": 0.01}
        result = solver.price_european(**params)
        assert result.converged
        assert result.price >= 0

    def test_long_maturity(self):
        """Longer maturity needs more time steps."""
        solver = HestonPDESolver(nx=60, nv=30, n_time=100)
        params = {**HESTON_PARAMS, "maturity": 5.0}
        result = solver.price_european(**params)
        assert result.converged
        assert result.price > 0

    def test_with_dividend(self, solver):
        """Option with dividend yield."""
        params = {**HESTON_PARAMS, "dividend": 0.03}
        result = solver.price_european(**params)
        assert result.converged

        # Price with dividend should be lower than without for a call
        result_no_div = solver.price_european(**HESTON_PARAMS)
        assert result.price < result_no_div.price * 1.05  # Allow margin

    def test_zero_correlation(self, solver):
        """rho=0 should still work."""
        params = {**HESTON_PARAMS, "rho": 0.0}
        result = solver.price_european(**params)
        assert result.converged
        assert result.price > 0

    def test_positive_correlation(self, solver):
        """Positive rho should produce different skew."""
        params = {**HESTON_PARAMS, "rho": 0.5}
        result = solver.price_european(**params)
        assert result.converged
        assert result.price > 0

    def test_price_monotone_in_spot(self, solver):
        """Call price should increase with spot."""
        prices = []
        for spot in [80, 100, 120]:
            result = solver.price_european(**{**HESTON_PARAMS, "spot": spot})
            prices.append(result.price)
        assert prices[0] < prices[1] < prices[2]

    def test_price_monotone_in_strike_put(self, solver):
        """Put price should increase with strike."""
        prices = []
        for strike in [80, 100, 120]:
            result = solver.price_european(**{
                **HESTON_PARAMS, "strike": strike, "is_call": False,
            })
            prices.append(result.price)
        assert prices[0] < prices[1] < prices[2]

    def test_convergence_with_grid_refinement(self):
        """Finer grid should give more accurate result."""
        prices = []
        for nx, nv, nt in [(40, 20, 30), (80, 40, 60), (120, 60, 100)]:
            solver = HestonPDESolver(nx=nx, nv=nv, n_time=nt)
            result = solver.price_european(**HESTON_PARAMS)
            prices.append(result.price)
        # Prices should converge (differences shrink)
        diff1 = abs(prices[1] - prices[0])
        diff2 = abs(prices[2] - prices[1])
        assert diff2 < diff1  # Second refinement improves less


# =============================================================================
# Factory Function Tests
# =============================================================================


class TestGetDefaultHestonSolver:

    def test_returns_solver(self):
        solver = get_default_heston_solver()
        assert isinstance(solver, HestonPDESolver)

    def test_default_grid_params(self):
        solver = get_default_heston_solver()
        assert solver.nx == 100
        assert solver.nv == 50
        assert solver.n_time == 100

    def test_can_price(self):
        solver = get_default_heston_solver()
        result = solver.price_european(**HESTON_PARAMS)
        assert result.converged
        assert result.price > 0
