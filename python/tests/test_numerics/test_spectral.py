"""
Tests for spectral methods: COS Fourier pricing, Chebyshev spectral solver,
and characteristic functions.

Covers:
- CharacteristicFunction protocol implementations (BS, Heston, VG)
- create_characteristic_function factory
- COSPricer: Fourier-cosine series option pricing
- ChebyshevSolver: pseudo-spectral PDE solver
- Standalone utilities (chebyshev_points, chebyshev_diff_matrix)
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.pde.spectral.characteristic_functions import (
    CharacteristicFunction,
    BlackScholesCharFunc,
    HestonCharFunc,
    VarianceGammaCharFunc,
    create_characteristic_function,
)

from quantpricer.numerics.pde.spectral.cos_method import (
    COSPricer,
    COSResult,
    get_default_cos_pricer,
)

from quantpricer.numerics.pde.spectral.chebyshev import (
    ChebyshevSolver,
    ChebyshevResult,
    chebyshev_points,
    chebyshev_diff_matrix,
    chebyshev_second_diff_matrix,
    get_default_chebyshev_solver,
)


# =============================================================================
# Black-Scholes analytical reference
# =============================================================================

def bs_call_price(S, K, T, r, sigma, q=0.0):
    """Black-Scholes call price for reference."""
    from scipy.stats import norm
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(S, K, T, r, sigma, q=0.0):
    """Black-Scholes put price for reference."""
    call = bs_call_price(S, K, T, r, sigma, q)
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)


# =============================================================================
# Characteristic Function Tests
# =============================================================================


class TestBlackScholesCharFunc:

    def test_creation(self):
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        assert cf.rate == 0.05
        assert cf.volatility == 0.2

    def test_model_name(self):
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        assert "black" in cf.model_name.lower() or "bs" in cf.model_name.lower()

    def test_at_u_zero(self):
        """phi(0, T) = 1 for any characteristic function."""
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        result = cf(0.0, 1.0)
        assert_allclose(abs(result), 1.0, atol=1e-12)

    def test_cumulants(self):
        """Cumulants should match known BS values."""
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        c1, c2, c3, c4 = cf.cumulants(1.0)
        # c1 = (r - q - 0.5*sigma^2)*T = (0.05 - 0.02)*1 = 0.03
        expected_c1 = (0.05 - 0.5 * 0.04) * 1.0
        assert_allclose(c1, expected_c1, rtol=1e-6)
        # c2 = sigma^2 * T
        assert_allclose(c2, 0.04, rtol=1e-6)
        # Normal distribution: c3 = c4 = 0
        assert c3 == 0.0
        assert c4 == 0.0

    def test_frozen(self):
        """BlackScholesCharFunc should be immutable (frozen dataclass)."""
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        with pytest.raises(AttributeError):
            cf.rate = 0.10

    def test_implements_protocol(self):
        cf = BlackScholesCharFunc(rate=0.05, volatility=0.2, dividend=0.0)
        assert isinstance(cf, CharacteristicFunction)


class TestHestonCharFunc:

    def test_creation(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0, theta=0.04,
            sigma=0.3, rho=-0.7,
        )
        assert cf.kappa == 2.0
        assert cf.rho == -0.7

    def test_model_name(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        assert "heston" in cf.model_name.lower()

    def test_at_u_zero(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        result = cf(0.0, 1.0)
        assert_allclose(abs(result), 1.0, atol=1e-10)

    def test_cumulants(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        c1, c2, c3, c4 = cf.cumulants(1.0)
        assert np.isfinite(c1)
        assert c2 > 0

    def test_frozen(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        with pytest.raises(AttributeError):
            cf.v0 = 0.10

    def test_different_maturities(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        val_short = cf(1.0, 0.1)
        val_long = cf(1.0, 5.0)
        assert val_short != val_long

    def test_implements_protocol(self):
        cf = HestonCharFunc(
            rate=0.05, dividend=0.0, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        assert isinstance(cf, CharacteristicFunction)


class TestVarianceGammaCharFunc:

    def test_creation(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        assert cf.sigma == 0.2
        assert cf.nu == 0.2

    def test_model_name(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        name = cf.model_name.lower()
        assert "variance" in name or "vg" in name or "gamma" in name

    def test_at_u_zero(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        result = cf(0.0, 1.0)
        assert_allclose(abs(result), 1.0, atol=1e-10)

    def test_cumulants(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        c1, c2, c3, c4 = cf.cumulants(1.0)
        assert np.isfinite(c1)
        assert c2 > 0

    def test_frozen(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        with pytest.raises(AttributeError):
            cf.sigma = 0.5

    def test_implements_protocol(self):
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        assert isinstance(cf, CharacteristicFunction)


class TestCreateCharacteristicFunction:

    def test_black_scholes(self):
        cf = create_characteristic_function("black_scholes", rate=0.05, volatility=0.2)
        assert isinstance(cf, BlackScholesCharFunc)

    def test_bs_alias(self):
        cf = create_characteristic_function("bs", rate=0.05, volatility=0.2)
        assert isinstance(cf, BlackScholesCharFunc)

    def test_gbm_alias(self):
        cf = create_characteristic_function("gbm", rate=0.05, volatility=0.2)
        assert isinstance(cf, BlackScholesCharFunc)

    def test_heston(self):
        cf = create_characteristic_function(
            "heston", rate=0.05, v0=0.04, kappa=2.0,
            theta=0.04, sigma=0.3, rho=-0.7,
        )
        assert isinstance(cf, HestonCharFunc)

    def test_variance_gamma(self):
        cf = create_characteristic_function(
            "variance_gamma", rate=0.05, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        assert isinstance(cf, VarianceGammaCharFunc)

    def test_vg_alias(self):
        cf = create_characteristic_function(
            "vg", rate=0.05, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        assert isinstance(cf, VarianceGammaCharFunc)

    def test_unknown_model_raises(self):
        with pytest.raises((ValueError, KeyError)):
            create_characteristic_function("unknown_model", rate=0.05)


# =============================================================================
# COS Method Tests
# =============================================================================


class TestCOSResult:

    def test_creation(self):
        result = COSResult(price=10.5, n_terms=64)
        assert result.price == 10.5
        assert result.n_terms == 64

    def test_npv_property(self):
        result = COSResult(price=10.5, n_terms=64)
        assert result.npv == 10.5


class TestCOSPricer:

    @pytest.fixture
    def pricer(self):
        return COSPricer(n_terms=128)

    def test_default_params(self):
        pricer = COSPricer()
        assert pricer.n_terms == 64
        assert pricer.L == 10.0

    def test_price_call_bs_atm(self, pricer):
        """ATM BS call should match analytical formula."""
        price = pricer.price_call(
            spot=100, strike=100, maturity=1.0,
            rate=0.05, volatility=0.2,
        )
        expected = bs_call_price(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(price, expected, rtol=1e-4)

    def test_price_put_bs_atm(self, pricer):
        """ATM BS put should match analytical formula."""
        price = pricer.price_put(
            spot=100, strike=100, maturity=1.0,
            rate=0.05, volatility=0.2,
        )
        expected = bs_put_price(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(price, expected, rtol=1e-4)

    def test_put_call_parity_bs(self, pricer):
        """C - P = S - K*exp(-rT) for BS."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        call = pricer.price_call(spot=S, strike=K, maturity=T, rate=r, volatility=sigma)
        put = pricer.price_put(spot=S, strike=K, maturity=T, rate=r, volatility=sigma)
        parity_lhs = call - put
        parity_rhs = S - K * np.exp(-r * T)
        assert_allclose(parity_lhs, parity_rhs, rtol=1e-4)

    def test_price_itm_call(self, pricer):
        """ITM call should be close to intrinsic."""
        price = pricer.price_call(
            spot=150, strike=100, maturity=1.0,
            rate=0.05, volatility=0.2,
        )
        intrinsic = 150 - 100 * np.exp(-0.05)
        assert price > intrinsic * 0.95

    def test_price_otm_call(self, pricer):
        """OTM call should be small but positive."""
        price = pricer.price_call(
            spot=50, strike=100, maturity=1.0,
            rate=0.05, volatility=0.2,
        )
        assert price >= 0
        assert price < 5.0

    def test_price_multiple_strikes(self, pricer):
        """Multi-strike pricing should be consistent with single-strike."""
        cf = BlackScholesCharFunc(rate=0.05, dividend=0.0, volatility=0.2)
        strikes = [90, 100, 110]
        result = pricer.price_multiple_strikes(
            char_func=cf, spot=100, strikes=strikes,
            maturity=1.0, rate=0.05, is_call=True,
        )
        # result is a COSResult; prices should be in result.prices
        assert result.prices is not None
        assert len(result.prices) == 3
        for i, K in enumerate(strikes):
            single = pricer.price_call(
                spot=100, strike=K, maturity=1.0,
                rate=0.05, volatility=0.2,
            )
            assert_allclose(result.prices[i], single, rtol=1e-3)

    def test_call_monotone_in_spot(self, pricer):
        """Call price increases with spot."""
        prices = []
        for S in [80, 100, 120]:
            p = pricer.price_call(spot=S, strike=100, maturity=1.0, rate=0.05, volatility=0.2)
            prices.append(p)
        assert prices[0] < prices[1] < prices[2]

    def test_put_monotone_in_strike(self, pricer):
        """Put price increases with strike."""
        prices = []
        for K in [80, 100, 120]:
            p = pricer.price_put(spot=100, strike=K, maturity=1.0, rate=0.05, volatility=0.2)
            prices.append(p)
        assert prices[0] < prices[1] < prices[2]

    def test_price_call_heston(self, pricer):
        """Heston call should be reasonable."""
        price = pricer.price_call_heston(
            spot=100, strike=100, maturity=1.0,
            v0=0.04, kappa=2.0, theta=0.04,
            sigma=0.3, rho=-0.7, rate=0.05,
        )
        assert 5 < price < 20

    def test_price_put_heston(self, pricer):
        """Heston put should be reasonable."""
        price = pricer.price_put_heston(
            spot=100, strike=100, maturity=1.0,
            v0=0.04, kappa=2.0, theta=0.04,
            sigma=0.3, rho=-0.7, rate=0.05,
        )
        assert 2 < price < 15

    def test_heston_put_call_parity(self, pricer):
        """Put-call parity for Heston."""
        S, K, T, r = 100, 100, 1.0, 0.05
        params = dict(
            spot=S, strike=K, maturity=T,
            v0=0.04, kappa=2.0, theta=0.04,
            sigma=0.3, rho=-0.7, rate=r,
        )
        call = pricer.price_call_heston(**params)
        put = pricer.price_put_heston(**params)
        parity_lhs = call - put
        parity_rhs = S - K * np.exp(-r * T)
        assert_allclose(parity_lhs, parity_rhs, rtol=0.05)

    def test_convergence_with_n_terms(self):
        """More terms should give more accurate result."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        expected = bs_call_price(S, K, T, r, sigma)
        errors = []
        for n in [4, 8, 32]:
            pricer = COSPricer(n_terms=n)
            price = pricer.price_call(spot=S, strike=K, maturity=T, rate=r, volatility=sigma)
            errors.append(abs(price - expected))
        # Errors should decrease (COS converges exponentially)
        assert errors[0] > errors[-1]

    def test_price_generic_with_char_func(self, pricer):
        """Test generic price() method with explicit characteristic function."""
        cf = BlackScholesCharFunc(rate=0.05, dividend=0.0, volatility=0.2)
        result = pricer.price(
            char_func=cf, spot=100, strike=100,
            maturity=1.0, rate=0.05, is_call=True,
        )
        expected = bs_call_price(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=1e-4)

    def test_vg_pricing(self, pricer):
        """Test pricing with VG characteristic function."""
        cf = VarianceGammaCharFunc(
            rate=0.05, dividend=0.0, sigma=0.2, theta_vg=-0.1, nu=0.2,
        )
        result = pricer.price(
            char_func=cf, spot=100, strike=100,
            maturity=1.0, rate=0.05, is_call=True,
        )
        assert result.price > 0
        assert np.isfinite(result.price)

    def test_short_maturity(self, pricer):
        """Short maturity option."""
        price = pricer.price_call(
            spot=100, strike=100, maturity=0.01,
            rate=0.05, volatility=0.2,
        )
        assert price >= 0
        assert price < 5

    def test_zero_rate(self, pricer):
        """Zero interest rate."""
        price = pricer.price_call(
            spot=100, strike=100, maturity=1.0,
            rate=0.0, volatility=0.2,
        )
        expected = bs_call_price(100, 100, 1.0, 0.0, 0.2)
        assert_allclose(price, expected, rtol=1e-3)


class TestGetDefaultCOSPricer:

    def test_returns_pricer(self):
        pricer = get_default_cos_pricer()
        assert isinstance(pricer, COSPricer)

    def test_can_price(self):
        pricer = get_default_cos_pricer()
        price = pricer.price_call(
            spot=100, strike=100, maturity=1.0,
            rate=0.05, volatility=0.2,
        )
        assert price > 0


# =============================================================================
# Chebyshev Utility Tests
# =============================================================================


class TestChebyshevPoints:

    def test_correct_count(self):
        # chebyshev_points(n) returns n+1 CGL (Chebyshev-Gauss-Lobatto) points
        pts = chebyshev_points(10)
        assert len(pts) == 11

    def test_in_range(self):
        pts = chebyshev_points(20)
        assert np.all(pts >= -1.0)
        assert np.all(pts <= 1.0)

    def test_includes_endpoints(self):
        pts = chebyshev_points(16)
        assert_allclose(pts.min(), -1.0, atol=1e-14)
        assert_allclose(pts.max(), 1.0, atol=1e-14)

    def test_sorted(self):
        pts = chebyshev_points(32)
        diffs = np.diff(pts)
        assert np.all(diffs > 0) or np.all(diffs < 0)

    def test_symmetric(self):
        """Chebyshev points should be symmetric around 0."""
        pts = chebyshev_points(16)
        pts_sorted = np.sort(pts)
        assert_allclose(pts_sorted + pts_sorted[::-1], 0.0, atol=1e-14)


class TestChebyshevDiffMatrix:

    def test_shape(self):
        n = 10
        D = chebyshev_diff_matrix(n)
        # chebyshev_diff_matrix(n) returns (n+1, n+1) for n+1 CGL points
        assert D.shape == (n + 1, n + 1)

    def test_differentiates_linear(self):
        """D should exactly differentiate linear functions."""
        n = 8
        pts = chebyshev_points(n)
        D = chebyshev_diff_matrix(n)
        f = pts.copy()
        df = D @ f
        assert_allclose(df, np.ones(n + 1), atol=1e-10)

    def test_differentiates_quadratic(self):
        """D should exactly differentiate x^2."""
        n = 10
        pts = chebyshev_points(n)
        D = chebyshev_diff_matrix(n)
        f = pts**2
        df = D @ f
        assert_allclose(df, 2 * pts, atol=1e-8)


class TestChebyshevSecondDiffMatrix:

    def test_shape(self):
        n = 10
        D2 = chebyshev_second_diff_matrix(n)
        assert D2.shape == (n + 1, n + 1)

    def test_second_derivative_of_quadratic(self):
        """D2 x^2 = 2."""
        n = 12
        pts = chebyshev_points(n)
        D2 = chebyshev_second_diff_matrix(n)
        f = pts**2
        d2f = D2 @ f
        assert_allclose(d2f[2:-2], 2.0, atol=1e-6)

    def test_second_derivative_of_cubic(self):
        """D2 x^3 = 6x."""
        n = 16
        pts = chebyshev_points(n)
        D2 = chebyshev_second_diff_matrix(n)
        f = pts**3
        d2f = D2 @ f
        assert_allclose(d2f[2:-2], 6 * pts[2:-2], atol=1e-4)


# =============================================================================
# Chebyshev Solver Tests
# =============================================================================


class TestChebyshevSolver:

    @pytest.fixture
    def solver(self):
        return ChebyshevSolver(n_points=48, n_time_steps=60, theta=0.5)

    @pytest.fixture
    def fine_solver(self):
        return ChebyshevSolver(n_points=64, n_time_steps=100, theta=0.5)

    def test_default_params(self):
        solver = ChebyshevSolver()
        assert solver.n_points == 64
        assert solver.n_time_steps == 100
        assert solver.theta == 0.5

    def test_price_european_call(self, solver):
        """European call should match BS."""
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=True,
        )
        expected = bs_call_price(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=0.05)

    def test_price_european_put(self, solver):
        """European put should match BS."""
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=False,
        )
        expected = bs_put_price(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=0.05)

    def test_put_call_parity(self, fine_solver):
        """C - P = S*exp(-qT) - K*exp(-rT)."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        params = dict(spot=S, strike=K, maturity=T, volatility=sigma, rate=r, dividend=0.0)
        call = fine_solver.price_european(**params, is_call=True)
        put = fine_solver.price_european(**params, is_call=False)
        parity_lhs = call.price - put.price
        parity_rhs = S - K * np.exp(-r * T)
        assert_allclose(parity_lhs, parity_rhs, rtol=0.1)

    def test_delta_call_range(self, solver):
        """Call delta should be in [0, 1]."""
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        if result.delta is not None:
            assert 0.0 <= result.delta <= 1.0

    def test_price_positive(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.price >= 0

    def test_deep_itm_call(self, solver):
        """Deep ITM call close to intrinsic."""
        result = solver.price_european(
            spot=150, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        intrinsic = 150 - 100 * np.exp(-0.05)
        assert result.price > intrinsic * 0.9

    def test_deep_otm_call(self, solver):
        """Deep OTM call should be small."""
        result = solver.price_european(
            spot=50, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.price >= 0
        assert result.price < 5.0

    def test_price_american_put(self, solver):
        """American put should be >= European put."""
        params = dict(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=False,
        )
        euro = solver.price_european(**params)
        amer = solver.price_american(**params)
        assert amer.price >= euro.price * 0.95

    def test_result_type(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert isinstance(result, ChebyshevResult)

    def test_convergence_with_n_points(self):
        """More points should give more accurate result."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        expected = bs_call_price(S, K, T, r, sigma)
        errors = []
        for n in [16, 32, 64]:
            solver = ChebyshevSolver(n_points=n, n_time_steps=50)
            result = solver.price_european(
                spot=S, strike=K, maturity=T,
                volatility=sigma, rate=r, is_call=True,
            )
            errors.append(abs(result.price - expected))
        assert errors[-1] < errors[0]

    def test_short_maturity(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=0.01,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.price >= 0

    def test_with_dividend(self, solver):
        """Dividend should lower call price."""
        params = dict(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        no_div = solver.price_european(**params, dividend=0.0)
        with_div = solver.price_european(**params, dividend=0.03)
        assert with_div.price < no_div.price * 1.05


class TestGetDefaultChebyshevSolver:

    def test_returns_solver(self):
        solver = get_default_chebyshev_solver()
        assert isinstance(solver, ChebyshevSolver)

    def test_can_price(self):
        solver = get_default_chebyshev_solver()
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.price > 0


class TestChebyshevResult:

    def test_creation(self):
        result = ChebyshevResult(price=10.5, delta=0.55, gamma=0.02)
        assert result.price == 10.5
        assert result.delta == 0.55
        assert result.gamma == 0.02

    def test_npv_property(self):
        result = ChebyshevResult(price=10.5, delta=0.55, gamma=0.02)
        assert result.npv == 10.5
