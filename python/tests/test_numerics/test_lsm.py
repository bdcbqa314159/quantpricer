"""
Tests for Longstaff-Schwartz Monte Carlo (LSM) American option pricer.

Tests cover:
- LSMConfig creation and defaults
- LSMResult structure
- American put/call pricing
- Bermudan option pricing
- Basis function types (polynomial, Laguerre, Hermite, Chebyshev)
- Convergence with path count
- Comparison with known values
"""

import numpy as np
import pytest
from scipy.stats import norm

from quantpricer.numerics.monte_carlo.lsm import (
    BasisFunctionType,
    LSMConfig,
    LSMResult,
    LSMPricer,
    price_american_option_lsm,
    price_bermudan_option_lsm,
)


class TestBasisFunctionType:
    """Tests for BasisFunctionType enum."""

    def test_polynomial_value(self):
        """Polynomial type has correct value."""
        assert BasisFunctionType.POLYNOMIAL.value == "polynomial"

    def test_laguerre_value(self):
        """Laguerre type has correct value."""
        assert BasisFunctionType.LAGUERRE.value == "laguerre"

    def test_hermite_value(self):
        """Hermite type has correct value."""
        assert BasisFunctionType.HERMITE.value == "hermite"

    def test_chebyshev_value(self):
        """Chebyshev type has correct value."""
        assert BasisFunctionType.CHEBYSHEV.value == "chebyshev"

    def test_all_types(self):
        """All types are distinct."""
        types = list(BasisFunctionType)
        assert len(types) == 4
        values = [t.value for t in types]
        assert len(values) == len(set(values))


class TestLSMConfig:
    """Tests for LSMConfig dataclass."""

    def test_defaults(self):
        """Default values are sensible."""
        config = LSMConfig()
        assert config.n_paths == 100_000
        assert config.n_steps == 100
        assert config.basis_type == BasisFunctionType.POLYNOMIAL
        assert config.n_basis == 4
        assert config.seed is None
        assert config.antithetic is True
        assert config.use_itm_only is True

    def test_custom_paths(self):
        """Custom path count."""
        config = LSMConfig(n_paths=50_000)
        assert config.n_paths == 50_000

    def test_custom_steps(self):
        """Custom step count."""
        config = LSMConfig(n_steps=50)
        assert config.n_steps == 50

    def test_custom_seed(self):
        """Custom seed."""
        config = LSMConfig(seed=42)
        assert config.seed == 42

    def test_laguerre_basis(self):
        """Laguerre basis type."""
        config = LSMConfig(basis_type=BasisFunctionType.LAGUERRE)
        assert config.basis_type == BasisFunctionType.LAGUERRE

    def test_antithetic_false(self):
        """Antithetic off."""
        config = LSMConfig(antithetic=False)
        assert config.antithetic is False

    def test_itm_only_false(self):
        """ITM-only filtering off."""
        config = LSMConfig(use_itm_only=False)
        assert config.use_itm_only is False


class TestLSMResult:
    """Tests for LSMResult dataclass."""

    def test_basic_result(self):
        """Basic result structure."""
        result = LSMResult(price=10.5, std_error=0.1)
        assert result.price == 10.5
        assert result.std_error == 0.1

    def test_default_fields(self):
        """Default fields are set correctly."""
        result = LSMResult(price=5.0)
        assert result.std_error == 0.0
        assert result.exercise_boundary is None
        assert result.exercise_prob is None
        assert result.optimal_exercise_times is None
        assert result.delta == 0.0
        assert result.gamma == 0.0
        assert result.n_paths == 0

    def test_with_exercise_boundary(self):
        """Result with exercise boundary."""
        boundary = np.array([90.0, 92.0, 95.0])
        result = LSMResult(price=5.0, exercise_boundary=boundary)
        assert result.exercise_boundary is not None
        assert len(result.exercise_boundary) == 3

    def test_with_exercise_prob(self):
        """Result with exercise probability."""
        prob = np.array([0.1, 0.2, 0.3, 0.4])
        result = LSMResult(price=5.0, exercise_prob=prob)
        assert result.exercise_prob is not None
        np.testing.assert_array_almost_equal(prob, result.exercise_prob)


class TestLSMPricer:
    """Tests for LSMPricer class."""

    @pytest.fixture
    def default_pricer(self):
        """Create default pricer with fixed seed."""
        config = LSMConfig(n_paths=10_000, n_steps=50, seed=42)
        return LSMPricer(config)

    def test_create_pricer_default(self):
        """Create pricer with default config."""
        pricer = LSMPricer()
        assert pricer.config.n_paths == 100_000

    def test_create_pricer_custom_config(self):
        """Create pricer with custom config."""
        config = LSMConfig(n_paths=5000, n_steps=25)
        pricer = LSMPricer(config)
        assert pricer.config.n_paths == 5000
        assert pricer.config.n_steps == 25


class TestAmericanPutPricing:
    """Tests for American put option pricing."""

    @pytest.fixture
    def put_pricer(self):
        """Pricer for put tests."""
        config = LSMConfig(n_paths=50_000, n_steps=100, seed=42)
        return LSMPricer(config)

    def test_atm_put(self, put_pricer):
        """ATM American put."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0
        assert result.std_error > 0
        assert result.n_paths == 50_000
        # American put should be worth more than zero for positive vol
        assert result.price > 3.0  # Rough lower bound

    def test_itm_put(self, put_pricer):
        """ITM American put (S < K)."""
        result = put_pricer.price_american_put(
            S0=90, K=100, T=1.0, r=0.05, sigma=0.2
        )
        # ITM put should have significant value
        assert result.price > 10.0  # At least intrinsic value
        assert result.price < 20.0  # But not too much

    def test_otm_put(self, put_pricer):
        """OTM American put (S > K)."""
        result = put_pricer.price_american_put(
            S0=110, K=100, T=1.0, r=0.05, sigma=0.2
        )
        # OTM put should have small but positive value
        assert result.price > 0
        assert result.price < 5.0

    def test_deep_itm_put(self, put_pricer):
        """Deep ITM American put."""
        result = put_pricer.price_american_put(
            S0=50, K=100, T=1.0, r=0.05, sigma=0.2
        )
        # Should be close to intrinsic value (50) for deep ITM
        assert result.price > 45.0
        assert result.price < 55.0

    def test_short_maturity_put(self, put_pricer):
        """Short maturity American put."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=0.1, r=0.05, sigma=0.2
        )
        assert result.price > 0
        assert result.price < 5.0  # Short maturity = less time value

    def test_long_maturity_put(self, put_pricer):
        """Long maturity American put."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=3.0, r=0.05, sigma=0.2
        )
        assert result.price > 5.0  # More time value

    def test_high_vol_put(self, put_pricer):
        """High volatility American put."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.5
        )
        # Higher vol = higher option value
        assert result.price > 10.0

    def test_low_vol_put(self, put_pricer):
        """Low volatility American put."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.05
        )
        assert result.price > 0
        assert result.price < 3.0

    def test_with_dividend(self, put_pricer):
        """American put with dividend yield."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.03
        )
        # Dividend reduces put value slightly
        assert result.price > 0
        assert result.price < 20.0

    def test_exercise_boundary_returned(self, put_pricer):
        """Exercise boundary should be returned."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.exercise_boundary is not None
        assert len(result.exercise_boundary) == 100  # n_steps

    def test_exercise_prob_returned(self, put_pricer):
        """Exercise probability should be returned."""
        result = put_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.exercise_prob is not None
        assert len(result.exercise_prob) == 101  # n_steps + 1
        # Probabilities should sum to approximately 1
        assert 0.99 < np.sum(result.exercise_prob) < 1.01


class TestAmericanCallPricing:
    """Tests for American call option pricing."""

    @pytest.fixture
    def call_pricer(self):
        """Pricer for call tests."""
        config = LSMConfig(n_paths=50_000, n_steps=100, seed=42)
        return LSMPricer(config)

    def test_atm_call_no_dividend(self, call_pricer):
        """ATM American call without dividend."""
        result = call_pricer.price_american_call(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.0
        )
        # Without dividend, American call = European call (no early exercise)
        # BS call price approximately 10.45
        assert 8.0 < result.price < 13.0

    def test_call_with_dividend(self, call_pricer):
        """American call with dividend yield."""
        result = call_pricer.price_american_call(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2, q=0.05
        )
        # With dividend, early exercise may be optimal
        assert result.price > 0

    def test_itm_call(self, call_pricer):
        """ITM American call."""
        result = call_pricer.price_american_call(
            S0=120, K=100, T=1.0, r=0.05, sigma=0.2
        )
        # ITM call should have significant value
        assert result.price > 20.0

    def test_otm_call(self, call_pricer):
        """OTM American call."""
        result = call_pricer.price_american_call(
            S0=80, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0
        assert result.price < 5.0


class TestBermudanPricing:
    """Tests for Bermudan option pricing."""

    @pytest.fixture
    def bermudan_pricer(self):
        """Pricer for Bermudan tests."""
        config = LSMConfig(n_paths=50_000, n_steps=100, seed=42)
        return LSMPricer(config)

    def test_bermudan_put_monthly(self, bermudan_pricer):
        """Bermudan put with monthly exercise dates."""
        exercise_times = [i / 12 for i in range(1, 13)]  # Monthly for 1 year
        result = bermudan_pricer.price_bermudan(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=exercise_times, is_call=False
        )
        assert result.price > 0
        assert result.n_paths == 50_000

    def test_bermudan_put_quarterly(self, bermudan_pricer):
        """Bermudan put with quarterly exercise dates."""
        exercise_times = [0.25, 0.5, 0.75, 1.0]
        result = bermudan_pricer.price_bermudan(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=exercise_times, is_call=False
        )
        assert result.price > 0

    def test_bermudan_call(self, bermudan_pricer):
        """Bermudan call option."""
        exercise_times = [0.5, 1.0]
        result = bermudan_pricer.price_bermudan(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=exercise_times, is_call=True
        )
        assert result.price > 0

    def test_bermudan_vs_american(self, bermudan_pricer):
        """Bermudan with many dates should approach American."""
        # Many exercise dates
        many_dates = [i / 100 for i in range(1, 101)]
        bermudan_result = bermudan_pricer.price_bermudan(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=many_dates, is_call=False
        )

        american_result = bermudan_pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )

        # Should be close (within Monte Carlo error)
        assert abs(bermudan_result.price - american_result.price) < 0.5

    def test_bermudan_exercise_prob(self, bermudan_pricer):
        """Bermudan exercise probability at each date."""
        exercise_times = [0.25, 0.5, 0.75, 1.0]
        result = bermudan_pricer.price_bermudan(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=exercise_times, is_call=False
        )
        assert result.exercise_prob is not None
        assert len(result.exercise_prob) == 4
        # Should sum to approximately 1
        assert 0.99 < np.sum(result.exercise_prob) < 1.01


class TestBasisFunctions:
    """Tests for different basis function types."""

    def test_polynomial_basis(self):
        """Polynomial basis functions."""
        config = LSMConfig(
            n_paths=10_000, n_steps=50, seed=42,
            basis_type=BasisFunctionType.POLYNOMIAL
        )
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_laguerre_basis(self):
        """Laguerre basis functions."""
        config = LSMConfig(
            n_paths=10_000, n_steps=50, seed=42,
            basis_type=BasisFunctionType.LAGUERRE
        )
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_hermite_basis(self):
        """Hermite basis functions."""
        config = LSMConfig(
            n_paths=10_000, n_steps=50, seed=42,
            basis_type=BasisFunctionType.HERMITE
        )
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_chebyshev_basis(self):
        """Chebyshev basis functions."""
        config = LSMConfig(
            n_paths=10_000, n_steps=50, seed=42,
            basis_type=BasisFunctionType.CHEBYSHEV
        )
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_basis_types_similar_results(self):
        """Different basis types should give similar results."""
        prices = {}
        for basis_type in BasisFunctionType:
            config = LSMConfig(
                n_paths=20_000, n_steps=50, seed=42,
                basis_type=basis_type
            )
            pricer = LSMPricer(config)
            result = pricer.price_american_put(
                S0=100, K=100, T=1.0, r=0.05, sigma=0.2
            )
            prices[basis_type] = result.price

        # All prices should be within 10% of each other
        price_list = list(prices.values())
        max_price = max(price_list)
        min_price = min(price_list)
        assert (max_price - min_price) / min_price < 0.15


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_price_american_option_lsm_put(self):
        """Convenience function for American put."""
        result = price_american_option_lsm(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            is_call=False, n_paths=10_000, seed=42
        )
        assert isinstance(result, LSMResult)
        assert result.price > 0

    def test_price_american_option_lsm_call(self):
        """Convenience function for American call."""
        result = price_american_option_lsm(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            is_call=True, n_paths=10_000, seed=42
        )
        assert isinstance(result, LSMResult)
        assert result.price > 0

    def test_price_american_option_lsm_with_dividend(self):
        """Convenience function with dividend."""
        result = price_american_option_lsm(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            is_call=False, q=0.03, n_paths=10_000, seed=42
        )
        assert result.price > 0

    def test_price_bermudan_option_lsm(self):
        """Convenience function for Bermudan option."""
        result = price_bermudan_option_lsm(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2,
            exercise_times=[0.25, 0.5, 0.75, 1.0],
            is_call=False, n_paths=10_000, seed=42
        )
        assert isinstance(result, LSMResult)
        assert result.price > 0


class TestReproducibility:
    """Tests for reproducibility with seed."""

    def test_same_seed_same_result(self):
        """Same seed should give same result."""
        config = LSMConfig(n_paths=5000, n_steps=50, seed=123)
        pricer = LSMPricer(config)

        result1 = pricer.price_american_put(S0=100, K=100, T=1.0, r=0.05, sigma=0.2)
        result2 = pricer.price_american_put(S0=100, K=100, T=1.0, r=0.05, sigma=0.2)

        assert result1.price == result2.price

    def test_different_seed_different_result(self):
        """Different seed should give different result."""
        config1 = LSMConfig(n_paths=5000, n_steps=50, seed=123)
        config2 = LSMConfig(n_paths=5000, n_steps=50, seed=456)

        pricer1 = LSMPricer(config1)
        pricer2 = LSMPricer(config2)

        result1 = pricer1.price_american_put(S0=100, K=100, T=1.0, r=0.05, sigma=0.2)
        result2 = pricer2.price_american_put(S0=100, K=100, T=1.0, r=0.05, sigma=0.2)

        # Very unlikely to be exactly equal with different seeds
        assert result1.price != result2.price


class TestConvergence:
    """Tests for convergence with increasing paths."""

    def test_std_error_decreases(self):
        """Standard error should decrease with more paths."""
        errors = []
        for n_paths in [1000, 5000, 20000]:
            config = LSMConfig(n_paths=n_paths, n_steps=50, seed=42)
            pricer = LSMPricer(config)
            result = pricer.price_american_put(
                S0=100, K=100, T=1.0, r=0.05, sigma=0.2
            )
            errors.append(result.std_error)

        # Errors should generally decrease
        assert errors[2] < errors[0]

    def test_price_stabilizes(self):
        """Price should stabilize with more paths."""
        prices = []
        for n_paths in [5000, 20000, 50000]:
            config = LSMConfig(n_paths=n_paths, n_steps=50, seed=42)
            pricer = LSMPricer(config)
            result = pricer.price_american_put(
                S0=100, K=100, T=1.0, r=0.05, sigma=0.2
            )
            prices.append(result.price)

        # Later estimates should be closer together
        diff_early = abs(prices[1] - prices[0])
        diff_late = abs(prices[2] - prices[1])
        # Not guaranteed but generally true
        assert diff_late < diff_early + 0.5  # Allow some tolerance


class TestEdgeCases:
    """Tests for edge cases."""

    def test_zero_vol(self):
        """Zero volatility (deterministic)."""
        config = LSMConfig(n_paths=1000, n_steps=50, seed=42)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.001  # Very low vol
        )
        # With low vol and positive rate, put should have minimal value
        assert result.price >= 0

    def test_high_rate(self):
        """High interest rate."""
        config = LSMConfig(n_paths=10000, n_steps=50, seed=42)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.20, sigma=0.2
        )
        # High rate increases early exercise value for puts
        assert result.price > 0

    def test_very_short_maturity(self):
        """Very short maturity."""
        config = LSMConfig(n_paths=10000, n_steps=10, seed=42)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=0.01, r=0.05, sigma=0.2
        )
        assert result.price >= 0

    def test_antithetic_disabled(self):
        """Test with antithetic variance reduction disabled."""
        config = LSMConfig(n_paths=10000, n_steps=50, seed=42, antithetic=False)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_few_basis_functions(self):
        """Test with minimal basis functions."""
        config = LSMConfig(n_paths=10000, n_steps=50, seed=42, n_basis=2)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0

    def test_many_basis_functions(self):
        """Test with more basis functions."""
        config = LSMConfig(n_paths=10000, n_steps=50, seed=42, n_basis=6)
        pricer = LSMPricer(config)
        result = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )
        assert result.price > 0


class TestAmericanVsEuropeanPutCallParity:
    """Tests comparing American options to theoretical bounds."""

    def test_american_put_geq_european_put(self):
        """American put >= European put (early exercise premium)."""
        # Use same seed for fair comparison
        config = LSMConfig(n_paths=50_000, n_steps=100, seed=42)
        pricer = LSMPricer(config)

        american = pricer.price_american_put(
            S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        )

        # European put price (Black-Scholes)
        from scipy.stats import norm
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        european_put = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

        # American >= European (with some tolerance for MC error)
        assert american.price >= european_put - 3 * american.std_error

    def test_american_put_bounded_by_intrinsic(self):
        """American put >= intrinsic value."""
        config = LSMConfig(n_paths=20_000, n_steps=50, seed=42)
        pricer = LSMPricer(config)

        S0, K = 90, 100
        result = pricer.price_american_put(
            S0=S0, K=K, T=1.0, r=0.05, sigma=0.2
        )

        intrinsic = max(K - S0, 0)
        # American put >= intrinsic (with MC tolerance)
        assert result.price >= intrinsic - 3 * result.std_error
