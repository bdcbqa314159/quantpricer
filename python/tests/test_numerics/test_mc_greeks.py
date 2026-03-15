"""
Tests for Monte Carlo Greeks computation.

Validates pathwise, likelihood ratio, and finite difference methods
against analytical Black-Scholes Greeks.
"""

import pytest
import numpy as np
from scipy.stats import norm

from quantpricer.numerics.monte_carlo.greeks import (
    GreeksMethod,
    GreeksConfig,
    PathwiseGreeks,
    LikelihoodRatioGreeks,
    FiniteDifferenceGreeks,
    UnifiedMCGreeks,
    get_greeks_engine,
)
from quantpricer.numerics.monte_carlo.results import GreeksResult


# =============================================================================
# Analytical Black-Scholes Greeks for validation
# =============================================================================

def bs_d1(S, K, r, q, sigma, T):
    """Black-Scholes d1."""
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def bs_d2(S, K, r, q, sigma, T):
    """Black-Scholes d2."""
    return bs_d1(S, K, r, q, sigma, T) - sigma * np.sqrt(T)


def bs_call_price(S, K, r, q, sigma, T):
    """Black-Scholes call price."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    d2 = bs_d2(S, K, r, q, sigma, T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(S, K, r, q, sigma, T):
    """Black-Scholes put price."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    d2 = bs_d2(S, K, r, q, sigma, T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_call_delta(S, K, r, q, sigma, T):
    """Black-Scholes call delta."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    return np.exp(-q * T) * norm.cdf(d1)


def bs_put_delta(S, K, r, q, sigma, T):
    """Black-Scholes put delta."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    return np.exp(-q * T) * (norm.cdf(d1) - 1)


def bs_gamma(S, K, r, q, sigma, T):
    """Black-Scholes gamma (same for call and put)."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, r, q, sigma, T):
    """Black-Scholes vega (same for call and put)."""
    d1 = bs_d1(S, K, r, q, sigma, T)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def bs_call_rho(S, K, r, q, sigma, T):
    """Black-Scholes call rho."""
    d2 = bs_d2(S, K, r, q, sigma, T)
    return K * T * np.exp(-r * T) * norm.cdf(d2)


def bs_put_rho(S, K, r, q, sigma, T):
    """Black-Scholes put rho."""
    d2 = bs_d2(S, K, r, q, sigma, T)
    return -K * T * np.exp(-r * T) * norm.cdf(-d2)


# =============================================================================
# Test fixtures
# =============================================================================

@pytest.fixture
def call_params():
    """Standard call option parameters."""
    return {
        "spot": 100.0,
        "strike": 100.0,
        "r": 0.05,
        "q": 0.02,
        "sigma": 0.20,
        "T": 1.0,
    }


@pytest.fixture
def itm_call_params():
    """ITM call option parameters."""
    return {
        "spot": 110.0,
        "strike": 100.0,
        "r": 0.05,
        "q": 0.0,
        "sigma": 0.25,
        "T": 0.5,
    }


@pytest.fixture
def otm_call_params():
    """OTM call option parameters."""
    return {
        "spot": 90.0,
        "strike": 100.0,
        "r": 0.05,
        "q": 0.0,
        "sigma": 0.25,
        "T": 0.5,
    }


@pytest.fixture
def greeks_config():
    """Standard Greeks configuration for testing."""
    return GreeksConfig(
        n_paths=200000,
        seed=42,
        antithetic=True,
        bump_size=0.01,
    )


@pytest.fixture
def high_accuracy_config():
    """High accuracy configuration for precise tests."""
    return GreeksConfig(
        n_paths=500000,
        seed=42,
        antithetic=True,
        bump_size=0.005,
    )


# =============================================================================
# Payoff functions
# =============================================================================

def call_payoff(K):
    """Create call payoff function."""
    return lambda S: np.maximum(S - K, 0)


def put_payoff(K):
    """Create put payoff function."""
    return lambda S: np.maximum(K - S, 0)


def call_payoff_derivative(K):
    """Create call payoff derivative (indicator function)."""
    return lambda S: np.where(S > K, 1.0, 0.0)


def put_payoff_derivative(K):
    """Create put payoff derivative."""
    return lambda S: np.where(S < K, -1.0, 0.0)


def digital_call_payoff(K):
    """Create digital call payoff."""
    return lambda S: np.where(S > K, 1.0, 0.0)


# =============================================================================
# Test PathwiseGreeks
# =============================================================================

class TestPathwiseGreeks:
    """Tests for pathwise derivatives method."""

    def test_call_delta_atm(self, call_params, greeks_config):
        """Test pathwise delta for ATM call."""
        K = call_params["strike"]
        payoff = call_payoff(K)
        payoff_deriv = call_payoff_derivative(K)

        engine = PathwiseGreeks()
        delta, se = engine.delta_with_derivative(
            payoff, payoff_deriv,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # Should be within 3 standard errors
        assert abs(delta - analytical_delta) < 3 * se
        # Should be reasonably close
        assert abs(delta - analytical_delta) < 0.02

    def test_call_delta_itm(self, itm_call_params, greeks_config):
        """Test pathwise delta for ITM call."""
        K = itm_call_params["strike"]
        payoff = call_payoff(K)
        payoff_deriv = call_payoff_derivative(K)

        engine = PathwiseGreeks()
        delta, se = engine.delta_with_derivative(
            payoff, payoff_deriv,
            spot=itm_call_params["spot"],
            r=itm_call_params["r"],
            q=itm_call_params["q"],
            sigma=itm_call_params["sigma"],
            T=itm_call_params["T"],
            config=greeks_config,
        )

        analytical_delta = bs_call_delta(
            itm_call_params["spot"], K, itm_call_params["r"],
            itm_call_params["q"], itm_call_params["sigma"], itm_call_params["T"]
        )

        assert abs(delta - analytical_delta) < 3 * se

    def test_put_delta(self, call_params, greeks_config):
        """Test pathwise delta for put."""
        K = call_params["strike"]
        payoff = put_payoff(K)
        payoff_deriv = put_payoff_derivative(K)

        engine = PathwiseGreeks()
        delta, se = engine.delta_with_derivative(
            payoff, payoff_deriv,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_delta = bs_put_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(delta - analytical_delta) < 3 * se

    def test_call_vega(self, call_params, greeks_config):
        """Test pathwise vega for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)
        payoff_deriv = call_payoff_derivative(K)

        engine = PathwiseGreeks()
        vega, se = engine.vega_with_derivative(
            payoff, payoff_deriv,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_vega = bs_vega(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # Vega can have higher variance, allow more tolerance
        assert abs(vega - analytical_vega) < 5 * se or abs(vega - analytical_vega) < 2.0

    def test_call_rho(self, call_params, greeks_config):
        """Test pathwise rho for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)
        payoff_deriv = call_payoff_derivative(K)

        engine = PathwiseGreeks()
        rho, se = engine.rho_with_derivative(
            payoff, payoff_deriv,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_rho = bs_call_rho(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # Allow reasonable tolerance
        assert abs(rho - analytical_rho) < max(5 * se, 2.0)


# =============================================================================
# Test LikelihoodRatioGreeks
# =============================================================================

class TestLikelihoodRatioGreeks:
    """Tests for likelihood ratio (score function) method."""

    def test_call_delta(self, call_params, high_accuracy_config):
        """Test LR delta for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = LikelihoodRatioGreeks()
        delta, se = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=high_accuracy_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # LR has higher variance, allow more tolerance
        assert abs(delta - analytical_delta) < max(5 * se, 0.05)

    def test_digital_call_delta(self, call_params, high_accuracy_config):
        """Test LR delta for digital call (discontinuous payoff)."""
        K = call_params["strike"]
        payoff = digital_call_payoff(K)

        engine = LikelihoodRatioGreeks()
        delta, se = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=high_accuracy_config,
        )

        # Delta should be positive for digital call at ATM
        assert delta > 0

        # Analytical: d/dS [exp(-rT) * N(d2)] = exp(-rT) * n(d2) / (S * sigma * sqrt(T))
        d2 = bs_d2(call_params["spot"], K, call_params["r"],
                   call_params["q"], call_params["sigma"], call_params["T"])
        analytical_delta = (np.exp(-call_params["r"] * call_params["T"]) *
                          norm.pdf(d2) /
                          (call_params["spot"] * call_params["sigma"] * np.sqrt(call_params["T"])))

        # Allow higher tolerance for digital
        assert abs(delta - analytical_delta) < max(5 * se, 0.01)

    def test_call_vega(self, call_params, high_accuracy_config):
        """Test LR vega for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = LikelihoodRatioGreeks()
        vega, se = engine.vega(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=high_accuracy_config,
        )

        analytical_vega = bs_vega(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # LR vega has high variance
        assert abs(vega - analytical_vega) < max(10 * se, 5.0)

    def test_call_gamma(self, call_params, high_accuracy_config):
        """Test LR gamma for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = LikelihoodRatioGreeks()
        gamma, se = engine.gamma(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=high_accuracy_config,
        )

        analytical_gamma = bs_gamma(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        # Second-order LR has very high variance
        # Just check sign and order of magnitude
        assert gamma > 0  # Gamma is always positive
        assert abs(gamma - analytical_gamma) < max(10 * se, 0.02)


# =============================================================================
# Test FiniteDifferenceGreeks
# =============================================================================

class TestFiniteDifferenceGreeks:
    """Tests for finite difference method."""

    def test_call_delta(self, call_params, greeks_config):
        """Test FD delta for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        delta, se = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(delta - analytical_delta) < 0.02

    def test_call_gamma(self, call_params, greeks_config):
        """Test FD gamma for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        gamma, se = engine.gamma(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_gamma = bs_gamma(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(gamma - analytical_gamma) < 0.005

    def test_call_vega(self, call_params, greeks_config):
        """Test FD vega for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        vega, se = engine.vega(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_vega = bs_vega(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(vega - analytical_vega) < 2.0

    def test_call_rho(self, call_params, greeks_config):
        """Test FD rho for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        rho, se = engine.rho(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_rho = bs_call_rho(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(rho - analytical_rho) < 2.0

    def test_call_theta(self, call_params, greeks_config):
        """Test FD theta for call."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        theta, se = engine.theta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        # Theta should be negative for long call (time decay)
        assert theta < 0

    def test_all_greeks(self, call_params, greeks_config):
        """Test all_greeks returns complete GreeksResult."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        result = engine.all_greeks(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        assert isinstance(result, GreeksResult)
        assert result.delta != 0
        assert result.gamma != 0
        assert result.vega != 0
        assert result.theta != 0
        assert result.rho != 0
        assert "delta" in result.std_errors


# =============================================================================
# Test UnifiedMCGreeks
# =============================================================================

class TestUnifiedMCGreeks:
    """Tests for unified Greeks engine."""

    def test_auto_select_pathwise(self, call_params, greeks_config):
        """Test auto-selection uses pathwise when derivative provided."""
        K = call_params["strike"]
        payoff = call_payoff(K)
        payoff_deriv = call_payoff_derivative(K)

        engine = UnifiedMCGreeks()
        result = engine.compute_greeks(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            payoff_derivative=payoff_deriv,
            config=greeks_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(result.delta - analytical_delta) < 0.02

    def test_auto_select_fd(self, call_params, greeks_config):
        """Test auto-selection uses FD when no derivative provided."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = UnifiedMCGreeks()
        result = engine.compute_greeks(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=greeks_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(result.delta - analytical_delta) < 0.02

    def test_explicit_lr_method(self, call_params, high_accuracy_config):
        """Test explicit likelihood ratio method selection."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = UnifiedMCGreeks()
        result = engine.compute_greeks(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            method=GreeksMethod.LIKELIHOOD_RATIO,
            config=high_accuracy_config,
        )

        analytical_delta = bs_call_delta(
            call_params["spot"], K, call_params["r"],
            call_params["q"], call_params["sigma"], call_params["T"]
        )

        assert abs(result.delta - analytical_delta) < 0.05

    def test_pathwise_requires_derivative(self, call_params, greeks_config):
        """Test that pathwise method requires derivative."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        engine = UnifiedMCGreeks()

        with pytest.raises(ValueError, match="requires payoff_derivative"):
            engine.compute_greeks(
                payoff,
                spot=call_params["spot"],
                r=call_params["r"],
                q=call_params["q"],
                sigma=call_params["sigma"],
                T=call_params["T"],
                method=GreeksMethod.PATHWISE,
                config=greeks_config,
            )


# =============================================================================
# Test Factory Function
# =============================================================================

class TestGetGreeksEngine:
    """Tests for get_greeks_engine factory."""

    def test_get_pathwise(self):
        """Test getting pathwise engine."""
        engine = get_greeks_engine("pathwise")
        assert isinstance(engine, PathwiseGreeks)

    def test_get_likelihood_ratio(self):
        """Test getting LR engine."""
        engine = get_greeks_engine("likelihood_ratio")
        assert isinstance(engine, LikelihoodRatioGreeks)

    def test_get_lr_alias(self):
        """Test LR alias."""
        engine = get_greeks_engine("lr")
        assert isinstance(engine, LikelihoodRatioGreeks)

    def test_get_finite_difference(self):
        """Test getting FD engine."""
        engine = get_greeks_engine("finite_difference")
        assert isinstance(engine, FiniteDifferenceGreeks)

    def test_get_fd_alias(self):
        """Test FD alias."""
        engine = get_greeks_engine("fd")
        assert isinstance(engine, FiniteDifferenceGreeks)

    def test_get_unified(self):
        """Test getting unified engine."""
        engine = get_greeks_engine("auto")
        assert isinstance(engine, UnifiedMCGreeks)

    def test_invalid_method(self):
        """Test invalid method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            get_greeks_engine("invalid")


# =============================================================================
# Test GreeksConfig
# =============================================================================

class TestGreeksConfig:
    """Tests for GreeksConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = GreeksConfig()
        assert config.n_paths == 100000
        assert config.antithetic is True
        assert config.bump_size == 0.01

    def test_custom_config(self):
        """Test custom configuration."""
        config = GreeksConfig(
            n_paths=50000,
            seed=123,
            antithetic=False,
            bump_size=0.005,
        )
        assert config.n_paths == 50000
        assert config.seed == 123
        assert config.antithetic is False
        assert config.bump_size == 0.005


# =============================================================================
# Test Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases."""

    def test_deep_itm_call(self, greeks_config):
        """Test Greeks for deep ITM call."""
        K = 80.0  # Deep ITM
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        delta, _ = engine.delta(
            payoff, spot=100, r=0.05, q=0, sigma=0.2, T=1.0,
            config=greeks_config,
        )

        # Deep ITM delta should be close to 1
        assert delta > 0.9

    def test_deep_otm_call(self, greeks_config):
        """Test Greeks for deep OTM call."""
        K = 150.0  # Deep OTM
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        delta, _ = engine.delta(
            payoff, spot=100, r=0.05, q=0, sigma=0.2, T=1.0,
            config=greeks_config,
        )

        # Deep OTM delta should be close to 0
        assert delta < 0.1

    def test_short_maturity(self, greeks_config):
        """Test Greeks for short maturity."""
        K = 100.0
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        result = engine.all_greeks(
            payoff, spot=100, r=0.05, q=0, sigma=0.2, T=0.01,
            config=greeks_config,
        )

        # Short maturity ATM should have delta near 0.5
        assert 0.3 < result.delta < 0.7
        # Gamma should be high
        assert result.gamma > 0

    def test_high_volatility(self, greeks_config):
        """Test Greeks for high volatility."""
        K = 100.0
        payoff = call_payoff(K)

        engine = FiniteDifferenceGreeks()
        result = engine.all_greeks(
            payoff, spot=100, r=0.05, q=0, sigma=0.8, T=1.0,
            config=greeks_config,
        )

        # High vol should give delta closer to 0.5
        assert result.delta > 0
        # High vol should give high vega
        assert result.vega > 0


# =============================================================================
# Test Reproducibility
# =============================================================================

class TestReproducibility:
    """Tests for reproducibility with seeds."""

    def test_same_seed_same_result(self, call_params):
        """Test that same seed gives same result."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        config1 = GreeksConfig(n_paths=10000, seed=42)
        config2 = GreeksConfig(n_paths=10000, seed=42)

        engine = LikelihoodRatioGreeks()

        delta1, _ = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=config1,
        )

        delta2, _ = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=config2,
        )

        assert delta1 == delta2

    def test_different_seed_different_result(self, call_params):
        """Test that different seeds give different results."""
        K = call_params["strike"]
        payoff = call_payoff(K)

        config1 = GreeksConfig(n_paths=10000, seed=42)
        config2 = GreeksConfig(n_paths=10000, seed=123)

        engine = LikelihoodRatioGreeks()

        delta1, _ = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=config1,
        )

        delta2, _ = engine.delta(
            payoff,
            spot=call_params["spot"],
            r=call_params["r"],
            q=call_params["q"],
            sigma=call_params["sigma"],
            T=call_params["T"],
            config=config2,
        )

        # Results should be different (but close due to Monte Carlo)
        assert delta1 != delta2
