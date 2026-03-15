"""
Tests for tree methods module.

Tests cover:
- Protocol definitions and type checking
- Binomial lattice construction (CRR, JR, LR, Tian)
- Trinomial lattice construction (Standard, Boyle, KR)
- Factory functions and registry
- Mathematical properties (martingale, symmetry)
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.trees import (
    # Protocols
    TreeSolver,
    LatticeBuilder,
    RateTreeSolver,
    # Results
    TreeResult,
    LatticeData,
    RateTreeResult,
    # Enums
    BinomialType,
    TrinomialType,
    ExerciseStyle,
    BarrierType,
    # Lattice builders
    BinomialLatticeBuilder,
    TrinomialLatticeBuilder,
    get_lattice_builder,
    create_lattice,
    get_available_lattice_builders,
    # Payoff helpers
    call_payoff,
    put_payoff,
    straddle_payoff,
    american_exercise,
    bermudan_exercise,
)


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def market_params():
    """Standard market parameters for testing."""
    return {
        "spot": 100.0,
        "volatility": 0.2,
        "rate": 0.05,
        "dividend": 0.02,
        "maturity": 1.0,
        "n_steps": 100,
    }


@pytest.fixture
def crr_builder():
    """CRR binomial lattice builder."""
    return BinomialLatticeBuilder(tree_type=BinomialType.CRR)


@pytest.fixture
def trinomial_builder():
    """Standard trinomial lattice builder."""
    return TrinomialLatticeBuilder(tree_type=TrinomialType.STANDARD)


# =============================================================================
# Protocol Tests
# =============================================================================


class TestProtocols:
    """Tests for protocol definitions."""

    def test_tree_result_creation(self):
        """Test TreeResult dataclass."""
        result = TreeResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-0.05,
            n_steps=100,
            tree_type="crr",
        )
        assert result.price == 10.5
        assert result.delta == 0.55
        assert result.gamma == 0.02
        assert result.theta == -0.05
        assert result.n_steps == 100

    def test_tree_result_early_exercise_premium(self):
        """Test early exercise premium calculation."""
        result = TreeResult(price=12.0, european_price=10.0)
        assert result.early_exercise_premium == 2.0

        result_no_euro = TreeResult(price=12.0)
        assert result_no_euro.early_exercise_premium is None

    def test_lattice_data_creation(self):
        """Test LatticeData dataclass."""
        # Create a proper 2D array (padded with zeros for triangular structure)
        spot_tree = np.array([[100, 0], [110, 90]])
        lattice = LatticeData(
            spot_tree=spot_tree,
            up_prob=0.5,
            dt=0.01,
            u=1.1,
            d=0.9,
            discount=0.99,
        )
        assert lattice.up_prob == 0.5
        assert lattice.u == 1.1
        assert lattice.d == 0.9
        assert not lattice.is_trinomial

    def test_lattice_data_trinomial(self):
        """Test trinomial LatticeData."""
        spot_tree = np.zeros((3, 5))
        lattice = LatticeData(
            spot_tree=spot_tree,
            up_prob=0.25,
            mid_prob=0.5,
            down_prob=0.25,
            dt=0.01,
            u=1.2,
            m=1.0,
            d=0.8,
            discount=0.99,
        )
        assert lattice.is_trinomial
        assert lattice.mid_prob == 0.5

    def test_binomial_type_enum(self):
        """Test BinomialType enum values."""
        assert BinomialType.CRR.value == "crr"
        assert BinomialType.JR.value == "jr"
        assert BinomialType.LR.value == "lr"
        assert BinomialType.TIAN.value == "tian"

    def test_trinomial_type_enum(self):
        """Test TrinomialType enum values."""
        assert TrinomialType.STANDARD.value == "standard"
        assert TrinomialType.BOYLE.value == "boyle"
        assert TrinomialType.KR.value == "kr"


# =============================================================================
# Binomial Lattice Tests
# =============================================================================


class TestBinomialLattice:
    """Tests for binomial lattice construction."""

    def test_crr_params(self, market_params):
        """Test CRR parameter calculation."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(**market_params)

        # CRR property: u * d = 1
        assert_allclose(lattice.u * lattice.d, 1.0, rtol=1e-10)

        # Probability should be between 0 and 1
        assert 0 < lattice.up_prob < 1

    def test_crr_martingale(self, market_params):
        """Test CRR satisfies martingale condition."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(**market_params)

        # E[S(t+dt)/S(t)] = exp((r-q)*dt)
        p = lattice.up_prob
        expected_growth = p * lattice.u + (1 - p) * lattice.d
        actual_growth = np.exp((market_params["rate"] - market_params["dividend"]) * lattice.dt)
        assert_allclose(expected_growth, actual_growth, rtol=1e-10)

    def test_jr_equal_probabilities(self, market_params):
        """Test JR has equal probabilities."""
        builder = get_lattice_builder("jr")
        lattice = builder.build(**market_params)

        assert lattice.up_prob == 0.5

    def test_jr_martingale(self, market_params):
        """Test JR satisfies martingale condition."""
        builder = get_lattice_builder("jr")
        lattice = builder.build(**market_params)

        p = lattice.up_prob
        expected_growth = p * lattice.u + (1 - p) * lattice.d
        actual_growth = np.exp((market_params["rate"] - market_params["dividend"]) * lattice.dt)
        assert_allclose(expected_growth, actual_growth, rtol=1e-6)

    def test_tian_martingale(self, market_params):
        """Test Tian satisfies martingale condition."""
        builder = get_lattice_builder("tian")
        lattice = builder.build(**market_params)

        p = lattice.up_prob
        expected_growth = p * lattice.u + (1 - p) * lattice.d
        actual_growth = np.exp((market_params["rate"] - market_params["dividend"]) * lattice.dt)
        assert_allclose(expected_growth, actual_growth, rtol=1e-6)

    def test_lr_convergence_params(self, market_params):
        """Test LR parameters are reasonable."""
        builder = get_lattice_builder("lr")
        lattice = builder.build(**market_params)

        # LR should have valid parameters
        assert lattice.u > 1.0
        assert lattice.d < 1.0
        assert 0 < lattice.up_prob < 1

    def test_spot_tree_shape(self, market_params):
        """Test spot tree has correct shape."""
        n_steps = 50
        params = {**market_params, "n_steps": n_steps}
        builder = get_lattice_builder("crr")
        lattice = builder.build(**params)

        # Shape should be (n_steps+1, n_steps+1)
        assert lattice.spot_tree.shape == (n_steps + 1, n_steps + 1)

    def test_spot_tree_values(self, market_params):
        """Test spot tree values are correct."""
        params = {**market_params, "n_steps": 3}
        builder = get_lattice_builder("crr")
        lattice = builder.build(**params)

        spot = params["spot"]
        u, d = lattice.u, lattice.d

        # Check specific nodes
        assert_allclose(lattice.spot_tree[0, 0], spot)  # Initial
        assert_allclose(lattice.spot_tree[1, 1], spot * u)  # One up
        assert_allclose(lattice.spot_tree[1, 0], spot * d)  # One down
        assert_allclose(lattice.spot_tree[3, 3], spot * u**3)  # Three ups
        assert_allclose(lattice.spot_tree[3, 0], spot * d**3)  # Three downs

    def test_all_binomial_types(self, market_params):
        """Test all binomial tree types build successfully."""
        for tree_type in BinomialType:
            builder = BinomialLatticeBuilder(tree_type=tree_type)
            lattice = builder.build(**market_params)
            assert lattice.u > 1.0
            assert lattice.d < 1.0
            assert 0 < lattice.up_prob < 1


# =============================================================================
# Trinomial Lattice Tests
# =============================================================================


class TestTrinomialLattice:
    """Tests for trinomial lattice construction."""

    def test_standard_params(self, market_params):
        """Test standard trinomial parameters."""
        builder = get_lattice_builder("trinomial-standard")
        lattice = builder.build(**market_params)

        # Should have three probabilities
        assert lattice.is_trinomial
        assert lattice.up_prob is not None
        assert lattice.mid_prob is not None
        assert lattice.down_prob is not None

        # Probabilities sum to 1
        total = lattice.up_prob + lattice.mid_prob + lattice.down_prob
        assert_allclose(total, 1.0, rtol=1e-10)

    def test_trinomial_martingale(self, market_params):
        """Test trinomial satisfies martingale condition."""
        builder = get_lattice_builder("trinomial")
        lattice = builder.build(**market_params)

        pu, pm, pd = lattice.up_prob, lattice.mid_prob, lattice.down_prob
        u, m, d = lattice.u, lattice.m, lattice.d

        expected_growth = pu * u + pm * m + pd * d
        actual_growth = np.exp((market_params["rate"] - market_params["dividend"]) * lattice.dt)
        assert_allclose(expected_growth, actual_growth, rtol=1e-4)

    def test_trinomial_probabilities_valid(self, market_params):
        """Test all trinomial probabilities are valid."""
        for tree_type in TrinomialType:
            builder = TrinomialLatticeBuilder(tree_type=tree_type)
            lattice = builder.build(**market_params)

            assert lattice.up_prob >= 0
            assert lattice.mid_prob >= 0
            assert lattice.down_prob >= 0
            assert lattice.up_prob <= 1
            assert lattice.mid_prob <= 1
            assert lattice.down_prob <= 1

    def test_kr_stretch_parameter(self, market_params):
        """Test KR with custom stretch parameter."""
        # Use fewer steps to see larger u factor
        params = {**market_params, "n_steps": 10}

        builder_default = TrinomialLatticeBuilder(tree_type=TrinomialType.KR)
        lattice_default = builder_default.build(**params)

        builder_large = TrinomialLatticeBuilder(
            tree_type=TrinomialType.KR,
            stretch=2.5,
        )
        lattice_large = builder_large.build(**params)

        assert lattice_large.is_trinomial
        # With larger stretch, u should be larger
        assert lattice_large.u > lattice_default.u

    def test_all_trinomial_types(self, market_params):
        """Test all trinomial tree types build successfully."""
        for tree_type in TrinomialType:
            builder = TrinomialLatticeBuilder(tree_type=tree_type)
            lattice = builder.build(**market_params)
            assert lattice.is_trinomial
            assert lattice.u > 1.0
            assert lattice.d < 1.0


# =============================================================================
# Factory Tests
# =============================================================================


class TestFactory:
    """Tests for factory functions."""

    def test_get_available_builders(self):
        """Test available builders list."""
        builders = get_available_lattice_builders()
        assert "crr" in builders
        assert "jr" in builders
        assert "tian" in builders
        assert "trinomial-standard" in builders

    def test_get_lattice_builder_binomial(self):
        """Test factory returns correct binomial builder."""
        builder = get_lattice_builder("crr")
        assert isinstance(builder, BinomialLatticeBuilder)
        assert builder.tree_type == BinomialType.CRR

        builder = get_lattice_builder("tian")
        assert builder.tree_type == BinomialType.TIAN

    def test_get_lattice_builder_trinomial(self):
        """Test factory returns correct trinomial builder."""
        builder = get_lattice_builder("trinomial-standard")
        assert isinstance(builder, TrinomialLatticeBuilder)
        assert builder.tree_type == TrinomialType.STANDARD

    def test_get_lattice_builder_alias(self):
        """Test factory handles aliases."""
        builder = get_lattice_builder("binomial")
        assert isinstance(builder, BinomialLatticeBuilder)
        assert builder.tree_type == BinomialType.CRR

        builder = get_lattice_builder("trinomial")
        assert isinstance(builder, TrinomialLatticeBuilder)

    def test_get_lattice_builder_invalid(self):
        """Test factory raises for invalid name."""
        with pytest.raises(ValueError, match="Unknown lattice builder"):
            get_lattice_builder("invalid_builder")

    def test_create_lattice_convenience(self, market_params):
        """Test create_lattice convenience function."""
        lattice = create_lattice(**market_params, builder="crr")
        assert lattice.n_steps == market_params["n_steps"]
        assert lattice.u > 1.0


# =============================================================================
# Payoff Helper Tests
# =============================================================================


class TestPayoffHelpers:
    """Tests for payoff helper functions."""

    def test_call_payoff(self):
        """Test call payoff function."""
        payoff = call_payoff(strike=100)
        spots = np.array([80, 90, 100, 110, 120])
        expected = np.array([0, 0, 0, 10, 20])
        assert_allclose(payoff(spots), expected)

    def test_put_payoff(self):
        """Test put payoff function."""
        payoff = put_payoff(strike=100)
        spots = np.array([80, 90, 100, 110, 120])
        expected = np.array([20, 10, 0, 0, 0])
        assert_allclose(payoff(spots), expected)

    def test_straddle_payoff(self):
        """Test straddle payoff function."""
        payoff = straddle_payoff(strike=100)
        spots = np.array([80, 90, 100, 110, 120])
        expected = np.array([20, 10, 0, 10, 20])
        assert_allclose(payoff(spots), expected)

    def test_american_exercise(self):
        """Test American exercise function."""
        payoff = call_payoff(strike=100)
        exercise = american_exercise(payoff)

        spots = np.array([90, 100, 110, 120])
        values = np.array([5, 8, 12, 18])  # Continuation values

        result = exercise(spots, values, t=0.5)

        # Exercise when intrinsic > continuation
        # intrinsic = [0, 0, 10, 20]
        # Exercise at spot=120 where 20 > 18
        expected = np.array([False, False, False, True])
        assert_allclose(result, expected)

    def test_bermudan_exercise(self):
        """Test Bermudan exercise function."""
        payoff = put_payoff(strike=100)
        exercise_times = [0.25, 0.5, 0.75]
        exercise = bermudan_exercise(payoff, exercise_times)

        spots = np.array([80, 90, 100, 110])
        values = np.array([15, 8, 2, 0])  # Continuation values

        # At exercise time
        result = exercise(spots, values, t=0.5)
        # intrinsic = [20, 10, 0, 0]
        # Exercise where intrinsic > continuation
        expected = np.array([True, True, False, False])
        assert_allclose(result, expected)

        # Not at exercise time
        result_no_ex = exercise(spots, values, t=0.3)
        expected_no_ex = np.array([False, False, False, False])
        assert_allclose(result_no_ex, expected_no_ex)


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_zero_volatility(self):
        """Test with zero volatility raises error due to invalid probabilities."""
        builder = get_lattice_builder("crr")
        # Zero volatility causes u = d = 1, which leads to division by zero
        # in probability calculation. The lattice builder should reject this.
        with pytest.raises(ValueError, match="Invalid risk-neutral probability"):
            builder.build(
                spot=100, volatility=1e-10, rate=0.05,
                dividend=0.0, maturity=1.0, n_steps=10,
            )

    def test_very_low_volatility(self):
        """Test with very low but valid volatility."""
        builder = get_lattice_builder("crr")
        # Use low volatility with more time steps to ensure valid probabilities
        # With low vol, we need smaller dt to keep probability in (0, 1)
        lattice = builder.build(
            spot=100, volatility=0.05, rate=0.05,
            dividend=0.0, maturity=1.0, n_steps=100,
        )
        # u and d should be close to 1 but not equal
        assert 1.0 < lattice.u < 1.02
        assert 0.98 < lattice.d < 1.0
        # Probability should be valid
        assert 0 < lattice.up_prob < 1

    def test_high_volatility(self):
        """Test with high volatility."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(
            spot=100, volatility=1.0, rate=0.05,
            dividend=0.0, maturity=1.0, n_steps=100,
        )
        assert lattice.u > 1.0
        assert lattice.d < 1.0
        assert 0 < lattice.up_prob < 1

    def test_negative_rate(self):
        """Test with negative interest rate."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(
            spot=100, volatility=0.2, rate=-0.01,
            dividend=0.0, maturity=1.0, n_steps=50,
        )
        assert lattice.discount > 1.0  # Negative rate means discount > 1

    def test_dividend_greater_than_rate(self):
        """Test with dividend yield greater than rate."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(
            spot=100, volatility=0.2, rate=0.02,
            dividend=0.05, maturity=1.0, n_steps=50,
        )
        # Should still produce valid probabilities
        assert 0 < lattice.up_prob < 1

    def test_single_step(self):
        """Test with single time step."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(
            spot=100, volatility=0.2, rate=0.05,
            dividend=0.0, maturity=1.0, n_steps=1,
        )
        assert lattice.spot_tree.shape == (2, 2)
        assert lattice.n_steps == 1

    def test_many_steps(self):
        """Test with many time steps."""
        builder = get_lattice_builder("crr")
        lattice = builder.build(
            spot=100, volatility=0.2, rate=0.05,
            dividend=0.0, maturity=1.0, n_steps=1000,
        )
        assert lattice.spot_tree.shape == (1001, 1001)
        assert lattice.n_steps == 1000


# =============================================================================
# Backward Induction Tests
# =============================================================================

from quantpricer.numerics.trees import (
    backward_induction,
    price_european_binomial,
    price_american_binomial,
    price_bermudan_binomial,
)


class TestBackwardInduction:
    """Tests for backward induction algorithm."""

    def test_european_call_convergence(self, market_params):
        """Test European call converges to Black-Scholes."""
        from scipy.stats import norm

        # Black-Scholes formula
        S = market_params["spot"]
        K = 100.0
        T = market_params["maturity"]
        r = market_params["rate"]
        q = market_params["dividend"]
        sigma = market_params["volatility"]

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        bs_call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

        # Tree price with many steps
        lattice = create_lattice(**{**market_params, "n_steps": 500})
        payoff = call_payoff(strike=K)
        result = backward_induction(lattice, payoff, is_american=False)

        # Should be within 0.5% of BS
        assert abs(result.price - bs_call) / bs_call < 0.005

    def test_european_put_convergence(self, market_params):
        """Test European put converges to Black-Scholes."""
        from scipy.stats import norm

        S = market_params["spot"]
        K = 100.0
        T = market_params["maturity"]
        r = market_params["rate"]
        q = market_params["dividend"]
        sigma = market_params["volatility"]

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        bs_put = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

        lattice = create_lattice(**{**market_params, "n_steps": 500})
        payoff = put_payoff(strike=K)
        result = backward_induction(lattice, payoff, is_american=False)

        assert abs(result.price - bs_put) / bs_put < 0.005

    def test_american_put_greater_than_european(self, market_params):
        """Test American put is worth at least as much as European."""
        lattice = create_lattice(**{**market_params, "n_steps": 200})
        payoff = put_payoff(strike=100)

        euro_result = backward_induction(lattice, payoff, is_american=False)
        amer_result = backward_induction(lattice, payoff, is_american=True)

        assert amer_result.price >= euro_result.price - 1e-10
        assert amer_result.european_price is not None
        assert_allclose(amer_result.european_price, euro_result.price, rtol=1e-10)

    def test_american_call_no_dividend_equals_european(self, market_params):
        """American call on non-dividend stock equals European call."""
        params = {**market_params, "dividend": 0.0, "n_steps": 200}
        lattice = create_lattice(**params)
        payoff = call_payoff(strike=100)

        euro = backward_induction(lattice, payoff, is_american=False)
        amer = backward_induction(lattice, payoff, is_american=True)

        # Should be very close (American call = European when no dividends)
        assert_allclose(amer.price, euro.price, rtol=1e-6)

    def test_early_exercise_premium_positive_for_put(self, market_params):
        """Test early exercise premium is positive for American put."""
        # Use deeper in-the-money put for higher early exercise premium
        params = {**market_params, "n_steps": 200}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=120)  # ITM put

        result = backward_induction(lattice, payoff, is_american=True)

        assert result.early_exercise_premium is not None
        assert result.early_exercise_premium > 0

    def test_put_call_parity_european(self, market_params):
        """Test put-call parity for European options."""
        S = market_params["spot"]
        K = 100.0
        T = market_params["maturity"]
        r = market_params["rate"]
        q = market_params["dividend"]

        lattice = create_lattice(**{**market_params, "n_steps": 300})

        call = backward_induction(lattice, call_payoff(K), is_american=False)
        put = backward_induction(lattice, put_payoff(K), is_american=False)

        # C - P = S*e^(-qT) - K*e^(-rT)
        parity_lhs = call.price - put.price
        parity_rhs = S * np.exp(-q * T) - K * np.exp(-r * T)

        assert_allclose(parity_lhs, parity_rhs, rtol=0.01)

    def test_greeks_computed(self, market_params):
        """Test Greeks are computed when requested."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = call_payoff(strike=100)

        result = backward_induction(lattice, payoff, compute_greeks=True)

        assert result.delta is not None
        assert result.gamma is not None
        assert result.theta is not None

    def test_delta_between_zero_and_one_for_call(self, market_params):
        """Test call delta is between 0 and 1."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = call_payoff(strike=100)

        result = backward_induction(lattice, payoff, is_american=False)

        assert 0 < result.delta < 1

    def test_delta_between_minus_one_and_zero_for_put(self, market_params):
        """Test put delta is between -1 and 0."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = put_payoff(strike=100)

        result = backward_induction(lattice, payoff, is_american=False)

        assert -1 < result.delta < 0

    def test_gamma_positive(self, market_params):
        """Test gamma is positive for vanilla options."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})

        call_result = backward_induction(lattice, call_payoff(100), is_american=False)
        put_result = backward_induction(lattice, put_payoff(100), is_american=False)

        assert call_result.gamma > 0
        assert put_result.gamma > 0

    def test_theta_negative_for_long_options(self, market_params):
        """Test theta is typically negative for long options."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = call_payoff(strike=100)

        result = backward_induction(lattice, payoff, is_american=False)

        # Theta should be negative (time decay)
        assert result.theta < 0


class TestBackwardInductionTrinomial:
    """Tests for trinomial backward induction."""

    def test_trinomial_european_call(self, market_params):
        """Test trinomial tree European call."""
        from scipy.stats import norm

        S = market_params["spot"]
        K = 100.0
        T = market_params["maturity"]
        r = market_params["rate"]
        q = market_params["dividend"]
        sigma = market_params["volatility"]

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        bs_call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

        lattice = create_lattice(**{**market_params, "n_steps": 200}, builder="trinomial")
        payoff = call_payoff(strike=K)
        result = backward_induction(lattice, payoff, is_american=False)

        # Trinomial should also converge
        assert abs(result.price - bs_call) / bs_call < 0.01

    def test_trinomial_american_put(self, market_params):
        """Test trinomial tree American put."""
        params = {**market_params, "n_steps": 100}

        # Compare binomial and trinomial
        bin_lattice = create_lattice(**params, builder="crr")
        tri_lattice = create_lattice(**params, builder="trinomial")
        payoff = put_payoff(strike=100)

        bin_result = backward_induction(bin_lattice, payoff, is_american=True)
        tri_result = backward_induction(tri_lattice, payoff, is_american=True)

        # Should give similar prices
        assert_allclose(bin_result.price, tri_result.price, rtol=0.02)


class TestBermudanOptions:
    """Tests for Bermudan option pricing."""

    def test_bermudan_between_european_and_american(self, market_params):
        """Test Bermudan price is between European and American."""
        params = {**market_params, "n_steps": 200}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=100)

        # Exercise quarterly
        exercise_times = [0.25, 0.5, 0.75, 1.0]

        euro = backward_induction(lattice, payoff, is_american=False)
        bermudan = backward_induction(
            lattice, payoff, exercise_times=exercise_times
        )
        american = backward_induction(lattice, payoff, is_american=True)

        assert euro.price <= bermudan.price <= american.price

    def test_bermudan_with_many_dates_approaches_american(self, market_params):
        """Bermudan with many exercise dates approaches American."""
        params = {**market_params, "n_steps": 100}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=100)

        # Monthly exercise
        exercise_times = [i / 12 for i in range(1, 13)]

        bermudan = backward_induction(
            lattice, payoff, exercise_times=exercise_times
        )
        american = backward_induction(lattice, payoff, is_american=True)

        # Should be within 2%
        assert_allclose(bermudan.price, american.price, rtol=0.02)

    def test_store_values(self, market_params):
        """Test backward induction with store_values=True."""
        lattice = create_lattice(**{**market_params, "n_steps": 50})
        payoff = put_payoff(strike=100)

        result = backward_induction(
            lattice, payoff, is_american=True, store_values=True
        )

        assert result.price > 0
        # Value tree should be stored in convergence_info
        assert result.convergence_info is not None


class TestConvenienceFunctions:
    """Tests for convenience pricing functions."""

    def test_price_european_binomial(self, market_params):
        """Test price_european_binomial function."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = call_payoff(strike=100)

        result = price_european_binomial(lattice, payoff)

        assert result.price > 0
        assert result.delta is not None

    def test_price_american_binomial(self, market_params):
        """Test price_american_binomial function."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = put_payoff(strike=100)

        result = price_american_binomial(lattice, payoff)

        assert result.price > 0
        assert result.european_price is not None
        assert result.price >= result.european_price

    def test_price_bermudan_binomial(self, market_params):
        """Test price_bermudan_binomial function."""
        lattice = create_lattice(**{**market_params, "n_steps": 100})
        payoff = put_payoff(strike=100)
        exercise_times = [0.5, 1.0]

        result = price_bermudan_binomial(lattice, payoff, exercise_times)

        assert result.price > 0


# =============================================================================
# Tree Solver Tests
# =============================================================================

from quantpricer.numerics.trees import (
    BinomialTreeSolver,
    TrinomialTreeSolver,
    get_tree_solver,
    get_available_tree_solvers,
)


class TestBinomialTreeSolver:
    """Tests for BinomialTreeSolver."""

    def test_solver_implements_protocol(self):
        """Test solver implements TreeSolver protocol."""
        solver = BinomialTreeSolver()
        assert isinstance(solver, TreeSolver)

    def test_solver_name(self):
        """Test solver name property."""
        solver = BinomialTreeSolver(BinomialType.CRR)
        assert solver.name == "Binomial-CRR"

        solver = BinomialTreeSolver(BinomialType.TIAN)
        assert solver.name == "Binomial-TIAN"

    def test_price_european_call(self, market_params):
        """Test European call pricing."""
        solver = BinomialTreeSolver()
        result = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            is_american=False,
            n_steps=200,
        )
        assert result.price > 0
        assert result.delta is not None
        assert result.tree_type == "Binomial-CRR"

    def test_price_american_put(self, market_params):
        """Test American put pricing."""
        solver = BinomialTreeSolver()
        result = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,
            is_american=True,
            n_steps=200,
        )
        assert result.price > 0
        assert result.european_price is not None
        assert result.price >= result.european_price

    def test_price_with_payoff(self, market_params):
        """Test pricing with custom payoff."""
        solver = BinomialTreeSolver()

        # Digital call payoff
        def digital_call(spots):
            return np.where(spots > 100, 1.0, 0.0)

        result = solver.price_with_payoff(
            spot=market_params["spot"],
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            payoff=digital_call,
            n_steps=100,
        )
        assert result.price > 0

    def test_price_with_payoff_and_exercise(self, market_params):
        """Test pricing with custom payoff and exercise function."""
        solver = BinomialTreeSolver()

        # Custom call payoff
        strike = 100.0
        def custom_call(spots):
            return np.maximum(spots - strike, 0)

        # Custom early exercise: exercise if ITM by more than 5%
        def early_exercise(spots, values, t):
            intrinsic = np.maximum(spots - strike, 0)
            return intrinsic > values

        result = solver.price_with_payoff(
            spot=market_params["spot"],
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            payoff=custom_call,
            exercise=early_exercise,
            n_steps=100,
        )
        assert result.price > 0

    def test_all_tree_types(self, market_params):
        """Test all binomial tree types work."""
        for tree_type in BinomialType:
            solver = BinomialTreeSolver(tree_type=tree_type)
            result = solver.price(
                spot=market_params["spot"],
                strike=100,
                maturity=market_params["maturity"],
                volatility=market_params["volatility"],
                rate=market_params["rate"],
                dividend=market_params["dividend"],
                n_steps=100,
            )
            assert result.price > 0


class TestTrinomialTreeSolver:
    """Tests for TrinomialTreeSolver."""

    def test_solver_implements_protocol(self):
        """Test solver implements TreeSolver protocol."""
        solver = TrinomialTreeSolver()
        assert isinstance(solver, TreeSolver)

    def test_solver_name(self):
        """Test solver name property."""
        solver = TrinomialTreeSolver(TrinomialType.STANDARD)
        assert solver.name == "Trinomial-STANDARD"

        solver = TrinomialTreeSolver(TrinomialType.KR)
        assert solver.name == "Trinomial-KR"

    def test_price_european_call(self, market_params):
        """Test European call pricing."""
        solver = TrinomialTreeSolver()
        result = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            is_american=False,
            n_steps=100,
        )
        assert result.price > 0
        assert result.tree_type == "Trinomial-STANDARD"

    def test_price_american_put(self, market_params):
        """Test American put pricing."""
        solver = TrinomialTreeSolver(TrinomialType.KR)
        result = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,
            is_american=True,
            n_steps=100,
        )
        assert result.price > 0
        assert result.european_price is not None

    def test_custom_stretch(self, market_params):
        """Test custom stretch parameter."""
        solver = TrinomialTreeSolver(TrinomialType.KR, stretch=2.5)
        result = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            n_steps=50,
        )
        assert result.price > 0


class TestTreeSolverFactory:
    """Tests for get_tree_solver factory."""

    def test_get_default_solver(self):
        """Test default solver is CRR."""
        solver = get_tree_solver()
        assert isinstance(solver, BinomialTreeSolver)
        assert solver.tree_type == BinomialType.CRR

    def test_get_binomial_solvers(self):
        """Test getting all binomial solvers."""
        for tree_type in BinomialType:
            solver = get_tree_solver(tree_type.value)
            assert isinstance(solver, BinomialTreeSolver)
            assert solver.tree_type == tree_type

    def test_get_trinomial_solvers(self):
        """Test getting all trinomial solvers."""
        for tree_type in TrinomialType:
            solver = get_tree_solver(f"trinomial-{tree_type.value}")
            assert isinstance(solver, TrinomialTreeSolver)
            assert solver.tree_type == tree_type

    def test_aliases(self):
        """Test solver aliases."""
        # Binomial alias
        solver = get_tree_solver("binomial")
        assert isinstance(solver, BinomialTreeSolver)
        assert solver.tree_type == BinomialType.CRR

        # Trinomial alias
        solver = get_tree_solver("trinomial")
        assert isinstance(solver, TrinomialTreeSolver)

        # Short alias
        solver = get_tree_solver("kr")
        assert isinstance(solver, TrinomialTreeSolver)
        assert solver.tree_type == TrinomialType.KR

    def test_trinomial_with_stretch(self):
        """Test trinomial solver with stretch parameter."""
        solver = get_tree_solver("trinomial-kr", stretch=2.0)
        assert isinstance(solver, TrinomialTreeSolver)
        assert solver.stretch == 2.0

    def test_invalid_solver_raises(self):
        """Test invalid solver name raises error."""
        with pytest.raises(ValueError, match="Unknown tree solver"):
            get_tree_solver("invalid")

    def test_available_solvers(self):
        """Test list of available solvers."""
        solvers = get_available_tree_solvers()
        assert "crr" in solvers
        assert "trinomial-standard" in solvers
        assert "trinomial-kr" in solvers


class TestBarrierOptions:
    """Tests for barrier option pricing."""

    def test_down_and_out_call(self, market_params):
        """Test down-and-out call pricing."""
        solver = get_tree_solver("crr")
        barrier = 80.0

        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=100,
        )

        # Barrier option should be less than vanilla
        vanilla = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            n_steps=100,
        )
        assert result.price < vanilla.price

    def test_up_and_out_put(self, market_params):
        """Test up-and-out put pricing."""
        solver = get_tree_solver("crr")
        barrier = 120.0

        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,
            barrier_type=BarrierType.UP_AND_OUT,
            n_steps=100,
        )

        assert result.price >= 0

    def test_knockin_knockou_parity(self, market_params):
        """Test knock-in + knock-out = vanilla."""
        solver = get_tree_solver("crr")
        barrier = 80.0

        vanilla = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            n_steps=200,
        )

        knockin = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_IN,
            n_steps=200,
        )

        knockout = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=200,
        )

        # Knock-in + Knock-out = Vanilla
        assert_allclose(knockin.price + knockout.price, vanilla.price, rtol=0.01)

    def test_up_and_in_parity(self, market_params):
        """Test knock-in + knock-out = vanilla for up barrier."""
        solver = get_tree_solver("crr")
        barrier = 120.0

        vanilla = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            n_steps=200,
        )

        knockin = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.UP_AND_IN,
            n_steps=200,
        )

        knockout = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=barrier,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.UP_AND_OUT,
            n_steps=200,
        )

        # Knock-in + Knock-out = Vanilla
        assert_allclose(knockin.price + knockout.price, vanilla.price, rtol=0.02)


# =============================================================================
# Convergence Acceleration Tests
# =============================================================================

from quantpricer.numerics.trees import (
    richardson_extrapolate,
    control_variate_price,
    adaptive_tree_price,
    estimate_convergence_order,
)


class TestRichardsonExtrapolation:
    """Tests for Richardson extrapolation."""

    def test_richardson_improves_accuracy(self, market_params):
        """Test Richardson extrapolation improves accuracy."""
        from scipy.stats import norm

        # Black-Scholes reference
        S = market_params["spot"]
        K = 100.0
        T = market_params["maturity"]
        r = market_params["rate"]
        q = market_params["dividend"]
        sigma = market_params["volatility"]

        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        bs_call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

        solver = get_tree_solver("crr")

        # Plain tree price
        plain = solver.price(
            spot=S, strike=K, maturity=T, volatility=sigma, rate=r,
            dividend=q, is_call=True, n_steps=100,
        )

        # Richardson extrapolated
        extrap = richardson_extrapolate(
            solver, spot=S, strike=K, maturity=T, volatility=sigma, rate=r,
            dividend=q, is_call=True, base_steps=100,
        )

        # Extrapolated should be closer to BS
        plain_error = abs(plain.price - bs_call)
        extrap_error = abs(extrap.price - bs_call)

        assert extrap_error < plain_error

    def test_richardson_order_2(self, market_params):
        """Test second-order Richardson extrapolation."""
        solver = get_tree_solver("crr")

        result = richardson_extrapolate(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            base_steps=50,
            extrapolation_order=2,
        )

        assert result.price > 0
        assert result.convergence_info["extrapolation_order"] == 2
        assert "quad_price" in result.convergence_info

    def test_richardson_convergence_info(self, market_params):
        """Test convergence info is populated."""
        solver = get_tree_solver("crr")

        result = richardson_extrapolate(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            base_steps=100,
        )

        assert "base_price" in result.convergence_info
        assert "double_price" in result.convergence_info
        assert "error_estimate" in result.convergence_info


class TestControlVariate:
    """Tests for control variate pricing."""

    def test_control_variate_reduces_bias(self, market_params):
        """Test control variate reduces pricing bias."""
        solver = get_tree_solver("crr")

        result = control_variate_price(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,  # Put for American value
            n_steps=100,
        )

        assert result.price > 0
        assert result.european_price is not None
        assert "adjustment" in result.convergence_info

    def test_control_variate_american_greater_than_european(self, market_params):
        """Test American put is greater than European after CV adjustment."""
        solver = get_tree_solver("crr")

        result = control_variate_price(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,
            n_steps=200,
        )

        # American should be >= European
        assert result.price >= result.european_price - 1e-10


class TestAdaptivePricing:
    """Tests for adaptive tree pricing."""

    def test_adaptive_achieves_target(self, market_params):
        """Test adaptive pricing achieves target accuracy."""
        solver = get_tree_solver("crr")

        result = adaptive_tree_price(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            target_accuracy=0.01,
            min_steps=50,
        )

        assert result.price > 0
        assert "iterations" in result.convergence_info

    def test_adaptive_increases_steps(self, market_params):
        """Test adaptive pricing increases steps for tighter accuracy."""
        solver = get_tree_solver("crr")

        loose = adaptive_tree_price(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            target_accuracy=0.1,
            min_steps=50,
        )

        tight = adaptive_tree_price(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            target_accuracy=0.001,
            min_steps=50,
        )

        # Tighter accuracy should use more steps
        assert tight.n_steps >= loose.n_steps


class TestConvergenceEstimation:
    """Tests for convergence order estimation."""

    def test_estimate_convergence_order(self, market_params):
        """Test convergence order estimation."""
        solver = get_tree_solver("crr")

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            step_sequence=[50, 100, 200, 400],
        )

        # CRR should have approximately O(1/n) convergence
        assert 0.5 < order < 2.0
        assert len(prices) == 4
        assert len(errors) == 4

    def test_errors_decrease_with_steps(self, market_params):
        """Test errors decrease as steps increase."""
        solver = get_tree_solver("crr")

        _, prices, errors = estimate_convergence_order(
            solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
        )

        # Errors should generally decrease (not strictly due to oscillation)
        assert errors[-1] < errors[0]


# =============================================================================
# Rate Tree Tests
# =============================================================================

from quantpricer.numerics.trees import (
    HullWhiteTreeSolver,
    BDTTreeSolver,
    BKTreeSolver,
    get_rate_tree_solver,
    get_available_rate_tree_solvers,
    RateTreeResult,
)


class MockDiscountCurve:
    """Simple mock discount curve for testing."""

    def __init__(self, rate: float = 0.03):
        self.rate = rate

    def discount_factor(self, t: float) -> float:
        return np.exp(-self.rate * t)

    def discount_factor_t(self, t: float) -> float:
        return np.exp(-self.rate * t)


class TestHullWhiteTreeSolver:
    """Tests for Hull-White tree solver."""

    @pytest.fixture
    def discount_curve(self):
        return MockDiscountCurve(rate=0.03)

    def test_implements_protocol(self):
        """Test solver implements RateTreeSolver protocol."""
        solver = HullWhiteTreeSolver()
        assert isinstance(solver, RateTreeSolver)

    def test_name(self):
        """Test solver name."""
        solver = HullWhiteTreeSolver()
        assert solver.name == "Hull-White"

    def test_calibration_required(self):
        """Test calibration is required before pricing."""
        solver = HullWhiteTreeSolver()
        with pytest.raises(RuntimeError, match="must be calibrated"):
            solver.price_bond(maturity=5.0, coupon=0.05)

    def test_calibrate(self, discount_curve):
        """Test calibration."""
        solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        solver.calibrate(discount_curve, horizon=10.0)

        assert solver.is_calibrated

    def test_price_bond(self, discount_curve):
        """Test straight bond pricing."""
        solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        solver.calibrate(discount_curve, horizon=10.0)

        result = solver.price_bond(maturity=5.0, coupon=0.05)

        assert isinstance(result, RateTreeResult)
        assert result.price > 0
        # 5% coupon with 3% rates should trade above par
        assert result.price > 100

    def test_price_callable_bond(self, discount_curve):
        """Test callable bond pricing."""
        solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        solver.calibrate(discount_curve, horizon=10.0)

        # Callable at par after 2 years
        call_schedule = [(2.0, 100.0), (3.0, 100.0), (4.0, 100.0)]

        callable_result = solver.price_callable_bond(
            maturity=5.0, coupon=0.05, call_schedule=call_schedule
        )

        straight_result = solver.price_bond(maturity=5.0, coupon=0.05)

        # Callable should be worth less than straight (issuer has option)
        assert callable_result.price < straight_result.price

    def test_price_putable_bond(self, discount_curve):
        """Test putable bond pricing."""
        solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        solver.calibrate(discount_curve, horizon=10.0)

        put_schedule = [(2.0, 100.0), (3.0, 100.0)]

        putable_result = solver.price_putable_bond(
            maturity=5.0, coupon=0.05, put_schedule=put_schedule
        )

        straight_result = solver.price_bond(maturity=5.0, coupon=0.05)

        # Putable should be worth more than straight (holder has option)
        assert putable_result.price >= straight_result.price

    def test_price_bermudan_swaption(self, discount_curve):
        """Test Bermudan swaption pricing."""
        solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        solver.calibrate(discount_curve, horizon=15.0)

        result = solver.price_bermudan_swaption(
            swap_maturity=10.0,
            option_expiries=[1.0, 2.0, 3.0, 4.0, 5.0],
            fixed_rate=0.035,
            notional=1_000_000.0,
            is_payer=True,
        )

        assert result.price >= 0


class TestBDTTreeSolver:
    """Tests for BDT tree solver."""

    @pytest.fixture
    def discount_curve(self):
        return MockDiscountCurve(rate=0.03)

    def test_implements_protocol(self):
        """Test solver implements RateTreeSolver protocol."""
        solver = BDTTreeSolver()
        assert isinstance(solver, RateTreeSolver)

    def test_name(self):
        """Test solver name."""
        solver = BDTTreeSolver()
        assert solver.name == "Black-Derman-Toy"

    def test_calibrate_and_price(self, discount_curve):
        """Test BDT calibration and pricing."""
        solver = BDTTreeSolver()
        solver.calibrate(discount_curve, horizon=10.0)

        result = solver.price_bond(maturity=5.0, coupon=0.05)

        assert result.price > 0

    def test_callable_bond(self, discount_curve):
        """Test callable bond pricing."""
        solver = BDTTreeSolver()
        solver.calibrate(discount_curve, horizon=10.0)

        call_schedule = [(2.0, 100.0), (3.0, 100.0)]

        callable_result = solver.price_callable_bond(
            maturity=5.0, coupon=0.05, call_schedule=call_schedule
        )

        assert callable_result.price > 0


class TestBKTreeSolver:
    """Tests for Black-Karasinski tree solver."""

    @pytest.fixture
    def discount_curve(self):
        return MockDiscountCurve(rate=0.03)

    def test_implements_protocol(self):
        """Test solver implements RateTreeSolver protocol."""
        solver = BKTreeSolver()
        assert isinstance(solver, RateTreeSolver)

    def test_name(self):
        """Test solver name."""
        solver = BKTreeSolver()
        assert solver.name == "Black-Karasinski"

    def test_calibrate_and_price(self, discount_curve):
        """Test BK calibration and pricing."""
        solver = BKTreeSolver(a=0.1, sigma=0.20)
        solver.calibrate(discount_curve, horizon=10.0)

        result = solver.price_bond(maturity=5.0, coupon=0.05)

        assert result.price > 0

    def test_callable_bond(self, discount_curve):
        """Test callable bond pricing."""
        solver = BKTreeSolver(a=0.1, sigma=0.20)
        solver.calibrate(discount_curve, horizon=10.0)

        call_schedule = [(2.0, 100.0)]

        callable_result = solver.price_callable_bond(
            maturity=5.0, coupon=0.05, call_schedule=call_schedule
        )

        assert callable_result.price > 0


class TestRateTreeSolverFactory:
    """Tests for rate tree solver factory."""

    def test_get_hull_white(self):
        """Test getting Hull-White solver."""
        solver = get_rate_tree_solver("hull_white", a=0.1, sigma=0.01)
        assert isinstance(solver, HullWhiteTreeSolver)
        assert solver.a == 0.1
        assert solver.sigma == 0.01

    def test_get_hull_white_alias(self):
        """Test HW alias."""
        solver = get_rate_tree_solver("hw")
        assert isinstance(solver, HullWhiteTreeSolver)

    def test_get_bdt(self):
        """Test getting BDT solver."""
        solver = get_rate_tree_solver("bdt")
        assert isinstance(solver, BDTTreeSolver)

    def test_get_black_karasinski(self):
        """Test getting Black-Karasinski solver."""
        solver = get_rate_tree_solver("bk", a=0.15, sigma=0.25)
        assert isinstance(solver, BKTreeSolver)
        assert solver.a == 0.15

    def test_invalid_solver(self):
        """Test invalid solver name raises error."""
        with pytest.raises(ValueError, match="Unknown rate tree solver"):
            get_rate_tree_solver("invalid")

    def test_available_solvers(self):
        """Test list of available solvers."""
        solvers = get_available_rate_tree_solvers()
        assert "hull_white" in solvers
        assert "bdt" in solvers
        assert "black_karasinski" in solvers


# =============================================================================
# Multi-Asset Tree Tests
# =============================================================================

from quantpricer.numerics.trees import (
    MultiAssetTreeSolver,
    MultiAssetLattice,
    get_multi_asset_solver,
)


class TestMultiAssetTreeSolver:
    """Tests for multi-asset tree solver."""

    def test_solver_creation(self):
        """Test basic solver creation."""
        solver = MultiAssetTreeSolver()
        assert solver.n_steps == 50
        assert solver.name == "MultiAsset-Binomial"

    def test_solver_with_custom_steps(self):
        """Test solver with custom step count."""
        solver = MultiAssetTreeSolver(n_steps=100)
        assert solver.n_steps == 100

    def test_build_lattice(self):
        """Test lattice construction."""
        solver = MultiAssetTreeSolver(n_steps=10)
        lattice = solver.build_lattice(
            spots=[100.0, 100.0],
            volatilities=[0.2, 0.2],
            rate=0.05,
            dividends=[0.0, 0.0],
            correlation=0.5,
            maturity=1.0,
        )

        assert isinstance(lattice, MultiAssetLattice)
        assert lattice.n_steps == 10
        assert lattice.spot1_grid.shape == (11, 11)
        assert lattice.spot2_grid.shape == (11, 11)
        assert len(lattice.probabilities) == 4
        # Probabilities should sum to 1
        assert_allclose(sum(lattice.probabilities), 1.0, rtol=1e-10)

    def test_lattice_probabilities_positive(self):
        """Test probabilities are all positive."""
        solver = MultiAssetTreeSolver(n_steps=10)
        for rho in [-0.5, 0.0, 0.5]:
            lattice = solver.build_lattice(
                spots=[100.0, 100.0],
                volatilities=[0.2, 0.2],
                rate=0.05,
                dividends=[0.0, 0.0],
                correlation=rho,
                maturity=1.0,
            )
            for p in lattice.probabilities:
                assert p > 0, f"Negative probability for rho={rho}"

    def test_spread_option_call(self):
        """Test spread call option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_spread_option(
            spots=[100.0, 95.0],
            strike=5.0,
            maturity=1.0,
            volatilities=[0.2, 0.25],
            rate=0.05,
            correlation=0.5,
            is_call=True,
        )

        assert result.price > 0
        # With S1=100, S2=95, K=5, spread = 0, so intrinsic = 0
        # But with volatility, option has time value

    def test_spread_option_put(self):
        """Test spread put option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_spread_option(
            spots=[100.0, 105.0],
            strike=5.0,
            maturity=1.0,
            volatilities=[0.2, 0.25],
            rate=0.05,
            correlation=0.5,
            is_call=False,
        )

        assert result.price > 0

    def test_basket_option(self):
        """Test basket option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_basket_option(
            spots=[100.0, 100.0],
            strike=100.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            weights=[0.5, 0.5],
            is_call=True,
        )

        assert result.price > 0
        # Basket = 0.5*100 + 0.5*100 = 100, strike = 100
        # Option is ATM, so has positive value

    def test_basket_option_with_weights(self):
        """Test basket option with custom weights."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result1 = solver.price_basket_option(
            spots=[100.0, 100.0],
            strike=100.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            weights=[0.7, 0.3],
        )

        result2 = solver.price_basket_option(
            spots=[100.0, 100.0],
            strike=100.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            weights=[0.3, 0.7],
        )

        # Different weights should give same price when spots/vols are identical
        assert_allclose(result1.price, result2.price, rtol=1e-10)

    def test_best_of_option(self):
        """Test best-of option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_best_of_option(
            spots=[100.0, 100.0],
            strike=95.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            is_call=True,
        )

        assert result.price > 0
        # max(S1, S2) = 100, strike = 95, so intrinsic = 5
        assert result.price >= 5.0 * np.exp(-0.05)  # At least intrinsic

    def test_worst_of_option(self):
        """Test worst-of option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_worst_of_option(
            spots=[100.0, 100.0],
            strike=95.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            is_call=True,
        )

        assert result.price > 0
        # min(S1, S2) = 100, strike = 95, intrinsic = 5
        assert result.price >= 5.0 * np.exp(-0.05)

    def test_exchange_option(self):
        """Test exchange (Margrabe) option pricing."""
        solver = MultiAssetTreeSolver(n_steps=30)
        result = solver.price_exchange_option(
            spots=[100.0, 95.0],
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.5,
        )

        assert result.price > 0
        # max(S1 - S2, 0) = max(100 - 95, 0) = 5
        assert result.price >= 5.0 * np.exp(-0.05) * 0.9  # Near intrinsic

    def test_correlation_effect_on_spread(self):
        """Test that correlation affects spread option price."""
        solver = MultiAssetTreeSolver(n_steps=50)

        # Higher correlation -> lower spread option value
        # (assets move together, less spread variability)
        result_low_corr = solver.price_spread_option(
            spots=[100.0, 100.0],
            strike=0.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.0,
        )

        result_high_corr = solver.price_spread_option(
            spots=[100.0, 100.0],
            strike=0.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.9,
        )

        # With higher correlation, spread has less variance
        assert result_low_corr.price > result_high_corr.price

    def test_american_spread_option(self):
        """Test American exercise for spread option."""
        solver = MultiAssetTreeSolver(n_steps=30)

        european = solver.price_spread_option(
            spots=[110.0, 95.0],
            strike=10.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.5,
            is_american=False,
        )

        american = solver.price_spread_option(
            spots=[110.0, 95.0],
            strike=10.0,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.5,
            is_american=True,
        )

        # American >= European
        assert american.price >= european.price * 0.999  # Allow small numerical tolerance

    def test_custom_payoff(self):
        """Test pricing with custom payoff function."""
        solver = MultiAssetTreeSolver(n_steps=30)

        # Custom payoff: (S1 * S2)^0.5 - K
        def geometric_payoff(s1: float, s2: float) -> float:
            return max(np.sqrt(s1 * s2) - 100.0, 0.0)

        result = solver.price_with_payoff(
            spots=[100.0, 100.0],
            maturity=1.0,
            volatilities=[0.2, 0.2],
            rate=0.05,
            correlation=0.3,
            payoff_func=geometric_payoff,
        )

        assert result.price > 0

    def test_invalid_correlation(self):
        """Test invalid correlation raises error."""
        solver = MultiAssetTreeSolver()

        with pytest.raises(ValueError, match="Correlation must be between"):
            solver.build_lattice(
                spots=[100.0, 100.0],
                volatilities=[0.2, 0.2],
                rate=0.05,
                dividends=[0.0, 0.0],
                correlation=1.5,  # Invalid
                maturity=1.0,
            )

    def test_wrong_number_of_assets(self):
        """Test wrong number of assets raises error."""
        solver = MultiAssetTreeSolver()

        with pytest.raises(ValueError, match="2 assets only"):
            solver.build_lattice(
                spots=[100.0, 100.0, 100.0],  # 3 assets
                volatilities=[0.2, 0.2],
                rate=0.05,
                dividends=[0.0, 0.0],
                correlation=0.5,
                maturity=1.0,
            )


class TestMultiAssetFactory:
    """Tests for multi-asset factory function."""

    def test_get_multi_asset_solver(self):
        """Test factory function."""
        solver = get_multi_asset_solver()
        assert isinstance(solver, MultiAssetTreeSolver)
        assert solver.n_steps == 50

    def test_get_multi_asset_solver_with_steps(self):
        """Test factory function with custom steps."""
        solver = get_multi_asset_solver(n_steps=200)
        assert solver.n_steps == 200


# =============================================================================
# Additional Backward Induction Tests
# =============================================================================


from quantpricer.numerics.trees.backward_induction import (
    compute_greeks_from_tree,
    extract_early_exercise_boundary,
    _greeks_from_binomial_tree,
    _greeks_from_trinomial_tree,
)


class TestComputeGreeksFromTree:
    """Tests for compute_greeks_from_tree function."""

    def test_greeks_from_binomial_tree(self, market_params):
        """Test Greeks from stored binomial tree values."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params)

        # Create simple value tree for testing
        n = 51  # n_steps + 1
        value_tree = np.zeros((n, n))

        # Fill with approximate European call values
        payoff = call_payoff(strike=100)
        for i in range(n):
            for j in range(i + 1):
                spot = lattice.spot_tree[i, j]
                # Approximate value
                value_tree[i, j] = max(spot - 100, 0) + 5  # Simple approximation

        delta, gamma, theta = _greeks_from_binomial_tree(
            lattice.spot_tree, value_tree, lattice.dt
        )

        assert delta is not None
        assert gamma is not None
        assert theta is not None

    def test_greeks_from_trinomial_tree(self, market_params):
        """Test Greeks from stored trinomial tree values."""
        params = {**market_params, "n_steps": 20}
        lattice = create_lattice(**params, builder="trinomial")

        n = 21  # n_steps + 1
        n_nodes = 2 * params["n_steps"] + 1
        value_tree = np.zeros((n, n_nodes))
        center = params["n_steps"]

        # Fill with approximate values
        for i in range(n):
            for j in range(n_nodes):
                if lattice.spot_tree[i, j] > 0:
                    value_tree[i, j] = max(lattice.spot_tree[i, j] - 100, 0) + 3

        delta, gamma, theta = _greeks_from_trinomial_tree(
            lattice.spot_tree, value_tree, lattice.dt
        )

        assert delta is not None
        assert gamma is not None
        assert theta is not None

    def test_compute_greeks_binomial(self, market_params):
        """Test compute_greeks_from_tree for binomial."""
        params = {**market_params, "n_steps": 20}
        lattice = create_lattice(**params)

        n = 21
        spot_tree = lattice.spot_tree
        value_tree = np.zeros((n, n))

        # Fill with simple values
        for i in range(n):
            for j in range(i + 1):
                value_tree[i, j] = max(spot_tree[i, j] - 100, 0) + 2

        delta, gamma, theta = compute_greeks_from_tree(
            spot_tree, value_tree, lattice.dt, is_trinomial=False
        )

        assert delta is not None
        assert gamma is not None
        assert theta is not None

    def test_compute_greeks_trinomial(self, market_params):
        """Test compute_greeks_from_tree for trinomial."""
        params = {**market_params, "n_steps": 15}
        lattice = create_lattice(**params, builder="trinomial")

        n = 16
        n_nodes = 2 * 15 + 1
        spot_tree = lattice.spot_tree
        value_tree = np.zeros((n, n_nodes))

        # Fill with simple values
        for i in range(n):
            for j in range(n_nodes):
                if spot_tree[i, j] > 0:
                    value_tree[i, j] = max(spot_tree[i, j] - 100, 0) + 3

        delta, gamma, theta = compute_greeks_from_tree(
            spot_tree, value_tree, lattice.dt, is_trinomial=True
        )

        assert delta is not None
        assert gamma is not None
        assert theta is not None


class TestExtractEarlyExerciseBoundary:
    """Tests for extract_early_exercise_boundary function."""

    def test_extract_boundary_put(self, market_params):
        """Test extracting early exercise boundary for put."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=100)

        boundary = extract_early_exercise_boundary(
            lattice=lattice,
            payoff=payoff,
            is_call=False,
        )

        # Should have some boundary values
        assert boundary is not None

    def test_extract_boundary_call(self, market_params):
        """Test extracting early exercise boundary for call (with dividend)."""
        params = {**market_params, "n_steps": 50, "dividend": 0.05}
        lattice = create_lattice(**params)
        payoff = call_payoff(strike=100)

        boundary = extract_early_exercise_boundary(
            lattice=lattice,
            payoff=payoff,
            is_call=True,
        )

        assert boundary is not None


class TestBackwardInductionEdgeCases:
    """Edge case tests for backward induction."""

    def test_bermudan_with_custom_exercise_func(self, market_params):
        """Test Bermudan with custom exercise function."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=100)

        # Custom exercise: only exercise if intrinsic > 5
        def custom_exercise(spots, values, t):
            intrinsic = payoff(spots)
            return intrinsic > values + 5

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            exercise_func=custom_exercise,
            compute_greeks=True,
        )

        assert result.price > 0
        # With stricter exercise criteria, price may be lower
        american = backward_induction(lattice, payoff, is_american=True)
        assert result.price <= american.price + 0.01

    def test_backward_induction_no_greeks(self, market_params):
        """Test backward induction without Greeks."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params)
        payoff = call_payoff(strike=100)

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            is_american=False,
            compute_greeks=False,
        )

        assert result.price > 0
        assert result.delta is None
        assert result.gamma is None
        assert result.theta is None

    def test_trinomial_bermudan_exercise_times(self, market_params):
        """Test trinomial with Bermudan exercise times."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params, builder="trinomial")
        payoff = put_payoff(strike=100)

        exercise_times = [0.25, 0.5, 0.75]

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            exercise_times=exercise_times,
            compute_greeks=True,
        )

        assert result.price > 0
        assert result.tree_type == "trinomial"

    def test_trinomial_american_put(self, market_params):
        """Test trinomial American put."""
        params = {**market_params, "n_steps": 50}
        lattice = create_lattice(**params, builder="trinomial")
        payoff = put_payoff(strike=100)

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            is_american=True,
            compute_greeks=True,
        )

        assert result.price > 0
        assert result.european_price is not None
        assert result.price >= result.european_price - 0.01

    def test_very_short_maturity(self, market_params):
        """Test with very short maturity."""
        params = {**market_params, "maturity": 0.01, "n_steps": 10}
        lattice = create_lattice(**params)
        payoff = call_payoff(strike=100)

        result = backward_induction(lattice, payoff, is_american=False)

        assert result.price >= 0

    def test_deep_itm_put(self, market_params):
        """Test deep in-the-money put."""
        params = {**market_params, "n_steps": 100}
        lattice = create_lattice(**params)
        payoff = put_payoff(strike=150)  # Deep ITM

        result = backward_induction(lattice, payoff, is_american=True)

        # Deep ITM put should be worth at least intrinsic
        assert result.price > 40  # strike - spot - some time value

    def test_deep_otm_call(self, market_params):
        """Test deep out-of-the-money call."""
        params = {**market_params, "n_steps": 100}
        lattice = create_lattice(**params)
        payoff = call_payoff(strike=200)  # Deep OTM

        result = backward_induction(lattice, payoff, is_american=False)

        # Deep OTM call should be worth very little
        assert result.price < 1


class TestBinomialTreeSolverEdgeCases:
    """Edge case tests for BinomialTreeSolver."""

    def test_price_with_payoff_european(self, market_params):
        """Test price_with_payoff for European (exercise=None)."""
        solver = BinomialTreeSolver()

        # Custom payoff with no early exercise
        def digital_put(spots):
            return np.where(spots < 100, 1.0, 0.0)

        result = solver.price_with_payoff(
            spot=market_params["spot"],
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            payoff=digital_put,
            exercise=None,  # Explicitly European
            n_steps=100,
            compute_greeks=True,
        )

        assert result.price >= 0
        assert result.price <= 1.0  # Digital payoff capped at 1

    def test_price_barrier_down_and_in(self, market_params):
        """Test down-and-in barrier option."""
        solver = BinomialTreeSolver()

        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_IN,
            n_steps=100,
        )

        assert result.price >= 0

    def test_price_barrier_up_and_in(self, market_params):
        """Test up-and-in barrier option."""
        solver = BinomialTreeSolver()

        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=115,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.UP_AND_IN,
            n_steps=100,
        )

        assert result.price >= 0

    def test_price_barrier_american(self, market_params):
        """Test American barrier option."""
        solver = BinomialTreeSolver()

        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,  # Put
            barrier_type=BarrierType.DOWN_AND_OUT,
            is_american=True,
            n_steps=100,
        )

        assert result.price >= 0

    def test_all_tree_types_american(self, market_params):
        """Test American pricing with all tree types."""
        for tree_type in BinomialType:
            solver = BinomialTreeSolver(tree_type=tree_type)
            result = solver.price(
                spot=market_params["spot"],
                strike=100,
                maturity=market_params["maturity"],
                volatility=market_params["volatility"],
                rate=market_params["rate"],
                dividend=market_params["dividend"],
                is_call=False,  # Put
                is_american=True,
                n_steps=50,
            )
            assert result.price > 0
            assert result.european_price is not None


class TestTrinomialTreeSolverEdgeCases:
    """Edge case tests for TrinomialTreeSolver."""

    def test_price_with_payoff(self, market_params):
        """Test trinomial price_with_payoff."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()

        # Straddle payoff
        def straddle(spots):
            return np.abs(spots - 100)

        result = solver.price_with_payoff(
            spot=market_params["spot"],
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            payoff=straddle,
            n_steps=50,
        )

        assert result.price > 0

    def test_all_trinomial_types_american(self, market_params):
        """Test American pricing with all trinomial types."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        for tree_type in TrinomialType:
            solver = TrinomialTreeSolver(tree_type=tree_type)
            result = solver.price(
                spot=market_params["spot"],
                strike=100,
                maturity=market_params["maturity"],
                volatility=market_params["volatility"],
                rate=market_params["rate"],
                dividend=market_params["dividend"],
                is_call=False,
                is_american=True,
                n_steps=50,
            )
            assert result.price > 0

    def test_price_barrier_down_and_out(self, market_params):
        """Test trinomial down-and-out barrier option."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()
        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=50,
        )

        assert result.price >= 0
        # Barrier option worth less than vanilla
        vanilla = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            n_steps=50,
        )
        assert result.price <= vanilla.price + 0.01

    def test_price_barrier_up_and_out(self, market_params):
        """Test trinomial up-and-out barrier option."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()
        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=120,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,  # Put
            barrier_type=BarrierType.UP_AND_OUT,
            n_steps=50,
        )

        assert result.price >= 0

    def test_price_barrier_down_and_in(self, market_params):
        """Test trinomial down-and-in barrier via parity."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()

        # Down-and-in uses parity: vanilla = knock-in + knock-out
        result_in = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_IN,
            n_steps=50,
        )

        result_out = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=50,
        )

        vanilla = solver.price(
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            n_steps=50,
        )

        # Parity check
        assert_allclose(result_in.price + result_out.price, vanilla.price, rtol=0.01)

    def test_price_barrier_up_and_in(self, market_params):
        """Test trinomial up-and-in barrier via parity."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()

        result_in = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=115,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,  # Put
            barrier_type=BarrierType.UP_AND_IN,
            n_steps=50,
        )

        assert result_in.price >= 0

    def test_price_barrier_american(self, market_params):
        """Test trinomial American barrier option."""
        from quantpricer.numerics.trees import TrinomialTreeSolver

        solver = TrinomialTreeSolver()
        result = solver.price_barrier(
            spot=market_params["spot"],
            strike=100,
            barrier=85,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=False,  # Put
            barrier_type=BarrierType.DOWN_AND_OUT,
            is_american=True,
            n_steps=50,
        )

        assert result.price >= 0


class TestAdaptivePricingEdgeCases:
    """Edge case tests for adaptive pricing."""

    def test_adaptive_max_steps_with_greeks(self, market_params):
        """Test adaptive pricing that hits max_steps with Greeks."""
        from quantpricer.numerics.trees.convergence import (
            adaptive_tree_price,
        )

        solver = BinomialTreeSolver()

        # Use very tight tolerance and low max_steps to force max_steps path
        result = adaptive_tree_price(
            solver=solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            is_american=False,
            min_steps=10,
            target_accuracy=1e-10,  # Very tight
            max_steps=40,  # Low max to hit limit
            compute_greeks=True,
        )

        assert result.price > 0
        # Should have convergence info indicating target not achieved
        assert result.convergence_info is not None
        assert result.convergence_info.get("target_not_achieved", False)

    def test_adaptive_max_steps_no_greeks(self, market_params):
        """Test adaptive pricing that hits max_steps without Greeks."""
        from quantpricer.numerics.trees.convergence import (
            adaptive_tree_price,
        )

        solver = BinomialTreeSolver()

        result = adaptive_tree_price(
            solver=solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            is_call=True,
            is_american=False,
            min_steps=10,
            target_accuracy=1e-10,
            max_steps=40,
            compute_greeks=False,
        )

        assert result.price > 0
        assert result.convergence_info is not None
        assert result.convergence_info.get("target_not_achieved", False)


class TestConvergenceOrderEdgeCases:
    """Edge case tests for convergence order estimation."""

    def test_estimate_order_two_steps_default_order(self, market_params):
        """Test estimate_convergence_order with only 2 steps -> 1 error point -> default order."""
        from quantpricer.numerics.trees.convergence import (
            estimate_convergence_order,
        )

        solver = BinomialTreeSolver()

        # With 2 steps, only 1 error point (excluding finest), can't do regression
        order, prices, errors = estimate_convergence_order(
            solver=solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            step_sequence=[50, 100],  # Only 2 values -> 1 error point
        )

        # Default order should be 1.0 (can't estimate with < 2 points)
        assert order == 1.0
        assert len(prices) == 2

    def test_estimate_order_three_steps(self, market_params):
        """Test estimate_convergence_order with 3+ steps."""
        from quantpricer.numerics.trees.convergence import (
            estimate_convergence_order,
        )

        solver = BinomialTreeSolver()

        order, prices, errors = estimate_convergence_order(
            solver=solver,
            spot=market_params["spot"],
            strike=100,
            maturity=market_params["maturity"],
            volatility=market_params["volatility"],
            rate=market_params["rate"],
            dividend=market_params["dividend"],
            step_sequence=[50, 100, 200],
        )

        # With 3 points, should estimate order
        assert order > 0
        assert len(prices) == 3


class TestBlackScholesPutBranch:
    """Test Black-Scholes put branch in convergence helper."""

    def test_black_scholes_put_zero_maturity(self):
        """Test _black_scholes put with zero maturity."""
        from quantpricer.numerics.trees.convergence import _black_scholes

        # Put with zero maturity - returns intrinsic
        price = _black_scholes(
            spot=90,
            strike=100,
            maturity=0.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )
        assert price == 10.0  # max(K - S, 0) = max(100 - 90, 0) = 10

    def test_black_scholes_put_negative_maturity(self):
        """Test _black_scholes put with negative maturity."""
        from quantpricer.numerics.trees.convergence import _black_scholes

        price = _black_scholes(
            spot=110,
            strike=100,
            maturity=-0.01,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )
        assert price == 0.0  # max(K - S, 0) = max(100 - 110, 0) = 0

    def test_black_scholes_put_itm_zero_maturity(self):
        """Test _black_scholes ITM put with zero maturity."""
        from quantpricer.numerics.trees.convergence import _black_scholes

        price = _black_scholes(
            spot=80,
            strike=100,
            maturity=0.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )
        assert price == 20.0  # max(100 - 80, 0) = 20


class TestCreateKnockoutPayoff:
    """Test the _create_knockout_payoff helper functions."""

    def test_binomial_create_knockout_up_barrier(self):
        """Test binomial _create_knockout_payoff with up barrier."""
        from quantpricer.numerics.trees.binomial import _create_knockout_payoff

        base_payoff = call_payoff(strike=100)

        knockout = _create_knockout_payoff(
            base_payoff=base_payoff,
            barrier=120,
            barrier_type=BarrierType.UP_AND_OUT,
            adjustment='none',
        )

        spots = np.array([80, 100, 115, 125, 130])
        values = knockout(spots)

        # Values at and above barrier should be 0
        assert values[0] == 0  # max(80 - 100, 0) = 0
        assert values[1] == 0  # max(100 - 100, 0) = 0
        assert values[2] == 15  # max(115 - 100, 0) = 15 (below barrier)
        assert values[3] == 0  # knocked out (>= barrier)
        assert values[4] == 0  # knocked out (>= barrier)

    def test_binomial_create_knockout_down_barrier(self):
        """Test binomial _create_knockout_payoff with down barrier."""
        from quantpricer.numerics.trees.binomial import _create_knockout_payoff

        base_payoff = put_payoff(strike=100)

        knockout = _create_knockout_payoff(
            base_payoff=base_payoff,
            barrier=80,
            barrier_type=BarrierType.DOWN_AND_OUT,
            adjustment='none',
        )

        spots = np.array([70, 80, 90, 100, 110])
        values = knockout(spots)

        # Values at and below barrier should be 0
        assert values[0] == 0  # knocked out (<= barrier)
        assert values[1] == 0  # knocked out (<= barrier)
        assert values[2] == 10  # max(100 - 90, 0) = 10 (above barrier)
        assert values[3] == 0  # max(100 - 100, 0) = 0
        assert values[4] == 0  # max(100 - 110, 0) = 0

    def test_trinomial_create_knockout_up_barrier(self):
        """Test trinomial _create_knockout_payoff with up barrier."""
        from quantpricer.numerics.trees.trinomial import _create_knockout_payoff

        base_payoff = call_payoff(strike=100)

        knockout = _create_knockout_payoff(
            base_payoff=base_payoff,
            barrier=120,
            barrier_type=BarrierType.UP_AND_OUT,
        )

        spots = np.array([90, 110, 125])
        values = knockout(spots)

        assert values[0] == 0  # below strike
        assert values[1] == 10  # above strike, below barrier
        assert values[2] == 0  # knocked out

    def test_trinomial_create_knockout_down_barrier(self):
        """Test trinomial _create_knockout_payoff with down barrier."""
        from quantpricer.numerics.trees.trinomial import _create_knockout_payoff

        base_payoff = put_payoff(strike=100)

        knockout = _create_knockout_payoff(
            base_payoff=base_payoff,
            barrier=80,
            barrier_type=BarrierType.DOWN_AND_OUT,
        )

        spots = np.array([75, 85, 95])
        values = knockout(spots)

        assert values[0] == 0  # knocked out
        assert values[1] == 15  # above barrier, ITM put
        assert values[2] == 5  # above barrier, ITM put
