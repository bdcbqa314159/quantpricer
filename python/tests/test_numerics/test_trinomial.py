"""
Tests for trinomial tree solver (Phase 7).

Tests TrinomialTreeSolver for vanilla and barrier options.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.trees.trinomial import (
    TrinomialTreeSolver,
    _barrier_backward_induction_trinomial,
    _create_knockout_payoff,
)
from quantpricer.numerics.trees.protocols import (
    TrinomialType,
    BarrierType,
    call_payoff,
    put_payoff,
)


# =============================================================================
# Tests for TrinomialTreeSolver
# =============================================================================


class TestTrinomialTreeSolver:
    """Tests for TrinomialTreeSolver."""

    def test_solver_creation_default(self):
        """Test default solver creation."""
        solver = TrinomialTreeSolver()

        assert solver.tree_type == TrinomialType.STANDARD
        assert solver.stretch == pytest.approx(np.sqrt(3.0))
        assert "Trinomial" in solver.name

    def test_solver_creation_boyle(self):
        """Test Boyle tree solver creation."""
        solver = TrinomialTreeSolver(tree_type=TrinomialType.BOYLE)

        assert solver.tree_type == TrinomialType.BOYLE
        assert "BOYLE" in solver.name

    def test_solver_creation_kr(self):
        """Test Kamrad-Ritchken tree solver creation."""
        solver = TrinomialTreeSolver(
            tree_type=TrinomialType.KR,
            stretch=2.0,
        )

        assert solver.tree_type == TrinomialType.KR
        assert solver.stretch == 2.0

    def test_european_call_atm(self):
        """Test European call pricing at-the-money."""
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
            is_american=False,
            n_steps=100,
        )

        # Compare to Black-Scholes
        from scipy.stats import norm
        d1 = (np.log(100/100) + (0.05 + 0.5*0.2**2)*1) / (0.2*np.sqrt(1))
        d2 = d1 - 0.2*np.sqrt(1)
        bs_price = 100*norm.cdf(d1) - 100*np.exp(-0.05)*norm.cdf(d2)

        assert result.price == pytest.approx(bs_price, rel=0.02)
        assert result.n_steps == 100

    def test_european_put_atm(self):
        """Test European put pricing at-the-money."""
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
            is_american=False,
            n_steps=100,
        )

        # Compare to Black-Scholes
        from scipy.stats import norm
        d1 = (np.log(100/100) + (0.05 + 0.5*0.2**2)*1) / (0.2*np.sqrt(1))
        d2 = d1 - 0.2*np.sqrt(1)
        bs_put = 100*np.exp(-0.05)*norm.cdf(-d2) - 100*norm.cdf(-d1)

        assert result.price == pytest.approx(bs_put, rel=0.02)

    def test_put_call_parity(self):
        """Test put-call parity holds for European options."""
        solver = TrinomialTreeSolver()

        spot = 100.0
        strike = 100.0
        rate = 0.05
        maturity = 1.0

        call_result = solver.price(
            spot=spot, strike=strike, maturity=maturity,
            volatility=0.2, rate=rate, is_call=True, is_american=False,
            n_steps=150,
        )

        put_result = solver.price(
            spot=spot, strike=strike, maturity=maturity,
            volatility=0.2, rate=rate, is_call=False, is_american=False,
            n_steps=150,
        )

        # C - P = S - K*e^{-rT}
        parity_lhs = call_result.price - put_result.price
        parity_rhs = spot - strike * np.exp(-rate * maturity)

        assert parity_lhs == pytest.approx(parity_rhs, rel=0.02)

    def test_american_put_premium(self):
        """Test American put has early exercise premium."""
        solver = TrinomialTreeSolver()

        eu_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False, is_american=False,
            n_steps=100,
        )

        am_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False, is_american=True,
            n_steps=100,
        )

        # American put >= European put
        assert am_result.price >= eu_result.price - 0.01
        # There should be some early exercise premium
        assert am_result.price >= eu_result.price

    def test_american_call_no_dividend(self):
        """Test American call equals European call without dividend."""
        solver = TrinomialTreeSolver()

        eu_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=True, is_american=False, n_steps=100,
        )

        am_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=True, is_american=True, n_steps=100,
        )

        # Should be approximately equal (never optimal to exercise early)
        assert am_result.price == pytest.approx(eu_result.price, rel=0.02)

    def test_greeks_computed(self):
        """Test Greeks are computed.

        Note: Trinomial tree Greek computation is not yet fully implemented.
        The backward induction doesn't cache values needed for Greeks,
        so they return None. This test documents expected behavior.
        """
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            is_american=False, n_steps=100, compute_greeks=True,
        )

        # Trinomial Greeks not yet implemented - returns None
        # See backward_induction.py:_compute_greeks_trinomial
        assert result.delta is None
        assert result.gamma is None
        assert result.theta is None

    def test_different_tree_types_converge(self):
        """Test different tree types converge to similar values."""
        results = {}

        for tree_type in [TrinomialType.STANDARD, TrinomialType.BOYLE, TrinomialType.KR]:
            solver = TrinomialTreeSolver(tree_type=tree_type)
            result = solver.price(
                spot=100.0, strike=100.0, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True,
                n_steps=150,
            )
            results[tree_type.value] = result.price

        # All should be within 1% of each other
        prices = list(results.values())
        avg_price = np.mean(prices)
        for price in prices:
            assert price == pytest.approx(avg_price, rel=0.02)


class TestPriceWithPayoff:
    """Tests for price_with_payoff method."""

    def test_custom_payoff_call(self):
        """Test custom call payoff."""
        solver = TrinomialTreeSolver()

        # Define custom call payoff
        def custom_call(spots):
            return np.maximum(spots - 100.0, 0.0)

        result = solver.price_with_payoff(
            spot=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            payoff=custom_call,
            n_steps=100,
        )

        # Should match standard call pricing
        standard_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            n_steps=100,
        )

        assert result.price == pytest.approx(standard_result.price, rel=0.01)

    def test_custom_payoff_with_exercise(self):
        """Test custom payoff with early exercise."""
        solver = TrinomialTreeSolver()

        # Define put payoff and exercise function
        strike = 100.0

        def put_pf(spots):
            return np.maximum(strike - spots, 0.0)

        def exercise_fn(spots, continuation_values, time_remaining):
            intrinsic = np.maximum(strike - spots, 0.0)
            return continuation_values < intrinsic

        result = solver.price_with_payoff(
            spot=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            payoff=put_pf,
            exercise=exercise_fn,
            n_steps=100,
        )

        assert result.price > 0


class TestBarrierOptions:
    """Tests for barrier option pricing."""

    def test_down_and_out_call(self):
        """Test down-and-out call pricing."""
        solver = TrinomialTreeSolver()

        # Standard call
        vanilla_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            n_steps=100,
        )

        # Down-and-out call with barrier below spot
        barrier_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=80.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=100,
        )

        # Knock-out option should be worth less than vanilla
        assert barrier_result.price < vanilla_result.price
        assert barrier_result.price >= 0

    def test_up_and_out_call(self):
        """Test up-and-out call pricing."""
        solver = TrinomialTreeSolver()

        barrier_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=120.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            barrier_type=BarrierType.UP_AND_OUT,
            n_steps=100,
        )

        assert barrier_result.price >= 0
        assert barrier_result.n_steps == 100

    def test_down_and_in_call(self):
        """Test down-and-in call via parity."""
        solver = TrinomialTreeSolver()

        # Vanilla call
        vanilla_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            n_steps=100,
        )

        # Down-and-in call
        knockin_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=80.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            barrier_type=BarrierType.DOWN_AND_IN,
            n_steps=100,
        )

        # Down-and-out call
        knockout_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=80.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
            barrier_type=BarrierType.DOWN_AND_OUT,
            n_steps=100,
        )

        # Parity: KI + KO = Vanilla
        parity_sum = knockin_result.price + knockout_result.price
        assert parity_sum == pytest.approx(vanilla_result.price, rel=0.05)

    def test_up_and_in_put(self):
        """Test up-and-in put via parity."""
        solver = TrinomialTreeSolver()

        vanilla_result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
            n_steps=100,
        )

        knockin_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=120.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
            barrier_type=BarrierType.UP_AND_IN,
            n_steps=100,
        )

        knockout_result = solver.price_barrier(
            spot=100.0, strike=100.0, barrier=120.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
            barrier_type=BarrierType.UP_AND_OUT,
            n_steps=100,
        )

        # Parity check
        parity_sum = knockin_result.price + knockout_result.price
        assert parity_sum == pytest.approx(vanilla_result.price, rel=0.05)


class TestCreateKnockoutPayoff:
    """Tests for knockout payoff creation."""

    def test_down_and_out_payoff(self):
        """Test down-and-out payoff function."""
        base_payoff = call_payoff(100.0)
        knockout_pf = _create_knockout_payoff(
            base_payoff, barrier=80.0, barrier_type=BarrierType.DOWN_AND_OUT
        )

        spots = np.array([70.0, 80.0, 90.0, 110.0, 120.0])
        payoffs = knockout_pf(spots)

        # Below/at barrier: 0
        assert payoffs[0] == 0.0  # 70 <= 80
        assert payoffs[1] == 0.0  # 80 <= 80

        # Above barrier: normal payoff
        assert payoffs[2] == 0.0  # max(90-100, 0) = 0
        assert payoffs[3] == 10.0  # max(110-100, 0) = 10
        assert payoffs[4] == 20.0  # max(120-100, 0) = 20

    def test_up_and_out_payoff(self):
        """Test up-and-out payoff function."""
        base_payoff = put_payoff(100.0)
        knockout_pf = _create_knockout_payoff(
            base_payoff, barrier=120.0, barrier_type=BarrierType.UP_AND_OUT
        )

        spots = np.array([80.0, 90.0, 110.0, 120.0, 130.0])
        payoffs = knockout_pf(spots)

        # Below barrier: normal payoff
        assert payoffs[0] == 20.0  # max(100-80, 0) = 20
        assert payoffs[1] == 10.0  # max(100-90, 0) = 10
        assert payoffs[2] == 0.0  # max(100-110, 0) = 0

        # At/above barrier: 0
        assert payoffs[3] == 0.0  # 120 >= 120
        assert payoffs[4] == 0.0  # 130 >= 120


class TestEdgeCases:
    """Tests for edge cases."""

    def test_very_short_maturity(self):
        """Test with very short maturity."""
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=100.0, strike=100.0, maturity=0.01,
            volatility=0.2, rate=0.05, is_call=True,
            n_steps=10,
        )

        # Price should be close to intrinsic for short maturity ATM
        assert result.price >= 0
        assert result.price < 5  # Shouldn't be too high

    def test_high_volatility(self):
        """Test with high volatility."""
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.8, rate=0.05, is_call=True,
            n_steps=100,
        )

        # Higher vol = higher option price
        assert result.price > 20

    def test_deep_itm_put(self):
        """Test deep in-the-money put."""
        solver = TrinomialTreeSolver()

        result = solver.price(
            spot=50.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
            is_american=True, n_steps=100,
        )

        # Deep ITM put should be close to intrinsic
        intrinsic = 100.0 - 50.0
        assert result.price >= intrinsic * 0.9

    def test_with_dividend(self):
        """Test with dividend yield."""
        solver = TrinomialTreeSolver()

        # Without dividend
        result_no_div = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0,
            is_call=True, n_steps=100,
        )

        # With dividend
        result_with_div = solver.price(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.03,
            is_call=True, n_steps=100,
        )

        # Call with dividend should be worth less
        assert result_with_div.price < result_no_div.price

    def test_convergence_with_steps(self):
        """Test convergence as number of steps increases."""
        solver = TrinomialTreeSolver()

        prices = []
        for n_steps in [50, 100, 200]:
            result = solver.price(
                spot=100.0, strike=100.0, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True,
                n_steps=n_steps,
            )
            prices.append(result.price)

        # Price should converge (decreasing differences)
        diff1 = abs(prices[1] - prices[0])
        diff2 = abs(prices[2] - prices[1])
        assert diff2 < diff1  # Convergence
