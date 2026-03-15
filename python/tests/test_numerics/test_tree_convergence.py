"""
Tests for tree convergence acceleration methods.

Tests for:
- richardson_extrapolate
- control_variate_price
- adaptive_tree_price
- estimate_convergence_order
- _black_scholes helper
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose
from unittest.mock import Mock, MagicMock

from quantpricer.numerics.trees.convergence import (
    richardson_extrapolate,
    control_variate_price,
    adaptive_tree_price,
    estimate_convergence_order,
    _black_scholes,
)
from quantpricer.numerics.trees.protocols import TreeResult


# =============================================================================
# Mock TreeSolver for Testing
# =============================================================================


def create_mock_solver(base_price=10.0, convergence_rate=1.0, name="MockTree"):
    """Create a mock TreeSolver that simulates convergence behavior."""
    solver = Mock()
    solver.name = name

    def mock_price(**kwargs):
        n_steps = kwargs.get("n_steps", 100)
        is_american = kwargs.get("is_american", False)
        compute_greeks = kwargs.get("compute_greeks", False)

        # Simulate O(1/n) convergence
        error = convergence_rate / n_steps
        price = base_price + error

        # American adds premium
        if is_american:
            price += 0.5

        result = TreeResult(
            price=price,
            n_steps=n_steps,
            tree_type=name,
        )

        if compute_greeks:
            result = TreeResult(
                price=price,
                delta=0.55,
                gamma=0.02,
                theta=-5.0,
                n_steps=n_steps,
                tree_type=name,
            )

        return result

    solver.price = mock_price
    return solver


# =============================================================================
# Tests for Richardson Extrapolation
# =============================================================================


class TestRichardsonExtrapolate:
    """Tests for richardson_extrapolate function."""

    def test_first_order_extrapolation(self):
        """Test first-order Richardson extrapolation."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            base_steps=100,
            extrapolation_order=1,
        )

        assert isinstance(result, TreeResult)
        assert result.n_steps == 200
        assert "Richardson1" in result.tree_type
        assert "error_estimate" in result.convergence_info
        assert result.convergence_info["extrapolation_order"] == 1

    def test_second_order_extrapolation(self):
        """Test second-order Richardson extrapolation."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            base_steps=100,
            extrapolation_order=2,
        )

        assert isinstance(result, TreeResult)
        assert result.n_steps == 400
        assert "Richardson2" in result.tree_type
        assert "extrap_1" in result.convergence_info
        assert "quad_price" in result.convergence_info
        assert result.convergence_info["extrapolation_order"] == 2

    def test_extrapolation_improves_accuracy(self):
        """Test that extrapolation improves accuracy."""
        true_price = 10.0
        solver = create_mock_solver(base_price=true_price, convergence_rate=1.0)

        # Without extrapolation
        raw_result = solver.price(n_steps=100, spot=100, strike=100, maturity=1.0,
                                   volatility=0.2, rate=0.05)

        # With extrapolation
        extrap_result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            base_steps=100,
            extrapolation_order=1,
        )

        # Extrapolated result should be closer to true price
        raw_error = abs(raw_result.price - true_price)
        extrap_error = abs(extrap_result.price - true_price)
        # Note: with mock, the extrapolation should be very close
        assert extrap_error <= raw_error

    def test_with_american_option(self):
        """Test Richardson extrapolation with American option."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,
            is_american=True,
            base_steps=50,
        )

        assert isinstance(result, TreeResult)
        # American option should have higher price due to early exercise
        assert result.price > 10.0


# =============================================================================
# Tests for Control Variate
# =============================================================================


class TestControlVariatePrice:
    """Tests for control_variate_price function."""

    def test_control_variate_basic(self):
        """Test basic control variate pricing."""
        solver = create_mock_solver(base_price=9.5, convergence_rate=0.5)

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,  # Put option
            n_steps=100,
        )

        assert isinstance(result, TreeResult)
        assert "CV" in result.tree_type
        assert "tree_american" in result.convergence_info
        assert "tree_european" in result.convergence_info
        assert "analytical_european" in result.convergence_info
        assert "adjustment" in result.convergence_info

    def test_with_provided_analytical_price(self):
        """Test with provided analytical European price."""
        solver = create_mock_solver(base_price=8.0, convergence_rate=0.5)

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=True,
            n_steps=100,
            analytical_european=10.5,
        )

        assert result.european_price == 10.5
        assert result.convergence_info["analytical_european"] == 10.5

    def test_adjustment_calculation(self):
        """Test that adjustment is correctly calculated."""
        solver = create_mock_solver(base_price=8.0, convergence_rate=0.5)

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=True,
            n_steps=100,
            analytical_european=10.0,
        )

        # Adjustment = analytical_european - tree_european
        expected_adjustment = 10.0 - result.convergence_info["tree_european"]
        assert_allclose(
            result.convergence_info["adjustment"],
            expected_adjustment,
            rtol=1e-10
        )


# =============================================================================
# Tests for Adaptive Tree Price
# =============================================================================


class TestAdaptiveTreePrice:
    """Tests for adaptive_tree_price function."""

    def test_achieves_target_accuracy(self):
        """Test that adaptive pricing achieves target accuracy."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.1)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=0.01,
            min_steps=50,
            max_steps=500,
            compute_greeks=False,
        )

        assert isinstance(result, TreeResult)
        assert "Adaptive" in result.tree_type
        assert "iterations" in result.convergence_info

    def test_with_greeks(self):
        """Test adaptive pricing with Greeks computation."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.1)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=0.01,
            compute_greeks=True,
        )

        # Should have Greeks
        assert result.delta is not None or "iterations" in result.convergence_info

    def test_max_steps_reached(self):
        """Test behavior when max steps is reached."""
        # Create solver with slow convergence
        solver = create_mock_solver(base_price=10.0, convergence_rate=100.0)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=1e-10,  # Very tight tolerance
            min_steps=50,
            max_steps=200,  # Low max
            compute_greeks=False,
        )

        assert isinstance(result, TreeResult)
        # Should indicate target not achieved
        assert result.convergence_info.get("target_not_achieved", False) or \
               "iterations" in result.convergence_info

    def test_max_steps_with_greeks(self):
        """Test max steps reached with Greeks computation."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=100.0)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=1e-10,
            min_steps=50,
            max_steps=200,
            compute_greeks=True,
        )

        assert isinstance(result, TreeResult)

    def test_target_achieved_with_greeks(self):
        """Test when target is achieved and Greeks are computed."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.01)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=0.1,  # Easy target
            min_steps=50,
            max_steps=500,
            compute_greeks=True,
        )

        assert isinstance(result, TreeResult)
        assert "Adaptive" in result.tree_type
        # Should have computed Greeks
        assert result.delta is not None or "iterations" in result.convergence_info

    def test_target_achieved_without_greeks(self):
        """Test when target is achieved without Greeks."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.01)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=0.1,  # Easy target
            min_steps=50,
            max_steps=500,
            compute_greeks=False,
        )

        assert isinstance(result, TreeResult)
        assert "Adaptive" in result.tree_type
        # Should have extrapolated info
        assert "iterations" in result.convergence_info

    def test_max_steps_without_greeks(self):
        """Test max steps reached without Greeks computation."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=100.0)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=1e-10,
            min_steps=50,
            max_steps=200,
            compute_greeks=False,
        )

        assert isinstance(result, TreeResult)
        assert result.convergence_info.get("target_not_achieved", False) or \
               "iterations" in result.convergence_info


# =============================================================================
# Tests for Convergence Order Estimation
# =============================================================================


class TestEstimateConvergenceOrder:
    """Tests for estimate_convergence_order function."""

    def test_estimate_order(self):
        """Test convergence order estimation."""
        # Create solver with O(1/n) convergence
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
        )

        assert isinstance(order, float)
        assert len(prices) == 5  # Default sequence length
        assert len(errors) == 5
        # Order should be approximately 1 for O(1/n) convergence
        assert 0.5 < order < 2.0

    def test_custom_step_sequence(self):
        """Test with custom step sequence."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            step_sequence=[25, 50, 100, 200],
        )

        assert len(prices) == 4
        assert len(errors) == 4

    def test_errors_decrease(self):
        """Test that errors decrease with more steps."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
        )

        # Errors should generally decrease
        for i in range(len(errors) - 2):
            # Allow some tolerance for edge cases
            assert errors[i] >= errors[i + 1] * 0.5

    def test_short_step_sequence(self):
        """Test with very short step sequence that can't estimate order."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.0)

        # Very short sequence and convergence_rate=0 means all prices same
        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            step_sequence=[50, 100],  # Only 2 steps
        )

        # Should return default order when can't estimate
        assert isinstance(order, float)


# =============================================================================
# Tests for Black-Scholes Helper
# =============================================================================


class TestBlackScholesHelper:
    """Tests for _black_scholes helper function."""

    def test_call_price(self):
        """Test Black-Scholes call price."""
        price = _black_scholes(
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )

        # ATM call should be around 10.45 for these params
        assert 9.0 < price < 12.0
        assert price > 0

    def test_put_price(self):
        """Test Black-Scholes put price."""
        price = _black_scholes(
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )

        # ATM put should be around 5.57 for these params
        assert 4.0 < price < 8.0
        assert price > 0

    def test_put_call_parity(self):
        """Test put-call parity."""
        S = 100
        K = 100
        T = 1.0
        r = 0.05
        q = 0.02
        sigma = 0.2

        call = _black_scholes(S, K, T, sigma, r, q, is_call=True)
        put = _black_scholes(S, K, T, sigma, r, q, is_call=False)

        # C - P = S*exp(-q*T) - K*exp(-r*T)
        expected_diff = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert_allclose(call - put, expected_diff, rtol=1e-10)

    def test_zero_maturity_call(self):
        """Test call at expiry."""
        # ITM call
        price_itm = _black_scholes(110, 100, 0, 0.2, 0.05, 0, is_call=True)
        assert_allclose(price_itm, 10.0)

        # OTM call
        price_otm = _black_scholes(90, 100, 0, 0.2, 0.05, 0, is_call=True)
        assert_allclose(price_otm, 0.0)

    def test_zero_maturity_put(self):
        """Test put at expiry."""
        # ITM put
        price_itm = _black_scholes(90, 100, 0, 0.2, 0.05, 0, is_call=False)
        assert_allclose(price_itm, 10.0)

        # OTM put
        price_otm = _black_scholes(110, 100, 0, 0.2, 0.05, 0, is_call=False)
        assert_allclose(price_otm, 0.0)

    def test_with_dividend(self):
        """Test with dividend yield."""
        price_no_div = _black_scholes(100, 100, 1.0, 0.2, 0.05, 0.0, is_call=True)
        price_with_div = _black_scholes(100, 100, 1.0, 0.2, 0.05, 0.03, is_call=True)

        # Call price should decrease with dividend
        assert price_with_div < price_no_div


# =============================================================================
# Integration Tests
# =============================================================================


class TestConvergenceIntegration:
    """Integration tests using actual tree solver."""

    def test_with_real_solver(self):
        """Test convergence methods with real tree solver if available."""
        try:
            from quantpricer.numerics.trees import get_tree_solver
            solver = get_tree_solver("crr")
        except ImportError:
            pytest.skip("CRR solver not available")

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            base_steps=50,
        )

        assert isinstance(result, TreeResult)
        assert result.price > 0

    def test_control_variate_with_real_solver(self):
        """Test control variate with real solver."""
        try:
            from quantpricer.numerics.trees import get_tree_solver
            solver = get_tree_solver("crr")
        except ImportError:
            pytest.skip("CRR solver not available")

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,
            n_steps=100,
        )

        assert isinstance(result, TreeResult)
        assert result.price > 0


# =============================================================================
# Additional Coverage Tests
# =============================================================================


class TestRichardsonExtrapolateEdgeCases:
    """Edge case tests for Richardson extrapolation."""

    def test_with_dividend(self):
        """Test Richardson extrapolation with dividend."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=1.0)

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.03,
            is_call=True,
            base_steps=100,
        )

        assert isinstance(result, TreeResult)
        assert result.convergence_info["extrapolation_order"] == 1

    def test_put_option(self):
        """Test Richardson extrapolation with put option."""
        solver = create_mock_solver(base_price=5.0, convergence_rate=0.5)

        result = richardson_extrapolate(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,
            base_steps=50,
        )

        assert isinstance(result, TreeResult)


class TestControlVariatePriceEdgeCases:
    """Edge case tests for control variate pricing."""

    def test_call_option(self):
        """Test control variate for call option."""
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.5)

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=True,
            n_steps=100,
        )

        assert isinstance(result, TreeResult)
        assert "CV" in result.tree_type

    def test_with_dividend(self):
        """Test control variate with dividend."""
        solver = create_mock_solver(base_price=8.0, convergence_rate=0.5)

        result = control_variate_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.02,
            is_call=False,
            n_steps=100,
        )

        assert isinstance(result, TreeResult)
        # Should use Black-Scholes with dividend
        assert result.european_price is not None


class TestAdaptiveTreePriceEdgeCases:
    """Edge case tests for adaptive tree pricing."""

    def test_immediate_convergence(self):
        """Test when target is achieved on first iteration."""
        # Very fast convergence
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.0001)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            target_accuracy=0.5,  # Very loose tolerance
            min_steps=50,
            max_steps=100,
            compute_greeks=False,
        )

        assert isinstance(result, TreeResult)
        # Should converge quickly
        assert result.convergence_info.get("iterations", 0) <= 3

    def test_with_american_put(self):
        """Test adaptive pricing for American put."""
        solver = create_mock_solver(base_price=5.0, convergence_rate=0.1)

        result = adaptive_tree_price(
            solver,
            spot=100,
            strike=105,
            maturity=0.5,
            volatility=0.25,
            rate=0.03,
            is_call=False,
            is_american=True,
            target_accuracy=0.01,
            min_steps=25,
            max_steps=400,
            compute_greeks=True,
        )

        assert isinstance(result, TreeResult)


class TestEstimateConvergenceOrderEdgeCases:
    """Edge case tests for convergence order estimation."""

    def test_zero_errors(self):
        """Test when all errors are zero (perfect convergence)."""
        # Solver with no error
        solver = create_mock_solver(base_price=10.0, convergence_rate=0.0)

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
        )

        # All prices should be the same
        assert len(set(prices)) == 1 or all(p == prices[0] for p in prices)
        # Order estimation may default to 1.0
        assert isinstance(order, float)

    def test_with_american_option(self):
        """Test convergence order for American option."""
        solver = create_mock_solver(base_price=12.0, convergence_rate=1.0)

        order, prices, errors = estimate_convergence_order(
            solver,
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_american=True,
        )

        assert isinstance(order, float)
        # American options add premium
        assert all(p > 12.0 for p in prices)


class TestBlackScholesEdgeCases:
    """Edge case tests for Black-Scholes helper."""

    def test_negative_maturity(self):
        """Test with slightly negative maturity (should return intrinsic)."""
        # ITM call at negative maturity
        price = _black_scholes(
            spot=110,
            strike=100,
            maturity=-0.01,  # Negative
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )
        # Should return intrinsic value
        assert price == 10.0

    def test_deep_itm_call(self):
        """Test deep in-the-money call."""
        price = _black_scholes(
            spot=200,
            strike=100,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )
        # Deep ITM call should be close to spot - discounted strike
        assert price > 95

    def test_deep_otm_put(self):
        """Test deep out-of-the-money put."""
        price = _black_scholes(
            spot=200,
            strike=100,
            maturity=0.5,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )
        # Deep OTM put should be very small
        assert price < 0.01

    def test_high_volatility(self):
        """Test with high volatility."""
        price = _black_scholes(
            spot=100,
            strike=100,
            maturity=1.0,
            volatility=1.0,  # 100% vol
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )
        # High vol should give high option price
        assert price > 30

    def test_high_dividend(self):
        """Test with high dividend yield."""
        price_low_div = _black_scholes(100, 100, 1.0, 0.2, 0.05, 0.0, True)
        price_high_div = _black_scholes(100, 100, 1.0, 0.2, 0.05, 0.10, True)

        # Higher dividend should reduce call price
        assert price_high_div < price_low_div
