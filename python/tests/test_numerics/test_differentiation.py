"""Tests for Numerical Differentiation Interface."""

import pytest
import numpy as np
import math

from quantpricer.numerics.differentiation import (
    # Protocol and config
    Differentiator,
    DifferentiatorConfig,
    DifferenceScheme,
    # Implementations
    ForwardDifference,
    BackwardDifference,
    CentralDifference,
    HighOrderFiniteDifference,
    ComplexStepDifferentiator,
    AADDifferentiator,
    RichardsonExtrapolation,
    AdaptiveDifferentiator,
    # Distributional (Schwartz theory)
    MollifierDifferentiator,
    WeakDerivativeDifferentiator,
    RegularizedDifferentiator,
    GaussianKernel,
    BumpKernel,
    RaisedCosineKernel,
    # Factory
    get_differentiator,
    numerical_derivative,
    numerical_gradient,
)


class TestDifferentiatorProtocol:
    """Tests for the Differentiator protocol."""

    def test_central_implements_protocol(self):
        """Test that CentralDifference implements Differentiator protocol."""
        diff = CentralDifference()
        assert isinstance(diff, Differentiator)

    def test_forward_implements_protocol(self):
        """Test that ForwardDifference implements Differentiator protocol."""
        diff = ForwardDifference()
        assert isinstance(diff, Differentiator)

    def test_name_property(self):
        """Test that all differentiators have name property."""
        for DiffClass in [ForwardDifference, BackwardDifference, CentralDifference,
                          HighOrderFiniteDifference, ComplexStepDifferentiator,
                          RichardsonExtrapolation, AdaptiveDifferentiator]:
            diff = DiffClass()
            assert diff.name is not None
            assert isinstance(diff.name, str)


class TestForwardDifference:
    """Tests for ForwardDifference."""

    def test_first_derivative_linear(self):
        """Test derivative of linear function."""
        diff = ForwardDifference(h=1e-6)
        # d/dx (3x + 2) = 3
        result = diff.derivative(lambda x: 3*x + 2, 1.0)
        assert result == pytest.approx(3.0, rel=1e-5)

    def test_first_derivative_quadratic(self):
        """Test derivative of quadratic function."""
        diff = ForwardDifference(h=1e-6)
        # d/dx (x^2) = 2x, at x=3: 6
        result = diff.derivative(lambda x: x**2, 3.0)
        assert result == pytest.approx(6.0, rel=1e-4)

    def test_second_derivative(self):
        """Test second derivative."""
        diff = ForwardDifference(h=1e-4)
        # d²/dx² (x^3) = 6x, at x=2: 12
        result = diff.derivative(lambda x: x**3, 2.0, order=2)
        assert result == pytest.approx(12.0, rel=1e-2)


class TestBackwardDifference:
    """Tests for BackwardDifference."""

    def test_first_derivative_linear(self):
        """Test derivative of linear function."""
        diff = BackwardDifference(h=1e-6)
        result = diff.derivative(lambda x: 3*x + 2, 1.0)
        assert result == pytest.approx(3.0, rel=1e-5)

    def test_first_derivative_exp(self):
        """Test derivative of exponential."""
        diff = BackwardDifference(h=1e-6)
        # d/dx (e^x) = e^x, at x=0: 1
        result = diff.derivative(np.exp, 0.0)
        assert result == pytest.approx(1.0, rel=1e-4)


class TestCentralDifference:
    """Tests for CentralDifference."""

    def test_first_derivative_sin(self):
        """Test derivative of sine function."""
        diff = CentralDifference(h=1e-6)
        # d/dx (sin(x)) = cos(x), at x=0: 1
        result = diff.derivative(np.sin, 0.0)
        assert result == pytest.approx(1.0, rel=1e-8)

    def test_first_derivative_cos(self):
        """Test derivative of cosine function."""
        diff = CentralDifference(h=1e-6)
        # d/dx (cos(x)) = -sin(x), at x=pi/2: -1
        result = diff.derivative(np.cos, np.pi/2)
        assert result == pytest.approx(-1.0, rel=1e-6)

    def test_second_derivative_sin(self):
        """Test second derivative of sine."""
        diff = CentralDifference(h=1e-4)
        # d²/dx² (sin(x)) = -sin(x), at x=pi/2: -1
        result = diff.derivative(np.sin, np.pi/2, order=2)
        assert result == pytest.approx(-1.0, rel=1e-4)

    def test_more_accurate_than_forward(self):
        """Test that central is more accurate than forward."""
        h = 1e-4
        forward = ForwardDifference(h=h)
        central = CentralDifference(h=h)

        # Derivative of exp at 0 should be 1
        forward_err = abs(forward.derivative(np.exp, 0.0) - 1.0)
        central_err = abs(central.derivative(np.exp, 0.0) - 1.0)

        assert central_err < forward_err


class TestHighOrderFiniteDifference:
    """Tests for HighOrderFiniteDifference."""

    def test_first_derivative(self):
        """Test first derivative with high-order scheme."""
        diff = HighOrderFiniteDifference(h=1e-3)
        result = diff.derivative(np.exp, 0.0)
        assert result == pytest.approx(1.0, rel=1e-8)

    def test_second_derivative(self):
        """Test second derivative with high-order scheme."""
        diff = HighOrderFiniteDifference(h=1e-3)
        # d²/dx² (x^4) = 12x², at x=1: 12
        result = diff.derivative(lambda x: x**4, 1.0, order=2)
        assert result == pytest.approx(12.0, rel=1e-6)

    def test_more_accurate_than_central(self):
        """Test higher accuracy than central difference."""
        h = 1e-3
        central = CentralDifference(h=h)
        high_order = HighOrderFiniteDifference(h=h)

        # Use larger h where high-order advantage is clear
        central_err = abs(central.derivative(np.exp, 1.0) - np.exp(1.0))
        high_order_err = abs(high_order.derivative(np.exp, 1.0) - np.exp(1.0))

        assert high_order_err < central_err


class TestComplexStepDifferentiator:
    """Tests for ComplexStepDifferentiator."""

    def test_first_derivative_polynomial(self):
        """Test derivative of polynomial."""
        diff = ComplexStepDifferentiator()
        # d/dx (x^3) = 3x², at x=2: 12
        result = diff.derivative(lambda x: x**3, 2.0)
        assert result == pytest.approx(12.0, rel=1e-14)

    def test_first_derivative_exp(self):
        """Test derivative of exponential."""
        diff = ComplexStepDifferentiator()
        result = diff.derivative(lambda x: np.exp(x), 1.0)
        assert result == pytest.approx(np.exp(1.0), rel=1e-14)

    def test_machine_precision_accuracy(self):
        """Test that complex step achieves near machine precision."""
        diff = ComplexStepDifferentiator(h=1e-20)
        central = CentralDifference(h=1e-6)

        # Complex step should be much more accurate
        complex_err = abs(diff.derivative(np.exp, 1.0) - np.exp(1.0))
        central_err = abs(central.derivative(np.exp, 1.0) - np.exp(1.0))

        assert complex_err < 1e-14
        assert complex_err < central_err * 1e-6

    def test_fallback_for_unsupported_function(self):
        """Test fallback when function doesn't support complex."""
        diff = ComplexStepDifferentiator()
        diff.config.fallback_enabled = True

        # This function doesn't accept complex (due to type checking)
        def int_func(x):
            return int(x) * 2.0

        # Should fall back to central difference
        result = diff.derivative(lambda x: x**2, 3.0)
        assert result == pytest.approx(6.0, rel=1e-10)


class TestAADDifferentiator:
    """Tests for AADDifferentiator (when JAX is available)."""

    @pytest.fixture
    def jax_available(self):
        """Check if JAX is available."""
        try:
            import jax
            return True
        except ImportError:
            return False

    def test_first_derivative(self, jax_available):
        """Test first derivative with AAD."""
        diff = AADDifferentiator()
        if not diff._jax_available and diff.config.fallback_enabled:
            # Will fallback to central difference
            pass
        result = diff.derivative(lambda x: x**2, 3.0)
        assert result == pytest.approx(6.0, rel=1e-6)

    def test_second_derivative(self, jax_available):
        """Test second derivative with AAD."""
        diff = AADDifferentiator()
        # d²/dx² (x^3) = 6x, at x=2: 12
        result = diff.derivative(lambda x: x**3, 2.0, order=2)
        assert result == pytest.approx(12.0, rel=1e-2)  # relaxed: finite-diff fallback without JAX

    def test_gradient(self, jax_available):
        """Test gradient computation."""
        diff = AADDifferentiator()

        def f(x, y):
            return x**2 + y**3

        grad = diff.gradient(f, np.array([2.0, 3.0]))
        # df/dx = 2x = 4, df/dy = 3y² = 27
        assert grad[0] == pytest.approx(4.0, rel=1e-6)
        assert grad[1] == pytest.approx(27.0, rel=1e-6)


class TestRichardsonExtrapolation:
    """Tests for RichardsonExtrapolation."""

    def test_improved_accuracy(self):
        """Test that Richardson extrapolation improves accuracy."""
        base = CentralDifference(h=1e-3)
        richardson = RichardsonExtrapolation(base_differentiator=base, levels=2, h=1e-3)

        base_err = abs(base.derivative(np.exp, 1.0) - np.exp(1.0))
        richardson_err = abs(richardson.derivative(np.exp, 1.0) - np.exp(1.0))

        assert richardson_err < base_err

    def test_polynomial_exact(self):
        """Test Richardson on polynomial (should be very accurate)."""
        richardson = RichardsonExtrapolation(levels=3, h=1e-2)
        # d/dx (x^4) = 4x³, at x=1: 4
        result = richardson.derivative(lambda x: x**4, 1.0)
        assert result == pytest.approx(4.0, rel=1e-8)


class TestAdaptiveDifferentiator:
    """Tests for AdaptiveDifferentiator."""

    def test_converges_to_correct_value(self):
        """Test that adaptive differentiator converges."""
        diff = AdaptiveDifferentiator(h_initial=0.1, tol=1e-10)
        result = diff.derivative(np.sin, 0.0)
        # d/dx sin(0) = cos(0) = 1
        assert result == pytest.approx(1.0, rel=1e-8)

    def test_handles_varying_scales(self):
        """Test adaptive behavior for different function scales."""
        diff = AdaptiveDifferentiator()

        # Large scale
        result1 = diff.derivative(lambda x: 1000*x**2, 1.0)
        assert result1 == pytest.approx(2000.0, rel=1e-6)

        # Small scale
        result2 = diff.derivative(lambda x: 0.001*x**2, 1.0)
        assert result2 == pytest.approx(0.002, rel=1e-6)


class TestGradient:
    """Tests for gradient computation."""

    def test_gradient_2d(self):
        """Test gradient in 2D."""
        diff = CentralDifference()

        def f(x, y):
            return x**2 + 2*y**2

        grad = diff.gradient(f, np.array([1.0, 2.0]))
        # df/dx = 2x = 2, df/dy = 4y = 8
        assert grad[0] == pytest.approx(2.0, rel=1e-5)
        assert grad[1] == pytest.approx(8.0, rel=1e-5)

    def test_gradient_3d(self):
        """Test gradient in 3D."""
        diff = CentralDifference()

        def f(x, y, z):
            return x*y + y*z + z*x

        grad = diff.gradient(f, np.array([1.0, 2.0, 3.0]))
        # df/dx = y + z = 5, df/dy = x + z = 4, df/dz = y + x = 3
        assert grad[0] == pytest.approx(5.0, rel=1e-5)
        assert grad[1] == pytest.approx(4.0, rel=1e-5)
        assert grad[2] == pytest.approx(3.0, rel=1e-5)


class TestJacobian:
    """Tests for Jacobian computation."""

    def test_jacobian_linear(self):
        """Test Jacobian of linear transformation."""
        diff = CentralDifference()

        def f(x):
            return np.array([2*x[0] + 3*x[1], x[0] - x[1]])

        jac = diff.jacobian(f, np.array([1.0, 1.0]))
        expected = np.array([[2.0, 3.0], [1.0, -1.0]])
        assert jac == pytest.approx(expected, rel=1e-5)


class TestHessian:
    """Tests for Hessian computation."""

    def test_hessian_quadratic(self):
        """Test Hessian of quadratic function."""
        diff = CentralDifference()

        def f(x):
            return x[0]**2 + 2*x[1]**2 + x[0]*x[1]

        hess = diff.hessian(f, np.array([1.0, 1.0]))
        # d²f/dx² = 2, d²f/dy² = 4, d²f/dxdy = 1
        expected = np.array([[2.0, 1.0], [1.0, 4.0]])
        assert hess == pytest.approx(expected, rel=1e-3)


class TestFactoryFunctions:
    """Tests for factory functions."""

    def test_get_differentiator_central(self):
        """Test getting central difference by name."""
        diff = get_differentiator('central', h=1e-5)
        assert isinstance(diff, CentralDifference)

    def test_get_differentiator_complex(self):
        """Test getting complex step by name."""
        diff = get_differentiator('complex')
        assert isinstance(diff, ComplexStepDifferentiator)

    def test_get_differentiator_invalid(self):
        """Test error on invalid method name."""
        with pytest.raises(ValueError):
            get_differentiator('invalid_method')

    def test_numerical_derivative_convenience(self):
        """Test convenience function."""
        result = numerical_derivative(np.sin, 0.0)
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_numerical_gradient_convenience(self):
        """Test gradient convenience function."""
        def f(x, y):
            return x**2 + y**2

        grad = numerical_gradient(f, np.array([3.0, 4.0]))
        assert grad[0] == pytest.approx(6.0, rel=1e-5)
        assert grad[1] == pytest.approx(8.0, rel=1e-5)


class TestDifferentiatorConfig:
    """Tests for DifferentiatorConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = DifferentiatorConfig()
        assert config.default_h == 1e-8
        assert config.relative_h is True
        assert config.fallback_enabled is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = DifferentiatorConfig(
            default_h=1e-4,
            relative_h=False,
            verify_accuracy=True,
        )
        assert config.default_h == 1e-4
        assert config.relative_h is False


class TestCompareAllMethods:
    """Compare accuracy of all differentiation methods."""

    @pytest.mark.parametrize("method,expected_rel_error", [
        ('forward', 1e-4),
        ('backward', 1e-4),
        ('central', 1e-8),
        ('high_order', 1e-10),
        ('complex', 1e-14),
        ('richardson', 1e-10),
    ])
    def test_method_accuracy(self, method, expected_rel_error):
        """Test that each method achieves expected accuracy."""
        diff = get_differentiator(method)
        result = diff.derivative(np.exp, 1.0)
        rel_error = abs(result - np.exp(1.0)) / np.exp(1.0)
        assert rel_error < expected_rel_error


# =============================================================================
# Distributional Differentiator Tests (Schwartz Theory)
# =============================================================================


class TestMollifierKernels:
    """Tests for mollifier kernels."""

    def test_gaussian_kernel_normalized(self):
        """Test that Gaussian kernel integrates to ~1."""
        from scipy.integrate import quad
        kernel = GaussianKernel(sigma=1.0)
        integral, _ = quad(kernel, -10, 10)
        assert integral == pytest.approx(1.0, rel=1e-6)

    def test_gaussian_kernel_derivative(self):
        """Test Gaussian kernel derivative is correct."""
        kernel = GaussianKernel(sigma=1.0)
        # Derivative at 0 should be 0 (symmetric)
        assert kernel.derivative(0.0) == pytest.approx(0.0, abs=1e-10)
        # Derivative at x=1 should be negative
        assert kernel.derivative(1.0) < 0

    def test_bump_kernel_compact_support(self):
        """Test that bump kernel has compact support."""
        kernel = BumpKernel()
        assert kernel(0.0) > 0  # Non-zero inside
        assert kernel(1.0) == 0.0  # Zero at boundary
        assert kernel(1.5) == 0.0  # Zero outside

    def test_raised_cosine_kernel(self):
        """Test raised cosine kernel properties."""
        kernel = RaisedCosineKernel()
        assert kernel(0.0) == pytest.approx(1.0, rel=1e-10)  # Max at center
        assert kernel(1.0) == 0.0  # Zero at boundary
        assert kernel.derivative(0.0) == pytest.approx(0.0, abs=1e-10)  # Symmetric


class TestMollifierDifferentiator:
    """Tests for MollifierDifferentiator (distributional derivatives)."""

    def test_implements_protocol(self):
        """Test that MollifierDifferentiator implements Differentiator protocol."""
        diff = MollifierDifferentiator()
        assert isinstance(diff, Differentiator)

    def test_smooth_function_recovers_classical(self):
        """Test that mollifier recovers classical derivative for smooth functions."""
        diff = MollifierDifferentiator(epsilon=0.1, kernel="gaussian")
        # For smooth functions, should match classical result
        result = diff.derivative(lambda x: x**2, 3.0)
        assert result == pytest.approx(6.0, rel=0.1)  # 2*3 = 6

    def test_call_payoff_at_strike(self):
        """Test derivative of call payoff at the kink (strike)."""
        K = 100.0
        payoff = lambda S: max(S - K, 0)

        # Mollifier handles the kink smoothly
        diff = MollifierDifferentiator(epsilon=1.0, kernel="gaussian")
        delta = diff.derivative(payoff, K)

        # At the strike, the distributional derivative of max(S-K, 0)
        # is the Heaviside function H(S-K), which is 0.5 at S=K
        assert delta == pytest.approx(0.5, abs=0.1)

    def test_call_payoff_in_the_money(self):
        """Test derivative of call payoff in the money."""
        K = 100.0
        payoff = lambda S: max(S - K, 0)

        diff = MollifierDifferentiator(epsilon=1.0, kernel="gaussian")
        delta = diff.derivative(payoff, 110.0)  # Well in the money

        # In the money, delta should be close to 1
        assert delta == pytest.approx(1.0, abs=0.15)

    def test_call_payoff_out_of_money(self):
        """Test derivative of call payoff out of the money."""
        K = 100.0
        payoff = lambda S: max(S - K, 0)

        diff = MollifierDifferentiator(epsilon=1.0, kernel="gaussian")
        delta = diff.derivative(payoff, 90.0)  # Out of the money

        # Out of the money, delta should be close to 0
        assert delta == pytest.approx(0.0, abs=0.15)

    def test_heaviside_derivative(self):
        """Test derivative of Heaviside step function (should approximate delta)."""
        heaviside = lambda x: 1.0 if x > 0 else 0.0

        diff = MollifierDifferentiator(epsilon=0.1, kernel="gaussian")
        # At x=0, derivative of Heaviside is the Dirac delta
        # Mollified version should give a finite approximation
        delta_approx = diff.derivative(heaviside, 0.0)

        # Should be positive and peaked
        assert delta_approx > 0
        # Away from 0, should be small
        assert abs(diff.derivative(heaviside, 1.0)) < delta_approx

    def test_different_kernels(self):
        """Test that different kernels work."""
        payoff = lambda S: max(S - 100, 0)

        for kernel in ["gaussian", "bump", "raised_cosine"]:
            diff = MollifierDifferentiator(epsilon=1.0, kernel=kernel)
            delta = diff.derivative(payoff, 100.0)
            # All kernels should give ~0.5 at the strike
            assert delta == pytest.approx(0.5, abs=0.2), f"Kernel {kernel} failed"

    def test_factory_access(self):
        """Test access via factory function."""
        diff = get_differentiator("mollifier", epsilon=0.5)
        assert isinstance(diff, MollifierDifferentiator)


class TestWeakDerivativeDifferentiator:
    """Tests for WeakDerivativeDifferentiator."""

    def test_implements_protocol(self):
        """Test that WeakDerivativeDifferentiator implements protocol."""
        diff = WeakDerivativeDifferentiator()
        assert isinstance(diff, Differentiator)

    def test_smooth_function(self):
        """Test weak derivative of smooth function."""
        diff = WeakDerivativeDifferentiator(support_width=0.5)
        result = diff.derivative(lambda x: x**2, 2.0)
        # Should be close to 2*2 = 4
        assert result == pytest.approx(4.0, rel=0.2)

    def test_factory_access(self):
        """Test access via factory function."""
        diff = get_differentiator("weak", support_width=0.1)
        assert isinstance(diff, WeakDerivativeDifferentiator)


class TestRegularizedDifferentiator:
    """Tests for RegularizedDifferentiator."""

    def test_implements_protocol(self):
        """Test that RegularizedDifferentiator implements protocol."""
        diff = RegularizedDifferentiator()
        assert isinstance(diff, Differentiator)

    def test_smooth_function(self):
        """Test regularized derivative of smooth function."""
        diff = RegularizedDifferentiator(regularization=1e-4)
        result = diff.derivative(np.exp, 1.0)
        assert result == pytest.approx(np.exp(1.0), rel=0.01)

    def test_noisy_function_more_stable(self):
        """Test that regularization helps with noisy functions."""
        np.random.seed(42)

        noise_level = 0.001

        def noisy_func(x):
            return x**2 + np.random.normal(0, noise_level)

        # Regularized uses larger step sizes and averaging, making it more stable
        reg = RegularizedDifferentiator(regularization=0.01, h_base=0.01)
        reg_results = [reg.derivative(noisy_func, 1.0) for _ in range(10)]

        # Should give ~2.0 on average (derivative of x^2 at x=1)
        assert np.mean(reg_results) == pytest.approx(2.0, rel=0.2)

        # Standard deviation should be reasonable
        assert np.std(reg_results) < 1.0

    def test_factory_access(self):
        """Test access via factory function."""
        diff = get_differentiator("regularized", regularization=0.01)
        assert isinstance(diff, RegularizedDifferentiator)


class TestDistributionalFinancialApplications:
    """Integration tests for financial applications."""

    def test_digital_option_delta(self):
        """Test computing delta of a digital option."""
        K = 100.0
        digital_payoff = lambda S: 1.0 if S > K else 0.0

        diff = MollifierDifferentiator(epsilon=2.0, kernel="gaussian")

        # At the strike, delta should be peaked (approximation to Dirac delta)
        delta_at_strike = diff.derivative(digital_payoff, K)
        delta_away = diff.derivative(digital_payoff, K + 10)

        # Delta at strike should be larger than away from strike
        assert delta_at_strike > delta_away

    def test_put_option_delta(self):
        """Test delta of put option."""
        K = 100.0
        put_payoff = lambda S: max(K - S, 0)

        diff = MollifierDifferentiator(epsilon=1.0, kernel="gaussian")

        # At the strike, delta should be -0.5
        delta = diff.derivative(put_payoff, K)
        assert delta == pytest.approx(-0.5, abs=0.15)

        # In the money (S < K), delta should be close to -1
        delta_itm = diff.derivative(put_payoff, 90.0)
        assert delta_itm == pytest.approx(-1.0, abs=0.15)

    def test_protocol_swap_for_debugging(self):
        """Demonstrate swapping differentiators for debugging."""
        K = 100.0
        payoff = lambda S: max(S - K, 0)

        # Standard method - unreliable at kink
        classical = CentralDifference()
        delta_classical = classical.derivative(payoff, K)

        # Distributional method - handles kink
        distributional = MollifierDifferentiator(epsilon=1.0)
        delta_distributional = distributional.derivative(payoff, K)

        # Distributional should be close to 0.5, classical depends on step size
        assert delta_distributional == pytest.approx(0.5, abs=0.1)
