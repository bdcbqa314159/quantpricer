"""Tests for Numerical Integration Interface."""

import pytest
import numpy as np
import math

from quantpricer.numerics.integration import (
    # Protocol and config
    Integrator,
    IntegratorConfig,
    IntegrationResult,
    IntegrationMethod,
    # Implementations
    GaussLegendreIntegrator,
    GaussLaguerreIntegrator,
    GaussHermiteIntegrator,
    SimpsonIntegrator,
    TrapezoidalIntegrator,
    MonteCarloIntegrator,
    AdaptiveIntegrator,
    RombergIntegrator,
    GaussKronrodIntegrator,
    CompositeIntegrator,
    # Factory
    get_integrator,
    numerical_integral,
    # Legacy function (still supported)
    integrate,
)


class TestIntegratorProtocol:
    """Tests for the Integrator protocol."""

    def test_gauss_legendre_implements_protocol(self):
        """Test that GaussLegendreIntegrator implements Integrator protocol."""
        integrator = GaussLegendreIntegrator()
        assert isinstance(integrator, Integrator)

    def test_adaptive_implements_protocol(self):
        """Test that AdaptiveIntegrator implements Integrator protocol."""
        integrator = AdaptiveIntegrator()
        assert isinstance(integrator, Integrator)

    def test_name_property(self):
        """Test that all integrators have name property."""
        for IntClass in [GaussLegendreIntegrator, SimpsonIntegrator,
                         TrapezoidalIntegrator, MonteCarloIntegrator,
                         AdaptiveIntegrator, RombergIntegrator]:
            integrator = IntClass()
            assert integrator.name is not None
            assert isinstance(integrator.name, str)


class TestIntegrationResult:
    """Tests for IntegrationResult dataclass."""

    def test_basic_result(self):
        """Test basic result creation."""
        result = IntegrationResult(value=0.333)
        assert result.value == pytest.approx(0.333)
        assert result.error is None
        assert result.converged is True

    def test_result_with_error(self):
        """Test result with error estimate."""
        result = IntegrationResult(value=1.0, error=1e-10, n_evals=100)
        assert result.error == pytest.approx(1e-10)
        assert result.n_evals == 100

    def test_result_repr(self):
        """Test string representation."""
        result = IntegrationResult(value=1.0, error=1e-10)
        repr_str = repr(result)
        assert "value=" in repr_str
        assert "error=" in repr_str


class TestGaussLegendreIntegrator:
    """Tests for GaussLegendreIntegrator."""

    def test_polynomial_exact(self):
        """Test that Gauss-Legendre is exact for polynomials."""
        integrator = GaussLegendreIntegrator(n_points=4)
        # Should be exact for polynomial of degree up to 2n-1 = 7
        result = integrator.integrate(lambda x: x**6, -1, 1)
        # ∫x⁶dx from -1 to 1 = 2/7
        assert result.value == pytest.approx(2/7, rel=1e-10)

    def test_quadratic(self):
        """Test integral of x²."""
        integrator = GaussLegendreIntegrator(n_points=32)
        result = integrator.integrate(lambda x: x**2, 0, 1)
        # ∫x²dx from 0 to 1 = 1/3
        assert result.value == pytest.approx(1/3, rel=1e-10)

    def test_exponential(self):
        """Test integral of exponential."""
        integrator = GaussLegendreIntegrator(n_points=64)
        result = integrator.integrate(np.exp, 0, 1)
        # ∫e^x dx from 0 to 1 = e - 1
        assert result.value == pytest.approx(np.e - 1, rel=1e-12)

    def test_n_evals_returned(self):
        """Test that n_evals is returned."""
        integrator = GaussLegendreIntegrator(n_points=32)
        result = integrator.integrate(lambda x: x, 0, 1)
        assert result.n_evals == 32


class TestGaussLaguerreIntegrator:
    """Tests for GaussLaguerreIntegrator."""

    def test_implements_protocol(self):
        """Test that GaussLaguerreIntegrator implements Integrator protocol."""
        integrator = GaussLaguerreIntegrator()
        assert isinstance(integrator, Integrator)

    def test_name_property(self):
        """Test name property."""
        integrator = GaussLaguerreIntegrator(n_points=32)
        assert "Gauss-Laguerre" in integrator.name
        assert "32" in integrator.name

    def test_gamma_function_integral(self):
        """Test integral of x^n * exp(-x) which equals n!."""
        integrator = GaussLaguerreIntegrator(n_points=64)
        # ∫x² * exp(-x) dx from 0 to ∞ = Γ(3) = 2! = 2
        result = integrator.integrate_weighted(lambda x: x**2, scale=1.0)
        assert result.value == pytest.approx(2.0, rel=1e-10)

    def test_gamma_function_higher_order(self):
        """Test Gamma(5) = 4! = 24."""
        integrator = GaussLaguerreIntegrator(n_points=64)
        # ∫x⁴ * exp(-x) dx from 0 to ∞ = Γ(5) = 4! = 24
        result = integrator.integrate_weighted(lambda x: x**4, scale=1.0)
        assert result.value == pytest.approx(24.0, rel=1e-8)

    def test_integrate_to_infinity(self):
        """Test semi-infinite integration."""
        integrator = GaussLaguerreIntegrator(n_points=64)
        # ∫exp(-x) dx from 0 to ∞ = 1
        result = integrator.integrate_to_infinity(lambda x: np.exp(-x), a=0)
        assert result.value == pytest.approx(1.0, rel=1e-6)

    def test_n_evals_returned(self):
        """Test that n_evals is returned."""
        integrator = GaussLaguerreIntegrator(n_points=32)
        result = integrator.integrate_weighted(lambda x: x, scale=1.0)
        assert result.n_evals == 32


class TestGaussHermiteIntegrator:
    """Tests for GaussHermiteIntegrator."""

    def test_implements_protocol(self):
        """Test that GaussHermiteIntegrator implements Integrator protocol."""
        integrator = GaussHermiteIntegrator()
        assert isinstance(integrator, Integrator)

    def test_name_property(self):
        """Test name property."""
        integrator = GaussHermiteIntegrator(n_points=32)
        assert "Gauss-Hermite" in integrator.name
        assert "32" in integrator.name

    def test_gaussian_integral(self):
        """Test integral of exp(-x²)."""
        integrator = GaussHermiteIntegrator(n_points=64)
        # ∫exp(-x²) dx from -∞ to ∞ = √π
        # integrate_weighted computes ∫f(x)*exp(-x²)dx, so f=1
        result = integrator.integrate_weighted(lambda x: 1.0)
        assert result.value == pytest.approx(math.sqrt(math.pi), rel=1e-12)

    def test_even_moment(self):
        """Test integral of x² * exp(-x²)."""
        integrator = GaussHermiteIntegrator(n_points=64)
        # ∫x² * exp(-x²) dx from -∞ to ∞ = √π/2
        result = integrator.integrate_weighted(lambda x: x**2)
        assert result.value == pytest.approx(math.sqrt(math.pi) / 2, rel=1e-10)

    def test_odd_moment_zero(self):
        """Test that odd moments are zero by symmetry."""
        integrator = GaussHermiteIntegrator(n_points=64)
        # ∫x * exp(-x²) dx from -∞ to ∞ = 0 (odd function)
        result = integrator.integrate_weighted(lambda x: x)
        assert result.value == pytest.approx(0.0, abs=1e-14)

    def test_expectation_normal_mean(self):
        """Test E[X] = mean for normal distribution."""
        integrator = GaussHermiteIntegrator(n_points=32)
        mean, std = 5.0, 2.0
        result = integrator.expectation_normal(lambda x: x, mean=mean, std=std)
        assert result.value == pytest.approx(mean, rel=1e-10)

    def test_expectation_normal_variance(self):
        """Test E[X²] - E[X]² = variance for normal distribution."""
        integrator = GaussHermiteIntegrator(n_points=32)
        mean, std = 3.0, 1.5
        # E[X²]
        result_x2 = integrator.expectation_normal(lambda x: x**2, mean=mean, std=std)
        # E[(X-μ)²] = E[X²] - μ²
        variance = result_x2.value - mean**2
        assert variance == pytest.approx(std**2, rel=1e-10)

    def test_expectation_normal_standard(self):
        """Test E[X²] = 1 for standard normal."""
        integrator = GaussHermiteIntegrator(n_points=32)
        result = integrator.expectation_normal(lambda x: x**2, mean=0.0, std=1.0)
        assert result.value == pytest.approx(1.0, rel=1e-10)

    def test_n_evals_returned(self):
        """Test that n_evals is returned."""
        integrator = GaussHermiteIntegrator(n_points=32)
        result = integrator.expectation_normal(lambda x: x, mean=0, std=1)
        assert result.n_evals == 32


class TestSimpsonIntegrator:
    """Tests for SimpsonIntegrator."""

    def test_quadratic(self):
        """Test integral of x² (Simpson should be exact for degree ≤ 3)."""
        integrator = SimpsonIntegrator(n_intervals=2)
        result = integrator.integrate(lambda x: x**2, 0, 1)
        assert result.value == pytest.approx(1/3, rel=1e-10)

    def test_cubic_exact(self):
        """Test that Simpson is exact for cubics."""
        integrator = SimpsonIntegrator(n_intervals=2)
        result = integrator.integrate(lambda x: x**3, 0, 1)
        # ∫x³dx from 0 to 1 = 1/4
        assert result.value == pytest.approx(0.25, rel=1e-10)

    def test_sine(self):
        """Test integral of sine."""
        integrator = SimpsonIntegrator(n_intervals=100)
        result = integrator.integrate(np.sin, 0, np.pi)
        # ∫sin(x)dx from 0 to π = 2
        assert result.value == pytest.approx(2.0, rel=1e-6)

    def test_ensures_even_intervals(self):
        """Test that odd intervals are converted to even."""
        integrator = SimpsonIntegrator(n_intervals=99)
        assert integrator.n_intervals == 100


class TestTrapezoidalIntegrator:
    """Tests for TrapezoidalIntegrator."""

    def test_linear_exact(self):
        """Test that trapezoidal is exact for linear functions."""
        integrator = TrapezoidalIntegrator(n_intervals=1)
        result = integrator.integrate(lambda x: 2*x + 1, 0, 1)
        # ∫(2x+1)dx from 0 to 1 = 2
        assert result.value == pytest.approx(2.0, rel=1e-10)

    def test_periodic_function(self):
        """Test integral of sine (periodic)."""
        integrator = TrapezoidalIntegrator(n_intervals=100)
        # Trapezoidal is excellent for periodic functions on full period
        result = integrator.integrate(np.sin, 0, 2*np.pi)
        assert result.value == pytest.approx(0.0, abs=1e-10)


class TestMonteCarloIntegrator:
    """Tests for MonteCarloIntegrator."""

    def test_simple_integral(self):
        """Test simple integral with MC."""
        integrator = MonteCarloIntegrator(n_samples=100000, seed=42)
        result = integrator.integrate(lambda x: x**2, 0, 1)
        # ∫x²dx from 0 to 1 = 1/3
        assert result.value == pytest.approx(1/3, rel=0.01)

    def test_returns_error_estimate(self):
        """Test that MC returns error estimate."""
        integrator = MonteCarloIntegrator(n_samples=10000, seed=42)
        result = integrator.integrate(lambda x: x, 0, 1)
        assert result.error is not None
        assert result.error > 0

    def test_error_decreases_with_samples(self):
        """Test that error decreases with more samples."""
        integrator1 = MonteCarloIntegrator(n_samples=1000, seed=42)
        integrator2 = MonteCarloIntegrator(n_samples=100000, seed=42)

        result1 = integrator1.integrate(lambda x: x**2, 0, 1)
        result2 = integrator2.integrate(lambda x: x**2, 0, 1)

        assert result2.error < result1.error

    def test_multidimensional(self):
        """Test multi-dimensional MC integration."""
        integrator = MonteCarloIntegrator(n_samples=100000, seed=42)
        # ∫∫ x*y dx dy from 0 to 1 = 1/4
        bounds = [(0, 1), (0, 1)]
        result = integrator.integrate_nd(lambda v: v[0] * v[1], bounds)
        assert result.value == pytest.approx(0.25, rel=0.02)


class TestAdaptiveIntegrator:
    """Tests for AdaptiveIntegrator."""

    def test_smooth_function(self):
        """Test adaptive on smooth function."""
        integrator = AdaptiveIntegrator(tol=1e-10)
        result = integrator.integrate(np.exp, 0, 1)
        assert result.value == pytest.approx(np.e - 1, rel=1e-10)
        assert result.error is not None
        assert result.error < 1e-10

    def test_oscillatory_function(self):
        """Test adaptive on oscillatory function."""
        integrator = AdaptiveIntegrator(tol=1e-8)
        result = integrator.integrate(lambda x: np.sin(10*x), 0, np.pi)
        # ∫sin(10x)dx from 0 to π = (1 - cos(10π))/10 = 0
        assert result.value == pytest.approx(0.0, abs=1e-7)

    def test_integrable_singularity(self):
        """Test adaptive on function with integrable singularity."""
        integrator = AdaptiveIntegrator(tol=1e-6)
        # ∫1/√x dx from 0 to 1 = 2
        result = integrator.integrate(lambda x: 1/np.sqrt(x) if x > 0 else 0, 1e-10, 1)
        # Exclude 0 to avoid division issues
        assert result.value == pytest.approx(2.0, rel=1e-4)

    def test_semi_infinite_to_infinity(self):
        """Test integration to infinity."""
        integrator = AdaptiveIntegrator(tol=1e-8)
        # ∫e^(-x) dx from 0 to ∞ = 1
        result = integrator.integrate_to_infinity(lambda x: np.exp(-x), 0)
        assert result.value == pytest.approx(1.0, rel=1e-6)


class TestRombergIntegrator:
    """Tests for RombergIntegrator."""

    def test_exponential(self):
        """Test Romberg on exponential."""
        integrator = RombergIntegrator(max_steps=10, tol=1e-12)
        result = integrator.integrate(np.exp, 0, 1)
        assert result.value == pytest.approx(np.e - 1, rel=1e-10)

    def test_polynomial(self):
        """Test Romberg on polynomial."""
        integrator = RombergIntegrator(max_steps=8)
        result = integrator.integrate(lambda x: x**5, 0, 1)
        # ∫x⁵dx from 0 to 1 = 1/6
        assert result.value == pytest.approx(1/6, rel=1e-10)

    def test_convergence_flag(self):
        """Test convergence flag is set."""
        integrator = RombergIntegrator(max_steps=15, tol=1e-12)
        result = integrator.integrate(np.sin, 0, np.pi)
        assert result.converged is True


class TestGaussKronrodIntegrator:
    """Tests for GaussKronrodIntegrator."""

    def test_cubic(self):
        """Test Gauss-Kronrod on cubic."""
        integrator = GaussKronrodIntegrator(n_gauss=15)
        result = integrator.integrate(lambda x: x**3, 0, 1)
        assert result.value == pytest.approx(0.25, rel=1e-10)

    def test_error_estimate(self):
        """Test that error estimate is provided."""
        integrator = GaussKronrodIntegrator()
        result = integrator.integrate(np.exp, 0, 1)
        assert result.error is not None


class TestCompositeIntegrator:
    """Tests for CompositeIntegrator."""

    def test_with_split_points(self):
        """Test composite with explicit split points."""
        base = GaussLegendreIntegrator(n_points=16)
        integrator = CompositeIntegrator(
            base_integrator=base,
            split_points=[0.5],
        )
        result = integrator.integrate(lambda x: x**2, 0, 1)
        assert result.value == pytest.approx(1/3, rel=1e-10)

    def test_with_intervals(self):
        """Test composite with uniform intervals."""
        base = SimpsonIntegrator(n_intervals=10)
        integrator = CompositeIntegrator(
            base_integrator=base,
            n_intervals=5,
        )
        result = integrator.integrate(np.exp, 0, 1)
        assert result.value == pytest.approx(np.e - 1, rel=1e-8)


class TestFactoryFunctions:
    """Tests for factory functions."""

    def test_get_integrator_gauss(self):
        """Test getting Gauss-Legendre by name."""
        integrator = get_integrator('gauss_legendre', n_points=32)
        assert isinstance(integrator, GaussLegendreIntegrator)

    def test_get_integrator_simpson(self):
        """Test getting Simpson by name."""
        integrator = get_integrator('simpson')
        assert isinstance(integrator, SimpsonIntegrator)

    def test_get_integrator_adaptive(self):
        """Test getting adaptive by name."""
        integrator = get_integrator('adaptive', tol=1e-12)
        assert isinstance(integrator, AdaptiveIntegrator)

    def test_get_integrator_mc(self):
        """Test getting Monte Carlo by alias."""
        integrator = get_integrator('mc', n_samples=1000)
        assert isinstance(integrator, MonteCarloIntegrator)

    def test_get_integrator_invalid(self):
        """Test error on invalid method name."""
        with pytest.raises(ValueError):
            get_integrator('invalid_method')

    def test_numerical_integral_convenience(self):
        """Test convenience function."""
        result = numerical_integral(lambda x: x**2, 0, 1)
        assert result == pytest.approx(1/3, rel=1e-8)

    def test_numerical_integral_with_method(self):
        """Test convenience function with method."""
        result = numerical_integral(lambda x: x**2, 0, 1, method='simpson')
        assert result == pytest.approx(1/3, rel=1e-6)


class TestLegacyFunctions:
    """Tests for backward-compatible legacy functions."""

    def test_integrate_adaptive(self):
        """Test legacy integrate function."""
        result = integrate(lambda x: x**2, 0, 1, method='adaptive')
        assert result.value == pytest.approx(1/3, rel=1e-10)

    def test_integrate_simpson(self):
        """Test legacy integrate with Simpson."""
        result = integrate(lambda x: x**2, 0, 1, method='simpson')
        assert result.value == pytest.approx(1/3, rel=1e-4)

    def test_integrate_gauss(self):
        """Test legacy integrate with Gauss."""
        result = integrate(lambda x: x**2, 0, 1, method='gauss')
        assert result.value == pytest.approx(1/3, rel=1e-6)

    def test_integrate_invalid_method(self):
        """Test legacy integrate with invalid method."""
        with pytest.raises(ValueError, match="Unknown method"):
            integrate(lambda x: x**2, 0, 1, method='invalid_method')


class TestIntegrateSemiInfinite:
    """Tests for integrate_semi_infinite function."""

    def test_semi_infinite_exponential_decay(self):
        """Test semi-infinite integration with exponential decay."""
        from quantpricer.numerics.integration.api import integrate_semi_infinite
        # ∫e^(-x) dx from 0 to ∞ = 1
        result = integrate_semi_infinite(lambda x: np.exp(-x), a=0)
        assert result.value == pytest.approx(1.0, rel=1e-6)

    def test_semi_infinite_from_nonzero(self):
        """Test semi-infinite integration starting from non-zero."""
        from quantpricer.numerics.integration.api import integrate_semi_infinite
        # ∫e^(-x) dx from 1 to ∞ = e^(-1)
        result = integrate_semi_infinite(lambda x: np.exp(-x), a=1)
        assert result.value == pytest.approx(np.exp(-1), rel=1e-6)

    def test_semi_infinite_gaussian_tail(self):
        """Test semi-infinite integration of Gaussian tail."""
        from quantpricer.numerics.integration.api import integrate_semi_infinite
        # ∫x*e^(-x²) dx from 0 to ∞ = 1/2
        result = integrate_semi_infinite(lambda x: x * np.exp(-x**2), a=0)
        assert result.value == pytest.approx(0.5, rel=1e-6)


class TestIntegratorUsage:
    """Tests demonstrating proper integrator usage."""

    def test_gauss_legendre_integrator(self):
        """Test GaussLegendreIntegrator usage."""
        integrator = GaussLegendreIntegrator(n_points=32)
        result = integrator.integrate(lambda x: x**2, 0, 1)
        assert result.value == pytest.approx(1/3, rel=1e-10)
        # Returns IntegrationResult with metadata
        assert result.n_evals == 32

    def test_gauss_hermite_integrator(self):
        """Test GaussHermiteIntegrator for normal expectations."""
        hermite_integrator = GaussHermiteIntegrator(n_points=32)
        result = hermite_integrator.expectation_normal(lambda x: x**2, mean=0, std=1)
        assert result.value == pytest.approx(1.0, rel=1e-8)


class TestIntegratorConfig:
    """Tests for IntegratorConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = IntegratorConfig()
        assert config.default_tol == 1e-10
        assert config.max_evals == 1000

    def test_custom_config(self):
        """Test custom configuration."""
        config = IntegratorConfig(
            default_tol=1e-8,
            max_evals=500,
        )
        assert config.default_tol == 1e-8
        assert config.max_evals == 500


class TestCompareAllMethods:
    """Compare accuracy and performance of all integration methods."""

    @pytest.mark.parametrize("method", [
        'gauss_legendre', 'simpson', 'trapezoidal', 'adaptive', 'romberg',
    ])
    def test_all_methods_correct(self, method):
        """Test that all methods compute correct integral."""
        integrator = get_integrator(method)
        result = integrator.integrate(lambda x: x**2, 0, 1)
        assert result.value == pytest.approx(1/3, rel=0.01)

    def test_method_comparison_accuracy(self):
        """Compare accuracy of different methods."""
        methods = ['simpson', 'gauss_legendre', 'adaptive', 'romberg']
        errors = {}

        for method in methods:
            integrator = get_integrator(method)
            result = integrator.integrate(np.exp, 0, 1)
            errors[method] = abs(result.value - (np.e - 1))

        # Adaptive and Gauss-Legendre should be most accurate
        assert errors['adaptive'] < 1e-10
        assert errors['gauss_legendre'] < 1e-10


class TestSpecialCases:
    """Tests for special integration cases."""

    def test_zero_width_interval(self):
        """Test integral over zero-width interval."""
        integrator = GaussLegendreIntegrator()
        result = integrator.integrate(lambda x: x**2, 1, 1)
        assert result.value == pytest.approx(0.0, abs=1e-15)

    def test_reversed_limits(self):
        """Test integral with reversed limits."""
        integrator = AdaptiveIntegrator()
        result1 = integrator.integrate(lambda x: x, 0, 1)
        result2 = integrator.integrate(lambda x: x, 1, 0)
        assert result1.value == pytest.approx(-result2.value, rel=1e-10)

    def test_narrow_peak(self):
        """Test integral of narrow Gaussian peak."""
        def narrow_peak(x):
            return np.exp(-100 * (x - 0.5)**2)

        integrator = AdaptiveIntegrator(tol=1e-8)
        result = integrator.integrate(narrow_peak, 0, 1)
        # Should be approximately sqrt(π/100) ≈ 0.177
        expected = np.sqrt(np.pi / 100)
        assert result.value == pytest.approx(expected, rel=0.01)


class TestIntegrationTypes:
    """Tests for integration types module."""

    def test_integration_method_enum(self):
        """Test IntegrationMethod enum values."""
        assert IntegrationMethod.GAUSS_LEGENDRE.value == "gauss_legendre"
        assert IntegrationMethod.GAUSS_LAGUERRE.value == "gauss_laguerre"
        assert IntegrationMethod.GAUSS_HERMITE.value == "gauss_hermite"
        assert IntegrationMethod.SIMPSON.value == "simpson"
        assert IntegrationMethod.TRAPEZOIDAL.value == "trapezoidal"
        assert IntegrationMethod.MONTE_CARLO.value == "monte_carlo"
        assert IntegrationMethod.ADAPTIVE.value == "adaptive"
        assert IntegrationMethod.ROMBERG.value == "romberg"

    def test_integration_result_repr_with_n_evals(self):
        """Test IntegrationResult repr with n_evals."""
        result = IntegrationResult(value=1.0, error=1e-10, n_evals=100)
        repr_str = repr(result)
        assert "value=" in repr_str
        assert "error=" in repr_str
        assert "n_evals=100" in repr_str

    def test_integration_result_repr_minimal(self):
        """Test IntegrationResult repr with minimal info."""
        result = IntegrationResult(value=3.14159)
        repr_str = repr(result)
        assert "value=" in repr_str
        assert "error" not in repr_str
        assert "n_evals" not in repr_str

    def test_integrator_config_defaults(self):
        """Test IntegratorConfig default values."""
        from quantpricer.numerics.integration.types import IntegratorConfig
        config = IntegratorConfig()
        assert config.default_tol == 1e-10
        assert config.max_evals == 1000
        assert config.min_points == 16
        assert config.verify_convergence is True


class TestSemiInfiniteIntegration:
    """Tests for semi-infinite integration methods."""

    def test_integrate_from_negative_infinity(self):
        """Test integration from negative infinity."""
        integrator = AdaptiveIntegrator(tol=1e-6)
        # ∫e^x dx from -∞ to 0 = 1
        result = integrator.integrate_from_negative_infinity(lambda x: np.exp(x), 0)
        assert result.value == pytest.approx(1.0, rel=1e-4)

    def test_integrate_from_negative_infinity_gaussian(self):
        """Test integration from -inf of half Gaussian."""
        integrator = GaussLegendreIntegrator(n_points=64)
        # ∫e^(-x²) dx from -∞ to 0 = √π/2
        result = integrator.integrate_from_negative_infinity(
            lambda x: np.exp(-x**2), 0
        )
        expected = np.sqrt(np.pi) / 2
        assert result.value == pytest.approx(expected, rel=0.1)

    def test_integrate_to_infinity_with_decay(self):
        """Test integration to infinity with faster decay."""
        integrator = GaussLegendreIntegrator(n_points=64)
        # ∫e^(-2x) dx from 0 to ∞ = 1/2
        result = integrator.integrate_to_infinity(
            lambda x: np.exp(-2 * x), 0
        )
        assert result.value == pytest.approx(0.5, rel=0.1)

    def test_integrate_to_infinity_from_nonzero(self):
        """Test integration to infinity starting from non-zero."""
        integrator = AdaptiveIntegrator(tol=1e-6)
        # ∫e^(-x) dx from 1 to ∞ = e^(-1) ≈ 0.368
        result = integrator.integrate_to_infinity(lambda x: np.exp(-x), 1)
        assert result.value == pytest.approx(np.exp(-1), rel=1e-4)
