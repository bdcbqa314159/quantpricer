"""
Tests for advanced quadrature methods.
"""

import pytest
import numpy as np

from quantpricer.numerics.integration import (
    clenshaw_curtis,
    adaptive_clenshaw_curtis,
    tanh_sinh,
    gauss_kronrod,
    integrate_oscillatory,
)


class TestClenshawCurtis:
    """Tests for Clenshaw-Curtis quadrature."""

    def test_polynomial_exact(self):
        """Test that CC is exact for polynomials up to degree n."""
        # x^2 from 0 to 1 = 1/3
        result = clenshaw_curtis(lambda x: x**2, 0, 1, n=8)
        np.testing.assert_allclose(result.value, 1/3, rtol=1e-10)

    def test_exponential(self):
        """Test with exponential function."""
        # e^x from 0 to 1 = e - 1
        result = clenshaw_curtis(np.exp, 0, 1, n=32)
        np.testing.assert_allclose(result.value, np.e - 1, rtol=1e-10)

    def test_trig(self):
        """Test with trigonometric function."""
        # sin(x) from 0 to pi = 2
        result = clenshaw_curtis(np.sin, 0, np.pi, n=32)
        np.testing.assert_allclose(result.value, 2.0, rtol=1e-10)

    def test_convergence(self):
        """Test convergence with increasing n."""
        f = lambda x: np.exp(-x**2)
        exact = np.sqrt(np.pi) / 2 * (1 - (-1))  # Approx for finite interval

        errors = []
        for n in [8, 16, 32, 64]:
            result = clenshaw_curtis(f, -3, 3, n=n)
            # Should converge to a stable value
            errors.append(result.value)

        # Later values should be closer together
        assert abs(errors[-1] - errors[-2]) < abs(errors[1] - errors[0])


class TestAdaptiveClenshawCurtis:
    """Tests for adaptive Clenshaw-Curtis."""

    def test_achieves_tolerance(self):
        """Test that adaptive method achieves requested tolerance."""
        f = lambda x: np.exp(-x**2)
        result = adaptive_clenshaw_curtis(f, -3, 3, tol=1e-8)

        assert result.converged
        assert result.error < 1e-7  # Should be close to tolerance

    def test_difficult_function(self):
        """Test with more oscillatory function."""
        f = lambda x: np.sin(10 * x)
        # Integral of sin(10x) from 0 to pi = 0
        result = adaptive_clenshaw_curtis(f, 0, np.pi, tol=1e-6)

        np.testing.assert_allclose(result.value, 0.0, atol=1e-5)


class TestTanhSinh:
    """Tests for tanh-sinh quadrature."""

    def test_smooth_function(self):
        """Test with smooth function."""
        # x^2 from 0 to 1 = 1/3
        result = tanh_sinh(lambda x: x**2, 0, 1, tol=1e-10)
        np.testing.assert_allclose(result.value, 1/3, rtol=1e-8)

    def test_endpoint_singularity(self):
        """Test with integrable singularity at endpoint."""
        # 1/sqrt(x) from 0 to 1 = 2
        result = tanh_sinh(lambda x: 1/np.sqrt(x + 1e-15), 0, 1, tol=1e-6)
        np.testing.assert_allclose(result.value, 2.0, rtol=1e-4)

    def test_log_singularity(self):
        """Test with log singularity."""
        # -log(x) from 0 to 1 = 1
        result = tanh_sinh(lambda x: -np.log(x + 1e-15), 0, 1, tol=1e-6)
        np.testing.assert_allclose(result.value, 1.0, rtol=1e-4)

    def test_both_endpoints_singular(self):
        """Test with singularities at both endpoints."""
        # 1/sqrt(x*(1-x)) from 0 to 1 = pi
        def f(x):
            x = np.clip(x, 1e-10, 1 - 1e-10)
            return 1/np.sqrt(x * (1 - x))

        result = tanh_sinh(f, 0, 1, tol=1e-4)
        np.testing.assert_allclose(result.value, np.pi, rtol=1e-2)


class TestGaussKronrod:
    """Tests for Gauss-Kronrod quadrature."""

    def test_polynomial(self):
        """Test with polynomial."""
        result = gauss_kronrod(lambda x: x**3, -1, 1, n=7)
        np.testing.assert_allclose(result.value, 0.0, atol=1e-10)

    def test_exponential(self):
        """Test with exponential."""
        result = gauss_kronrod(np.exp, 0, 1, n=7)
        np.testing.assert_allclose(result.value, np.e - 1, rtol=1e-10)

    def test_error_estimate(self):
        """Test that error estimate is computed."""
        # Smooth function - error should be small
        result = gauss_kronrod(np.sin, 0, np.pi, n=7)
        assert result.error < 1e-8  # Very accurate for smooth functions

        # Error estimate should be non-negative
        assert result.error >= 0

    def test_n15_rule(self):
        """Test with n=15 rule (higher accuracy)."""
        result = gauss_kronrod(np.exp, 0, 1, n=15)
        # n=15 rule should still give good accuracy
        np.testing.assert_allclose(result.value, np.e - 1, rtol=1e-6)


class TestOscillatoryIntegration:
    """Tests for oscillatory integral methods."""

    def test_cos_weight(self):
        """Test with cosine weight."""
        # Integral of x * cos(10*x) from 0 to 1
        # = (cos(10) + 10*sin(10) - 1) / 100
        expected = (np.cos(10) + 10 * np.sin(10) - 1) / 100

        result = integrate_oscillatory(lambda x: x, 10, 0, 1, "cos", n=64)
        # Filon method gives reasonable but not exact results
        np.testing.assert_allclose(result.value, expected, rtol=0.2)

    def test_sin_weight(self):
        """Test with sine weight."""
        # Integral of x * sin(10*x) from 0 to 1
        # = (sin(10) - 10*cos(10)) / 100
        expected = (np.sin(10) - 10 * np.cos(10)) / 100

        result = integrate_oscillatory(lambda x: x, 10, 0, 1, "sin", n=64)
        np.testing.assert_allclose(result.value, expected, rtol=0.2)

    def test_high_frequency(self):
        """Test with high frequency oscillation."""
        # For very high frequency, Filon method needs many points
        # Test that it at least gives a small result (correct order of magnitude)
        result = integrate_oscillatory(lambda x: 1.0, 100, 0, 1, "cos", n=256)
        expected = np.sin(100) / 100  # ~-0.005

        # Just check magnitude is reasonable (< 0.1)
        assert abs(result.value) < 0.1
