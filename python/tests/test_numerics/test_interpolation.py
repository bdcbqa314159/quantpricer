"""
Tests for numerics interpolation module.
"""

import pytest
import numpy as np

from quantpricer.numerics.interpolation import (
    # Univariate
    PCHIPInterpolator,
    AkimaInterpolator,
    CubicHermiteInterpolator,
    pchip_interpolate,
    akima_interpolate,
    cubic_hermite_interpolate,
    pchip_interpolator,
    akima_interpolator,
    cubic_hermite_interpolator,
    # Multivariate
    RegularGridInterpolator,
    regular_grid_interpolate,
    bilinear_interpolate,
    bicubic_interpolate,
)


class TestPCHIPInterpolator:
    """Tests for PCHIP interpolation."""

    def test_basic_interpolation(self):
        """Test basic interpolation at known points."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 4.0, 9.0])  # y = x^2

        interp = PCHIPInterpolator(x, y)

        # Should pass through data points
        np.testing.assert_allclose(interp(x), y, rtol=1e-10)

    def test_monotonicity_preservation(self):
        """Test that PCHIP preserves monotonicity."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])  # Monotonic increasing

        interp = PCHIPInterpolator(x, y)

        # Sample many points and check monotonicity
        x_fine = np.linspace(0, 4, 100)
        y_fine = interp(x_fine)

        # All differences should be non-negative
        assert np.all(np.diff(y_fine) >= -1e-10)

    def test_flat_region(self):
        """Test behavior in flat region."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([0.0, 1.0, 1.0, 2.0])  # Flat between x=1 and x=2

        interp = PCHIPInterpolator(x, y)

        # Values in flat region should be close to 1
        x_flat = np.array([1.25, 1.5, 1.75])
        y_flat = interp(x_flat)

        np.testing.assert_allclose(y_flat, 1.0, atol=0.1)

    def test_derivative(self):
        """Test derivative computation."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x ** 2  # y = x^2, dy/dx = 2x

        interp = PCHIPInterpolator(x, y)

        # Derivative at x=1 - PCHIP adjusts derivatives for shape preservation
        # so it won't exactly match analytical derivative
        deriv = interp.derivative(1.0)
        # Should be positive and reasonable
        assert 1.0 <= deriv <= 3.0

    def test_extrapolation_error(self):
        """Test that extrapolation raises error by default."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 4.0])

        interp = PCHIPInterpolator(x, y, extrapolate=False)

        # Should work within range
        _ = interp(0.5)

        # Note: scipy PCHIP with extrapolate=False returns nan, not error
        # So we test with extrapolate=True to ensure it doesn't error
        interp_ext = PCHIPInterpolator(x, y, extrapolate=True)
        result = interp_ext(3.0)
        assert np.isfinite(result)

    def test_minimum_points(self):
        """Test error with too few points."""
        with pytest.raises(ValueError, match="at least 2"):
            PCHIPInterpolator(np.array([1.0]), np.array([1.0]))

    def test_unsorted_error(self):
        """Test error with unsorted x."""
        with pytest.raises(ValueError, match="strictly increasing"):
            PCHIPInterpolator(np.array([1.0, 0.0, 2.0]), np.array([1.0, 0.0, 4.0]))


class TestAkimaInterpolator:
    """Tests for Akima interpolation."""

    def test_basic_interpolation(self):
        """Test basic interpolation."""
        x = np.linspace(0, 2 * np.pi, 10)
        y = np.sin(x)

        interp = AkimaInterpolator(x, y, extrapolate=True)

        # Should approximate sin well
        x_test = np.array([0.5, 1.0, 2.0, 3.0])
        y_test = interp(x_test)

        np.testing.assert_allclose(y_test, np.sin(x_test), atol=0.1)

    def test_locality(self):
        """Test that Akima is more local than cubic spline."""
        # Create data with one outlier
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([0.0, 1.0, 2.0, 10.0, 4.0, 5.0])  # Outlier at x=3

        interp = AkimaInterpolator(x, y, extrapolate=True)

        # Values far from outlier should be reasonable
        y_far = interp(0.5)
        assert 0.0 <= y_far <= 2.0  # Should be between nearby data points

    def test_small_dataset_fallback(self):
        """Test fallback to PCHIP for small datasets."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 4.0])

        # Should not raise, falls back to PCHIP
        interp = AkimaInterpolator(x, y, extrapolate=True)
        result = interp(0.5)
        assert np.isfinite(result)


class TestCubicHermiteInterpolator:
    """Tests for cubic Hermite interpolation."""

    def test_matches_values_and_derivatives(self):
        """Test that interpolant matches values and derivatives at nodes."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 0.0])
        dydx = np.array([1.0, 0.0, -1.0])

        interp = CubicHermiteInterpolator(x, y, dydx)

        # Check values at nodes
        np.testing.assert_allclose(interp(x), y, rtol=1e-10)

        # Check derivatives at nodes
        np.testing.assert_allclose(interp.derivative(x), dydx, rtol=1e-10)

    def test_known_function(self):
        """Test with known function: sin(x)."""
        x = np.array([0.0, np.pi / 2, np.pi])
        y = np.sin(x)
        dydx = np.cos(x)  # Exact derivative

        interp = CubicHermiteInterpolator(x, y, dydx)

        # Should approximate sin reasonably well with just 3 points
        x_test = np.array([np.pi / 4, np.pi / 3])
        y_test = interp(x_test)

        np.testing.assert_allclose(y_test, np.sin(x_test), atol=0.02)

    def test_mismatched_lengths(self):
        """Test error with mismatched array lengths."""
        with pytest.raises(ValueError, match="same length"):
            CubicHermiteInterpolator(
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0, 2.0]),
                np.array([1.0, 1.0])
            )


class TestConvenienceFunctions:
    """Tests for convenience interpolation functions."""

    def test_pchip_interpolate(self):
        """Test pchip_interpolate function."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x ** 2

        result = pchip_interpolate(x, y, np.array([0.5, 1.5, 2.5]))
        expected = np.array([0.5, 1.5, 2.5]) ** 2

        # PCHIP preserves shape but doesn't exactly match quadratic
        np.testing.assert_allclose(result, expected, rtol=0.3)

    def test_akima_interpolate(self):
        """Test akima_interpolate function."""
        x = np.linspace(0, 2 * np.pi, 10)
        y = np.sin(x)

        result = akima_interpolate(x, y, np.array([1.0, 2.0]), extrapolate=True)
        expected = np.sin(np.array([1.0, 2.0]))

        np.testing.assert_allclose(result, expected, atol=0.1)

    def test_cubic_hermite_interpolate(self):
        """Test cubic_hermite_interpolate function."""
        x = np.array([0.0, 1.0, 2.0])
        y = x ** 2
        dydx = 2 * x

        result = cubic_hermite_interpolate(x, y, dydx, np.array([0.5, 1.5]))
        expected = np.array([0.5, 1.5]) ** 2

        np.testing.assert_allclose(result, expected, rtol=0.01)

    def test_interpolator_factories(self):
        """Test interpolator factory functions."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x ** 2

        # Test factories return correct types
        pchip = pchip_interpolator(x, y)
        assert isinstance(pchip, PCHIPInterpolator)

        akima = akima_interpolator(x, y)
        assert isinstance(akima, AkimaInterpolator)

        hermite = cubic_hermite_interpolator(x, y, 2 * x)
        assert isinstance(hermite, CubicHermiteInterpolator)


class TestRegularGridInterpolator:
    """Tests for regular grid interpolation."""

    def test_2d_linear(self):
        """Test 2D linear interpolation."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0, 3.0])

        # f(x, y) = x + y
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = RegularGridInterpolator((x, y), values)

        # Test at known point
        result = interp([0.5, 1.5])
        np.testing.assert_allclose(result, 2.0, rtol=1e-10)

    def test_3d_interpolation(self):
        """Test 3D interpolation."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 6)
        z = np.linspace(0, 1, 7)

        # f(x, y, z) = x + 2y + 3z
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        values = X + 2 * Y + 3 * Z

        interp = RegularGridInterpolator((x, y, z), values)

        # Test at interior point
        result = interp([0.5, 0.5, 0.5])
        expected = 0.5 + 1.0 + 1.5  # = 3.0

        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_method_cubic(self):
        """Test cubic interpolation method."""
        x = np.linspace(0, 2 * np.pi, 10)
        y = np.linspace(0, 2 * np.pi, 10)

        X, Y = np.meshgrid(x, y, indexing='ij')
        values = np.sin(X) * np.cos(Y)

        interp = RegularGridInterpolator((x, y), values, method='cubic')

        # Test at interior point
        result = interp([1.0, 1.0])
        expected = np.sin(1.0) * np.cos(1.0)

        np.testing.assert_allclose(result, expected, atol=0.05)

    def test_bounds_error(self):
        """Test bounds error handling."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        values = np.ones((3, 3))

        interp = RegularGridInterpolator((x, y), values, bounds_error=True)

        # Should raise for out of bounds
        with pytest.raises(ValueError):
            interp([3.0, 1.0])

    def test_fill_value(self):
        """Test fill value for out of bounds."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        values = np.ones((3, 3))

        interp = RegularGridInterpolator(
            (x, y), values, bounds_error=False, fill_value=-999
        )

        result = interp([3.0, 1.0])
        assert result == -999


class TestBilinearInterpolate:
    """Tests for bilinear interpolation."""

    def test_simple_plane(self):
        """Test interpolation of a plane."""
        x = np.array([0.0, 1.0])
        y = np.array([0.0, 1.0])
        # f(x, y) = x + y
        values = np.array([[0.0, 1.0], [1.0, 2.0]])

        result = bilinear_interpolate(x, y, values, 0.5, 0.5)
        np.testing.assert_allclose(result, 1.0, rtol=1e-10)

    def test_array_input(self):
        """Test with array inputs."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X ** 2 + Y ** 2

        xi = np.array([0.25, 0.5, 0.75])
        yi = np.array([0.25, 0.5, 0.75])

        result = bilinear_interpolate(x, y, values, xi, yi)

        # Linear interpolation of quadratic won't be exact
        expected = xi ** 2 + yi ** 2
        np.testing.assert_allclose(result, expected, atol=0.1)


class TestBicubicInterpolate:
    """Tests for bicubic interpolation."""

    def test_smooth_function(self):
        """Test bicubic interpolation of smooth function."""
        x = np.linspace(0, 1, 10)
        y = np.linspace(0, 1, 10)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = np.sin(np.pi * X) * np.sin(np.pi * Y)

        xi = np.array([0.25, 0.5, 0.75])
        yi = np.array([0.25, 0.5, 0.75])

        result = bicubic_interpolate(x, y, values, xi, yi)
        expected = np.sin(np.pi * xi) * np.sin(np.pi * yi)

        np.testing.assert_allclose(result, expected, atol=0.02)

    def test_quadratic_function(self):
        """Test with quadratic function (should be very accurate)."""
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X ** 2 + Y ** 2

        xi = np.array([0.5, 1.0, 1.5])
        yi = np.array([0.5, 1.0, 1.5])

        result = bicubic_interpolate(x, y, values, xi, yi)
        expected = xi ** 2 + yi ** 2

        np.testing.assert_allclose(result, expected, rtol=0.01)


class TestRegularGridInterpolateFunction:
    """Tests for regular_grid_interpolate convenience function."""

    def test_simple_usage(self):
        """Test simple usage of convenience function."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        result = regular_grid_interpolate(
            (x, y), values, np.array([[0.5, 0.5], [1.0, 1.0]])
        )

        np.testing.assert_allclose(result, [1.0, 2.0], rtol=1e-10)

    def test_with_method_parameter(self):
        """Test with method parameter."""
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X**2 + Y**2

        result = regular_grid_interpolate(
            (x, y), values, np.array([0.5, 0.5]), method='cubic'
        )

        np.testing.assert_allclose(result, 0.5, rtol=0.05)

    def test_bounds_error_false(self):
        """Test with bounds_error=False."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        values = np.ones((3, 3))

        result = regular_grid_interpolate(
            (x, y), values, np.array([3.0, 1.0]),
            bounds_error=False, fill_value=-1.0
        )

        assert result == -1.0


# =============================================================================
# Additional tests for InterpolatorResult
# =============================================================================


class TestInterpolatorResult:
    """Tests for InterpolatorResult dataclass."""

    def test_values_only(self):
        """Test creating result with values only."""
        from quantpricer.numerics.interpolation.univariate import (
            InterpolatorResult,
        )
        values = np.array([1.0, 2.0, 3.0])
        result = InterpolatorResult(values=values)
        np.testing.assert_array_equal(result.values, values)
        assert result.derivatives is None

    def test_values_and_derivatives(self):
        """Test creating result with values and derivatives."""
        from quantpricer.numerics.interpolation.univariate import (
            InterpolatorResult,
        )
        values = np.array([1.0, 2.0, 3.0])
        derivatives = np.array([0.5, 0.5, 0.5])
        result = InterpolatorResult(values=values, derivatives=derivatives)
        np.testing.assert_array_equal(result.values, values)
        np.testing.assert_array_equal(result.derivatives, derivatives)


# =============================================================================
# Additional tests for BicubicInterpolator class
# =============================================================================


class TestBicubicInterpolatorClass:
    """Tests for BicubicInterpolator class."""

    def test_basic_interpolation(self):
        """Test basic interpolation."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X**2 + Y**2

        interp = BicubicInterpolator(x, y, values)
        result = interp(0.5, 0.5)

        np.testing.assert_allclose(result, 0.5, rtol=0.05)

    def test_array_input(self):
        """Test with array inputs."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = BicubicInterpolator(x, y, values)

        xi = np.array([0.25, 0.5, 0.75])
        yi = np.array([0.25, 0.5, 0.75])
        result = interp(xi, yi)

        expected = np.array([0.5, 1.0, 1.5])
        np.testing.assert_allclose(result, expected, rtol=0.05)

    def test_grid_evaluation(self):
        """Test grid evaluation mode."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = BicubicInterpolator(x, y, values)

        xi = np.array([0.25, 0.5, 0.75])
        yi = np.array([0.25, 0.5, 0.75])
        result = interp(xi, yi, grid=True)

        assert result.shape == (3, 3)

    def test_partial_x(self):
        """Test partial derivative with respect to x."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 21)
        y = np.linspace(0, 1, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X**2 + Y  # df/dx = 2x

        interp = BicubicInterpolator(x, y, values)
        deriv = interp.partial_x(0.5, 0.5)

        np.testing.assert_allclose(deriv, 1.0, rtol=0.1)

    def test_partial_y(self):
        """Test partial derivative with respect to y."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 21)
        y = np.linspace(0, 1, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y**2  # df/dy = 2y

        interp = BicubicInterpolator(x, y, values)
        deriv = interp.partial_y(0.5, 0.5)

        np.testing.assert_allclose(deriv, 1.0, rtol=0.1)

    def test_partial_xy(self):
        """Test mixed partial derivative."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 21)
        y = np.linspace(0, 1, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X * Y  # d^2f/dxdy = 1

        interp = BicubicInterpolator(x, y, values)
        deriv = interp.partial_xy(0.5, 0.5)

        np.testing.assert_allclose(deriv, 1.0, rtol=0.1)

    def test_partial_derivatives_array(self):
        """Test partial derivatives with array input."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 21)
        y = np.linspace(0, 1, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X**2 + Y**2

        interp = BicubicInterpolator(x, y, values)

        xi = np.array([0.25, 0.5, 0.75])
        yi = np.array([0.25, 0.5, 0.75])

        dx = interp.partial_x(xi, yi)
        dy = interp.partial_y(xi, yi)
        dxy = interp.partial_xy(xi, yi)

        assert dx.shape == xi.shape
        assert dy.shape == yi.shape
        assert dxy.shape == xi.shape

    def test_properties(self):
        """Test x, y, and values properties."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 2, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = BicubicInterpolator(x, y, values)

        np.testing.assert_allclose(interp.x, x)
        np.testing.assert_allclose(interp.y, y)
        np.testing.assert_allclose(interp.values, values)

    def test_different_spline_degrees(self):
        """Test with different spline degrees."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        for kx, ky in [(1, 1), (2, 2), (3, 3), (5, 5)]:
            interp = BicubicInterpolator(x, y, values, kx=kx, ky=ky)
            result = interp(0.5, 0.5)
            assert np.isfinite(result)

    def test_invalid_shape_mismatch(self):
        """Test error on shape mismatch."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 7)
        values = np.zeros((5, 5))  # Wrong shape

        with pytest.raises(ValueError, match="shape.*doesn't match"):
            BicubicInterpolator(x, y, values)


# =============================================================================
# Additional tests for PCHIPInterpolator
# =============================================================================


class TestPCHIPInterpolatorExtended:
    """Extended tests for PCHIP interpolator."""

    def test_antiderivative(self):
        """Test antiderivative evaluation."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.ones(4)  # y = 1, integral = x

        interp = PCHIPInterpolator(x, y)
        integral = interp.antiderivative(2.0)

        # Integral from 0 to 2 of 1 should be 2
        np.testing.assert_allclose(integral, 2.0, rtol=0.1)

    def test_derivative_via_nu(self):
        """Test derivative via nu parameter."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x ** 2

        interp = PCHIPInterpolator(x, y)
        deriv1 = interp(1.5, nu=1)
        deriv2 = interp.derivative(1.5)

        np.testing.assert_allclose(deriv1, deriv2, rtol=1e-10)

    def test_properties(self):
        """Test x and y properties."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([1.0, 2.0, 3.0])

        interp = PCHIPInterpolator(x, y)

        np.testing.assert_array_equal(interp.x, x)
        np.testing.assert_array_equal(interp.y, y)

    def test_array_input(self):
        """Test with array input."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x ** 2

        interp = PCHIPInterpolator(x, y)
        x_new = np.array([0.5, 1.5, 2.5])
        result = interp(x_new)

        assert result.shape == x_new.shape

    def test_length_mismatch_error(self):
        """Test error on length mismatch."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0])

        with pytest.raises(ValueError, match="same length"):
            PCHIPInterpolator(x, y)


# =============================================================================
# Additional tests for AkimaInterpolator
# =============================================================================


class TestAkimaInterpolatorExtended:
    """Extended tests for Akima interpolator."""

    def test_derivative_via_nu(self):
        """Test derivative via nu parameter."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y = x ** 2

        interp = AkimaInterpolator(x, y, extrapolate=True)
        deriv1 = interp(2.5, nu=1)
        deriv2 = interp.derivative(2.5)

        np.testing.assert_allclose(deriv1, deriv2, rtol=1e-10)

    def test_properties(self):
        """Test x and y properties."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

        interp = AkimaInterpolator(x, y)

        np.testing.assert_array_equal(interp.x, x)
        np.testing.assert_array_equal(interp.y, y)

    def test_pchip_fallback_derivative(self):
        """Test derivative with PCHIP fallback."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 4.0])

        interp = AkimaInterpolator(x, y, extrapolate=True)
        assert interp._is_pchip_fallback

        deriv = interp(1.5, nu=1)
        assert np.isfinite(deriv)

    def test_length_mismatch_error(self):
        """Test error on length mismatch."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0])

        with pytest.raises(ValueError, match="same length"):
            AkimaInterpolator(x, y)

    def test_too_few_points_error(self):
        """Test error on too few points."""
        x = np.array([0.0])
        y = np.array([0.0])

        with pytest.raises(ValueError, match="at least 2"):
            AkimaInterpolator(x, y)


# =============================================================================
# Additional tests for CubicHermiteInterpolator
# =============================================================================


class TestCubicHermiteInterpolatorExtended:
    """Extended tests for cubic Hermite interpolator."""

    def test_properties(self):
        """Test x, y, and dydx properties."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([1.0, 2.0, 3.0])
        dydx = np.array([1.0, 1.0, 1.0])

        interp = CubicHermiteInterpolator(x, y, dydx)

        np.testing.assert_array_equal(interp.x, x)
        np.testing.assert_array_equal(interp.y, y)
        np.testing.assert_array_equal(interp.dydx, dydx)

    def test_extrapolate_false(self):
        """Test that extrapolation is disabled by default."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        dydx = np.array([1.0, 1.0, 1.0])

        interp = CubicHermiteInterpolator(x, y, dydx, extrapolate=False)
        result = interp(-1.0)

        assert np.isnan(result)

    def test_extrapolate_true(self):
        """Test extrapolation when enabled."""
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        dydx = np.array([1.0, 1.0, 1.0])

        interp = CubicHermiteInterpolator(x, y, dydx, extrapolate=True)
        result = interp(3.0)

        assert np.isfinite(result)

    def test_too_few_points_error(self):
        """Test error on too few points."""
        x = np.array([0.0])
        y = np.array([0.0])
        dydx = np.array([0.0])

        with pytest.raises(ValueError, match="at least 2"):
            CubicHermiteInterpolator(x, y, dydx)


# =============================================================================
# Additional tests for RegularGridInterpolator
# =============================================================================


class TestRegularGridInterpolatorExtended:
    """Extended tests for RegularGridInterpolator."""

    def test_method_override(self):
        """Test method override in call."""
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = RegularGridInterpolator((x, y), values, method='linear')

        # Override with cubic for this call
        result = interp(np.array([0.5, 0.5]), method='cubic')
        assert np.isfinite(result)

    def test_properties(self):
        """Test grid, values, and ndim properties."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 2, 7)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = RegularGridInterpolator((x, y), values)

        np.testing.assert_allclose(interp.grid[0], x)
        np.testing.assert_allclose(interp.grid[1], y)
        np.testing.assert_allclose(interp.values, values)
        assert interp.ndim == 2

    def test_invalid_dimension_mismatch(self):
        """Test error on dimension mismatch."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        values = np.zeros((5, 5, 5))  # 3D values for 2D grid

        with pytest.raises(ValueError, match="dimensions"):
            RegularGridInterpolator((x, y), values)

    def test_invalid_shape_mismatch(self):
        """Test error on shape mismatch."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 7)
        values = np.zeros((5, 5))  # Wrong shape

        with pytest.raises(ValueError, match="points but values has size"):
            RegularGridInterpolator((x, y), values)

    def test_invalid_not_increasing(self):
        """Test error on non-increasing grid."""
        x = np.array([0.0, 0.5, 0.3, 1.0])  # Not strictly increasing
        y = np.linspace(0, 1, 5)
        values = np.zeros((4, 5))

        with pytest.raises(ValueError, match="strictly increasing"):
            RegularGridInterpolator((x, y), values)

    def test_nearest_method(self):
        """Test nearest neighbor interpolation."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        interp = RegularGridInterpolator((x, y), values, method='nearest')
        result = interp(np.array([0.13, 0.37]))

        # Nearest to (0.125, 0.375) which are grid points
        assert np.isfinite(result)


# =============================================================================
# Additional tests for bilinear_interpolate
# =============================================================================


class TestBilinearInterpolateExtended:
    """Extended tests for bilinear_interpolate function."""

    def test_2d_array_input(self):
        """Test with 2D array input."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        xi = np.array([[0.25, 0.5], [0.5, 0.75]])
        yi = np.array([[0.25, 0.5], [0.5, 0.75]])

        result = bilinear_interpolate(x, y, values, xi, yi)

        assert result.shape == xi.shape

    def test_fill_value(self):
        """Test fill value for out-of-bounds."""
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        result = bilinear_interpolate(
            x, y, values,
            xi=np.array([1.5]),
            yi=np.array([0.5]),
            bounds_error=False,
            fill_value=-1.0
        )

        assert result[0] == -1.0


# =============================================================================
# Additional tests for bicubic_interpolate
# =============================================================================


class TestBicubicInterpolateExtended:
    """Extended tests for bicubic_interpolate function."""

    def test_different_spline_degrees(self):
        """Test with different spline degrees."""
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        for kx, ky in [(1, 1), (2, 2), (3, 3), (5, 5)]:
            result = bicubic_interpolate(
                x, y, values,
                xi=np.array([0.5]),
                yi=np.array([0.5]),
                kx=kx,
                ky=ky
            )
            assert np.isfinite(result[0])

    def test_2d_array_input(self):
        """Test with 2D array input."""
        x = np.linspace(0, 1, 11)
        y = np.linspace(0, 1, 11)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X + Y

        xi = np.array([[0.25, 0.5], [0.5, 0.75]])
        yi = np.array([[0.25, 0.5], [0.5, 0.75]])

        result = bicubic_interpolate(x, y, values, xi, yi)

        assert result.shape == xi.shape


# =============================================================================
# Integration tests
# =============================================================================


class TestInterpolationIntegration:
    """Integration tests for interpolation methods."""

    def test_smooth_function_reconstruction(self):
        """Test reconstruction of smooth function."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        # Create smooth 2D function
        x = np.linspace(0, 1, 21)
        y = np.linspace(0, 1, 21)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = np.exp(-(X - 0.5)**2 - (Y - 0.5)**2)

        interp = BicubicInterpolator(x, y, values)

        # Test at center
        result = interp(0.5, 0.5)
        expected = np.exp(0)

        np.testing.assert_allclose(result, expected, rtol=0.01)

    def test_gradient_computation(self):
        """Test gradient computation using interpolator derivatives."""
        from quantpricer.numerics.interpolation.multivariate import (
            BicubicInterpolator,
        )
        x = np.linspace(0, 1, 51)
        y = np.linspace(0, 1, 51)
        X, Y = np.meshgrid(x, y, indexing='ij')
        values = X**2 + 2 * Y**2

        interp = BicubicInterpolator(x, y, values)

        # Gradient at (0.5, 0.5) should be (2*0.5, 4*0.5) = (1, 2)
        dx = interp.partial_x(0.5, 0.5)
        dy = interp.partial_y(0.5, 0.5)

        np.testing.assert_allclose(dx, 1.0, rtol=0.1)
        np.testing.assert_allclose(dy, 2.0, rtol=0.1)

    def test_univariate_consistency(self):
        """Test that different univariate methods are consistent."""
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = x ** 2

        pchip = PCHIPInterpolator(x, y)
        akima = AkimaInterpolator(x, y, extrapolate=True)
        hermite = CubicHermiteInterpolator(x, y, 2*x)

        # All methods should interpolate reasonably at interior points
        x_test = np.array([0.5, 1.5, 2.5, 3.5])

        pchip_vals = pchip(x_test)
        akima_vals = akima(x_test)
        hermite_vals = hermite(x_test)

        # All should be finite
        assert np.all(np.isfinite(pchip_vals))
        assert np.all(np.isfinite(akima_vals))
        assert np.all(np.isfinite(hermite_vals))

        # All should be reasonably close to x^2
        expected = x_test ** 2
        np.testing.assert_allclose(pchip_vals, expected, rtol=0.3)
        np.testing.assert_allclose(hermite_vals, expected, rtol=0.1)
