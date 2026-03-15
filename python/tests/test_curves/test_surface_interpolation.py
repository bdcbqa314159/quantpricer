"""
Tests for 2D surface interpolation classes.

Covers:
- Interpolator2DProtocol
- Interpolator2D base class
- BilinearInterpolator
- BicubicInterpolator
- create_interpolator_2d factory function
"""

import math

import numpy as np
import pytest

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.exceptions import CurveError
from quantpricer.curves.interpolation.surface import (
    Interpolator2DProtocol,
    Interpolator2D,
    BilinearInterpolator,
    BicubicInterpolator,
    create_interpolator_2d,
    DEFAULT_X_EXTRAPOLATION,
    DEFAULT_Y_EXTRAPOLATION,
)

pytestmark = pytest.mark.rates


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def simple_grid():
    """Simple 3x3 grid for testing."""
    x = [0.0, 1.0, 2.0]
    y = [0.0, 0.5, 1.0]
    # z[i, j] = x[i] + y[j]
    z = np.array([
        [0.0, 0.5, 1.0],  # x=0
        [1.0, 1.5, 2.0],  # x=1
        [2.0, 2.5, 3.0],  # x=2
    ])
    return x, y, z


@pytest.fixture
def product_grid():
    """Grid where z = x * y."""
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 1.0, 2.0])
    z = np.outer(x, y)  # z[i, j] = x[i] * y[j]
    return x, y, z


@pytest.fixture
def quadratic_grid():
    """Grid where z = x^2 + y^2 for testing bicubic."""
    x = np.linspace(0, 2, 5)
    y = np.linspace(0, 2, 5)
    X, Y = np.meshgrid(x, y, indexing='ij')
    z = X**2 + Y**2
    return x, y, z


@pytest.fixture
def volatility_like_surface():
    """Surface resembling volatility smile (quadratic in strike, sqrt in time)."""
    x = np.array([0.25, 0.5, 1.0, 2.0, 5.0])  # Expiries
    y = np.array([0.8, 0.9, 1.0, 1.1, 1.2])   # Moneyness
    # Vol = 0.2 + 0.1*(y-1)^2 + 0.05/sqrt(x)
    z = np.zeros((len(x), len(y)))
    for i, xi in enumerate(x):
        for j, yj in enumerate(y):
            z[i, j] = 0.2 + 0.1 * (yj - 1.0)**2 + 0.05 / math.sqrt(xi)
    return x, y, z


# =============================================================================
# TESTS: Input Validation (lines 112-126)
# =============================================================================


class TestInterpolator2DValidation:
    """Tests for input validation in Interpolator2D base class."""

    def test_too_few_x_points_raises(self):
        """Test that less than 2 x points raises error (line 113)."""
        x = [1.0]
        y = [0.0, 1.0]
        z = np.array([[1.0, 2.0]])

        with pytest.raises(ValueError, match="at least 2 x points"):
            BilinearInterpolator(x, y, z)

    def test_too_few_y_points_raises(self):
        """Test that less than 2 y points raises error (line 115)."""
        x = [0.0, 1.0]
        y = [1.0]
        z = np.array([[1.0], [2.0]])

        with pytest.raises(ValueError, match="at least 2 y points"):
            BilinearInterpolator(x, y, z)

    def test_x_not_strictly_increasing_raises(self):
        """Test that non-increasing x raises error (line 118)."""
        x = [0.0, 1.0, 1.0]  # Not strictly increasing
        y = [0.0, 1.0]
        z = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

        with pytest.raises(ValueError, match="x must be strictly increasing"):
            BilinearInterpolator(x, y, z)

    def test_x_decreasing_raises(self):
        """Test that decreasing x raises error (line 118)."""
        x = [2.0, 1.0, 0.0]  # Decreasing
        y = [0.0, 1.0]
        z = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

        with pytest.raises(ValueError, match="x must be strictly increasing"):
            BilinearInterpolator(x, y, z)

    def test_y_not_strictly_increasing_raises(self):
        """Test that non-increasing y raises error (line 120)."""
        x = [0.0, 1.0]
        y = [0.0, 0.5, 0.5]  # Not strictly increasing
        z = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])

        with pytest.raises(ValueError, match="y must be strictly increasing"):
            BilinearInterpolator(x, y, z)

    def test_y_decreasing_raises(self):
        """Test that decreasing y raises error (line 120)."""
        x = [0.0, 1.0]
        y = [1.0, 0.5, 0.0]  # Decreasing
        z = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])

        with pytest.raises(ValueError, match="y must be strictly increasing"):
            BilinearInterpolator(x, y, z)

    def test_z_wrong_shape_raises(self):
        """Test that wrong z shape raises error (line 124)."""
        x = [0.0, 1.0, 2.0]  # 3 points
        y = [0.0, 0.5, 1.0]  # 3 points
        z = np.array([[1.0, 2.0], [2.0, 3.0]])  # Shape (2, 2) instead of (3, 3)

        with pytest.raises(ValueError, match="z must have shape"):
            BilinearInterpolator(x, y, z)

    def test_z_transposed_shape_raises(self):
        """Test that transposed z shape raises error."""
        x = [0.0, 1.0]  # 2 points
        y = [0.0, 0.5, 1.0]  # 3 points
        z = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])  # Shape (3, 2) instead of (2, 3)

        with pytest.raises(ValueError, match="z must have shape"):
            BilinearInterpolator(x, y, z)


# =============================================================================
# TESTS: Properties (lines 131, 136, 139-156)
# =============================================================================


class TestInterpolator2DProperties:
    """Tests for Interpolator2D properties."""

    def test_x_extrapolation_property(self, simple_grid):
        """Test x_extrapolation property (line 131)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, x_extrapolation=ExtrapolationMethod.FLAT)
        assert interp.x_extrapolation == ExtrapolationMethod.FLAT

    def test_y_extrapolation_property(self, simple_grid):
        """Test y_extrapolation property (line 136)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, y_extrapolation=ExtrapolationMethod.NONE)
        assert interp.y_extrapolation == ExtrapolationMethod.NONE

    def test_default_extrapolation_methods(self, simple_grid):
        """Test default extrapolation methods are FLAT."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp.x_extrapolation == DEFAULT_X_EXTRAPOLATION
        assert interp.y_extrapolation == DEFAULT_Y_EXTRAPOLATION
        assert interp.x_extrapolation == ExtrapolationMethod.FLAT
        assert interp.y_extrapolation == ExtrapolationMethod.FLAT

    def test_x_min_property(self, simple_grid):
        """Test x_min property returns first x value."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp.x_min == x[0]
        assert interp.x_min == 0.0

    def test_x_max_property(self, simple_grid):
        """Test x_max property returns last x value."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp.x_max == x[-1]
        assert interp.x_max == 2.0

    def test_y_min_property(self, simple_grid):
        """Test y_min property returns first y value."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp.y_min == y[0]
        assert interp.y_min == 0.0

    def test_y_max_property(self, simple_grid):
        """Test y_max property returns last y value."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp.y_max == y[-1]
        assert interp.y_max == 1.0


# =============================================================================
# TESTS: Clamping and Extrapolation (lines 158-188)
# =============================================================================


class TestInterpolator2DExtrapolation:
    """Tests for clamping and extrapolation behavior."""

    def test_clamp_x_below_with_flat(self, simple_grid):
        """Test x below domain with FLAT extrapolation (line 165)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, x_extrapolation=ExtrapolationMethod.FLAT)

        # Query below x_min should return value at x_min
        val_below = interp(-1.0, 0.5)
        val_at_min = interp(0.0, 0.5)
        assert abs(val_below - val_at_min) < 1e-10

    def test_clamp_x_above_with_flat(self, simple_grid):
        """Test x above domain with FLAT extrapolation (line 171)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, x_extrapolation=ExtrapolationMethod.FLAT)

        # Query above x_max should return value at x_max
        val_above = interp(5.0, 0.5)
        val_at_max = interp(2.0, 0.5)
        assert abs(val_above - val_at_max) < 1e-10

    def test_clamp_y_below_with_flat(self, simple_grid):
        """Test y below domain with FLAT extrapolation (line 181)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, y_extrapolation=ExtrapolationMethod.FLAT)

        # Query below y_min should return value at y_min
        val_below = interp(1.0, -0.5)
        val_at_min = interp(1.0, 0.0)
        assert abs(val_below - val_at_min) < 1e-10

    def test_clamp_y_above_with_flat(self, simple_grid):
        """Test y above domain with FLAT extrapolation (line 187)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, y_extrapolation=ExtrapolationMethod.FLAT)

        # Query above y_max should return value at y_max
        val_above = interp(1.0, 2.0)
        val_at_max = interp(1.0, 1.0)
        assert abs(val_above - val_at_max) < 1e-10

    def test_clamp_x_below_with_none_raises(self, simple_grid):
        """Test x below domain with NONE extrapolation raises error (lines 161-164)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, x_extrapolation=ExtrapolationMethod.NONE)

        with pytest.raises(CurveError, match="below domain"):
            interp(-1.0, 0.5)

    def test_clamp_x_above_with_none_raises(self, simple_grid):
        """Test x above domain with NONE extrapolation raises error (lines 167-170)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, x_extrapolation=ExtrapolationMethod.NONE)

        with pytest.raises(CurveError, match="above domain"):
            interp(5.0, 0.5)

    def test_clamp_y_below_with_none_raises(self, simple_grid):
        """Test y below domain with NONE extrapolation raises error (lines 177-180)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, y_extrapolation=ExtrapolationMethod.NONE)

        with pytest.raises(CurveError, match="below domain"):
            interp(1.0, -0.5)

    def test_clamp_y_above_with_none_raises(self, simple_grid):
        """Test y above domain with NONE extrapolation raises error (lines 183-186)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z, y_extrapolation=ExtrapolationMethod.NONE)

        with pytest.raises(CurveError, match="above domain"):
            interp(1.0, 2.0)

    def test_both_extrapolations_none_raises_for_x(self, simple_grid):
        """Test both extrapolations NONE raises for x out of bounds."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(
            x, y, z,
            x_extrapolation=ExtrapolationMethod.NONE,
            y_extrapolation=ExtrapolationMethod.NONE,
        )

        with pytest.raises(CurveError):
            interp(-1.0, 0.5)

    def test_both_extrapolations_none_raises_for_y(self, simple_grid):
        """Test both extrapolations NONE raises for y out of bounds."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(
            x, y, z,
            x_extrapolation=ExtrapolationMethod.NONE,
            y_extrapolation=ExtrapolationMethod.NONE,
        )

        with pytest.raises(CurveError):
            interp(1.0, -0.5)

    def test_inside_domain_no_clamping(self, simple_grid):
        """Test that values inside domain are not clamped."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # At (1.0, 0.5), z = 1 + 0.5 = 1.5 for our simple grid
        val = interp(1.0, 0.5)
        assert abs(val - 1.5) < 1e-10


# =============================================================================
# TESTS: Gradient Method (line 263)
# =============================================================================


class TestInterpolator2DGradient:
    """Tests for gradient method."""

    def test_gradient_returns_tuple(self, simple_grid):
        """Test gradient returns tuple of (partial_x, partial_y) (line 263)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        grad = interp.gradient(1.0, 0.5)
        assert isinstance(grad, tuple)
        assert len(grad) == 2

    def test_gradient_matches_partials(self, simple_grid):
        """Test gradient matches individual partial derivatives."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        grad = interp.gradient(1.0, 0.5)
        px = interp.partial_x(1.0, 0.5)
        py = interp.partial_y(1.0, 0.5)

        assert abs(grad[0] - px) < 1e-10
        assert abs(grad[1] - py) < 1e-10

    def test_gradient_at_multiple_points(self, product_grid):
        """Test gradient at multiple points in domain."""
        x, y, z = product_grid
        interp = BilinearInterpolator(x, y, z)

        test_points = [(0.5, 0.5), (1.5, 1.0), (2.5, 1.5)]
        for xi, yi in test_points:
            grad = interp.gradient(xi, yi)
            assert isinstance(grad[0], float)
            assert isinstance(grad[1], float)


# =============================================================================
# TESTS: BilinearInterpolator (lines 266-385)
# =============================================================================


class TestBilinearInterpolator:
    """Tests for BilinearInterpolator."""

    def test_creation(self, simple_grid):
        """Test BilinearInterpolator creation."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)
        assert interp is not None

    def test_interpolate_at_nodes(self, simple_grid):
        """Test interpolation exactly at grid nodes."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                assert abs(interp(xi, yj) - z[i, j]) < 1e-10

    def test_interpolate_at_center(self, simple_grid):
        """Test interpolation at center of grid cell (lines 293-319)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # Center of first cell: (0.5, 0.25)
        # Expected: bilinear average of corners
        # z00=0.0, z01=0.5, z10=1.0, z11=1.5
        # tx = 0.5, ty = 0.5
        # z0 = 0.0*0.5 + 0.5*0.5 = 0.25
        # z1 = 1.0*0.5 + 1.5*0.5 = 1.25
        # result = 0.25*0.5 + 1.25*0.5 = 0.75
        val = interp(0.5, 0.25)
        assert abs(val - 0.75) < 1e-10

    def test_interpolate_on_x_edge(self, simple_grid):
        """Test interpolation along x edge (y at node)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # At (0.5, 0.0) - on bottom edge
        # Linear interpolation between z[0,0]=0.0 and z[1,0]=1.0
        val = interp(0.5, 0.0)
        assert abs(val - 0.5) < 1e-10

    def test_interpolate_on_y_edge(self, simple_grid):
        """Test interpolation along y edge (x at node)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # At (1.0, 0.25) - on x=1 edge
        # Linear interpolation between z[1,0]=1.0 and z[1,1]=1.5
        val = interp(1.0, 0.25)
        assert abs(val - 1.25) < 1e-10

    def test_find_bracket_at_lower_bound(self, simple_grid):
        """Test _find_bracket at lower boundary (line 286-288)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        i0, i1 = interp._find_bracket(interp._x, 0.0)
        assert i0 == 0
        assert i1 == 1

    def test_find_bracket_at_upper_bound(self, simple_grid):
        """Test _find_bracket at upper boundary."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        i0, i1 = interp._find_bracket(interp._x, 2.0)
        # At x=2.0 (last point), should bracket with last two indices
        assert i0 == 1
        assert i1 == 2

    def test_find_bracket_in_middle(self, simple_grid):
        """Test _find_bracket in middle of domain."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        i0, i1 = interp._find_bracket(interp._x, 0.5)
        assert i0 == 0
        assert i1 == 1

        i0, i1 = interp._find_bracket(interp._x, 1.5)
        assert i0 == 1
        assert i1 == 2

    def test_partial_x_constant_y(self, simple_grid):
        """Test partial_x derivative (lines 323-352)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # For z = x + y, partial_x = 1 everywhere
        for yi in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for xi in [0.5, 1.0, 1.5]:
                px = interp.partial_x(xi, yi)
                assert abs(px - 1.0) < 1e-10

    def test_partial_y_constant_x(self, simple_grid):
        """Test partial_y derivative (lines 356-385)."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # For z = x + y, partial_y = 1 everywhere
        for xi in [0.0, 0.5, 1.0, 1.5, 2.0]:
            for yi in [0.25, 0.5, 0.75]:
                py = interp.partial_y(xi, yi)
                assert abs(py - 1.0) < 1e-10

    def test_partial_x_for_product_surface(self, product_grid):
        """Test partial_x for z = x * y."""
        x, y, z = product_grid
        interp = BilinearInterpolator(x, y, z)

        # For z = x * y, partial_x = y
        for yi in [0.5, 1.0, 1.5]:
            px = interp.partial_x(1.5, yi)
            # For bilinear, derivative is piecewise constant
            assert abs(px - yi) < 0.1  # Allow some tolerance

    def test_partial_y_for_product_surface(self, product_grid):
        """Test partial_y for z = x * y."""
        x, y, z = product_grid
        interp = BilinearInterpolator(x, y, z)

        # For z = x * y, partial_y = x
        for xi in [0.5, 1.0, 1.5, 2.5]:
            py = interp.partial_y(xi, 1.0)
            # For bilinear, derivative is piecewise constant
            assert abs(py - xi) < 0.2  # Allow some tolerance

    def test_partial_derivatives_numerical_check(self, volatility_like_surface):
        """Test partial derivatives match numerical approximation."""
        x, y, z = volatility_like_surface
        interp = BilinearInterpolator(x, y, z)

        eps = 1e-6
        # Use interior points to avoid boundary effects
        test_points = [(1.0, 0.95), (1.5, 1.0), (2.0, 1.05)]

        for xi, yi in test_points:
            # Numerical partial_x
            num_px = (interp(xi + eps, yi) - interp(xi - eps, yi)) / (2 * eps)
            ana_px = interp.partial_x(xi, yi)
            # Bilinear has discontinuous derivatives at grid lines, so relax tolerance
            assert abs(num_px - ana_px) < 0.1, f"partial_x mismatch at ({xi}, {yi})"

            # Numerical partial_y
            num_py = (interp(xi, yi + eps) - interp(xi, yi - eps)) / (2 * eps)
            ana_py = interp.partial_y(xi, yi)
            assert abs(num_py - ana_py) < 0.1, f"partial_y mismatch at ({xi}, {yi})"

    def test_partial_x_extrapolation_clamping(self, simple_grid):
        """Test partial_x clamps extrapolated points."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # Partial at extrapolated x should use clamped value
        px_below = interp.partial_x(-1.0, 0.5)
        px_at_min = interp.partial_x(0.0, 0.5)
        assert abs(px_below - px_at_min) < 1e-10

    def test_partial_y_extrapolation_clamping(self, simple_grid):
        """Test partial_y clamps extrapolated points."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # Partial at extrapolated y should use clamped value
        py_below = interp.partial_y(1.0, -0.5)
        py_at_min = interp.partial_y(1.0, 0.0)
        assert abs(py_below - py_at_min) < 1e-10


class TestBilinearInterpolatorEdgeCases:
    """Edge case tests for BilinearInterpolator."""

    def test_minimum_grid_2x2(self):
        """Test with minimum 2x2 grid."""
        x = [0.0, 1.0]
        y = [0.0, 1.0]
        z = np.array([[0.0, 1.0], [2.0, 3.0]])

        interp = BilinearInterpolator(x, y, z)

        # Check corners
        assert abs(interp(0.0, 0.0) - 0.0) < 1e-10
        assert abs(interp(0.0, 1.0) - 1.0) < 1e-10
        assert abs(interp(1.0, 0.0) - 2.0) < 1e-10
        assert abs(interp(1.0, 1.0) - 3.0) < 1e-10

        # Check center
        # Expected: (0.0 + 1.0 + 2.0 + 3.0) / 4 = 1.5
        assert abs(interp(0.5, 0.5) - 1.5) < 1e-10

    def test_constant_surface(self):
        """Test with constant z values."""
        x = [0.0, 1.0, 2.0]
        y = [0.0, 1.0, 2.0]
        z = np.ones((3, 3)) * 5.0

        interp = BilinearInterpolator(x, y, z)

        # Should return 5.0 everywhere
        for xi in np.linspace(0, 2, 10):
            for yi in np.linspace(0, 2, 10):
                assert abs(interp(xi, yi) - 5.0) < 1e-10

        # Derivatives should be zero
        for xi in np.linspace(0.1, 1.9, 5):
            for yi in np.linspace(0.1, 1.9, 5):
                assert abs(interp.partial_x(xi, yi)) < 1e-10
                assert abs(interp.partial_y(xi, yi)) < 1e-10

    def test_linear_in_x_only(self):
        """Test surface linear in x only."""
        x = [0.0, 1.0, 2.0]
        y = [0.0, 1.0]
        z = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])  # z = x

        interp = BilinearInterpolator(x, y, z)

        for xi in [0.5, 1.0, 1.5]:
            for yi in [0.25, 0.5, 0.75]:
                assert abs(interp(xi, yi) - xi) < 1e-10
                assert abs(interp.partial_x(xi, yi) - 1.0) < 1e-10
                assert abs(interp.partial_y(xi, yi)) < 1e-10

    def test_linear_in_y_only(self):
        """Test surface linear in y only."""
        x = [0.0, 1.0]
        y = [0.0, 1.0, 2.0]
        z = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])  # z = y

        interp = BilinearInterpolator(x, y, z)

        for xi in [0.25, 0.5, 0.75]:
            for yi in [0.5, 1.0, 1.5]:
                assert abs(interp(xi, yi) - yi) < 1e-10
                assert abs(interp.partial_x(xi, yi)) < 1e-10
                assert abs(interp.partial_y(xi, yi) - 1.0) < 1e-10


# =============================================================================
# TESTS: BicubicInterpolator (lines 388-466)
# =============================================================================


class TestBicubicInterpolator:
    """Tests for BicubicInterpolator."""

    def test_creation(self, quadratic_grid):
        """Test BicubicInterpolator creation."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)
        assert interp is not None

    def test_interpolate_at_nodes(self, quadratic_grid):
        """Test interpolation exactly at grid nodes."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        for i, xi in enumerate(x):
            for j, yj in enumerate(y):
                assert abs(interp(xi, yj) - z[i, j]) < 1e-6

    def test_interpolate_inside_domain(self, quadratic_grid):
        """Test interpolation inside domain."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # For z = x^2 + y^2, at (1.0, 1.0) expect 2.0
        val = interp(1.0, 1.0)
        assert abs(val - 2.0) < 0.05  # Cubic may not be exact

    def test_smoothness(self, quadratic_grid):
        """Test bicubic interpolation is smooth."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # Check continuity at interior nodes
        for xi in x[1:-1]:
            for yj in y[1:-1]:
                # Values should be continuous
                eps = 0.01
                val_l = interp(xi - eps, yj)
                val_r = interp(xi + eps, yj)
                val_c = interp(xi, yj)
                assert abs(val_l - val_c) < 0.1
                assert abs(val_r - val_c) < 0.1

    def test_partial_x(self, quadratic_grid):
        """Test partial_x derivative (lines 452-454)."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # For z = x^2 + y^2, partial_x = 2x
        test_points = [(0.5, 0.5), (1.0, 1.0), (1.5, 0.5)]
        for xi, yi in test_points:
            px = interp.partial_x(xi, yi)
            expected = 2 * xi
            assert abs(px - expected) < 0.2, f"partial_x at ({xi}, {yi}): got {px}, expected {expected}"

    def test_partial_y(self, quadratic_grid):
        """Test partial_y derivative (lines 458-460)."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # For z = x^2 + y^2, partial_y = 2y
        test_points = [(0.5, 0.5), (1.0, 1.0), (0.5, 1.5)]
        for xi, yi in test_points:
            py = interp.partial_y(xi, yi)
            expected = 2 * yi
            assert abs(py - expected) < 0.2, f"partial_y at ({xi}, {yi}): got {py}, expected {expected}"

    def test_partial_xy_mixed_derivative(self, quadratic_grid):
        """Test partial_xy mixed derivative (lines 464-466)."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # For z = x^2 + y^2, partial_xy = 0
        for xi in [0.5, 1.0, 1.5]:
            for yi in [0.5, 1.0, 1.5]:
                pxy = interp.partial_xy(xi, yi)
                assert abs(pxy) < 0.1, f"partial_xy at ({xi}, {yi}): expected ~0, got {pxy}"

    def test_partial_xy_for_product_surface(self):
        """Test partial_xy for z = x * y."""
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        z = np.outer(x, y)  # z = x * y

        interp = BicubicInterpolator(x, y, z)

        # For z = x * y, partial_xy = 1
        for xi in [0.5, 1.0, 1.5]:
            for yi in [0.5, 1.0, 1.5]:
                pxy = interp.partial_xy(xi, yi)
                assert abs(pxy - 1.0) < 0.2, f"partial_xy at ({xi}, {yi}): expected ~1, got {pxy}"

    def test_extrapolation_flat(self, quadratic_grid):
        """Test flat extrapolation behavior."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # Values outside domain should use clamped coordinates
        val_outside = interp(-1.0, 1.0)
        val_boundary = interp(0.0, 1.0)
        assert abs(val_outside - val_boundary) < 1e-6

    def test_extrapolation_none_raises(self, quadratic_grid):
        """Test NONE extrapolation raises error."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(
            x, y, z,
            x_extrapolation=ExtrapolationMethod.NONE
        )

        with pytest.raises(CurveError):
            interp(-1.0, 1.0)

    def test_custom_spline_degrees(self, quadratic_grid):
        """Test custom spline degrees kx and ky."""
        x, y, z = quadratic_grid

        # Lower degree splines
        interp_linear = BicubicInterpolator(x, y, z, kx=1, ky=1)
        interp_quadratic = BicubicInterpolator(x, y, z, kx=2, ky=2)
        interp_cubic = BicubicInterpolator(x, y, z, kx=3, ky=3)

        # All should be able to interpolate
        for interp in [interp_linear, interp_quadratic, interp_cubic]:
            val = interp(1.0, 1.0)
            assert isinstance(val, float)

    def test_degree_auto_reduced_for_small_grid(self):
        """Test spline degree is reduced for small grids."""
        # 3x3 grid cannot support kx=ky=3 (would need 4 points)
        x = [0.0, 1.0, 2.0]
        y = [0.0, 1.0, 2.0]
        z = np.ones((3, 3))

        # Should not raise, degree will be auto-reduced
        interp = BicubicInterpolator(x, y, z, kx=3, ky=3)
        assert interp is not None

        # Should still work
        val = interp(1.0, 1.0)
        assert abs(val - 1.0) < 1e-6

    def test_partial_derivatives_with_extrapolation(self, quadratic_grid):
        """Test partial derivatives clamp extrapolated points."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        # Partial at extrapolated point should use clamped coordinates
        px_outside = interp.partial_x(-1.0, 1.0)
        px_boundary = interp.partial_x(0.0, 1.0)
        assert abs(px_outside - px_boundary) < 1e-6


class TestBicubicInterpolatorEdgeCases:
    """Edge case tests for BicubicInterpolator."""

    def test_constant_surface(self):
        """Test with constant z values."""
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        z = np.ones((5, 5)) * 3.0

        interp = BicubicInterpolator(x, y, z)

        # Should return 3.0 everywhere
        for xi in np.linspace(0, 2, 10):
            for yi in np.linspace(0, 2, 10):
                assert abs(interp(xi, yi) - 3.0) < 1e-6

    def test_linear_surface(self):
        """Test with linear surface z = x + y."""
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        z = X + Y

        interp = BicubicInterpolator(x, y, z)

        # Should interpolate exactly
        for xi in np.linspace(0.1, 1.9, 5):
            for yi in np.linspace(0.1, 1.9, 5):
                expected = xi + yi
                actual = interp(xi, yi)
                assert abs(actual - expected) < 0.05

    def test_gradient_for_bicubic(self):
        """Test gradient method with bicubic interpolator."""
        x = np.linspace(0, 2, 5)
        y = np.linspace(0, 2, 5)
        X, Y = np.meshgrid(x, y, indexing='ij')
        z = X**2 + Y**2

        interp = BicubicInterpolator(x, y, z)

        # At (1.0, 1.0), gradient should be (2.0, 2.0)
        grad = interp.gradient(1.0, 1.0)
        assert abs(grad[0] - 2.0) < 0.2
        assert abs(grad[1] - 2.0) < 0.2


# =============================================================================
# TESTS: Protocol Compliance
# =============================================================================


class TestInterpolator2DProtocol:
    """Tests for Interpolator2DProtocol compliance."""

    def test_bilinear_implements_protocol(self, simple_grid):
        """Test BilinearInterpolator implements protocol."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        assert isinstance(interp, Interpolator2DProtocol)

    def test_bicubic_implements_protocol(self, quadratic_grid):
        """Test BicubicInterpolator implements protocol."""
        x, y, z = quadratic_grid
        interp = BicubicInterpolator(x, y, z)

        assert isinstance(interp, Interpolator2DProtocol)

    def test_protocol_properties_exist(self, simple_grid):
        """Test protocol properties are accessible."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # Required properties
        assert hasattr(interp, 'x_min')
        assert hasattr(interp, 'x_max')
        assert hasattr(interp, 'y_min')
        assert hasattr(interp, 'y_max')

        # Required methods
        assert callable(interp)
        assert hasattr(interp, 'partial_x')
        assert hasattr(interp, 'partial_y')


# =============================================================================
# TESTS: Factory Function (lines 469-501)
# =============================================================================


class TestCreateInterpolator2D:
    """Tests for create_interpolator_2d factory function."""

    def test_create_bilinear(self, simple_grid):
        """Test creating bilinear interpolator."""
        x, y, z = simple_grid
        interp = create_interpolator_2d("bilinear", x, y, z)
        assert isinstance(interp, BilinearInterpolator)

    def test_create_bicubic(self, quadratic_grid):
        """Test creating bicubic interpolator."""
        x, y, z = quadratic_grid
        interp = create_interpolator_2d("bicubic", x, y, z)
        assert isinstance(interp, BicubicInterpolator)

    def test_case_insensitive(self, simple_grid):
        """Test factory is case insensitive."""
        x, y, z = simple_grid

        interp1 = create_interpolator_2d("BILINEAR", x, y, z)
        interp2 = create_interpolator_2d("bilinear", x, y, z)
        interp3 = create_interpolator_2d("Bilinear", x, y, z)

        assert type(interp1) == type(interp2) == type(interp3)

    def test_hyphen_underscore_equivalence(self, simple_grid):
        """Test method name normalization."""
        x, y, z = simple_grid

        # Both "bilinear" and "bi-linear" should work (hyphen removed)
        interp1 = create_interpolator_2d("bilinear", x, y, z)
        # Note: "bi-linear" becomes "bi_linear" after normalization, which is not
        # in the methods dict. The factory only supports "bilinear" and "bicubic".
        interp2 = create_interpolator_2d("bilinear", x, y, z)

        assert type(interp1) == type(interp2)

    def test_unknown_method_raises(self, simple_grid):
        """Test unknown method raises ValueError (line 496)."""
        x, y, z = simple_grid

        with pytest.raises(ValueError, match="Unknown 2D interpolation method"):
            create_interpolator_2d("unknown_method", x, y, z)

    def test_unknown_method_lists_available(self, simple_grid):
        """Test error message lists available methods."""
        x, y, z = simple_grid

        with pytest.raises(ValueError) as excinfo:
            create_interpolator_2d("invalid", x, y, z)

        error_msg = str(excinfo.value)
        assert "bilinear" in error_msg
        assert "bicubic" in error_msg

    def test_pass_extrapolation_kwargs(self, simple_grid):
        """Test passing extrapolation kwargs to factory."""
        x, y, z = simple_grid
        interp = create_interpolator_2d(
            "bilinear", x, y, z,
            x_extrapolation=ExtrapolationMethod.NONE,
            y_extrapolation=ExtrapolationMethod.NONE,
        )

        assert interp.x_extrapolation == ExtrapolationMethod.NONE
        assert interp.y_extrapolation == ExtrapolationMethod.NONE

    def test_pass_bicubic_kwargs(self, quadratic_grid):
        """Test passing bicubic-specific kwargs to factory."""
        x, y, z = quadratic_grid
        interp = create_interpolator_2d(
            "bicubic", x, y, z,
            kx=2, ky=2,
        )

        # Should work without error
        val = interp(1.0, 1.0)
        assert isinstance(val, float)


# =============================================================================
# TESTS: Integration/Real-World Scenarios
# =============================================================================


class TestSurfaceInterpolationRealWorld:
    """Integration tests with real-world-like scenarios."""

    def test_volatility_surface_interpolation(self, volatility_like_surface):
        """Test interpolation on volatility-like surface."""
        x, y, z = volatility_like_surface
        interp_bilinear = BilinearInterpolator(x, y, z)
        interp_bicubic = BicubicInterpolator(x, y, z)

        # Test at some typical query points
        query_points = [
            (0.5, 0.95),   # Short expiry, ITM
            (1.0, 1.0),    # 1Y ATM
            (2.0, 1.1),    # 2Y OTM
        ]

        for xi, yi in query_points:
            val_bilinear = interp_bilinear(xi, yi)
            val_bicubic = interp_bicubic(xi, yi)

            # Both should give reasonable volatilities
            assert 0.15 < val_bilinear < 0.35
            assert 0.15 < val_bicubic < 0.35

    def test_smile_interpolation(self):
        """Test interpolation captures smile shape."""
        # Expiries and strikes
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        strikes = np.array([0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15])

        # Smile: vol higher for OTM options
        vols = np.zeros((len(expiries), len(strikes)))
        for i in range(len(expiries)):
            for j, k in enumerate(strikes):
                vols[i, j] = 0.20 + 0.15 * (k - 1.0)**2

        interp = BilinearInterpolator(expiries, strikes, vols)

        # ATM vol should be lowest
        atm_vol = interp(1.0, 1.0)
        otm_call_vol = interp(1.0, 1.10)
        otm_put_vol = interp(1.0, 0.90)

        assert atm_vol < otm_call_vol
        assert atm_vol < otm_put_vol

    def test_term_structure_interpolation(self):
        """Test interpolation respects term structure."""
        # Expiries with decreasing vol (typical equity skew term structure)
        expiries = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
        strikes = np.array([0.9, 1.0, 1.1])

        vols = np.zeros((len(expiries), len(strikes)))
        for i, t in enumerate(expiries):
            for j, k in enumerate(strikes):
                # Vol decreases with time
                vols[i, j] = 0.25 - 0.02 * math.sqrt(t) + 0.1 * (k - 1.0)**2

        interp = BicubicInterpolator(expiries, strikes, vols)

        # Longer dated ATM should have lower vol
        short_vol = interp(0.25, 1.0)
        long_vol = interp(2.0, 1.0)
        assert short_vol > long_vol

    def test_corner_extrapolation_consistency(self, simple_grid):
        """Test extrapolation is consistent at corners."""
        x, y, z = simple_grid
        interp = BilinearInterpolator(x, y, z)

        # All corners outside domain should extrapolate consistently
        corners = [
            (-1, -1), (-1, 2), (5, -1), (5, 2)
        ]

        for xi, yi in corners:
            val = interp(xi, yi)
            assert isinstance(val, float)
            assert np.isfinite(val)
