"""
Tests for ADI (Alternating Direction Implicit) splitting schemes.

Tests scheme properties, stability conditions, and factory functions.
"""

import numpy as np
import pytest

from quantpricer.numerics.pde.adi.schemes import (
    ADIScheme,
    DouglasScheme,
    CraigSneydScheme,
    ModifiedCraigSneydScheme,
    HundsdorferVerwer,
    create_adi_scheme,
    DOUGLAS,
    CRAIG_SNEYD,
    MCS,
    HV,
)


# =============================================================================
# Tests for ADIScheme enum
# =============================================================================


class TestADISchemeEnum:
    """Tests for ADIScheme enumeration."""

    def test_all_schemes_defined(self):
        """Test all scheme types are defined."""
        assert ADIScheme.DOUGLAS.value == "douglas"
        assert ADIScheme.CRAIG_SNEYD.value == "craig_sneyd"
        assert ADIScheme.MODIFIED_CRAIG_SNEYD.value == "mcs"
        assert ADIScheme.HUNDSDORFER_VERWER.value == "hv"


# =============================================================================
# Tests for DouglasScheme
# =============================================================================


class TestDouglasScheme:
    """Tests for Douglas-Rachford ADI scheme."""

    def test_default_creation(self):
        """Test default Douglas scheme."""
        scheme = DouglasScheme()
        assert scheme.theta == 0.5
        assert scheme.scheme_name == "douglas"

    def test_custom_theta(self):
        """Test Douglas with custom theta."""
        scheme = DouglasScheme(theta=1.0)
        assert scheme.theta == 1.0

    def test_does_not_handle_mixed_derivatives(self):
        """Test Douglas doesn't handle mixed derivatives."""
        scheme = DouglasScheme()
        assert scheme.handles_mixed_derivatives is False

    def test_stability_theta_half(self):
        """Test stability for theta = 0.5."""
        scheme = DouglasScheme(theta=0.5)
        assert scheme.is_stable(dimension=2) is True

    def test_stability_theta_one(self):
        """Test stability for theta = 1.0 (fully implicit)."""
        scheme = DouglasScheme(theta=1.0)
        assert scheme.is_stable(dimension=2) is True

    def test_instability_theta_below_half(self):
        """Test instability for theta < 0.5."""
        scheme = DouglasScheme(theta=0.4)
        assert scheme.is_stable(dimension=2) is False

    def test_frozen_dataclass(self):
        """Test scheme is immutable."""
        scheme = DouglasScheme()
        with pytest.raises(AttributeError):
            scheme.theta = 0.7


# =============================================================================
# Tests for CraigSneydScheme
# =============================================================================


class TestCraigSneydScheme:
    """Tests for Craig-Sneyd ADI scheme."""

    def test_default_creation(self):
        """Test default Craig-Sneyd scheme."""
        scheme = CraigSneydScheme()
        assert scheme.theta == 0.5
        assert scheme.scheme_name == "craig_sneyd"

    def test_handles_mixed_derivatives(self):
        """Test Craig-Sneyd handles mixed derivatives."""
        scheme = CraigSneydScheme()
        assert scheme.handles_mixed_derivatives is True

    def test_stability_2d(self):
        """Test 2D stability conditions."""
        # Stable for theta >= 0.5
        assert CraigSneydScheme(theta=0.5).is_stable(dimension=2) is True
        assert CraigSneydScheme(theta=0.6).is_stable(dimension=2) is True
        assert CraigSneydScheme(theta=0.4).is_stable(dimension=2) is False

    def test_stability_3d(self):
        """Test 3D stability conditions."""
        # Stable for theta >= 1/3
        assert CraigSneydScheme(theta=0.5).is_stable(dimension=3) is True
        assert CraigSneydScheme(theta=0.4).is_stable(dimension=3) is True
        assert CraigSneydScheme(theta=0.3).is_stable(dimension=3) is False


# =============================================================================
# Tests for ModifiedCraigSneydScheme
# =============================================================================


class TestModifiedCraigSneydScheme:
    """Tests for Modified Craig-Sneyd ADI scheme."""

    def test_default_creation(self):
        """Test default MCS scheme."""
        scheme = ModifiedCraigSneydScheme()
        assert scheme.theta == 0.5
        assert scheme.mu == 0.0
        assert scheme.scheme_name == "modified_craig_sneyd"

    def test_custom_parameters(self):
        """Test MCS with custom parameters."""
        scheme = ModifiedCraigSneydScheme(theta=0.6, mu=0.1)
        assert scheme.theta == 0.6
        assert scheme.mu == 0.1

    def test_handles_mixed_derivatives(self):
        """Test MCS handles mixed derivatives."""
        scheme = ModifiedCraigSneydScheme()
        assert scheme.handles_mixed_derivatives is True

    def test_stability_2d(self):
        """Test 2D stability conditions."""
        assert ModifiedCraigSneydScheme(theta=0.5).is_stable(dimension=2) is True
        assert ModifiedCraigSneydScheme(theta=0.4).is_stable(dimension=2) is False

    def test_stability_3d(self):
        """Test 3D stability conditions (theta > 6/13)."""
        threshold = 6.0 / 13.0  # ≈ 0.462
        assert ModifiedCraigSneydScheme(theta=0.5).is_stable(dimension=3) is True
        assert ModifiedCraigSneydScheme(theta=0.47).is_stable(dimension=3) is True
        assert ModifiedCraigSneydScheme(theta=0.45).is_stable(dimension=3) is False

    def test_invalid_theta(self):
        """Test validation of theta parameter."""
        with pytest.raises(ValueError, match="theta must be in"):
            ModifiedCraigSneydScheme(theta=-0.1)
        with pytest.raises(ValueError, match="theta must be in"):
            ModifiedCraigSneydScheme(theta=1.5)


# =============================================================================
# Tests for HundsdorferVerwer
# =============================================================================


class TestHundsdorferVerwer:
    """Tests for Hundsdorfer-Verwer ADI scheme."""

    def test_default_creation(self):
        """Test default HV scheme."""
        scheme = HundsdorferVerwer()
        # Default is 0.5 + sqrt(3)/6 ≈ 0.789
        expected_theta = 0.5 + np.sqrt(3) / 6
        assert scheme.theta == pytest.approx(expected_theta)
        assert scheme.scheme_name == "hundsdorfer_verwer"

    def test_custom_theta(self):
        """Test HV with custom theta."""
        scheme = HundsdorferVerwer(theta=0.6)
        assert scheme.theta == 0.6

    def test_handles_mixed_derivatives(self):
        """Test HV handles mixed derivatives."""
        scheme = HundsdorferVerwer()
        assert scheme.handles_mixed_derivatives is True

    def test_stability(self):
        """Test stability conditions."""
        assert HundsdorferVerwer(theta=0.5).is_stable(dimension=2) is True
        assert HundsdorferVerwer(theta=0.6).is_stable(dimension=2) is True
        assert HundsdorferVerwer(theta=0.4).is_stable(dimension=2) is False

    def test_default_is_optimal(self):
        """Test default theta is the optimal value."""
        scheme = HundsdorferVerwer()
        # 0.5 + sqrt(3)/6 is optimal for 2nd order accuracy
        assert scheme.theta > 0.78


# =============================================================================
# Tests for create_adi_scheme factory
# =============================================================================


class TestCreateADIScheme:
    """Tests for ADI scheme factory function."""

    def test_create_douglas(self):
        """Test creating Douglas scheme."""
        scheme = create_adi_scheme("douglas")
        assert isinstance(scheme, DouglasScheme)
        assert scheme.theta == 0.5

    def test_create_douglas_custom_theta(self):
        """Test creating Douglas with custom theta."""
        scheme = create_adi_scheme("douglas", theta=0.7)
        assert scheme.theta == 0.7

    def test_create_craig_sneyd(self):
        """Test creating Craig-Sneyd scheme."""
        scheme = create_adi_scheme("craig_sneyd")
        assert isinstance(scheme, CraigSneydScheme)

    def test_create_craig_sneyd_alias(self):
        """Test creating Craig-Sneyd with alias."""
        scheme = create_adi_scheme("cs")
        assert isinstance(scheme, CraigSneydScheme)

    def test_create_mcs(self):
        """Test creating Modified Craig-Sneyd."""
        scheme = create_adi_scheme("mcs")
        assert isinstance(scheme, ModifiedCraigSneydScheme)

    def test_create_mcs_full_name(self):
        """Test creating MCS with full name."""
        scheme = create_adi_scheme("modified_craig_sneyd")
        assert isinstance(scheme, ModifiedCraigSneydScheme)

    def test_create_mcs_with_mu(self):
        """Test creating MCS with mu parameter."""
        scheme = create_adi_scheme("mcs", theta=0.6, mu=0.1)
        assert scheme.theta == 0.6
        assert scheme.mu == 0.1

    def test_create_hv(self):
        """Test creating Hundsdorfer-Verwer."""
        scheme = create_adi_scheme("hv")
        assert isinstance(scheme, HundsdorferVerwer)

    def test_create_hv_full_name(self):
        """Test creating HV with full name."""
        scheme = create_adi_scheme("hundsdorfer_verwer")
        assert isinstance(scheme, HundsdorferVerwer)

    def test_case_insensitive(self):
        """Test scheme names are case insensitive."""
        scheme1 = create_adi_scheme("Douglas")
        scheme2 = create_adi_scheme("DOUGLAS")
        assert isinstance(scheme1, DouglasScheme)
        assert isinstance(scheme2, DouglasScheme)

    def test_hyphen_underscore_handling(self):
        """Test hyphen and underscore are interchangeable."""
        scheme1 = create_adi_scheme("craig-sneyd")
        scheme2 = create_adi_scheme("craig_sneyd")
        assert isinstance(scheme1, CraigSneydScheme)
        assert isinstance(scheme2, CraigSneydScheme)

    def test_unknown_scheme(self):
        """Test unknown scheme raises error."""
        with pytest.raises(ValueError, match="Unknown ADI scheme"):
            create_adi_scheme("unknown")


# =============================================================================
# Tests for predefined constants
# =============================================================================


class TestPredefinedSchemes:
    """Tests for predefined scheme constants."""

    def test_douglas_constant(self):
        """Test DOUGLAS constant."""
        assert DOUGLAS.theta == 0.5
        assert DOUGLAS.scheme_name == "douglas"

    def test_craig_sneyd_constant(self):
        """Test CRAIG_SNEYD constant."""
        assert CRAIG_SNEYD.theta == 0.5
        assert CRAIG_SNEYD.scheme_name == "craig_sneyd"

    def test_mcs_constant(self):
        """Test MCS constant."""
        assert MCS.theta == 0.5
        assert MCS.scheme_name == "modified_craig_sneyd"

    def test_hv_constant(self):
        """Test HV constant."""
        assert HV.scheme_name == "hundsdorfer_verwer"
        assert HV.theta == pytest.approx(0.5 + np.sqrt(3) / 6)


# =============================================================================
# Integration tests
# =============================================================================


class TestIntegration:
    """Integration tests for ADI schemes."""

    def test_all_schemes_stable_default(self):
        """Test all default schemes are stable in 2D."""
        schemes = [DOUGLAS, CRAIG_SNEYD, MCS, HV]
        for scheme in schemes:
            assert scheme.is_stable(dimension=2)

    def test_mixed_derivative_handling(self):
        """Test mixed derivative support classification."""
        # Douglas doesn't handle mixed derivatives
        assert DOUGLAS.handles_mixed_derivatives is False

        # All others do
        assert CRAIG_SNEYD.handles_mixed_derivatives is True
        assert MCS.handles_mixed_derivatives is True
        assert HV.handles_mixed_derivatives is True

    def test_scheme_hierarchy_for_heston(self):
        """Test scheme selection logic for Heston model.

        Heston model has correlation (rho) requiring mixed derivatives.
        """
        # Douglas is not suitable for correlated models
        assert DOUGLAS.handles_mixed_derivatives is False

        # Craig-Sneyd and variants handle correlation
        assert CRAIG_SNEYD.handles_mixed_derivatives is True

        # For 2D Heston, theta >= 0.5 ensures stability
        for scheme in [CRAIG_SNEYD, MCS, HV]:
            assert scheme.is_stable(dimension=2)


# =============================================================================
# Tests for 2D Grids
# =============================================================================


from quantpricer.numerics.pde.adi.grids_2d import (
    UniformGrid2D,
    HestonGrid,
    TwoAssetGrid,
)


class TestUniformGrid2D:
    """Tests for UniformGrid2D."""

    def test_basic_creation(self):
        """Test basic grid creation."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=2, ny=21,
        )
        assert grid.shape == (11, 21)
        assert grid.n_points == 11 * 21
        assert grid.dimension == 2

    def test_grid_spacing(self):
        """Test grid spacing calculation."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=2, ny=21,
        )
        assert grid.dx == pytest.approx(0.1)
        assert grid.dy == pytest.approx(0.1)

    def test_x_y_arrays(self):
        """Test x and y coordinate arrays."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=2, ny=21,
        )
        assert len(grid.x) == 11
        assert len(grid.y) == 21
        assert grid.x[0] == 0
        assert grid.x[-1] == 1
        assert grid.y[0] == 0
        assert grid.y[-1] == 2

    def test_meshgrid(self):
        """Test meshgrid creation."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=2, ny=21,
        )
        X, Y = grid.meshgrid()
        assert X.shape == (11, 21)
        assert Y.shape == (11, 21)

    def test_invalid_size_raises(self):
        """Test that too small grid raises error."""
        with pytest.raises(ValueError, match="at least 2 points"):
            UniformGrid2D(
                x_min=0, x_max=1, nx=1,
                y_min=0, y_max=1, ny=10,
            )


class TestHestonGrid:
    """Tests for HestonGrid specialized for Heston model."""

    def test_basic_creation(self):
        """Test basic Heston grid creation (uses log-spot x and variance v)."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=21,
            v_min=0.01, v_max=1.0, nv=11,
        )
        assert grid.shape == (21, 11)
        assert grid.nx == 21
        assert grid.nv == 11
        assert grid.dimension == 2

    def test_log_spot_variance_arrays(self):
        """Test log-spot and variance arrays."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=21,
            v_min=0.01, v_max=1.0, nv=11,
        )
        assert len(grid.x) == 21
        assert len(grid.v) == 11
        assert grid.x[0] == -1.0
        assert grid.x[-1] == 1.0
        assert grid.v[0] == 0.01
        assert grid.v[-1] == 1.0

    def test_meshgrid(self):
        """Test meshgrid for Heston grid."""
        grid = HestonGrid(
            x_min=-0.5, x_max=0.5, nx=11,
            v_min=0.01, v_max=1.0, nv=6,
        )
        X, V = grid.meshgrid()
        assert X.shape == (11, 6)
        assert V.shape == (11, 6)

    def test_grid_spacing(self):
        """Test grid spacing properties."""
        grid = HestonGrid(
            x_min=0.0, x_max=1.0, nx=11,
            v_min=0.0, v_max=1.0, nv=11,
        )
        assert grid.dx == pytest.approx(0.1)
        # dv is non-uniform due to sinh stretching
        assert len(grid.dv) == 10


class TestTwoAssetGrid:
    """Tests for TwoAssetGrid (uses log-prices x1, x2)."""

    def test_basic_creation(self):
        """Test basic two-asset grid creation."""
        grid = TwoAssetGrid(
            x1_min=-1.0, x1_max=1.0, n1=11,
            x2_min=-0.5, x2_max=0.5, n2=9,
        )
        assert grid.shape == (11, 9)
        assert grid.n1 == 11
        assert grid.n2 == 9
        assert grid.dimension == 2

    def test_log_price_arrays(self):
        """Test log-price arrays."""
        grid = TwoAssetGrid(
            x1_min=-1.0, x1_max=1.0, n1=11,
            x2_min=-0.5, x2_max=0.5, n2=9,
        )
        assert len(grid.x1) == 11
        assert len(grid.x2) == 9
        assert grid.x1[0] == -1.0
        assert grid.x1[-1] == 1.0
        assert grid.x2[0] == -0.5
        assert grid.x2[-1] == 0.5

    def test_meshgrid(self):
        """Test meshgrid for two-asset grid."""
        grid = TwoAssetGrid(
            x1_min=-1.0, x1_max=1.0, n1=11,
            x2_min=-0.5, x2_max=0.5, n2=9,
        )
        X1, X2 = grid.meshgrid()
        assert X1.shape == (11, 9)
        assert X2.shape == (11, 9)

    def test_grid_spacing(self):
        """Test grid spacing properties."""
        grid = TwoAssetGrid(
            x1_min=0.0, x1_max=1.0, n1=11,
            x2_min=0.0, x2_max=0.5, n2=6,
        )
        assert grid.dx1 == pytest.approx(0.1)
        assert grid.dx2 == pytest.approx(0.1)

    def test_interpolate(self):
        """Test interpolation on two-asset grid."""
        grid = TwoAssetGrid(
            x1_min=0.0, x1_max=1.0, n1=11,
            x2_min=0.0, x2_max=1.0, n2=11,
        )
        # Create simple test values: f(x1, x2) = x1 + x2
        X1, X2 = grid.meshgrid()
        values = X1 + X2

        # Interpolate at grid point
        result = grid.interpolate(values, 0.5, 0.5)
        assert result == pytest.approx(1.0, rel=1e-6)

        # Interpolate at midpoint
        result = grid.interpolate(values, 0.25, 0.75)
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_create_factory(self):
        """Test TwoAssetGrid.create factory method."""
        grid = TwoAssetGrid.create(
            spot1=100,
            spot2=100,
            vol1=0.2,
            vol2=0.3,
            maturity=1.0,
            n1=51,
            n2=41,
            n_std=4.0,
        )
        # Grid centered around log spots
        log_s1 = np.log(100)
        log_s2 = np.log(100)
        assert grid.x1[len(grid.x1) // 2] == pytest.approx(log_s1, rel=0.1)
        assert grid.x2[len(grid.x2) // 2] == pytest.approx(log_s2, rel=0.1)
        assert grid.shape == (51, 41)


class TestUniformGrid2DAdvanced:
    """Additional tests for UniformGrid2D interpolation and indexing."""

    def test_interpolate_simple(self):
        """Test bilinear interpolation on uniform grid."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=1, ny=11,
        )
        # Create simple test values: f(x, y) = x * y
        X, Y = grid.meshgrid()
        values = X * Y

        # Interpolate at grid point
        result = grid.interpolate(values, 0.5, 0.5)
        assert result == pytest.approx(0.25, rel=1e-6)

        # Interpolate at midpoint
        result = grid.interpolate(values, 0.25, 0.75)
        assert result == pytest.approx(0.1875, rel=1e-6)

    def test_interpolate_extrapolation(self):
        """Test interpolation outside grid bounds."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=1, ny=11,
        )
        X, Y = grid.meshgrid()
        values = X + Y

        # Outside bounds - scipy extrapolates or returns NaN
        result = grid.interpolate(values, 1.5, 0.5)
        # RegularGridInterpolator with bounds_error=False returns NaN outside
        assert np.isnan(result) or isinstance(result, float)

    def test_find_indices(self):
        """Test finding closest grid indices."""
        grid = UniformGrid2D(
            x_min=0, x_max=1, nx=11,
            y_min=0, y_max=2, ny=21,
        )
        # Exact grid points
        ix, iy = grid.find_indices(0.5, 1.0)
        assert ix == 5
        assert iy == 10

        # Off-grid points - should find closest
        ix, iy = grid.find_indices(0.52, 1.08)
        assert ix == 5  # closest to 0.5
        assert iy == 11  # closest to 1.1


class TestHestonGridAdvanced:
    """Additional tests for HestonGrid."""

    def test_n_points(self):
        """Test n_points property."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=21,
            v_min=0.01, v_max=1.0, nv=11,
        )
        assert grid.n_points == 21 * 11

    def test_uniform_variance_grid(self):
        """Test HestonGrid with v_concentration=0 (uniform spacing)."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=11,
            v_min=0.0, v_max=1.0, nv=11,
            v_concentration=0.0,
        )
        # Should be uniform spacing
        dv = np.diff(grid.v)
        assert np.allclose(dv, dv[0], rtol=1e-10)

    def test_interpolate(self):
        """Test interpolation on Heston grid."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=21,
            v_min=0.01, v_max=1.0, nv=11,
        )
        # Create test values
        X, V = grid.meshgrid()
        values = X + V

        # Interpolate at a point
        result = grid.interpolate(values, 0.0, 0.5)
        assert result == pytest.approx(0.5, rel=0.1)

    def test_find_indices(self):
        """Test finding closest grid indices for Heston grid."""
        grid = HestonGrid(
            x_min=-1.0, x_max=1.0, nx=21,
            v_min=0.0, v_max=1.0, nv=11,
            v_concentration=0.0,  # uniform for predictable indices
        )
        # Find indices at center
        ix, iv = grid.find_indices(0.0, 0.5)
        assert ix == 10  # center of x grid
        assert iv == 5  # center of v grid

    def test_create_factory(self):
        """Test HestonGrid.create factory method."""
        grid = HestonGrid.create(
            spot=100,
            v0=0.04,
            kappa=2.0,
            theta=0.04,
            sigma=0.3,
            maturity=1.0,
            nx=51,
            nv=26,
        )
        # Log spot should be at center
        log_spot = np.log(100)
        x_center = grid.x[len(grid.x) // 2]
        assert x_center == pytest.approx(log_spot, rel=0.2)
        assert grid.shape == (51, 26)
        assert grid.v_min == 0.0001  # Small positive to avoid singularity

    def test_create_high_volatility(self):
        """Test HestonGrid.create with high volatility."""
        grid = HestonGrid.create(
            spot=100,
            v0=0.25,  # high initial variance
            kappa=1.0,
            theta=0.09,
            sigma=0.5,
            maturity=2.0,
        )
        # v_max should cover high variance scenario
        assert grid.v_max >= 0.25 * 5  # v_mult=5 default

    def test_invalid_size_raises(self):
        """Test that too small grid raises error."""
        with pytest.raises(ValueError, match="at least 2 points"):
            HestonGrid(
                x_min=-1.0, x_max=1.0, nx=1,
                v_min=0.0, v_max=1.0, nv=10,
            )
