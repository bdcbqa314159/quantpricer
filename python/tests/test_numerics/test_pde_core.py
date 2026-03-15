"""
Tests for PDE core modules (Phase 7).

Tests grids, boundary conditions, and 1D finite difference solver.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.pde.grids import (
    UniformGrid1D,
    SinhGrid1D,
    TanhGrid1D,
    create_grid_for_option,
)

from quantpricer.numerics.pde.boundary_conditions import (
    DirichletBC,
    NeumannBC,
    LinearityBC,
    CallBoundaryConditions,
    PutBoundaryConditions,
    create_option_boundary_conditions,
)

from quantpricer.numerics.pde.fd_1d import (
    FiniteDifferenceSolver1D,
    get_default_fd_solver,
)

from quantpricer.numerics.pde.protocols import BoundaryType, GridType


# =============================================================================
# Tests for UniformGrid1D
# =============================================================================


class TestUniformGrid1D:
    """Tests for UniformGrid1D."""

    def test_basic_creation(self):
        """Test basic grid creation."""
        grid = UniformGrid1D(_x_min=0.0, _x_max=1.0, _n_points=11)

        assert grid.n_points == 11
        assert grid.x_min == 0.0
        assert grid.x_max == 1.0
        assert grid.dimension == 1
        assert grid.grid_type == GridType.UNIFORM
        assert_allclose(grid.dx, 0.1)

    def test_points_array(self):
        """Test points array is correctly generated."""
        grid = UniformGrid1D(_x_min=0.0, _x_max=1.0, _n_points=11)
        expected = np.linspace(0.0, 1.0, 11)
        assert_allclose(grid.points, expected)

    def test_spacing_uniform(self):
        """Test spacing is uniform."""
        grid = UniformGrid1D(_x_min=0.0, _x_max=2.0, _n_points=5)

        # Individual spacing
        assert_allclose(grid.spacing(0), 0.5)
        assert_allclose(grid.spacing(1), 0.5)

        # All spacings
        spacings = grid.spacing()
        assert len(spacings) == 4
        assert_allclose(spacings, 0.5)

    def test_interpolate(self):
        """Test linear interpolation."""
        grid = UniformGrid1D(_x_min=0.0, _x_max=1.0, _n_points=11)
        values = grid.points ** 2  # Quadratic function

        # Interpolate at grid point
        assert_allclose(grid.interpolate(values, 0.5), 0.25)

        # Interpolate between points
        result = grid.interpolate(values, 0.55)
        assert 0.25 < result < 0.36  # Between 0.5² and 0.6²

    def test_find_index(self):
        """Test finding nearest index."""
        grid = UniformGrid1D(_x_min=0.0, _x_max=1.0, _n_points=11)

        assert grid.find_index(0.0) == 0
        assert grid.find_index(1.0) == 10
        assert grid.find_index(0.52) == 5  # Nearest to 0.5

    def test_validation_n_points(self):
        """Test validation of n_points."""
        with pytest.raises(ValueError, match="at least 2"):
            UniformGrid1D(_x_min=0.0, _x_max=1.0, _n_points=1)

    def test_validation_bounds(self):
        """Test validation of bounds."""
        with pytest.raises(ValueError, match="greater than"):
            UniformGrid1D(_x_min=1.0, _x_max=0.0, _n_points=10)

    def test_for_option_log_space(self):
        """Test creating grid for option in log space."""
        grid = UniformGrid1D.for_option(
            spot=100.0,
            volatility=0.2,
            maturity=1.0,
            n_std=3.0,
            n_points=50,
            log_space=True,
        )

        log_spot = np.log(100.0)
        half_width = 3.0 * 0.2 * np.sqrt(1.0)

        assert grid.n_points == 50
        assert_allclose(grid.x_min, log_spot - half_width)
        assert_allclose(grid.x_max, log_spot + half_width)

    def test_for_option_price_space(self):
        """Test creating grid for option in price space."""
        grid = UniformGrid1D.for_option(
            spot=100.0,
            volatility=0.2,
            maturity=1.0,
            n_std=3.0,
            n_points=50,
            log_space=False,
        )

        assert grid.n_points == 50
        assert grid.x_min > 0  # Should be positive
        assert grid.x_max > 100  # Should extend beyond spot


# =============================================================================
# Tests for SinhGrid1D
# =============================================================================


class TestSinhGrid1D:
    """Tests for SinhGrid1D."""

    def test_basic_creation(self):
        """Test basic sinh grid creation."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=2.0,
            _x_focus=1.0,
            _n_points=21,
            _concentration=0.1,
        )

        assert grid.n_points == 21
        assert grid.x_min == 0.0
        assert grid.x_max == 2.0
        assert grid.x_focus == 1.0
        assert grid.dimension == 1
        assert grid.grid_type == GridType.SINH

    def test_concentration_near_focus(self):
        """Test that points are concentrated near focus."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=2.0,
            _x_focus=1.0,
            _n_points=21,
            _concentration=0.1,  # Low concentration = more clustering
        )

        # Points should be denser near focus
        # Check spacing near focus is smaller than at boundaries
        spacings = grid.spacing()
        middle_idx = len(spacings) // 2

        # Middle spacings should be smaller (more concentrated)
        middle_spacing = np.mean(spacings[middle_idx-2:middle_idx+2])
        edge_spacing = np.mean([spacings[0], spacings[1], spacings[-1], spacings[-2]])

        assert middle_spacing < edge_spacing

    def test_spacing_by_index(self):
        """Test getting spacing by index."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=11,
            _concentration=0.5,
        )

        # Should return float for single index
        assert isinstance(grid.spacing(0), float)
        assert isinstance(grid.spacing(5), float)

    def test_spacing_index_error(self):
        """Test spacing raises error for invalid index."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=11,
            _concentration=0.5,
        )

        with pytest.raises(IndexError):
            grid.spacing(100)

    def test_interpolate(self):
        """Test interpolation on sinh grid."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=21,
            _concentration=0.5,
        )

        values = np.sin(np.pi * grid.points)

        # Interpolate at a point
        result = grid.interpolate(values, 0.5)
        expected = np.sin(np.pi * 0.5)  # Should be close to 1.0
        assert_allclose(result, expected, atol=0.1)

    def test_find_index(self):
        """Test finding index on sinh grid."""
        grid = SinhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=21,
            _concentration=0.5,
        )

        idx = grid.find_index(0.5)
        assert grid.points[idx] == pytest.approx(0.5, abs=0.1)

    def test_validation_n_points(self):
        """Test validation of n_points."""
        with pytest.raises(ValueError, match="at least 2"):
            SinhGrid1D(_x_min=0.0, _x_max=1.0, _x_focus=0.5, _n_points=1)

    def test_validation_bounds(self):
        """Test validation of bounds."""
        with pytest.raises(ValueError, match="greater than"):
            SinhGrid1D(_x_min=1.0, _x_max=0.0, _x_focus=0.5, _n_points=10)

    def test_validation_concentration(self):
        """Test validation of concentration."""
        with pytest.raises(ValueError, match="positive"):
            SinhGrid1D(_x_min=0.0, _x_max=1.0, _x_focus=0.5, _n_points=10, _concentration=0.0)

    def test_for_option(self):
        """Test creating sinh grid for option pricing."""
        grid = SinhGrid1D.for_option(
            spot=100.0,
            strike=100.0,
            volatility=0.2,
            maturity=1.0,
            n_std=3.0,
            n_points=50,
            concentration=0.1,
            log_space=True,
        )

        assert grid.n_points == 50
        assert grid.x_focus == pytest.approx(np.log(100.0))


# =============================================================================
# Tests for TanhGrid1D
# =============================================================================


class TestTanhGrid1D:
    """Tests for TanhGrid1D."""

    def test_basic_creation(self):
        """Test basic tanh grid creation."""
        grid = TanhGrid1D(
            _x_min=0.0,
            _x_max=2.0,
            _x_focus=1.0,
            _n_points=21,
            _concentration=2.0,
        )

        assert grid.n_points == 21
        assert grid.x_min == 0.0
        assert grid.x_max == 2.0
        assert grid.dimension == 1
        assert grid.grid_type == GridType.ADAPTIVE

    def test_spacing(self):
        """Test spacing on tanh grid."""
        grid = TanhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=11,
            _concentration=2.0,
        )

        # All spacings
        spacings = grid.spacing()
        assert len(spacings) == 10

        # Individual spacing
        assert isinstance(grid.spacing(0), float)

    def test_interpolate(self):
        """Test interpolation on tanh grid."""
        grid = TanhGrid1D(
            _x_min=0.0,
            _x_max=1.0,
            _x_focus=0.5,
            _n_points=21,
            _concentration=2.0,
        )

        values = grid.points ** 2
        result = grid.interpolate(values, 0.5)
        assert result == pytest.approx(0.25, abs=0.1)


# =============================================================================
# Tests for create_grid_for_option
# =============================================================================


class TestCreateGridForOption:
    """Tests for grid factory function."""

    def test_uniform_grid(self):
        """Test creating uniform grid."""
        grid = create_grid_for_option(
            spot=100.0,
            strike=100.0,
            volatility=0.2,
            maturity=1.0,
            n_points=50,
            grid_type="uniform",
        )

        assert isinstance(grid, UniformGrid1D)
        assert grid.n_points == 50

    def test_sinh_grid(self):
        """Test creating sinh grid."""
        grid = create_grid_for_option(
            spot=100.0,
            strike=100.0,
            volatility=0.2,
            maturity=1.0,
            n_points=50,
            grid_type="sinh",
        )

        assert isinstance(grid, SinhGrid1D)
        assert grid.n_points == 50

    def test_tanh_grid(self):
        """Test creating tanh grid."""
        grid = create_grid_for_option(
            spot=100.0,
            strike=100.0,
            volatility=0.2,
            maturity=1.0,
            n_points=50,
            grid_type="tanh",
        )

        assert isinstance(grid, TanhGrid1D)
        assert grid.n_points == 50

    def test_unknown_grid_type(self):
        """Test error for unknown grid type."""
        with pytest.raises(ValueError, match="Unknown grid type"):
            create_grid_for_option(
                spot=100.0,
                strike=100.0,
                volatility=0.2,
                maturity=1.0,
                grid_type="unknown",
            )


# =============================================================================
# Tests for DirichletBC
# =============================================================================


class TestDirichletBC:
    """Tests for Dirichlet boundary conditions."""

    def test_constant_value(self):
        """Test constant boundary value."""
        bc = DirichletBC(value=5.0)

        assert bc.bc_type == BoundaryType.DIRICHLET
        assert bc.get_value(t=0.0, S=0.0) == 5.0
        assert bc.get_value(t=1.0, S=10.0) == 5.0

    def test_callable_value(self):
        """Test time-dependent boundary value."""
        bc = DirichletBC(value=lambda t: t * 2.0)

        assert bc.get_value(t=0.0, S=0.0) == 0.0
        assert bc.get_value(t=1.0, S=0.0) == 2.0
        assert bc.get_value(t=0.5, S=0.0) == 1.0


# =============================================================================
# Tests for NeumannBC
# =============================================================================


class TestNeumannBC:
    """Tests for Neumann boundary conditions."""

    def test_constant_derivative(self):
        """Test constant derivative."""
        bc = NeumannBC(derivative=1.0)

        assert bc.bc_type == BoundaryType.NEUMANN
        assert bc.get_derivative(t=0.0) == 1.0
        assert bc.get_derivative(t=1.0) == 1.0

    def test_callable_derivative(self):
        """Test time-dependent derivative."""
        bc = NeumannBC(derivative=lambda t: np.exp(-t))

        assert_allclose(bc.get_derivative(t=0.0), 1.0)
        assert_allclose(bc.get_derivative(t=1.0), np.exp(-1.0))


# =============================================================================
# Tests for LinearityBC
# =============================================================================


class TestLinearityBC:
    """Tests for linearity boundary conditions."""

    def test_bc_type(self):
        """Test boundary condition type."""
        bc = LinearityBC()
        assert bc.bc_type == BoundaryType.LINEARITY


# =============================================================================
# Tests for CallBoundaryConditions
# =============================================================================


class TestCallBoundaryConditions:
    """Tests for call option boundary conditions."""

    def test_lower_boundary(self):
        """Test lower boundary (S -> 0)."""
        bc = CallBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        # Call value -> 0 as S -> 0
        assert bc.lower_value(t=0.0, x=-10.0) == 0.0
        assert bc.lower_value(t=0.5, x=-10.0) == 0.0

    def test_upper_boundary_at_maturity(self):
        """Test upper boundary at maturity (T-t = 0)."""
        bc = CallBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        log_s = np.log(200.0)  # S = 200
        # At maturity (t=1), V = max(S - K, 0) = 200 - 100 = 100
        value = bc.upper_value(t=1.0, x=log_s)
        assert value == pytest.approx(100.0)

    def test_upper_boundary_with_time_value(self):
        """Test upper boundary with time to maturity."""
        bc = CallBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        log_s = np.log(200.0)  # S = 200
        # At t=0, V = S - K*e^{-rT} = 200 - 100*e^{-0.05} ≈ 200 - 95.12
        value = bc.upper_value(t=0.0, x=log_s)
        expected = 200.0 - 100.0 * np.exp(-0.05)
        assert value == pytest.approx(expected)

    def test_apply_methods(self):
        """Test apply boundary condition methods."""
        bc = CallBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        # Create mock grid
        class MockGrid:
            x_min = np.log(50.0)
            x_max = np.log(200.0)

        grid = MockGrid()
        V = np.ones(10) * 50.0  # Initial values

        V_lower = bc.apply_lower(V, t=0.5, grid=grid)
        assert V_lower[0] == 0.0  # Lower BC applied
        assert V_lower[1] == 50.0  # Interior unchanged

        V_upper = bc.apply_upper(V, t=0.5, grid=grid)
        assert V_upper[-1] != 50.0  # Upper BC changed
        assert V_upper[-2] == 50.0  # Interior unchanged

        V_both = bc.apply(V, t=0.5, grid=grid)
        assert V_both[0] == 0.0  # Lower applied
        assert V_both[-1] != 50.0  # Upper applied

    def test_upper_boundary_spot_space(self):
        """Test upper boundary in spot space (not log space)."""
        bc = CallBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=False,  # Spot space
        )

        S = 200.0  # Spot price directly
        # At t=0, V = S - K*e^{-rT}
        value = bc.upper_value(t=0.0, x=S)
        expected = S - 100.0 * np.exp(-0.05)
        assert value == pytest.approx(expected)

        # At maturity
        value_maturity = bc.upper_value(t=1.0, x=S)
        assert value_maturity == pytest.approx(100.0)  # S - K = 200 - 100


# =============================================================================
# Tests for PutBoundaryConditions
# =============================================================================


class TestPutBoundaryConditions:
    """Tests for put option boundary conditions."""

    def test_lower_boundary(self):
        """Test lower boundary (S -> 0)."""
        bc = PutBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        # Put value -> K*e^{-r(T-t)} as S -> 0
        # At maturity (t=1), V = K = 100
        value = bc.lower_value(t=1.0, x=-10.0)
        assert value == pytest.approx(100.0)

        # At t=0, V = K*e^{-rT}
        value = bc.lower_value(t=0.0, x=-10.0)
        expected = 100.0 * np.exp(-0.05)
        assert value == pytest.approx(expected)

    def test_upper_boundary(self):
        """Test upper boundary (S -> ∞)."""
        bc = PutBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        # Put value -> 0 as S -> ∞
        assert bc.upper_value(t=0.0, x=10.0) == 0.0
        assert bc.upper_value(t=0.5, x=10.0) == 0.0

    def test_apply_methods(self):
        """Test apply boundary condition methods."""
        bc = PutBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        class MockGrid:
            x_min = np.log(50.0)
            x_max = np.log(200.0)

        grid = MockGrid()
        V = np.ones(10) * 50.0

        V_both = bc.apply(V, t=0.5, grid=grid)
        assert V_both[0] != 50.0  # Lower BC applied
        assert V_both[-1] == 0.0  # Upper BC is 0 for put

    def test_apply_lower_method(self):
        """Test apply_lower method specifically."""
        bc = PutBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        class MockGrid:
            x_min = np.log(50.0)
            x_max = np.log(200.0)

        grid = MockGrid()
        V = np.ones(10) * 50.0

        V_lower = bc.apply_lower(V, t=0.5, grid=grid)
        # Only lower boundary should change
        assert V_lower[0] != 50.0
        assert V_lower[-1] == 50.0  # Upper unchanged

    def test_apply_upper_method(self):
        """Test apply_upper method specifically."""
        bc = PutBoundaryConditions(
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        class MockGrid:
            x_min = np.log(50.0)
            x_max = np.log(200.0)

        grid = MockGrid()
        V = np.ones(10) * 50.0

        V_upper = bc.apply_upper(V, t=0.5, grid=grid)
        # Only upper boundary should change
        assert V_upper[0] == 50.0  # Lower unchanged
        assert V_upper[-1] == 0.0  # Upper is 0 for put


# =============================================================================
# Tests for create_option_boundary_conditions
# =============================================================================


class TestCreateOptionBoundaryConditions:
    """Tests for boundary conditions factory."""

    def test_create_call_bc(self):
        """Test creating call boundary conditions."""
        bc = create_option_boundary_conditions(
            is_call=True,
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        assert isinstance(bc, CallBoundaryConditions)
        assert bc.strike == 100.0
        assert bc.rate == 0.05

    def test_create_put_bc(self):
        """Test creating put boundary conditions."""
        bc = create_option_boundary_conditions(
            is_call=False,
            strike=100.0,
            rate=0.05,
            maturity=1.0,
            log_space=True,
        )

        assert isinstance(bc, PutBoundaryConditions)
        assert bc.strike == 100.0


# =============================================================================
# Tests for FiniteDifferenceSolver1D
# =============================================================================


class TestFiniteDifferenceSolver1D:
    """Tests for 1D finite difference solver."""

    def test_solver_creation(self):
        """Test solver creation with defaults."""
        solver = FiniteDifferenceSolver1D()

        assert solver.n_spatial == 200
        assert solver.n_time == 100
        assert solver.solver_type == "fd_1d"

    def test_solver_with_parameters(self):
        """Test solver creation with custom parameters."""
        solver = FiniteDifferenceSolver1D(
            n_spatial=100,
            n_time=50,
            n_std=4.0,
            grid_type="sinh",
        )

        assert solver.n_spatial == 100
        assert solver.n_time == 50
        assert solver.n_std == 4.0
        assert solver.grid_type == "sinh"

    def test_european_call_atm(self):
        """Test European call pricing at-the-money."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )

        # Compare to Black-Scholes analytical price
        from scipy.stats import norm
        d1 = (np.log(100/100) + (0.05 + 0.5*0.2**2)*1) / (0.2*np.sqrt(1))
        d2 = d1 - 0.2*np.sqrt(1)
        bs_price = 100*norm.cdf(d1) - 100*np.exp(-0.05)*norm.cdf(d2)

        assert result.price == pytest.approx(bs_price, rel=0.05)
        assert result.converged

    def test_european_put_atm(self):
        """Test European put pricing at-the-money."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )

        # Compare to Black-Scholes analytical price
        from scipy.stats import norm
        d1 = (np.log(100/100) + (0.05 + 0.5*0.2**2)*1) / (0.2*np.sqrt(1))
        d2 = d1 - 0.2*np.sqrt(1)
        bs_put = 100*np.exp(-0.05)*norm.cdf(-d2) - 100*norm.cdf(-d1)

        assert result.price == pytest.approx(bs_put, rel=0.05)

    def test_put_call_parity(self):
        """Test put-call parity holds."""
        solver = FiniteDifferenceSolver1D(n_spatial=150, n_time=75)

        spot = 100.0
        strike = 100.0
        rate = 0.05
        maturity = 1.0

        call_result = solver.price_european(
            spot=spot, strike=strike, maturity=maturity,
            volatility=0.2, rate=rate, is_call=True,
        )

        put_result = solver.price_european(
            spot=spot, strike=strike, maturity=maturity,
            volatility=0.2, rate=rate, is_call=False,
        )

        # Put-call parity: C - P = S - K*e^{-rT}
        parity_lhs = call_result.price - put_result.price
        parity_rhs = spot - strike * np.exp(-rate * maturity)

        assert parity_lhs == pytest.approx(parity_rhs, rel=0.02)

    def test_american_put(self):
        """Test American put pricing."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=100)

        result = solver.price_american(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )

        # American put >= European put
        eu_result = solver.price_european(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
        )

        assert result.price >= eu_result.price - 0.01  # Allow small numerical error
        assert result.converged

    def test_american_call_no_dividend(self):
        """Test American call equals European call (no dividend)."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        am_result = solver.price_american(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0, is_call=True,
        )

        eu_result = solver.price_european(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0, is_call=True,
        )

        # Should be very close (never optimal to exercise early)
        assert am_result.price == pytest.approx(eu_result.price, rel=0.02)

    def test_greeks_computed(self):
        """Test that Greeks are computed."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_european(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )

        # Delta should be around 0.5 for ATM call
        assert 0.3 < result.delta < 0.8

        # Gamma should be positive
        assert result.gamma > 0

    def test_different_grid_types(self):
        """Test solver works with different grid types."""
        for grid_type in ["uniform", "sinh"]:
            solver = FiniteDifferenceSolver1D(
                n_spatial=80,
                n_time=40,
                grid_type=grid_type,
            )

            result = solver.price_european(
                spot=100.0, strike=100.0, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True,
            )

            assert result.converged
            assert 5 < result.price < 15  # Reasonable range

    def test_store_history(self):
        """Test storing value history."""
        solver = FiniteDifferenceSolver1D(
            n_spatial=50,
            n_time=25,
            store_history=True,
        )

        result = solver.price_european(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )

        assert result.solution is not None
        assert result.solution.value_history is not None
        assert result.solution.value_history.shape == (26, 50)  # n_time+1 x n_spatial

    def test_exercise_boundary_american(self):
        """Test exercise boundary is computed for American options."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_american(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
        )

        # American put should have exercise boundary
        assert result.exercise_boundary is not None
        assert result.exercise_times is not None
        assert len(result.exercise_boundary) == 51  # n_time + 1


class TestGetDefaultFDSolver:
    """Tests for default solver factory."""

    def test_returns_solver(self):
        """Test that factory returns a solver instance."""
        solver = get_default_fd_solver()
        assert isinstance(solver, FiniteDifferenceSolver1D)


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_very_short_maturity(self):
        """Test pricing with very short maturity."""
        solver = FiniteDifferenceSolver1D(n_spatial=50, n_time=10)

        result = solver.price_european(
            spot=100.0, strike=100.0, maturity=0.01,  # ~4 days
            volatility=0.2, rate=0.05, is_call=True,
        )

        # Price should be close to intrinsic value
        assert result.converged
        assert result.price > 0

    def test_deep_itm_call(self):
        """Test deep in-the-money call."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_european(
            spot=150.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )

        # Deep ITM call price should be close to S - K*e^{-rT}
        intrinsic = 150.0 - 100.0 * np.exp(-0.05)
        assert result.price >= intrinsic - 1.0
        assert result.delta > 0.9  # Delta near 1

    def test_deep_otm_put(self):
        """Test deep out-of-the-money put."""
        solver = FiniteDifferenceSolver1D(n_spatial=100, n_time=50)

        result = solver.price_european(
            spot=150.0, strike=100.0, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
        )

        # Deep OTM put should have low value
        assert result.price < 2.0
        assert result.price >= 0

    def test_high_volatility(self):
        """Test with high volatility."""
        solver = FiniteDifferenceSolver1D(n_spatial=150, n_time=100)

        result = solver.price_european(
            spot=100.0, strike=100.0, maturity=1.0,
            volatility=0.8,  # 80% vol
            rate=0.05, is_call=True,
        )

        assert result.converged
        assert result.price > 20  # Higher vol = higher option price
