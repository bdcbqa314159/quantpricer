"""
Tests for ODE solver infrastructure.

Covers:
- ODEResult, ODEConfig, ODEMethod (types.py)
- Factory functions (factory.py)
- Explicit solvers: Euler, RK4, RK23, RK45, DOP853 (methods.py)
- Implicit solvers: BDF, Radau, LSODA (implicit.py)
- Protocols: ODESolver, StiffODESolver (protocols.py)
"""

import pytest
import numpy as np

from quantpricer.numerics.ode.types import ODEResult, ODEConfig, ODEMethod
from quantpricer.numerics.ode.factory import (
    get_ode_solver,
    get_available_ode_solvers,
    get_ode_solver_class,
    recommend_ode_solver,
    list_ode_solver_aliases,
)
from quantpricer.numerics.ode.methods import (
    EulerSolver,
    RK4Solver,
    RK23Solver,
    RK45Solver,
    DOP853Solver,
    BaseODESolver,
)
from quantpricer.numerics.ode.implicit import (
    BDFSolver,
    RadauSolver,
    LSODASolver,
)
from quantpricer.numerics.ode.protocols import (
    ODESolver,
    StiffODESolver,
)


# =============================================================================
# Standard ODE Test Problems
# =============================================================================


def exponential_decay(t, y):
    """dy/dt = -y, solution: y(t) = y0 * exp(-t)."""
    return -y


def exponential_decay_jac(t, y):
    return np.array([[-1.0]])


def harmonic_oscillator(t, y):
    """d²x/dt² = -x  =>  y' = [y[1], -y[0]]
    Solution: x(t) = cos(t), v(t) = -sin(t) for y0 = [1, 0]."""
    return np.array([y[1], -y[0]])


def logistic_growth(t, y):
    """dy/dt = y*(1-y), solution: y(t) = 1/(1 + (1/y0 - 1)*exp(-t))."""
    return y * (1 - y)


def stiff_ode(t, y):
    """Stiff: dy/dt = -1000*(y - cos(t)) - sin(t)."""
    return -1000.0 * (y - np.cos(t)) - np.sin(t)


def stiff_ode_jac(t, y):
    return np.array([[-1000.0]])


def lorenz_system(t, y, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    """Lorenz system (chaotic)."""
    return np.array([
        sigma * (y[1] - y[0]),
        y[0] * (rho - y[2]) - y[1],
        y[0] * y[1] - beta * y[2],
    ])


# =============================================================================
# ODEMethod Enum Tests
# =============================================================================


class TestODEMethod:

    def test_explicit_methods(self):
        assert ODEMethod.EULER.value == "euler"
        assert ODEMethod.RK4.value == "rk4"
        assert ODEMethod.RK23.value == "rk23"
        assert ODEMethod.RK45.value == "rk45"
        assert ODEMethod.DOP853.value == "dop853"

    def test_implicit_methods(self):
        assert ODEMethod.BDF.value == "bdf"
        assert ODEMethod.RADAU.value == "radau"
        assert ODEMethod.LSODA.value == "lsoda"

    def test_total_count(self):
        assert len(ODEMethod) == 8


# =============================================================================
# ODEConfig Tests
# =============================================================================


class TestODEConfig:

    def test_defaults(self):
        config = ODEConfig()
        assert config.rtol == 1e-6
        assert config.atol == 1e-9
        assert config.max_step == float("inf")
        assert config.first_step is None
        assert config.dense_output is False
        assert config.max_nfev is None

    def test_high_accuracy(self):
        config = ODEConfig.high_accuracy()
        assert config.rtol == 1e-10
        assert config.atol == 1e-12

    def test_fast(self):
        config = ODEConfig.fast()
        assert config.rtol == 1e-4
        assert config.atol == 1e-6

    def test_default_classmethod(self):
        config = ODEConfig.default()
        assert config.rtol == 1e-6

    def test_invalid_rtol(self):
        with pytest.raises(ValueError, match="rtol must be positive"):
            ODEConfig(rtol=-1.0)

    def test_zero_rtol(self):
        with pytest.raises(ValueError, match="rtol must be positive"):
            ODEConfig(rtol=0.0)

    def test_invalid_atol(self):
        with pytest.raises(ValueError, match="atol must be positive"):
            ODEConfig(atol=-1e-9)

    def test_invalid_max_step(self):
        with pytest.raises(ValueError, match="max_step must be positive"):
            ODEConfig(max_step=-1.0)

    def test_invalid_first_step(self):
        with pytest.raises(ValueError, match="first_step must be positive"):
            ODEConfig(first_step=-0.1)

    def test_valid_first_step(self):
        config = ODEConfig(first_step=0.01)
        assert config.first_step == 0.01


# =============================================================================
# ODEResult Tests
# =============================================================================


class TestODEResult:

    @pytest.fixture
    def scalar_result(self):
        t = np.linspace(0, 5, 100)
        y = np.exp(-t)
        return ODEResult(t=t, y=y, success=True, n_evals=99)

    @pytest.fixture
    def system_result(self):
        t = np.linspace(0, 2 * np.pi, 100)
        y = np.column_stack([np.cos(t), -np.sin(t)])
        return ODEResult(t=t, y=y, success=True, n_evals=396)

    def test_y_final_scalar(self, scalar_result):
        y_final = scalar_result.y_final
        np.testing.assert_allclose(y_final, [np.exp(-5)], rtol=1e-6)

    def test_y_final_system(self, system_result):
        y_final = system_result.y_final
        assert y_final.shape == (2,)

    def test_t_final(self, scalar_result):
        assert scalar_result.t_final == pytest.approx(5.0)

    def test_n_points(self, scalar_result):
        assert scalar_result.n_points == 100

    def test_n_dims_scalar(self, scalar_result):
        assert scalar_result.n_dims == 1

    def test_n_dims_system(self, system_result):
        assert system_result.n_dims == 2

    def test_interpolation_scalar(self, scalar_result):
        """Test __call__ interpolation for scalar ODE."""
        val = scalar_result(2.5)
        np.testing.assert_allclose(val, [np.exp(-2.5)], rtol=1e-2)

    def test_interpolation_system(self, system_result):
        val = system_result(np.pi)
        # cos(pi) = -1, -sin(pi) = 0
        np.testing.assert_allclose(val[0], -1.0, atol=0.1)
        np.testing.assert_allclose(val[1], 0.0, atol=0.1)

    def test_repr_success(self, scalar_result):
        r = repr(scalar_result)
        assert "success" in r
        assert "n_points=100" in r

    def test_repr_failed(self):
        result = ODEResult(
            t=np.array([0, 1]), y=np.array([1.0, 0.5]),
            success=False, message="Failed", n_evals=10,
        )
        assert "failed" in repr(result)

    def test_repr_multidim(self, system_result):
        r = repr(system_result)
        assert "n_dims=2" in r


# =============================================================================
# Factory Tests
# =============================================================================


class TestODEFactory:

    def test_get_default(self):
        solver = get_ode_solver()
        assert solver.name == "rk45"

    def test_get_euler(self):
        solver = get_ode_solver("euler", n_steps=200)
        assert isinstance(solver, EulerSolver)
        assert solver.n_steps == 200

    def test_get_rk4(self):
        solver = get_ode_solver("rk4", n_steps=500)
        assert isinstance(solver, RK4Solver)

    def test_get_rk23(self):
        solver = get_ode_solver("rk23")
        assert isinstance(solver, RK23Solver)

    def test_get_rk45(self):
        solver = get_ode_solver("rk45")
        assert isinstance(solver, RK45Solver)

    def test_get_dop853(self):
        solver = get_ode_solver("dop853")
        assert isinstance(solver, DOP853Solver)

    def test_get_bdf(self):
        solver = get_ode_solver("bdf")
        assert isinstance(solver, BDFSolver)

    def test_get_radau(self):
        solver = get_ode_solver("radau")
        assert isinstance(solver, RadauSolver)

    def test_get_lsoda(self):
        solver = get_ode_solver("lsoda")
        assert isinstance(solver, LSODASolver)

    def test_get_with_config(self):
        config = ODEConfig(rtol=1e-10, atol=1e-12)
        solver = get_ode_solver("rk45", config=config)
        assert solver.config.rtol == 1e-10

    def test_get_by_alias_forward_euler(self):
        solver = get_ode_solver("forward_euler")
        assert isinstance(solver, EulerSolver)

    def test_get_by_alias_dopri5(self):
        solver = get_ode_solver("dopri5")
        assert isinstance(solver, RK45Solver)

    def test_get_by_alias_stiff(self):
        solver = get_ode_solver("stiff")
        assert isinstance(solver, BDFSolver)

    def test_get_by_alias_auto(self):
        solver = get_ode_solver("auto")
        assert isinstance(solver, LSODASolver)

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="Unknown ODE solver"):
            get_ode_solver("nonexistent")

    def test_get_class(self):
        cls = get_ode_solver_class("rk45")
        assert cls is RK45Solver

    def test_get_class_unknown(self):
        with pytest.raises(ValueError, match="Unknown ODE solver"):
            get_ode_solver_class("nonexistent")

    def test_available_solvers(self):
        available = get_available_ode_solvers()
        assert "euler" in available
        assert "rk4" in available
        assert "rk45" in available
        assert "bdf" in available
        assert "radau" in available
        assert "lsoda" in available

    def test_list_aliases(self):
        aliases = list_ode_solver_aliases()
        # euler has alias 'forward_euler'
        assert "euler" in aliases
        assert "forward_euler" in aliases["euler"]


# =============================================================================
# Recommend Solver Tests
# =============================================================================


class TestRecommendSolver:

    def test_unknown_stiffness(self):
        assert recommend_ode_solver(is_stiff=None) == "lsoda"

    def test_stiff_default(self):
        assert recommend_ode_solver(is_stiff=True) == "bdf"

    def test_stiff_high_accuracy_with_jacobian(self):
        assert recommend_ode_solver(is_stiff=True, accuracy="high", jacobian_available=True) == "radau"

    def test_stiff_high_accuracy_no_jacobian(self):
        assert recommend_ode_solver(is_stiff=True, accuracy="high", jacobian_available=False) == "bdf"

    def test_non_stiff_default(self):
        assert recommend_ode_solver(is_stiff=False) == "rk45"

    def test_non_stiff_high_accuracy(self):
        assert recommend_ode_solver(is_stiff=False, accuracy="high") == "dop853"

    def test_non_stiff_low_accuracy(self):
        assert recommend_ode_solver(is_stiff=False, accuracy="low") == "rk23"


# =============================================================================
# Euler Solver Tests
# =============================================================================


class TestEulerSolver:

    def test_properties(self):
        solver = EulerSolver(n_steps=100)
        assert solver.name == "euler"
        assert solver.order == 1
        assert solver.is_implicit is False

    def test_exponential_decay(self):
        solver = EulerSolver(n_steps=10000)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=2e-3)

    def test_system_ode(self):
        solver = EulerSolver(n_steps=10000)
        result = solver.solve(harmonic_oscillator, (0, 2 * np.pi), np.array([1.0, 0.0]))
        assert result.success
        assert result.n_dims == 2
        # After one period, should return near (1, 0) - but Euler has drift
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=0.1)

    def test_custom_t_eval(self):
        solver = EulerSolver()
        t_eval = np.array([0, 0.5, 1.0, 2.0, 5.0])
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]), t_eval=t_eval)
        assert len(result.t) == 5
        assert result.n_points == 5

    def test_n_evals_reported(self):
        solver = EulerSolver(n_steps=100)
        result = solver.solve(exponential_decay, (0, 1), np.array([1.0]))
        assert result.n_evals == 100

    def test_convergence_order(self):
        """Euler should have order 1 convergence."""
        errors = []
        for n in [100, 200, 400, 800]:
            solver = EulerSolver(n_steps=n)
            result = solver.solve(exponential_decay, (0, 1), np.array([1.0]))
            error = abs(result.y_final[0] - np.exp(-1))
            errors.append(error)
        # Error should halve roughly when steps double (order 1)
        ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
        for ratio in ratios:
            assert 1.8 < ratio < 2.2


# =============================================================================
# RK4 Solver Tests
# =============================================================================


class TestRK4Solver:

    def test_properties(self):
        solver = RK4Solver(n_steps=100)
        assert solver.name == "rk4"
        assert solver.order == 4
        assert solver.is_implicit is False

    def test_exponential_decay(self):
        solver = RK4Solver(n_steps=100)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-6)

    def test_harmonic_oscillator(self):
        solver = RK4Solver(n_steps=1000)
        result = solver.solve(harmonic_oscillator, (0, 2 * np.pi), np.array([1.0, 0.0]))
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=1e-6)
        np.testing.assert_allclose(result.y_final[1], 0.0, atol=1e-5)

    def test_n_evals_4_per_step(self):
        solver = RK4Solver(n_steps=100)
        result = solver.solve(exponential_decay, (0, 1), np.array([1.0]))
        assert result.n_evals == 400

    def test_much_more_accurate_than_euler(self):
        solver_euler = EulerSolver(n_steps=100)
        solver_rk4 = RK4Solver(n_steps=100)
        result_euler = solver_euler.solve(exponential_decay, (0, 1), np.array([1.0]))
        result_rk4 = solver_rk4.solve(exponential_decay, (0, 1), np.array([1.0]))
        error_euler = abs(result_euler.y_final[0] - np.exp(-1))
        error_rk4 = abs(result_rk4.y_final[0] - np.exp(-1))
        assert error_rk4 < error_euler * 1e-4

    def test_convergence_order(self):
        """RK4 should have order 4 convergence."""
        errors = []
        for n in [20, 40, 80]:
            solver = RK4Solver(n_steps=n)
            result = solver.solve(exponential_decay, (0, 1), np.array([1.0]))
            error = abs(result.y_final[0] - np.exp(-1))
            errors.append(error)
        # Error should reduce by ~16x when steps double (order 4)
        ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
        for ratio in ratios:
            assert 12 < ratio < 20


# =============================================================================
# RK23 Solver Tests (Adaptive)
# =============================================================================


class TestRK23Solver:

    def test_properties(self):
        solver = RK23Solver()
        assert solver.name == "rk23"
        assert solver.order == 3
        assert solver.is_implicit is False

    def test_exponential_decay(self):
        solver = RK23Solver()
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-4)

    def test_with_config(self):
        config = ODEConfig(rtol=1e-8, atol=1e-10)
        solver = RK23Solver(config=config)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-6)

    def test_t_eval(self):
        solver = RK23Solver()
        t_eval = np.linspace(0, 5, 50)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]), t_eval=t_eval)
        assert len(result.t) == 50

    def test_system_ode(self):
        solver = RK23Solver()
        result = solver.solve(harmonic_oscillator, (0, 2 * np.pi), np.array([1.0, 0.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=1e-3)


# =============================================================================
# RK45 Solver Tests (Adaptive)
# =============================================================================


class TestRK45Solver:

    def test_properties(self):
        solver = RK45Solver()
        assert solver.name == "rk45"
        assert solver.order == 5
        assert solver.is_implicit is False

    def test_exponential_decay(self):
        solver = RK45Solver()
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-5)

    def test_harmonic_oscillator(self):
        solver = RK45Solver()
        result = solver.solve(harmonic_oscillator, (0, 2 * np.pi), np.array([1.0, 0.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=1e-5)
        np.testing.assert_allclose(result.y_final[1], 0.0, atol=1e-4)

    def test_logistic_growth(self):
        solver = RK45Solver()
        result = solver.solve(logistic_growth, (0, 10), np.array([0.1]))
        assert result.success
        expected = 1.0 / (1.0 + (1.0 / 0.1 - 1.0) * np.exp(-10.0))
        np.testing.assert_allclose(result.y_final, [expected], rtol=1e-5)

    def test_with_t_eval(self):
        solver = RK45Solver()
        t_eval = np.linspace(0, 5, 200)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]), t_eval=t_eval)
        assert len(result.t) == 200
        expected = np.exp(-t_eval)
        np.testing.assert_allclose(result.y[:], expected, rtol=1e-4)

    def test_high_accuracy_config(self):
        config = ODEConfig.high_accuracy()
        solver = RK45Solver(config=config)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-9)

    def test_lorenz_system(self):
        """3D chaotic system should still integrate."""
        solver = RK45Solver()
        y0 = np.array([1.0, 1.0, 1.0])
        result = solver.solve(lorenz_system, (0, 1), y0)
        assert result.success
        assert result.n_dims == 3


# =============================================================================
# DOP853 Solver Tests
# =============================================================================


class TestDOP853Solver:

    def test_properties(self):
        solver = DOP853Solver()
        assert solver.name == "dop853"
        assert solver.order == 8
        assert solver.is_implicit is False

    def test_exponential_decay_high_accuracy(self):
        config = ODEConfig(rtol=1e-12, atol=1e-14)
        solver = DOP853Solver(config=config)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-11)

    def test_harmonic_oscillator(self):
        config = ODEConfig(rtol=1e-10, atol=1e-12)
        solver = DOP853Solver(config=config)
        result = solver.solve(harmonic_oscillator, (0, 4 * np.pi), np.array([1.0, 0.0]))
        # After 2 full periods, should be back to (1, 0)
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=1e-8)

    def test_most_accurate_explicit(self):
        """DOP853 should be more accurate than RK45 for same default config."""
        config = ODEConfig(rtol=1e-10, atol=1e-12)
        solver_rk45 = RK45Solver(config=config)
        solver_dop = DOP853Solver(config=config)
        result_rk45 = solver_rk45.solve(exponential_decay, (0, 10), np.array([1.0]))
        result_dop = solver_dop.solve(exponential_decay, (0, 10), np.array([1.0]))
        error_rk45 = abs(result_rk45.y_final[0] - np.exp(-10))
        error_dop = abs(result_dop.y_final[0] - np.exp(-10))
        assert error_dop <= error_rk45 * 1.1  # DOP853 should be at least as good


# =============================================================================
# BDF Solver Tests (Implicit)
# =============================================================================


class TestBDFSolver:

    def test_properties(self):
        solver = BDFSolver()
        assert solver.name == "bdf"
        assert solver.order == 5
        assert solver.is_implicit is True

    def test_exponential_decay(self):
        solver = BDFSolver()
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-4)

    def test_stiff_ode(self):
        """BDF should handle stiff ODE that explicit solvers struggle with."""
        solver = BDFSolver()
        result = solver.solve(stiff_ode, (0, 1), np.array([1.0]))
        assert result.success
        expected = np.cos(1.0)
        np.testing.assert_allclose(result.y_final, [expected], rtol=1e-3)

    def test_stiff_with_jacobian(self):
        solver = BDFSolver()
        result = solver.solve(stiff_ode, (0, 1), np.array([1.0]), jacobian=stiff_ode_jac)
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.cos(1.0)], rtol=1e-3)

    def test_solve_with_jacobian_method(self):
        solver = BDFSolver()
        result = solver.solve_with_jacobian(
            stiff_ode, (0, 1), np.array([1.0]), jacobian=stiff_ode_jac,
        )
        assert result.success

    def test_with_t_eval(self):
        solver = BDFSolver()
        t_eval = np.linspace(0, 5, 50)
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]), t_eval=t_eval)
        assert len(result.t) == 50

    def test_stiff_solver_protocol(self):
        solver = BDFSolver()
        assert isinstance(solver, StiffODESolver)


# =============================================================================
# Radau Solver Tests (Implicit)
# =============================================================================


class TestRadauSolver:

    def test_properties(self):
        solver = RadauSolver()
        assert solver.name == "radau"
        assert solver.order == 5
        assert solver.is_implicit is True

    def test_exponential_decay(self):
        solver = RadauSolver()
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-4)

    def test_very_stiff_ode(self):
        """Radau should handle very stiff problems."""
        def very_stiff(t, y):
            return -10000.0 * (y - np.cos(t)) - np.sin(t)

        solver = RadauSolver()
        result = solver.solve(very_stiff, (0, 1), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.cos(1.0)], rtol=1e-2)

    def test_solve_with_jacobian_method(self):
        solver = RadauSolver()
        result = solver.solve_with_jacobian(
            stiff_ode, (0, 1), np.array([1.0]), jacobian=stiff_ode_jac,
        )
        assert result.success

    def test_stiff_solver_protocol(self):
        solver = RadauSolver()
        assert isinstance(solver, StiffODESolver)


# =============================================================================
# LSODA Solver Tests (Auto-switching)
# =============================================================================


class TestLSODASolver:

    def test_properties(self):
        solver = LSODASolver()
        assert solver.name == "lsoda"
        assert solver.order == 5
        assert solver.is_implicit is True

    def test_non_stiff_ode(self):
        solver = LSODASolver()
        result = solver.solve(exponential_decay, (0, 5), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.exp(-5)], rtol=1e-4)

    def test_stiff_ode(self):
        """LSODA should auto-detect stiffness and switch to BDF."""
        solver = LSODASolver()
        result = solver.solve(stiff_ode, (0, 1), np.array([1.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final, [np.cos(1.0)], rtol=1e-3)

    def test_system_ode(self):
        solver = LSODASolver()
        result = solver.solve(harmonic_oscillator, (0, 2 * np.pi), np.array([1.0, 0.0]))
        assert result.success
        np.testing.assert_allclose(result.y_final[0], 1.0, atol=1e-4)


# =============================================================================
# Cross-Solver Comparison Tests
# =============================================================================


class TestSolverComparisons:
    """Verify all solvers agree on standard problems."""

    @pytest.mark.parametrize("method", ["rk4", "rk23", "rk45", "dop853", "bdf", "radau", "lsoda"])
    def test_all_solvers_exponential_decay(self, method):
        kwargs = {"n_steps": 1000} if method == "rk4" else {}
        solver = get_ode_solver(method, **kwargs)
        result = solver.solve(exponential_decay, (0, 3), np.array([2.0]))
        assert result.success
        expected = 2.0 * np.exp(-3)
        np.testing.assert_allclose(result.y_final, [expected], rtol=1e-2)

    @pytest.mark.parametrize("method", ["rk45", "dop853", "bdf", "radau", "lsoda"])
    def test_all_adaptive_solvers_logistic(self, method):
        solver = get_ode_solver(method)
        result = solver.solve(logistic_growth, (0, 10), np.array([0.1]))
        assert result.success
        expected = 1.0 / (1.0 + 9.0 * np.exp(-10.0))
        np.testing.assert_allclose(result.y_final, [expected], rtol=1e-3)


# =============================================================================
# Protocol Conformance Tests
# =============================================================================


class TestProtocols:

    @pytest.mark.parametrize("solver_cls", [
        EulerSolver, RK4Solver, RK23Solver, RK45Solver, DOP853Solver,
        BDFSolver, RadauSolver, LSODASolver,
    ])
    def test_ode_solver_protocol(self, solver_cls):
        solver = solver_cls()
        assert isinstance(solver, ODESolver)
        assert hasattr(solver, "name")
        assert hasattr(solver, "order")
        assert hasattr(solver, "is_implicit")
        assert hasattr(solver, "solve")

    @pytest.mark.parametrize("solver_cls", [BDFSolver, RadauSolver])
    def test_stiff_solver_protocol(self, solver_cls):
        solver = solver_cls()
        assert isinstance(solver, StiffODESolver)
        assert hasattr(solver, "solve_with_jacobian")


# =============================================================================
# BaseODESolver Tests
# =============================================================================


class TestBaseODESolver:

    def test_default_config(self):
        solver = EulerSolver()
        assert solver.config.rtol == 1e-6
        assert solver.config.atol == 1e-9

    def test_custom_config(self):
        config = ODEConfig(rtol=1e-8)
        solver = RK45Solver(config=config)
        assert solver.config.rtol == 1e-8

    def test_to_result_conversion(self):
        """Test _to_result handles scipy result correctly."""
        solver = RK45Solver()
        result = solver.solve(exponential_decay, (0, 1), np.array([1.0]))
        assert isinstance(result, ODEResult)
        assert result.success
        assert result.n_evals is not None
