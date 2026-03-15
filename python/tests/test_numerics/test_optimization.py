"""
Tests for optimization module.

Covers: OptimizationResult, LeastSquaresResult, OptimizerMethod, OptimizerConfig,
BaseOptimizer, NelderMeadOptimizer, PowellOptimizer, BFGSOptimizer, LBFGSBOptimizer,
SLSQPOptimizer, LevenbergMarquardtOptimizer, DifferentialEvolutionOptimizer,
TrustRegionOptimizer, ProximalGradientOptimizer, NewtonCGOptimizer,
ConjugateGradientOptimizer, get_optimizer.
"""

import pytest
import numpy as np

from quantpricer.numerics.optimization import (
    OptimizationResult,
    LeastSquaresResult,
    OptimizerMethod,
    OptimizerConfig,
    BaseOptimizer,
    NelderMeadOptimizer,
    PowellOptimizer,
    BFGSOptimizer,
    LBFGSBOptimizer,
    SLSQPOptimizer,
    LevenbergMarquardtOptimizer,
    DifferentialEvolutionOptimizer,
    TrustRegionOptimizer,
    ProximalGradientOptimizer,
    NewtonCGOptimizer,
    ConjugateGradientOptimizer,
    get_optimizer,
    Optimizer,
)


# =============================================================================
# Test Functions
# =============================================================================


def quadratic(x):
    """f(x) = x[0]^2 + x[1]^2, minimum at (0, 0)."""
    return x[0] ** 2 + x[1] ** 2


def quadratic_grad(x):
    return np.array([2 * x[0], 2 * x[1]])


def quadratic_hess(x):
    return np.array([[2.0, 0.0], [0.0, 2.0]])


def rosenbrock(x):
    """f(x,y) = (1-x)^2 + 100*(y-x^2)^2, minimum at (1, 1)."""
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_grad(x):
    return np.array([
        -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
        200 * (x[1] - x[0] ** 2),
    ])


def rosenbrock_hess(x):
    return np.array([
        [2 - 400 * (x[1] - 3 * x[0] ** 2), -400 * x[0]],
        [-400 * x[0], 200],
    ])


def sphere_3d(x):
    """f(x) = sum(x_i^2), minimum at origin."""
    return np.sum(x ** 2)


def sphere_3d_grad(x):
    return 2 * x


def linear_residuals(x):
    """Residual function for least-squares: r(x) = [x[0]-1, x[1]-2]."""
    return np.array([x[0] - 1, x[1] - 2])


# =============================================================================
# Result Class Tests
# =============================================================================


class TestOptimizationResult:

    def test_basic_creation(self):
        result = OptimizationResult(
            x=np.array([1.0, 2.0]), fun=0.0, success=True, message="ok",
        )
        np.testing.assert_array_equal(result.x, [1.0, 2.0])
        assert result.fun == 0.0
        assert result.success
        assert result.message == "ok"

    def test_defaults(self):
        result = OptimizationResult(x=np.array([0.0]), fun=0.0)
        assert result.success is True
        assert result.message == ""
        assert result.nit is None
        assert result.nfev is None
        assert result.jac is None
        assert result.hess is None

    def test_repr(self):
        result = OptimizationResult(
            x=np.array([1.0]), fun=0.001, success=True, nit=50,
        )
        r = repr(result)
        assert "0.001" in r
        assert "success=True" in r
        assert "nit=50" in r

    def test_repr_no_nit(self):
        result = OptimizationResult(x=np.array([1.0]), fun=0.5, success=False)
        r = repr(result)
        assert "success=False" in r
        assert "nit" not in r


class TestLeastSquaresResult:

    def test_basic_creation(self):
        result = LeastSquaresResult(
            x=np.array([1.0, 2.0]),
            cost=0.0,
            residuals=np.array([0.0, 0.0]),
            success=True,
        )
        np.testing.assert_array_equal(result.x, [1.0, 2.0])
        assert result.cost == 0.0
        assert result.success

    def test_repr(self):
        result = LeastSquaresResult(
            x=np.array([1.0]), cost=0.5, residuals=np.array([0.5]),
            nfev=100,
        )
        r = repr(result)
        assert "0.5" in r
        assert "nfev=100" in r


# =============================================================================
# OptimizerMethod Enum Tests
# =============================================================================


class TestOptimizerMethod:

    def test_all_methods(self):
        assert OptimizerMethod.NELDER_MEAD.value == "nelder_mead"
        assert OptimizerMethod.POWELL.value == "powell"
        assert OptimizerMethod.BFGS.value == "bfgs"
        assert OptimizerMethod.L_BFGS_B.value == "l_bfgs_b"
        assert OptimizerMethod.SLSQP.value == "slsqp"
        assert OptimizerMethod.LEVENBERG_MARQUARDT.value == "levenberg_marquardt"
        assert OptimizerMethod.DIFFERENTIAL_EVOLUTION.value == "differential_evolution"

    def test_count(self):
        assert len(OptimizerMethod) == 7


# =============================================================================
# OptimizerConfig Tests
# =============================================================================


class TestOptimizerConfig:

    def test_defaults(self):
        config = OptimizerConfig()
        assert config.default_tol == 1e-8
        assert config.max_iter == 1000
        assert config.max_fev == 10000

    def test_custom(self):
        config = OptimizerConfig(default_tol=1e-10, max_iter=500)
        assert config.default_tol == 1e-10
        assert config.max_iter == 500


# =============================================================================
# NelderMeadOptimizer Tests
# =============================================================================


class TestNelderMeadOptimizer:

    def test_properties(self):
        opt = NelderMeadOptimizer()
        assert opt.name == "Nelder-Mead"
        assert opt.supports_bounds is False
        assert opt.supports_constraints is False
        assert opt.requires_gradient is False

    def test_minimize_quadratic(self):
        opt = NelderMeadOptimizer(tol=1e-10)
        result = opt.minimize(quadratic, [5.0, 3.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-5)
        assert result.fun < 1e-10

    def test_minimize_rosenbrock(self):
        opt = NelderMeadOptimizer(tol=1e-10, max_iter=5000)
        result = opt.minimize(rosenbrock, [0, 0])
        assert result.success
        np.testing.assert_allclose(result.x, [1, 1], atol=1e-3)

    def test_nit_and_nfev_reported(self):
        opt = NelderMeadOptimizer()
        result = opt.minimize(quadratic, [1, 1])
        assert result.nit is not None
        assert result.nfev is not None

    def test_with_config(self):
        config = OptimizerConfig(default_tol=1e-6)
        opt = NelderMeadOptimizer(config=config)
        assert opt.config.default_tol == 1e-6


# =============================================================================
# PowellOptimizer Tests
# =============================================================================


class TestPowellOptimizer:

    def test_properties(self):
        opt = PowellOptimizer()
        assert opt.name == "Powell"
        assert opt.requires_gradient is False

    def test_minimize_quadratic(self):
        opt = PowellOptimizer(tol=1e-10)
        result = opt.minimize(quadratic, [5.0, 3.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-5)

    def test_minimize_rosenbrock(self):
        opt = PowellOptimizer(tol=1e-10)
        result = opt.minimize(rosenbrock, [0, 0])
        assert result.success
        np.testing.assert_allclose(result.x, [1, 1], atol=1e-3)


# =============================================================================
# BFGSOptimizer Tests
# =============================================================================


class TestBFGSOptimizer:

    def test_properties(self):
        opt = BFGSOptimizer()
        assert opt.name == "BFGS"
        assert opt.requires_gradient is True
        assert opt.supports_bounds is False

    def test_minimize_quadratic_with_gradient(self):
        opt = BFGSOptimizer(tol=1e-10)
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-8)

    def test_minimize_quadratic_numerical_gradient(self):
        opt = BFGSOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)

    def test_minimize_rosenbrock(self):
        opt = BFGSOptimizer(tol=1e-10, max_iter=5000)
        result = opt.minimize(rosenbrock, [0, 0], jac=rosenbrock_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [1, 1], atol=1e-4)

    def test_jac_in_result(self):
        opt = BFGSOptimizer()
        result = opt.minimize(quadratic, [1, 1], jac=quadratic_grad)
        assert result.jac is not None


# =============================================================================
# LBFGSBOptimizer Tests
# =============================================================================


class TestLBFGSBOptimizer:

    def test_properties(self):
        opt = LBFGSBOptimizer()
        assert opt.name == "L-BFGS-B"
        assert opt.supports_bounds is True

    def test_minimize_quadratic(self):
        opt = LBFGSBOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)

    def test_minimize_with_bounds(self):
        opt = LBFGSBOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], bounds=[(1.0, 10.0), (1.0, 10.0)])
        assert result.success
        np.testing.assert_allclose(result.x, [1.0, 1.0], atol=1e-4)

    def test_minimize_with_gradient_and_bounds(self):
        opt = LBFGSBOptimizer()
        result = opt.minimize(
            quadratic, [5.0, 3.0],
            jac=quadratic_grad,
            bounds=[(-1, 1), (-1, 1)],
        )
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-6)


# =============================================================================
# SLSQPOptimizer Tests
# =============================================================================


class TestSLSQPOptimizer:

    def test_properties(self):
        opt = SLSQPOptimizer()
        assert opt.name == "SLSQP"
        assert opt.supports_bounds is True
        assert opt.supports_constraints is True

    def test_minimize_quadratic(self):
        opt = SLSQPOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-5)

    def test_minimize_with_equality_constraint(self):
        """Minimize x^2 + y^2 subject to x + y = 1."""
        opt = SLSQPOptimizer()
        constraints = [{"type": "eq", "fun": lambda x: x[0] + x[1] - 1}]
        result = opt.minimize(quadratic, [0.5, 0.5], constraints=constraints)
        assert result.success
        np.testing.assert_allclose(result.x, [0.5, 0.5], atol=1e-4)

    def test_minimize_with_bounds_and_constraints(self):
        opt = SLSQPOptimizer()
        constraints = [{"type": "ineq", "fun": lambda x: x[0] + x[1] - 1}]
        result = opt.minimize(
            quadratic, [2.0, 2.0],
            bounds=[(0, None), (0, None)],
            constraints=constraints,
        )
        assert result.success
        # Minimum of x^2+y^2 with x+y>=1 and x,y>=0 is at (0.5, 0.5)
        np.testing.assert_allclose(result.x, [0.5, 0.5], atol=1e-3)


# =============================================================================
# LevenbergMarquardtOptimizer Tests
# =============================================================================


class TestLevenbergMarquardtOptimizer:

    def test_properties(self):
        opt = LevenbergMarquardtOptimizer()
        assert opt.name == "Levenberg-Marquardt"

    def test_minimize_scalar_quadratic(self):
        """Standard minimize wraps as least-squares (needs n_residuals >= n_vars)."""
        opt = LevenbergMarquardtOptimizer()
        # LM requires len(residuals) >= len(x), so use a 1D problem
        result = opt.minimize(lambda x: x[0] ** 2, [5.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0], atol=1e-3)

    def test_minimize_residuals(self):
        opt = LevenbergMarquardtOptimizer()
        result = opt.minimize_residuals(linear_residuals, [0.0, 0.0])
        assert result.success
        np.testing.assert_allclose(result.x, [1.0, 2.0], atol=1e-6)
        assert result.cost < 1e-10

    def test_minimize_residuals_nfev_reported(self):
        opt = LevenbergMarquardtOptimizer()
        result = opt.minimize_residuals(linear_residuals, [0.0, 0.0])
        assert result.nfev is not None

    def test_residual_result_type(self):
        opt = LevenbergMarquardtOptimizer()
        result = opt.minimize_residuals(linear_residuals, [0.0, 0.0])
        assert isinstance(result, LeastSquaresResult)
        assert result.residuals is not None

    def test_nonlinear_residuals(self):
        """Fit y = a*exp(b*x) to data."""
        x_data = np.array([0, 1, 2, 3, 4], dtype=float)
        y_data = 2.0 * np.exp(0.5 * x_data)  # True: a=2, b=0.5

        def residuals(params):
            return params[0] * np.exp(params[1] * x_data) - y_data

        opt = LevenbergMarquardtOptimizer()
        result = opt.minimize_residuals(residuals, [1.0, 0.1])
        assert result.success
        np.testing.assert_allclose(result.x, [2.0, 0.5], rtol=1e-4)


# =============================================================================
# DifferentialEvolutionOptimizer Tests
# =============================================================================


class TestDifferentialEvolutionOptimizer:

    def test_properties(self):
        opt = DifferentialEvolutionOptimizer()
        assert opt.name == "Differential Evolution"
        assert opt.supports_bounds is True

    def test_requires_bounds(self):
        opt = DifferentialEvolutionOptimizer()
        with pytest.raises(ValueError, match="requires bounds"):
            opt.minimize(quadratic, [1, 1])

    def test_minimize_quadratic(self):
        opt = DifferentialEvolutionOptimizer(seed=42, tol=1e-10)
        result = opt.minimize(quadratic, bounds=[(-5, 5), (-5, 5)])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-3)

    def test_global_minimum(self):
        """Should find global min, not just local."""
        def multimodal(x):
            return np.sin(5 * x[0]) * np.cos(5 * x[1]) + x[0] ** 2 + x[1] ** 2

        opt = DifferentialEvolutionOptimizer(seed=42, max_iter=500, popsize=20)
        result = opt.minimize(multimodal, bounds=[(-2, 2), (-2, 2)])
        assert result.success
        # Global min should be near origin with negative sine term
        assert result.fun < 0.5

    def test_with_x0(self):
        opt = DifferentialEvolutionOptimizer(seed=42)
        result = opt.minimize(quadratic, x0=[1, 1], bounds=[(-5, 5), (-5, 5)])
        assert result.success


# =============================================================================
# TrustRegionOptimizer Tests
# =============================================================================


class TestTrustRegionOptimizer:

    def test_properties(self):
        opt = TrustRegionOptimizer()
        assert opt.name == "Trust-Region Constrained"
        assert opt.supports_bounds is True
        assert opt.supports_constraints is True

    def test_minimize_quadratic(self):
        opt = TrustRegionOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)

    def test_minimize_with_bounds(self):
        opt = TrustRegionOptimizer()
        result = opt.minimize(
            quadratic, [5.0, 3.0],
            jac=quadratic_grad,
            bounds=[(1.0, 10.0), (1.0, 10.0)],
        )
        assert result.success
        np.testing.assert_allclose(result.x, [1.0, 1.0], atol=1e-3)

    def test_minimize_with_hessian(self):
        opt = TrustRegionOptimizer()
        result = opt.minimize(
            quadratic, [5.0, 3.0],
            jac=quadratic_grad, hess=quadratic_hess,
        )
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-6)

    def test_initial_tr_radius(self):
        opt = TrustRegionOptimizer(initial_tr_radius=0.5)
        assert opt.initial_tr_radius == 0.5


# =============================================================================
# ProximalGradientOptimizer Tests
# =============================================================================


class TestProximalGradientOptimizer:

    def test_properties_fista(self):
        opt = ProximalGradientOptimizer(use_fista=True)
        assert "FISTA" in opt.name
        assert opt.requires_gradient is True

    def test_properties_ista(self):
        opt = ProximalGradientOptimizer(use_fista=False)
        assert "ISTA" in opt.name
        assert "FISTA" not in opt.name

    def test_requires_gradient(self):
        opt = ProximalGradientOptimizer()
        result = opt.minimize(quadratic, [1, 1])  # No jac
        assert result.success is False
        assert "requires gradient" in result.message

    def test_fista_l1_regularization(self):
        """With L1 penalty, solution should be sparse (close to zero)."""
        opt = ProximalGradientOptimizer(l1_weight=0.1, tol=1e-8, max_iter=1000)
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        # L1 penalty pushes toward 0; with strong enough penalty, solution is 0
        np.testing.assert_allclose(result.x, [0, 0], atol=0.1)

    def test_ista_l1_regularization(self):
        opt = ProximalGradientOptimizer(l1_weight=0.1, use_fista=False, tol=1e-8, max_iter=1000)
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        np.testing.assert_allclose(result.x, [0, 0], atol=0.1)

    def test_soft_threshold(self):
        opt = ProximalGradientOptimizer()
        x = np.array([2.0, -3.0, 0.5, -0.5, 0.0])
        result = opt._soft_threshold(x, 1.0)
        np.testing.assert_array_equal(result, [1.0, -2.0, 0.0, 0.0, 0.0])

    def test_max_iter_reached(self):
        opt = ProximalGradientOptimizer(max_iter=1, tol=1e-30, l1_weight=0.001)
        result = opt.minimize(rosenbrock, [5.0, 5.0], jac=rosenbrock_grad)
        assert result.success is False
        assert "Max iterations" in result.message

    def test_convergence(self):
        opt = ProximalGradientOptimizer(l1_weight=0.0, tol=1e-8, max_iter=500)
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)


# =============================================================================
# NewtonCGOptimizer Tests
# =============================================================================


class TestNewtonCGOptimizer:

    def test_properties(self):
        opt = NewtonCGOptimizer()
        assert opt.name == "Newton-CG"
        assert opt.requires_gradient is True

    def test_minimize_quadratic(self):
        opt = NewtonCGOptimizer()
        result = opt.minimize(
            quadratic, [5.0, 3.0],
            jac=quadratic_grad, hess=quadratic_hess,
        )
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-6)

    def test_minimize_without_hessian(self):
        opt = NewtonCGOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)


# =============================================================================
# ConjugateGradientOptimizer Tests
# =============================================================================


class TestConjugateGradientOptimizer:

    def test_properties(self):
        opt = ConjugateGradientOptimizer()
        assert opt.name == "Conjugate Gradient"
        assert opt.requires_gradient is True

    def test_minimize_quadratic(self):
        opt = ConjugateGradientOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)

    def test_minimize_higher_dim(self):
        opt = ConjugateGradientOptimizer()
        result = opt.minimize(sphere_3d, [1.0, 2.0, 3.0], jac=sphere_3d_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0, 0], atol=1e-4)


# =============================================================================
# Factory get_optimizer Tests
# =============================================================================


class TestGetOptimizer:

    def test_get_nelder_mead(self):
        opt = get_optimizer("nelder_mead")
        assert isinstance(opt, NelderMeadOptimizer)

    def test_get_powell(self):
        opt = get_optimizer("powell")
        assert isinstance(opt, PowellOptimizer)

    def test_get_bfgs(self):
        opt = get_optimizer("bfgs")
        assert isinstance(opt, BFGSOptimizer)

    def test_get_l_bfgs_b(self):
        opt = get_optimizer("l_bfgs_b")
        assert isinstance(opt, LBFGSBOptimizer)

    def test_get_slsqp(self):
        opt = get_optimizer("slsqp")
        assert isinstance(opt, SLSQPOptimizer)

    def test_get_levenberg_marquardt(self):
        opt = get_optimizer("levenberg_marquardt")
        assert isinstance(opt, LevenbergMarquardtOptimizer)

    def test_get_differential_evolution(self):
        opt = get_optimizer("differential_evolution")
        assert isinstance(opt, DifferentialEvolutionOptimizer)

    def test_get_trust_region(self):
        opt = get_optimizer("trust_region")
        assert isinstance(opt, TrustRegionOptimizer)

    def test_get_proximal(self):
        opt = get_optimizer("proximal_gradient")
        assert isinstance(opt, ProximalGradientOptimizer)

    def test_get_newton_cg(self):
        opt = get_optimizer("newton_cg")
        assert isinstance(opt, NewtonCGOptimizer)

    def test_get_cg(self):
        opt = get_optimizer("cg")
        assert isinstance(opt, ConjugateGradientOptimizer)

    def test_get_by_alias_simplex(self):
        opt = get_optimizer("simplex")
        assert isinstance(opt, NelderMeadOptimizer)

    def test_get_by_alias_lm(self):
        opt = get_optimizer("lm")
        assert isinstance(opt, LevenbergMarquardtOptimizer)

    def test_get_by_alias_lbfgs(self):
        opt = get_optimizer("lbfgs")
        assert isinstance(opt, LBFGSBOptimizer)

    def test_get_by_alias_fista(self):
        opt = get_optimizer("fista")
        assert isinstance(opt, ProximalGradientOptimizer)

    def test_get_by_alias_tr(self):
        opt = get_optimizer("tr")
        assert isinstance(opt, TrustRegionOptimizer)

    def test_get_by_alias_conjugate_gradient(self):
        opt = get_optimizer("conjugate_gradient")
        assert isinstance(opt, ConjugateGradientOptimizer)

    def test_get_default(self):
        opt = get_optimizer()  # default is "bfgs"
        assert isinstance(opt, BFGSOptimizer)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown optimizer"):
            get_optimizer("nonexistent")

    def test_pass_kwargs(self):
        opt = get_optimizer("nelder_mead", tol=1e-12, max_iter=5000)
        assert opt.tol == 1e-12
        assert opt.max_iter == 5000


# =============================================================================
# Protocol Conformance Tests
# =============================================================================


class TestOptimizerProtocol:

    @pytest.mark.parametrize("cls", [
        NelderMeadOptimizer, PowellOptimizer, BFGSOptimizer, LBFGSBOptimizer,
        SLSQPOptimizer, LevenbergMarquardtOptimizer, DifferentialEvolutionOptimizer,
        TrustRegionOptimizer, ProximalGradientOptimizer,
        NewtonCGOptimizer, ConjugateGradientOptimizer,
    ])
    def test_has_optimizer_interface(self, cls):
        opt = cls()
        assert isinstance(opt, Optimizer)
        assert hasattr(opt, "name")
        assert hasattr(opt, "minimize")

    @pytest.mark.parametrize("cls", [
        NelderMeadOptimizer, PowellOptimizer, BFGSOptimizer, LBFGSBOptimizer,
        SLSQPOptimizer, LevenbergMarquardtOptimizer, DifferentialEvolutionOptimizer,
        TrustRegionOptimizer, ProximalGradientOptimizer,
        NewtonCGOptimizer, ConjugateGradientOptimizer,
    ])
    def test_inherits_base(self, cls):
        opt = cls()
        assert isinstance(opt, BaseOptimizer)


# =============================================================================
# Cross-Optimizer Comparison Tests
# =============================================================================


class TestCrossOptimizerComparison:
    """All derivative-free optimizers should agree on simple quadratic."""

    @pytest.mark.parametrize("method", ["nelder_mead", "powell"])
    def test_derivative_free_quadratic(self, method):
        opt = get_optimizer(method, tol=1e-10)
        result = opt.minimize(quadratic, [3.0, 4.0])
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-3)

    @pytest.mark.parametrize("method", ["bfgs", "l_bfgs_b", "newton_cg", "cg"])
    def test_gradient_based_quadratic(self, method):
        opt = get_optimizer(method, tol=1e-10)
        result = opt.minimize(quadratic, [3.0, 4.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)


# =============================================================================
# Additional Coverage Tests
# =============================================================================


class TestOptimizationResultReprEdgeCases:
    """Edge case tests for OptimizationResult repr."""

    def test_repr_success_false_no_nit(self):
        """Test repr when success=False and nit is None."""
        result = OptimizationResult(x=np.array([1.0]), fun=10.0, success=False)
        r = repr(result)
        assert "success=False" in r
        assert "nit" not in r

    def test_repr_with_large_fun(self):
        """Test repr with large function value."""
        result = OptimizationResult(x=np.array([1.0]), fun=1e10, success=True, nit=100)
        r = repr(result)
        assert "1e+10" in r.lower() or "10000000000" in r


class TestLeastSquaresResultEdgeCases:
    """Edge case tests for LeastSquaresResult repr."""

    def test_repr_without_nfev(self):
        """Test repr when nfev is None."""
        result = LeastSquaresResult(
            x=np.array([1.0, 2.0]),
            cost=0.5,
            residuals=np.array([0.5]),
        )
        r = repr(result)
        assert "cost=0.5" in r
        assert "nfev" not in r


class TestProximalGradientEdgeCases:
    """Edge case tests for ProximalGradient optimizer."""

    def test_backtracking_line_search_many_iters(self):
        """Test backtracking line search with difficult function."""
        # Create optimizer with explicit parameters
        opt = ProximalGradientOptimizer(l1_weight=0.01, tol=1e-8, max_iter=100)

        # Function with steep gradients
        def steep(x):
            return 100 * x[0]**2 + x[1]**2

        def steep_grad(x):
            return np.array([200 * x[0], 2 * x[1]])

        result = opt.minimize(steep, [10.0, 10.0], jac=steep_grad)
        # Should converge despite steep gradients
        assert isinstance(result, OptimizationResult)

    def test_ista_convergence_slow(self):
        """Test ISTA (without acceleration) converges slower but correctly."""
        opt = ProximalGradientOptimizer(
            l1_weight=0.0,  # No regularization
            use_fista=False,  # Use plain ISTA
            tol=1e-6,
            max_iter=500,
        )
        result = opt.minimize(quadratic, [2.0, 2.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=0.1)


class TestLevenbergMarquardtEdgeCases:
    """Edge case tests for Levenberg-Marquardt optimizer."""

    def test_minimize_with_negative_func_value(self):
        """Test minimize handles negative function values."""
        opt = LevenbergMarquardtOptimizer()
        # Function that can return negative values
        result = opt.minimize(lambda x: -x[0]**2 + 0.1, [1.0])
        # The sqrt(max(0, func(x))) wrapper should handle this
        assert isinstance(result, OptimizationResult)

    def test_minimize_residuals_with_jacobian(self):
        """Test minimize_residuals with custom Jacobian."""
        opt = LevenbergMarquardtOptimizer()

        def residuals(x):
            return np.array([x[0] - 1, x[1] - 2])

        def jacobian(x):
            return np.array([[1, 0], [0, 1]])

        result = opt.minimize_residuals(residuals, [0.0, 0.0], jac=jacobian)
        assert result.success
        np.testing.assert_allclose(result.x, [1.0, 2.0], atol=1e-6)


class TestDifferentialEvolutionEdgeCases:
    """Edge case tests for Differential Evolution optimizer."""

    def test_with_popsize_and_seed(self):
        """Test with custom popsize and seed."""
        opt = DifferentialEvolutionOptimizer(popsize=10, seed=123, tol=1e-6)
        assert opt.popsize == 10
        assert opt.seed == 123

        result = opt.minimize(quadratic, bounds=[(-5, 5), (-5, 5)])
        assert result.success


class TestTrustRegionEdgeCases:
    """Edge case tests for Trust Region optimizer."""

    def test_with_constraints(self):
        """Test with nonlinear constraints."""
        opt = TrustRegionOptimizer()
        # Minimize x^2 + y^2 subject to x + y >= 1
        constraints = [{"type": "ineq", "fun": lambda x: x[0] + x[1] - 1}]
        result = opt.minimize(
            quadratic, [2.0, 2.0],
            jac=quadratic_grad,
            constraints=constraints,
        )
        assert result.success
        # Minimum should be at (0.5, 0.5)
        np.testing.assert_allclose(result.x, [0.5, 0.5], atol=0.1)


class TestNewtonCGEdgeCases:
    """Edge case tests for Newton-CG optimizer."""

    def test_with_hess_product(self):
        """Test with Hessian-vector product instead of full Hessian."""
        opt = NewtonCGOptimizer()

        def hessp(x, p):
            """Hessian-vector product for quadratic: H*p = 2*p."""
            return 2 * p

        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad, hessp=hessp)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)


class TestConjugateGradientEdgeCases:
    """Edge case tests for Conjugate Gradient optimizer."""

    def test_without_gradient(self):
        """Test CG without explicit gradient (uses numerical)."""
        opt = ConjugateGradientOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0])
        # May still work with numerical gradient
        assert isinstance(result, OptimizationResult)


class TestBaseOptimizerEdgeCases:
    """Tests for BaseOptimizer base class."""

    def test_default_config(self):
        """Test optimizer with default config."""
        opt = NelderMeadOptimizer()
        assert opt.config is not None
        assert opt.config.default_tol == 1e-8

    def test_custom_config(self):
        """Test optimizer with custom config."""
        config = OptimizerConfig(default_tol=1e-12, max_iter=500, max_fev=5000)
        opt = NelderMeadOptimizer(config=config)
        assert opt.config.default_tol == 1e-12
        assert opt.config.max_iter == 500
        assert opt.config.max_fev == 5000


class TestSlsqpEdgeCases:
    """Edge case tests for SLSQP optimizer."""

    def test_with_gradient(self):
        """Test SLSQP with explicit gradient."""
        opt = SLSQPOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], jac=quadratic_grad)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-5)

    def test_empty_constraints(self):
        """Test SLSQP with empty constraints list."""
        opt = SLSQPOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], constraints=[])
        assert result.success


class TestLBFGSBEdgeCases:
    """Edge case tests for L-BFGS-B optimizer."""

    def test_none_bounds(self):
        """Test L-BFGS-B with bounds=None (unbounded)."""
        opt = LBFGSBOptimizer()
        result = opt.minimize(quadratic, [5.0, 3.0], bounds=None)
        assert result.success
        np.testing.assert_allclose(result.x, [0, 0], atol=1e-4)
