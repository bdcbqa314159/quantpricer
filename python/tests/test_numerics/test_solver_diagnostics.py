"""
Tests for solver diagnostics and benchmarking module.

Tests:
- ConvergencePoint, ConvergenceHistory (dataclasses)
- ConvergenceTracker (convergence monitoring)
- Benchmark functions (rosenbrock, rastrigin, sphere, etc.)
- BenchmarkProblem, BenchmarkResult, BenchmarkReport
- benchmark_solvers, benchmark_optimizers
- recommend_solver, recommend_optimizer
- SolverLogger
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose
import logging

from quantpricer.numerics.diagnostics import (
    ConvergencePoint,
    ConvergenceHistory,
    ConvergenceTracker,
    BenchmarkProblem,
    BenchmarkResult,
    BenchmarkReport,
    rosenbrock,
    rastrigin,
    sphere,
    ackley,
    beale,
    himmelblau,
    booth,
    get_benchmark_problems,
    get_root_finding_problems,
    benchmark_solvers,
    benchmark_optimizers,
    recommend_solver,
    recommend_optimizer,
    setup_numerics_logging,
    SolverLogger,
)


# =============================================================================
# ConvergencePoint Tests
# =============================================================================


class TestConvergencePoint:
    """Tests for ConvergencePoint dataclass."""

    def test_creation(self):
        point = ConvergencePoint(
            iteration=1,
            x=0.5,
            f_value=0.25,
            residual=0.1,
            elapsed_time=0.001,
        )
        assert point.iteration == 1
        assert point.x == 0.5
        assert point.f_value == 0.25
        assert point.residual == 0.1
        assert point.elapsed_time == 0.001

    def test_with_array_x(self):
        point = ConvergencePoint(
            iteration=1,
            x=np.array([1.0, 2.0]),
            f_value=5.0,
        )
        assert_allclose(point.x, [1.0, 2.0])

    def test_optional_fields(self):
        point = ConvergencePoint(iteration=1, x=0.5, f_value=0.25)
        assert point.residual is None
        assert point.elapsed_time == 0.0


# =============================================================================
# ConvergenceHistory Tests
# =============================================================================


class TestConvergenceHistory:
    """Tests for ConvergenceHistory dataclass."""

    @pytest.fixture
    def history_with_points(self):
        history = ConvergenceHistory(
            solver_name="brent",
            problem_name="test_problem",
        )
        for i in range(5):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=1.0 / (i + 1),
                    f_value=1.0 / (i + 1) ** 2,
                    residual=0.1 ** (i + 1),
                    elapsed_time=0.001 * (i + 1),
                )
            )
        history.converged = True
        history.total_time = 0.015
        return history

    def test_creation(self):
        history = ConvergenceHistory()
        assert history.points == []
        assert history.solver_name == ""
        assert history.converged is False

    def test_iterations(self, history_with_points):
        assert history_with_points.iterations == 5

    def test_x_history(self, history_with_points):
        x_hist = history_with_points.x_history
        assert len(x_hist) == 5
        assert x_hist[0] == 1.0

    def test_f_history(self, history_with_points):
        f_hist = history_with_points.f_history
        assert len(f_hist) == 5
        assert f_hist[0] == 1.0

    def test_residual_history(self, history_with_points):
        r_hist = history_with_points.residual_history
        assert len(r_hist) == 5
        assert r_hist[0] == 0.1

    def test_convergence_rate(self, history_with_points):
        rate = history_with_points.convergence_rate()
        # Rate estimation might return None or a value
        if rate is not None:
            assert 0.5 < rate < 4.0

    def test_convergence_rate_few_points(self):
        history = ConvergenceHistory()
        history.points.append(ConvergencePoint(iteration=1, x=1.0, f_value=1.0))
        assert history.convergence_rate() is None

    def test_summary(self, history_with_points):
        summary = history_with_points.summary()
        assert "Convergence History" in summary
        assert "brent" in summary
        assert "Iterations: 5" in summary
        assert "Converged: True" in summary


# =============================================================================
# Benchmark Functions Tests
# =============================================================================


class TestBenchmarkFunctions:
    """Tests for standard benchmark functions."""

    def test_sphere_at_zero(self):
        x = np.zeros(3)
        assert sphere(x) == 0.0

    def test_sphere_positive(self):
        x = np.array([1.0, 2.0, 3.0])
        assert sphere(x) == 14.0  # 1 + 4 + 9

    def test_rosenbrock_at_optimum(self):
        x = np.ones(2)
        assert_allclose(rosenbrock(x), 0.0, atol=1e-10)

    def test_rosenbrock_away_from_optimum(self):
        x = np.zeros(2)
        assert rosenbrock(x) > 0

    def test_rastrigin_at_zero(self):
        x = np.zeros(2)
        assert_allclose(rastrigin(x), 0.0, atol=1e-10)

    def test_rastrigin_positive(self):
        x = np.array([0.5, 0.5])
        assert rastrigin(x) > 0

    def test_ackley_at_zero(self):
        x = np.zeros(2)
        assert_allclose(ackley(x), 0.0, atol=1e-10)

    def test_ackley_positive(self):
        x = np.array([1.0, 1.0])
        assert ackley(x) > 0

    def test_beale_at_optimum(self):
        x = np.array([3.0, 0.5])
        assert_allclose(beale(x), 0.0, atol=1e-10)

    def test_himmelblau_at_one_optimum(self):
        # One of four global minima
        x = np.array([3.0, 2.0])
        assert_allclose(himmelblau(x), 0.0, atol=1e-10)

    def test_booth_at_optimum(self):
        x = np.array([1.0, 3.0])
        assert_allclose(booth(x), 0.0, atol=1e-10)


# =============================================================================
# BenchmarkProblem Tests
# =============================================================================


class TestBenchmarkProblem:
    """Tests for BenchmarkProblem dataclass."""

    def test_creation(self):
        problem = BenchmarkProblem(
            name="Sphere",
            func=sphere,
            bounds=[(-5, 5), (-5, 5)],
            x_opt=np.zeros(2),
            f_opt=0.0,
            dimension=2,
            category="unimodal",
        )
        assert problem.name == "Sphere"
        assert problem.dimension == 2
        assert problem.category == "unimodal"

    def test_func_callable(self):
        problem = BenchmarkProblem(
            name="Sphere",
            func=sphere,
            bounds=[(-5, 5)],
            x_opt=np.zeros(1),
            f_opt=0.0,
            dimension=1,
        )
        result = problem.func(np.array([2.0]))
        assert result == 4.0


# =============================================================================
# get_benchmark_problems Tests
# =============================================================================


class TestGetBenchmarkProblems:
    """Tests for get_benchmark_problems function."""

    def test_returns_dict(self):
        problems = get_benchmark_problems()
        assert isinstance(problems, dict)

    def test_contains_standard_problems(self):
        problems = get_benchmark_problems()
        assert "sphere" in problems
        assert "rosenbrock" in problems
        assert "rastrigin" in problems
        assert "ackley" in problems

    def test_2d_has_extra_problems(self):
        problems = get_benchmark_problems(dimension=2)
        assert "beale" in problems
        assert "himmelblau" in problems
        assert "booth" in problems

    def test_3d_no_2d_specific(self):
        problems = get_benchmark_problems(dimension=3)
        assert "beale" not in problems
        assert "himmelblau" not in problems

    def test_dimension_affects_bounds(self):
        problems_2d = get_benchmark_problems(dimension=2)
        problems_3d = get_benchmark_problems(dimension=3)
        assert len(problems_2d["sphere"].bounds) == 2
        assert len(problems_3d["sphere"].bounds) == 3


class TestGetRootFindingProblems:
    """Tests for get_root_finding_problems function."""

    def test_returns_dict(self):
        problems = get_root_finding_problems()
        assert isinstance(problems, dict)

    def test_contains_standard_problems(self):
        problems = get_root_finding_problems()
        assert "polynomial" in problems
        assert "trigonometric" in problems
        assert "exponential" in problems
        assert "difficult" in problems

    def test_problem_structure(self):
        problems = get_root_finding_problems()
        for name, prob in problems.items():
            assert "func" in prob
            assert "bracket" in prob
            assert "root" in prob
            assert callable(prob["func"])

    def test_root_accuracy(self):
        problems = get_root_finding_problems()
        for name, prob in problems.items():
            func_at_root = prob["func"](prob["root"])
            assert_allclose(func_at_root, 0.0, atol=1e-10)


# =============================================================================
# BenchmarkResult and BenchmarkReport Tests
# =============================================================================


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_creation(self):
        result = BenchmarkResult(
            solver_name="brent",
            problem_name="polynomial",
            success=True,
            final_value=1.5213797,
            error=1e-10,
            iterations=5,
            function_calls=6,
            time_seconds=0.001,
        )
        assert result.solver_name == "brent"
        assert result.success is True
        assert result.iterations == 5


class TestBenchmarkReport:
    """Tests for BenchmarkReport dataclass."""

    @pytest.fixture
    def report_with_results(self):
        report = BenchmarkReport()
        report.results.append(
            BenchmarkResult(
                solver_name="brent",
                problem_name="polynomial",
                success=True,
                final_value=1.52,
                error=1e-10,
                iterations=5,
                function_calls=6,
                time_seconds=0.001,
            )
        )
        report.results.append(
            BenchmarkResult(
                solver_name="brent",
                problem_name="trigonometric",
                success=True,
                final_value=0.739,
                error=1e-10,
                iterations=4,
                function_calls=5,
                time_seconds=0.0008,
            )
        )
        return report

    def test_empty_report(self):
        report = BenchmarkReport()
        assert len(report.results) == 0

    def test_summary(self, report_with_results):
        summary = report_with_results.summary()
        assert "Benchmark Summary" in summary
        assert "brent" in summary
        assert "Success rate: 2/2" in summary

    def test_empty_summary(self):
        report = BenchmarkReport()
        assert report.summary() == "No results"


# =============================================================================
# benchmark_solvers Tests
# =============================================================================


class TestBenchmarkSolvers:
    """Tests for benchmark_solvers function."""

    def test_returns_report(self):
        report = benchmark_solvers(["brent"])
        assert isinstance(report, BenchmarkReport)

    def test_multiple_solvers(self):
        report = benchmark_solvers(["brent", "bisection"])
        # Each solver runs on 4 problems
        assert len(report.results) == 8

    def test_results_have_solver_names(self):
        report = benchmark_solvers(["brent"])
        for result in report.results:
            # Solver name is display name, not the key
            assert "Brent" in result.solver_name

    def test_custom_problems(self):
        problems = {
            "simple": {
                "name": "x^2 - 4",
                "func": lambda x: x**2 - 4,
                "bracket": (0.0, 3.0),
                "root": 2.0,
            }
        }
        report = benchmark_solvers(["brent"], problems=problems)
        assert len(report.results) == 1
        assert report.results[0].problem_name == "x^2 - 4"


# =============================================================================
# benchmark_optimizers Tests
# =============================================================================


class TestBenchmarkOptimizers:
    """Tests for benchmark_optimizers function."""

    def test_returns_report(self):
        report = benchmark_optimizers(["nelder_mead"])
        assert isinstance(report, BenchmarkReport)

    def test_results_have_optimizer_names(self):
        report = benchmark_optimizers(["nelder_mead"])
        for result in report.results:
            # Optimizer name is display name, not the key
            assert "Nelder" in result.solver_name

    def test_custom_dimension(self):
        report = benchmark_optimizers(["nelder_mead"], dimension=3)
        # Should not have 2D-only problems
        problem_names = [r.problem_name for r in report.results]
        assert "Beale" not in problem_names


# =============================================================================
# recommend_solver Tests
# =============================================================================


class TestRecommendSolver:
    """Tests for recommend_solver function."""

    def test_default_is_brent(self):
        solver = recommend_solver()
        assert solver == "brent"

    def test_robust_is_bisection(self):
        solver = recommend_solver(needs_robustness=True)
        assert solver == "bisection"

    def test_derivative_with_speed(self):
        solver = recommend_solver(has_derivative=True, needs_speed=True)
        assert solver == "newton"

    def test_no_bracket_no_derivative(self):
        solver = recommend_solver(has_bracket=False)
        assert solver == "secant"

    def test_no_bracket_with_derivative(self):
        solver = recommend_solver(has_bracket=False, has_derivative=True)
        assert solver == "halley"


# =============================================================================
# recommend_optimizer Tests
# =============================================================================


class TestRecommendOptimizer:
    """Tests for recommend_optimizer function."""

    def test_multimodal(self):
        opt = recommend_optimizer(is_multimodal=True)
        assert opt == "dual_annealing"

    def test_with_constraints(self):
        opt = recommend_optimizer(has_constraints=True)
        assert opt in ["slsqp", "trust_region"]

    def test_noisy(self):
        opt = recommend_optimizer(is_noisy=True)
        assert opt == "nelder_mead"

    def test_with_bounds(self):
        opt = recommend_optimizer(has_bounds=True)
        assert opt == "l_bfgs_b"

    def test_with_gradient(self):
        opt = recommend_optimizer(has_gradient=True)
        assert opt == "bfgs"

    def test_large_dimension(self):
        opt = recommend_optimizer(n_params=50)
        assert opt == "powell"

    def test_default_small(self):
        opt = recommend_optimizer()
        assert opt == "nelder_mead"


# =============================================================================
# SolverLogger Tests
# =============================================================================


class TestSolverLogger:
    """Tests for SolverLogger context manager."""

    def test_context_manager_usage(self):
        logger = SolverLogger(level=logging.DEBUG)
        with logger:
            pass  # Just test that it works as context manager

    def test_restores_level(self):
        numerics_logger = logging.getLogger("quantpricer.numerics")
        original_level = numerics_logger.level

        with SolverLogger(level=logging.DEBUG):
            assert numerics_logger.level == logging.DEBUG

        assert numerics_logger.level == original_level


class TestSetupNumericsLogging:
    """Tests for setup_numerics_logging function."""

    def test_returns_logger(self):
        logger = setup_numerics_logging()
        assert isinstance(logger, logging.Logger)

    def test_sets_level(self):
        logger = setup_numerics_logging(level=logging.WARNING)
        assert logger.level == logging.WARNING


# =============================================================================
# ConvergenceTracker Tests
# =============================================================================


class TestConvergenceTracker:
    """Tests for ConvergenceTracker class."""

    def test_initial_state(self):
        tracker = ConvergenceTracker()
        assert tracker.history is None

    def test_solve_tracks_history(self):
        from quantpricer.numerics.solvers import get_solver

        tracker = ConvergenceTracker()
        solver = get_solver("brent")
        result = tracker.solve(solver, lambda x: x**2 - 2, 0, 2)

        assert tracker.history is not None
        assert tracker.history.converged
        assert tracker.history.iterations > 0

    def test_solve_result_correct(self):
        from quantpricer.numerics.solvers import get_solver

        tracker = ConvergenceTracker()
        solver = get_solver("brent")
        result = tracker.solve(solver, lambda x: x**2 - 2, 0, 2)

        assert result.converged
        assert_allclose(result.root, np.sqrt(2), rtol=1e-8)

    def test_history_has_points(self):
        from quantpricer.numerics.solvers import get_solver

        tracker = ConvergenceTracker()
        solver = get_solver("brent")
        tracker.solve(solver, lambda x: x**2 - 2, 0, 2)

        assert len(tracker.history.points) > 0
        assert all(p.iteration > 0 for p in tracker.history.points)

    def test_minimize_tracks_history(self):
        from quantpricer.numerics.optimization import get_optimizer

        tracker = ConvergenceTracker()
        optimizer = get_optimizer("nelder_mead")
        result = tracker.minimize(optimizer, sphere, np.array([1.0, 1.0]))

        assert tracker.history is not None
        assert tracker.history.iterations > 0

    def test_minimize_result_correct(self):
        from quantpricer.numerics.optimization import get_optimizer

        tracker = ConvergenceTracker()
        optimizer = get_optimizer("nelder_mead", tol=1e-6)
        result = tracker.minimize(optimizer, sphere, np.array([1.0, 1.0]))

        assert result.success
        assert_allclose(result.x, np.zeros(2), atol=1e-4)

    def test_problem_name_stored(self):
        from quantpricer.numerics.solvers import get_solver

        tracker = ConvergenceTracker()
        solver = get_solver("brent")
        tracker.solve(solver, lambda x: x**2 - 2, 0, 2, problem_name="sqrt_2")

        assert tracker.history.problem_name == "sqrt_2"

    def test_solver_name_stored(self):
        from quantpricer.numerics.solvers import get_solver

        tracker = ConvergenceTracker()
        solver = get_solver("brent")
        tracker.solve(solver, lambda x: x**2 - 2, 0, 2)

        # Solver name is display name
        assert "Brent" in tracker.history.solver_name


# =============================================================================
# Convergence Rate Edge Cases Tests
# =============================================================================


class TestConvergenceRateEdgeCases:
    """Tests for convergence rate edge cases."""

    def test_convergence_rate_insufficient_residuals(self):
        """Test convergence rate with points that have None residuals."""
        history = ConvergenceHistory(solver_name="test")
        # Add 5 points but only 3 have non-None residuals
        for i in range(5):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=1.0 / (i + 1),
                    f_value=1.0 / (i + 1) ** 2,
                    residual=0.1 ** (i + 1) if i < 3 else None,
                )
            )

        # Should return None because only 3 non-None residuals
        assert history.convergence_rate() is None

    def test_convergence_rate_zero_residuals(self):
        """Test convergence rate when residuals contain zeros."""
        history = ConvergenceHistory(solver_name="test")
        # Add points with some zero residuals
        residuals = [1.0, 0.5, 0.0, 0.0]  # Contains zeros
        for i, r in enumerate(residuals):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=1.0 / (i + 1),
                    f_value=r,
                    residual=r,
                )
            )

        # Should return None because after filtering zeros, less than 3 residuals
        assert history.convergence_rate() is None

    def test_convergence_rate_negative_residuals(self):
        """Test convergence rate when residuals contain negative values."""
        history = ConvergenceHistory(solver_name="test")
        # Add points with negative residuals
        residuals = [1.0, -0.5, 0.1, -0.1]  # Contains negatives
        for i, r in enumerate(residuals):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=1.0 / abs(r) if r != 0 else 1.0,
                    f_value=abs(r),
                    residual=r,
                )
            )

        # Should return None because after filtering negatives, less than 3 residuals
        assert history.convergence_rate() is None

    def test_convergence_rate_constant_residuals(self):
        """Test convergence rate when residuals are constant (no convergence)."""
        history = ConvergenceHistory(solver_name="test")
        # Add points with constant residuals
        for i in range(5):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=float(i),
                    f_value=1.0,
                    residual=1.0,  # Constant - no convergence
                )
            )

        # Should return None because log differences are near-zero
        rate = history.convergence_rate()
        assert rate is None

    def test_convergence_rate_out_of_bounds_ratios(self):
        """Test convergence rate when ratios are outside reasonable bounds."""
        history = ConvergenceHistory(solver_name="test")
        # Add points with very erratic convergence
        residuals = [100.0, 10.0, 1.0, 0.0001]  # Rapid then sudden drop
        for i, r in enumerate(residuals):
            history.points.append(
                ConvergencePoint(
                    iteration=i + 1,
                    x=float(i),
                    f_value=r,
                    residual=r,
                )
            )

        # Rate may be None or out of typical bounds
        rate = history.convergence_rate()
        # Just verify it doesn't crash and returns None or a valid float
        assert rate is None or isinstance(rate, float)
