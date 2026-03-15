"""
Tests for Monte Carlo diagnostics module.

Tests:
- ConvergenceMonitor (online convergence tracking)
- MCDiagnostics (statistical diagnostics)
- ConvergenceStats and DiagnosticsResult dataclasses
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.monte_carlo.diagnostics import (
    ConvergenceMonitor,
    MCDiagnostics,
    ConvergenceStats,
    DiagnosticsResult,
)


# =============================================================================
# ConvergenceMonitor Tests
# =============================================================================


class TestConvergenceMonitor:
    """Tests for ConvergenceMonitor class."""

    def test_initial_state(self):
        monitor = ConvergenceMonitor()
        assert monitor.n_samples == 0
        assert monitor.mean == 0.0
        assert monitor.variance == 0.0
        assert monitor.std_error == float("inf")
        assert not monitor.has_converged

    def test_update_single_value(self):
        monitor = ConvergenceMonitor()
        stats = monitor.update(np.array([5.0]))
        assert monitor.n_samples == 1
        assert monitor.mean == 5.0
        assert isinstance(stats, ConvergenceStats)

    def test_update_batch(self):
        monitor = ConvergenceMonitor()
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        monitor.update(values)
        assert monitor.n_samples == 5
        assert_allclose(monitor.mean, 3.0, rtol=1e-10)

    def test_mean_correct(self):
        monitor = ConvergenceMonitor()
        rng = np.random.default_rng(42)
        data = rng.normal(100, 10, 1000)
        monitor.update(data)
        assert_allclose(monitor.mean, np.mean(data), rtol=1e-10)

    def test_variance_correct(self):
        monitor = ConvergenceMonitor()
        rng = np.random.default_rng(42)
        data = rng.normal(100, 10, 1000)
        monitor.update(data)
        expected_var = np.var(data, ddof=1)
        assert_allclose(monitor.variance, expected_var, rtol=1e-10)

    def test_std_error_correct(self):
        monitor = ConvergenceMonitor()
        rng = np.random.default_rng(42)
        data = rng.normal(100, 10, 1000)
        monitor.update(data)
        expected_se = np.std(data, ddof=1) / np.sqrt(len(data))
        assert_allclose(monitor.std_error, expected_se, rtol=1e-10)

    def test_relative_error(self):
        monitor = ConvergenceMonitor()
        monitor.update(np.array([10.0] * 100))  # All same values
        # Variance = 0, so std_error should be very small
        assert monitor.relative_error >= 0

    def test_relative_error_near_zero_mean(self):
        monitor = ConvergenceMonitor()
        monitor.update(np.array([-1, 1, -1, 1, -1, 1] * 10))  # Mean ≈ 0
        assert monitor.relative_error == float("inf")

    def test_confidence_interval(self):
        monitor = ConvergenceMonitor()
        rng = np.random.default_rng(42)
        data = rng.normal(100, 10, 10000)
        monitor.update(data)
        ci_lower, ci_upper = monitor.confidence_interval
        assert ci_lower < monitor.mean < ci_upper
        # True mean should be in CI for this sample
        assert ci_lower < 100 < ci_upper

    def test_convergence_min_samples(self):
        monitor = ConvergenceMonitor(target_std_error=0.1, min_samples=1000)
        monitor.update(np.ones(500))
        assert not monitor.has_converged  # Not enough samples

    def test_convergence_target_std_error(self):
        monitor = ConvergenceMonitor(target_std_error=1.0, min_samples=100)
        rng = np.random.default_rng(42)
        data = rng.normal(100, 1, 10000)  # Low variance
        monitor.update(data)
        assert monitor.has_converged
        assert monitor.std_error < 1.0

    def test_convergence_target_relative_error(self):
        monitor = ConvergenceMonitor(target_relative_error=0.01, min_samples=100)
        rng = np.random.default_rng(42)
        data = rng.normal(100, 1, 10000)  # SE/mean will be small
        monitor.update(data)
        assert monitor.has_converged
        assert monitor.relative_error < 0.01

    def test_convergence_max_samples(self):
        monitor = ConvergenceMonitor(max_samples=500, min_samples=100)
        monitor.update(np.ones(600))
        assert monitor.has_converged  # Exceeded max samples

    def test_reset(self):
        monitor = ConvergenceMonitor()
        monitor.update(np.array([1.0, 2.0, 3.0]))
        monitor.reset()
        assert monitor.n_samples == 0
        assert monitor.mean == 0.0

    def test_get_history(self):
        monitor = ConvergenceMonitor()
        monitor.update(np.array([1.0, 2.0, 3.0]))
        monitor.update(np.array([4.0, 5.0]))
        history = monitor.get_history()
        assert len(history) == 2  # Two update calls
        assert all(isinstance(h, ConvergenceStats) for h in history)

    def test_summary(self):
        monitor = ConvergenceMonitor()
        monitor.update(np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 100))
        summary = monitor.summary()
        assert "Convergence Monitor" in summary
        assert "Samples" in summary
        assert "Mean" in summary
        assert "Std Error" in summary

    def test_incremental_updates_same_as_batch(self):
        """Incremental updates should give same result as batch."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 1000)

        # Batch update
        monitor_batch = ConvergenceMonitor()
        monitor_batch.update(data)

        # Incremental updates
        monitor_inc = ConvergenceMonitor()
        for batch in np.split(data, 10):
            monitor_inc.update(batch)

        assert_allclose(monitor_batch.mean, monitor_inc.mean, rtol=1e-10)
        assert_allclose(monitor_batch.variance, monitor_inc.variance, rtol=1e-10)

    def test_numerical_stability_large_values(self):
        """Should be numerically stable with large values."""
        monitor = ConvergenceMonitor()
        rng = np.random.default_rng(42)
        data = rng.normal(1e8, 1, 1000)  # Large mean
        monitor.update(data)
        assert np.isfinite(monitor.mean)
        assert np.isfinite(monitor.variance)
        assert np.isfinite(monitor.std_error)


class TestConvergenceStats:
    """Tests for ConvergenceStats dataclass."""

    def test_creation(self):
        stats = ConvergenceStats(
            n_samples=100,
            mean=5.0,
            variance=1.0,
            std_error=0.1,
            relative_error=0.02,
            confidence_interval=(4.8, 5.2),
        )
        assert stats.n_samples == 100
        assert stats.mean == 5.0


# =============================================================================
# MCDiagnostics Tests
# =============================================================================


class TestMCDiagnostics:
    """Tests for MCDiagnostics class."""

    @pytest.fixture
    def normal_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(100, 10, 5000)

    @pytest.fixture
    def correlated_samples(self):
        """AR(1) process with positive autocorrelation."""
        rng = np.random.default_rng(42)
        n = 1000
        samples = np.zeros(n)
        samples[0] = rng.normal()
        for i in range(1, n):
            samples[i] = 0.8 * samples[i - 1] + rng.normal() * 0.6
        return samples

    def test_run_all_returns_result(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert isinstance(result, DiagnosticsResult)

    def test_diagnostics_n_samples(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert result.n_samples == len(normal_samples)

    def test_diagnostics_mean(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert_allclose(result.mean, np.mean(normal_samples), rtol=1e-10)

    def test_diagnostics_std_error(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        expected_se = np.std(normal_samples, ddof=1) / np.sqrt(len(normal_samples))
        assert_allclose(result.std_error, expected_se, rtol=1e-10)

    def test_diagnostics_skewness(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert abs(result.skewness) < 0.5  # Normal has skew ≈ 0

    def test_diagnostics_kurtosis(self, normal_samples):
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert abs(result.kurtosis) < 1.0  # Normal has excess kurtosis ≈ 0

    def test_autocorrelation_lag1_iid(self, normal_samples):
        """IID samples should have low lag-1 autocorrelation."""
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert abs(result.autocorrelation_lag1) < 0.1

    def test_autocorrelation_lag1_correlated(self, correlated_samples):
        """Correlated samples should have high lag-1 autocorrelation."""
        diag = MCDiagnostics(correlated_samples)
        result = diag.run_all()
        assert result.autocorrelation_lag1 > 0.5

    def test_effective_sample_size_iid(self, normal_samples):
        """ESS for IID samples should be close to n."""
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        # ESS should be close to n for IID
        assert result.effective_sample_size > len(normal_samples) * 0.8

    def test_effective_sample_size_correlated(self, correlated_samples):
        """ESS for correlated samples should be much less than n."""
        diag = MCDiagnostics(correlated_samples)
        result = diag.run_all()
        # ESS should be much less than n for correlated data
        assert result.effective_sample_size < len(correlated_samples) * 0.5

    def test_normality_pvalue(self, normal_samples):
        """Normal samples should pass normality test."""
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert result.normality_pvalue is not None
        assert result.normality_pvalue > 0.01

    def test_jarque_bera_pvalue(self, normal_samples):
        """Normal samples should pass Jarque-Bera test."""
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        assert result.jarque_bera_pvalue > 0.01

    def test_autocorrelation_method(self, normal_samples):
        """Test autocorrelation method directly."""
        diag = MCDiagnostics(normal_samples)
        ac1 = diag.autocorrelation(lag=1)
        ac5 = diag.autocorrelation(lag=5)
        assert -1 <= ac1 <= 1
        assert -1 <= ac5 <= 1

    def test_autocorrelation_small_sample(self):
        """Autocorrelation should handle small samples."""
        diag = MCDiagnostics(np.array([1, 2, 3]))
        ac = diag.autocorrelation(lag=5)  # Lag > n
        assert ac == 0.0

    def test_convergence_rate(self, normal_samples):
        """Convergence rate for IID should be close to 0.5."""
        diag = MCDiagnostics(normal_samples)
        rate_info = diag.convergence_rate()
        assert "alpha" in rate_info
        assert "r_squared" in rate_info
        # For IID samples, alpha should be close to 0.5 (CLT)
        assert 0.3 < rate_info["alpha"] < 0.7

    def test_confidence_interval_normal(self, normal_samples):
        """Test normal confidence interval."""
        diag = MCDiagnostics(normal_samples)
        ci_lower, ci_upper = diag.confidence_interval(confidence_level=0.95, method="normal")
        assert ci_lower < diag.samples.mean() < ci_upper

    def test_confidence_interval_t(self, normal_samples):
        """Test t-distribution confidence interval."""
        diag = MCDiagnostics(normal_samples)
        ci_lower, ci_upper = diag.confidence_interval(confidence_level=0.95, method="t")
        assert ci_lower < diag.samples.mean() < ci_upper

    def test_diagnostics_summary(self, normal_samples):
        """Test summary output."""
        diag = MCDiagnostics(normal_samples)
        result = diag.run_all()
        summary = result.summary()
        assert "Monte Carlo Diagnostics" in summary
        assert "Samples" in summary
        assert "ESS" in summary


class TestDiagnosticsResult:
    """Tests for DiagnosticsResult dataclass."""

    def test_summary_format(self):
        result = DiagnosticsResult(
            n_samples=1000,
            mean=5.0,
            std_error=0.1,
            skewness=0.05,
            kurtosis=0.02,
            effective_sample_size=950.0,
            autocorrelation_lag1=0.01,
            normality_pvalue=0.5,
            jarque_bera_pvalue=0.8,
        )
        summary = result.summary()
        assert "1,000" in summary  # Formatted number
        assert "5.0" in summary
        assert "950" in summary  # ESS


# =============================================================================
# Edge Cases and Numerical Stability
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and numerical stability."""

    def test_constant_samples(self):
        """Constant samples should give zero variance."""
        diag = MCDiagnostics(np.ones(100))
        result = diag.run_all()
        assert result.std_error == 0.0 or np.isnan(result.std_error)

    def test_two_samples(self):
        """Should handle minimum sample size."""
        diag = MCDiagnostics(np.array([1.0, 2.0]))
        result = diag.run_all()
        assert result.n_samples == 2

    def test_negative_samples(self):
        """Should handle negative values."""
        rng = np.random.default_rng(42)
        samples = rng.normal(-100, 10, 1000)
        diag = MCDiagnostics(samples)
        result = diag.run_all()
        assert result.mean < 0

    def test_mixed_positive_negative(self):
        """Should handle samples crossing zero."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 10, 1000)
        diag = MCDiagnostics(samples)
        result = diag.run_all()
        assert np.isfinite(result.mean)

    def test_large_sample_size(self):
        """Should handle large sample sizes efficiently."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 100000)
        diag = MCDiagnostics(samples)
        result = diag.run_all()
        assert result.n_samples == 100000
        # Normality test is skipped for n > 5000
        assert result.normality_pvalue is None

    def test_very_small_values(self):
        """Should handle very small values."""
        rng = np.random.default_rng(42)
        samples = rng.normal(1e-10, 1e-11, 1000)
        diag = MCDiagnostics(samples)
        result = diag.run_all()
        assert np.isfinite(result.mean)
        assert np.isfinite(result.std_error)

    def test_very_large_values(self):
        """Should handle very large values."""
        rng = np.random.default_rng(42)
        samples = rng.normal(1e10, 1e9, 1000)
        diag = MCDiagnostics(samples)
        result = diag.run_all()
        assert np.isfinite(result.mean)
        assert np.isfinite(result.std_error)

    def test_convergence_rate_few_batch_sizes(self):
        """Should handle case with fewer than 3 batch sizes."""
        samples = np.array([1.0, 2.0, 3.0])
        diag = MCDiagnostics(samples)
        rate_info = diag.convergence_rate()
        assert rate_info["alpha"] == 0.5
        assert rate_info["r_squared"] == 0.0

    def test_effective_sample_size_small_n(self):
        """ESS for very small samples."""
        diag = MCDiagnostics(np.array([1, 2, 3, 4, 5]))
        ess = diag.effective_sample_size()
        assert ess == 5  # Returns n for small samples

    def test_autocorrelation_zero_variance(self):
        """Autocorrelation with zero variance."""
        diag = MCDiagnostics(np.ones(100))
        ac = diag.autocorrelation(lag=1)
        assert ac == 0.0


# =============================================================================
# ConvergencePlotter Tests
# =============================================================================


class TestConvergencePlotter:
    """Tests for ConvergencePlotter class."""

    @pytest.fixture
    def normal_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(100, 10, 1000)

    def test_init(self, normal_samples):
        """Test plotter initialization."""
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        plotter = ConvergencePlotter(normal_samples)
        assert plotter.n == len(normal_samples)
        assert len(plotter.samples) == len(normal_samples)

    def test_plot_convergence_with_matplotlib(self, normal_samples):
        """Test plot_convergence when matplotlib is available."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_convergence()
        assert ax is not None
        plt.close("all")

    def test_plot_convergence_no_ci(self, normal_samples):
        """Test plot_convergence without confidence interval."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_convergence(show_ci=False)
        assert ax is not None
        plt.close("all")

    def test_plot_std_error_decay_with_matplotlib(self, normal_samples):
        """Test plot_std_error_decay when matplotlib is available."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_std_error_decay()
        assert ax is not None
        plt.close("all")

    def test_plot_histogram_with_matplotlib(self, normal_samples):
        """Test plot_histogram when matplotlib is available."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_histogram()
        assert ax is not None
        plt.close("all")

    def test_plot_histogram_custom_bins(self, normal_samples):
        """Test plot_histogram with custom bins."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_histogram(bins=30)
        assert ax is not None
        plt.close("all")

    def test_plot_acf_with_matplotlib(self, normal_samples):
        """Test plot_acf when matplotlib is available."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_acf()
        assert ax is not None
        plt.close("all")

    def test_plot_acf_custom_max_lag(self, normal_samples):
        """Test plot_acf with custom max_lag."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        ax = plotter.plot_acf(max_lag=20)
        assert ax is not None
        plt.close("all")

    def test_plot_with_provided_axis(self, normal_samples):
        """Test plotting with provided axis."""
        pytest.importorskip("matplotlib")
        from quantpricer.numerics.monte_carlo.diagnostics import (
            ConvergencePlotter,
        )
        import matplotlib.pyplot as plt

        plotter = ConvergencePlotter(normal_samples)
        fig, ax = plt.subplots()
        returned_ax = plotter.plot_convergence(ax=ax)
        assert returned_ax is ax
        plt.close("all")
