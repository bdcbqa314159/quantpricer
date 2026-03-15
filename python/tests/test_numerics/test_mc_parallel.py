"""
Tests for parallel Monte Carlo execution and diagnostics.

Tests cover:
- Parallel configuration
- Batch processing
- Convergence monitoring
- Statistical diagnostics
"""

import numpy as np
import pytest
from scipy import stats

from quantpricer.numerics.monte_carlo.parallel import (
    ParallelConfig,
    BatchProcessor,
    BatchResult,
    jax_available,
)
from quantpricer.numerics.monte_carlo.diagnostics import (
    ConvergenceStats,
    ConvergenceMonitor,
    DiagnosticsResult,
    MCDiagnostics,
)


# Module-level payoff functions for pickle compatibility
def _call_payoff_paths(paths):
    """Call option payoff for paths."""
    return np.maximum(paths.terminal_values - 100, 0)


def _call_payoff_terminals(terminals):
    """Call option payoff for terminal values."""
    return np.maximum(terminals - 100, 0)


def _constant_payoff(paths):
    """Constant payoff for testing."""
    return np.ones(len(paths.terminal_values)) * 10.0


class TestParallelConfig:
    """Test parallel configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ParallelConfig()

        assert config.n_workers is not None
        assert config.n_workers >= 1
        assert config.batch_size == 50000
        assert config.use_threads is False
        assert config.chunk_size is not None

    def test_custom_config(self):
        """Test custom configuration."""
        config = ParallelConfig(
            n_workers=2,
            batch_size=10000,
            use_threads=True,
            chunk_size=5000,
            seed=42,
        )

        assert config.n_workers == 2
        assert config.batch_size == 10000
        assert config.use_threads is True
        assert config.chunk_size == 5000
        assert config.seed == 42

    def test_chunk_size_auto(self):
        """Test automatic chunk size computation."""
        config = ParallelConfig(n_workers=4, batch_size=40000)

        # chunk_size = max(1000, batch_size // n_workers)
        expected = max(1000, 40000 // 4)
        assert config.chunk_size == expected


class TestBatchProcessor:
    """Test batch processing."""

    def test_initialization(self):
        """Test batch processor initialization."""
        processor = BatchProcessor(batch_size=5000, seed=42)

        assert processor.batch_size == 5000
        assert processor.seed == 42

    def test_batch_processing_yields_results(self):
        """Test that batch processing yields results."""
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        processor = BatchProcessor(batch_size=1000, seed=42)
        path_gen = GBMPathGenerator(spot=100, r=0.05, sigma=0.2)

        def payoff(paths):
            return np.maximum(paths.terminal_values - 100, 0)

        batches = list(
            processor.process_batches(
                payoff, path_gen, T=1.0, n_paths=3000, n_steps=10
            )
        )

        assert len(batches) == 3  # 3000 / 1000 = 3 batches
        assert all(isinstance(b, BatchResult) for b in batches)
        assert sum(b.n_paths for b in batches) == 3000

    def test_compute_price(self):
        """Test batch-based pricing."""
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        processor = BatchProcessor(batch_size=5000, seed=42)
        path_gen = GBMPathGenerator(spot=100, r=0.05, sigma=0.2)

        def payoff(paths):
            return np.maximum(paths.terminal_values - 100, 0)

        result = processor.compute_price(
            payoff,
            path_gen,
            T=1.0,
            discount_factor=np.exp(-0.05),
            n_paths=20000,
            n_steps=50,
        )

        assert result.value > 0
        assert result.std_error > 0
        assert result.n_paths == 20000

        # Should be close to BS price (~10.45)
        assert 5 < result.value < 15


class TestConvergenceMonitor:
    """Test convergence monitoring."""

    def test_initialization(self):
        """Test monitor initialization."""
        monitor = ConvergenceMonitor(target_std_error=0.01)

        assert monitor.target_std_error == 0.01
        assert monitor.n_samples == 0
        assert monitor.mean == 0.0
        assert not monitor.has_converged

    def test_update_with_samples(self):
        """Test updating with samples."""
        monitor = ConvergenceMonitor()

        samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        stats = monitor.update(samples)

        assert monitor.n_samples == 5
        assert abs(monitor.mean - 3.0) < 1e-10
        assert monitor.variance > 0
        assert monitor.std_error > 0

    def test_convergence_detection(self):
        """Test convergence detection."""
        monitor = ConvergenceMonitor(
            target_std_error=0.1,
            min_samples=10,
        )

        # Not enough samples yet
        monitor.update(np.ones(5))
        assert not monitor.has_converged

        # Add more samples with low variance
        monitor.update(np.ones(1000))
        # Should converge due to low std error
        assert monitor.has_converged or monitor.std_error > 0.1

    def test_max_samples_stops(self):
        """Test that max_samples triggers convergence."""
        monitor = ConvergenceMonitor(
            target_std_error=0.001,  # Very tight
            min_samples=10,
            max_samples=100,
        )

        monitor.update(np.random.randn(100))
        assert monitor.has_converged  # Due to max_samples

    def test_relative_error_convergence(self):
        """Test relative error convergence."""
        monitor = ConvergenceMonitor(
            target_relative_error=0.05,
            min_samples=100,
        )

        # Add samples with mean ~100 and std ~5
        samples = 100 + np.random.randn(10000) * 5
        monitor.update(samples)

        # std_error = 5/sqrt(10000) = 0.05
        # relative_error = 0.05/100 = 0.0005
        assert monitor.has_converged

    def test_confidence_interval(self):
        """Test confidence interval computation."""
        monitor = ConvergenceMonitor(confidence_level=0.95)

        samples = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        monitor.update(samples)

        ci = monitor.confidence_interval
        assert ci[0] < monitor.mean < ci[1]

    def test_reset(self):
        """Test monitor reset."""
        monitor = ConvergenceMonitor()
        monitor.update(np.ones(100))

        monitor.reset()

        assert monitor.n_samples == 0
        assert monitor.mean == 0.0
        assert len(monitor.get_history()) == 0

    def test_summary(self):
        """Test summary generation."""
        monitor = ConvergenceMonitor(target_std_error=0.1)
        monitor.update(np.random.randn(100))

        summary = monitor.summary()

        assert "Samples" in summary
        assert "Mean" in summary
        assert "Std Error" in summary


class TestMCDiagnostics:
    """Test Monte Carlo diagnostics."""

    def test_run_all_diagnostics(self):
        """Test running all diagnostics."""
        samples = np.random.randn(1000)
        diag = MCDiagnostics(samples)

        result = diag.run_all()

        assert isinstance(result, DiagnosticsResult)
        assert result.n_samples == 1000
        assert abs(result.mean) < 0.2  # Should be near 0 for normal
        assert result.std_error > 0
        assert result.effective_sample_size > 0

    def test_skewness_kurtosis(self):
        """Test skewness and kurtosis for normal samples."""
        np.random.seed(42)
        samples = np.random.randn(10000)
        diag = MCDiagnostics(samples)

        result = diag.run_all()

        # Normal distribution: skewness ~0, kurtosis ~0
        assert abs(result.skewness) < 0.2
        assert abs(result.kurtosis) < 0.2

    def test_autocorrelation_iid(self):
        """Test autocorrelation for IID samples."""
        np.random.seed(42)
        samples = np.random.randn(1000)
        diag = MCDiagnostics(samples)

        ac1 = diag.autocorrelation(lag=1)

        # Should be close to 0 for IID
        assert abs(ac1) < 0.1

    def test_autocorrelation_correlated(self):
        """Test autocorrelation for correlated samples."""
        # AR(1) process: x_t = 0.9 * x_{t-1} + noise
        np.random.seed(42)
        n = 1000
        samples = np.zeros(n)
        samples[0] = np.random.randn()
        for i in range(1, n):
            samples[i] = 0.9 * samples[i - 1] + np.random.randn()

        diag = MCDiagnostics(samples)
        ac1 = diag.autocorrelation(lag=1)

        # Should be close to 0.9
        assert ac1 > 0.7

    def test_effective_sample_size_iid(self):
        """Test ESS for IID samples."""
        np.random.seed(42)
        samples = np.random.randn(1000)
        diag = MCDiagnostics(samples)

        ess = diag.effective_sample_size()

        # ESS should be close to n for IID
        assert ess > 800  # Allow some tolerance

    def test_effective_sample_size_correlated(self):
        """Test ESS for correlated samples."""
        # AR(1) with high correlation
        np.random.seed(42)
        n = 1000
        samples = np.zeros(n)
        samples[0] = np.random.randn()
        for i in range(1, n):
            samples[i] = 0.95 * samples[i - 1] + np.random.randn() * 0.1

        diag = MCDiagnostics(samples)
        ess = diag.effective_sample_size()

        # ESS should be much less than n
        assert ess < n / 2

    def test_convergence_rate(self):
        """Test convergence rate estimation."""
        np.random.seed(42)
        samples = np.random.randn(10000)
        diag = MCDiagnostics(samples)

        rate = diag.convergence_rate()

        # For IID, alpha should be close to 0.5
        assert 0.4 < rate["alpha"] < 0.6
        assert 0 <= rate["r_squared"] <= 1

    def test_confidence_interval_normal(self):
        """Test CI with normal approximation."""
        np.random.seed(42)
        samples = 100 + np.random.randn(1000) * 10
        diag = MCDiagnostics(samples)

        ci = diag.confidence_interval(confidence_level=0.95, method="normal")

        assert ci[0] < 100 < ci[1]
        assert ci[1] - ci[0] < 2  # Width should be reasonable

    def test_confidence_interval_t(self):
        """Test CI with t-distribution."""
        np.random.seed(42)
        samples = 100 + np.random.randn(100) * 10  # Small sample
        diag = MCDiagnostics(samples)

        ci_t = diag.confidence_interval(method="t")
        ci_normal = diag.confidence_interval(method="normal")

        # t interval should be wider for small samples
        assert (ci_t[1] - ci_t[0]) >= (ci_normal[1] - ci_normal[0])

    def test_jarque_bera_normal(self):
        """Test Jarque-Bera for normal samples."""
        np.random.seed(42)
        samples = np.random.randn(5000)
        diag = MCDiagnostics(samples)

        result = diag.run_all()

        # Should not reject normality
        assert result.jarque_bera_pvalue > 0.01

    def test_jarque_bera_nonnormal(self):
        """Test Jarque-Bera for non-normal samples."""
        np.random.seed(42)
        # Exponential distribution - definitely not normal
        samples = np.random.exponential(1, 1000)
        diag = MCDiagnostics(samples)

        result = diag.run_all()

        # Should reject normality
        assert result.jarque_bera_pvalue < 0.05

    def test_summary(self):
        """Test diagnostics summary."""
        samples = np.random.randn(1000)
        diag = MCDiagnostics(samples)

        result = diag.run_all()
        summary = result.summary()

        assert "Diagnostics" in summary
        assert "Mean" in summary
        assert "ESS" in summary


class TestConvergenceStats:
    """Test convergence statistics dataclass."""

    def test_creation(self):
        """Test creating convergence stats."""
        stats = ConvergenceStats(
            n_samples=1000,
            mean=10.5,
            variance=1.0,
            std_error=0.031,
            relative_error=0.003,
            confidence_interval=(10.4, 10.6),
        )

        assert stats.n_samples == 1000
        assert stats.mean == 10.5
        assert stats.std_error == 0.031


class TestJAXAvailability:
    """Test JAX availability check."""

    def test_jax_available_returns_bool(self):
        """Test that jax_available returns boolean."""
        result = jax_available()
        assert isinstance(result, bool)


class TestParallelMCEngine:
    """Tests for ParallelMCEngine class."""

    def test_basic_creation(self):
        """Test basic creation."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        engine = ParallelMCEngine()
        assert engine.config is not None
        assert engine.n_workers >= 1
        engine.close()

    def test_custom_config(self):
        """Test creation with custom config."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        config = ParallelConfig(n_workers=2, batch_size=5000)
        engine = ParallelMCEngine(config)

        assert engine.n_workers == 2
        assert engine.config.batch_size == 5000
        engine.close()

    def test_context_manager(self):
        """Test context manager protocol."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        config = ParallelConfig(n_workers=2)
        with ParallelMCEngine(config) as engine:
            assert engine is not None
        # After context, executor should be closed
        assert engine._executor is None

    def test_close(self):
        """Test close method."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        engine = ParallelMCEngine()
        # Force executor creation
        engine._get_executor()
        assert engine._executor is not None

        engine.close()
        assert engine._executor is None

    def test_extract_generator_params_gbm(self):
        """Test parameter extraction for GBM."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        engine = ParallelMCEngine()
        gbm = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)
        params = engine._extract_generator_params(gbm)

        assert "dynamics" in params
        assert params["dynamics"] == "gbm"
        assert params["spot"] == 100.0
        engine.close()

    def test_get_executor_process(self):
        """Test getting process executor."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from concurrent.futures import ProcessPoolExecutor

        config = ParallelConfig(n_workers=2, use_threads=False)
        engine = ParallelMCEngine(config)

        executor = engine._get_executor()
        assert isinstance(executor, ProcessPoolExecutor)

        engine.close()

    def test_get_executor_thread(self):
        """Test getting thread executor."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from concurrent.futures import ThreadPoolExecutor

        config = ParallelConfig(n_workers=2, use_threads=True)
        engine = ParallelMCEngine(config)

        executor = engine._get_executor()
        assert isinstance(executor, ThreadPoolExecutor)

        engine.close()


class TestJAXMCEngine:
    """Tests for JAX-accelerated Monte Carlo."""

    @pytest.mark.skipif(not jax_available(), reason="JAX not available")
    def test_jax_engine_creation(self):
        """Test JAX engine creation."""
        from quantpricer.numerics.monte_carlo.parallel import JAXMCEngine

        engine = JAXMCEngine(seed=42)
        assert engine.key is not None

    @pytest.mark.skipif(not jax_available(), reason="JAX not available")
    def test_jax_european_call(self):
        """Test JAX European call pricing."""
        from quantpricer.numerics.monte_carlo.parallel import JAXMCEngine

        engine = JAXMCEngine(seed=42)
        price, std_error = engine.price_european_call(
            spot=100.0,
            r=0.05,
            sigma=0.2,
            T=1.0,
            K=100.0,
            n_paths=100000,
        )

        # Should produce reasonable value
        assert price > 0
        assert std_error > 0
        # Call on ATM should be roughly 10-15
        assert 5 < price < 20

    @pytest.mark.skipif(not jax_available(), reason="JAX not available")
    def test_jax_european_put(self):
        """Test JAX European put pricing."""
        from quantpricer.numerics.monte_carlo.parallel import JAXMCEngine

        engine = JAXMCEngine(seed=42)
        price, std_error = engine.price_european_put(
            spot=100.0,
            r=0.05,
            sigma=0.2,
            T=1.0,
            K=100.0,
            n_paths=100000,
        )

        assert price > 0
        assert std_error > 0

    @pytest.mark.skipif(not jax_available(), reason="JAX not available")
    def test_jax_reproducibility(self):
        """Test JAX engine reproducibility."""
        from quantpricer.numerics.monte_carlo.parallel import JAXMCEngine

        engine1 = JAXMCEngine(seed=123)
        engine2 = JAXMCEngine(seed=123)

        price1, _ = engine1.price_european_call(
            spot=100.0, r=0.05, sigma=0.2, T=1.0, K=100.0, n_paths=10000
        )
        price2, _ = engine2.price_european_call(
            spot=100.0, r=0.05, sigma=0.2, T=1.0, K=100.0, n_paths=10000
        )

        assert price1 == pytest.approx(price2, rel=1e-10)

    @pytest.mark.skipif(not jax_available(), reason="JAX not available")
    def test_jax_with_dividend(self):
        """Test JAX pricing with dividend."""
        from quantpricer.numerics.monte_carlo.parallel import JAXMCEngine

        engine = JAXMCEngine(seed=42)
        price_no_div, _ = engine.price_european_call(
            spot=100.0, r=0.05, sigma=0.2, T=1.0, K=100.0, n_paths=50000, q=0.0
        )
        price_with_div, _ = engine.price_european_call(
            spot=100.0, r=0.05, sigma=0.2, T=1.0, K=100.0, n_paths=50000, q=0.03
        )

        # Dividend should reduce call price
        assert price_with_div < price_no_div


class TestIntegration:
    """Integration tests."""

    def test_import_from_package(self):
        """Test importing from main package."""
        from quantpricer.numerics.monte_carlo import (
            ParallelConfig,
            BatchProcessor,
            ConvergenceMonitor,
            MCDiagnostics,
        )

        config = ParallelConfig()
        processor = BatchProcessor()
        monitor = ConvergenceMonitor()
        diag = MCDiagnostics(np.random.randn(100))

        assert config is not None
        assert processor is not None
        assert monitor is not None
        assert diag is not None

    def test_full_workflow(self):
        """Test complete MC workflow with diagnostics."""
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        # Setup
        path_gen = GBMPathGenerator(spot=100, r=0.05, sigma=0.2)
        monitor = ConvergenceMonitor(target_std_error=0.5, min_samples=1000)
        processor = BatchProcessor(batch_size=1000, seed=42)

        def payoff(paths):
            return np.maximum(paths.terminal_values - 100, 0)

        # Collect samples
        all_payoffs = []
        for batch in processor.process_batches(payoff, path_gen, T=1.0, n_paths=5000):
            all_payoffs.extend(batch.payoffs)
            monitor.update(batch.payoffs)

            if monitor.has_converged:
                break

        # Run diagnostics
        diag = MCDiagnostics(np.array(all_payoffs))
        result = diag.run_all()

        assert result.n_samples >= 1000
        assert result.mean > 0


class TestParallelMCEnginePricing:
    """Tests for ParallelMCEngine pricing methods."""

    def test_price_with_threads(self):
        """Test price method using thread executor."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        # Use threads to avoid pickle issues in tests
        config = ParallelConfig(n_workers=2, batch_size=2000, chunk_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price(
                payoff=_call_payoff_paths,
                path_generator=path_gen,
                T=1.0,
                discount_factor=np.exp(-0.05),
                n_paths=2000,
                n_steps=50,
                antithetic=True,
            )

            assert result.value > 0
            assert result.std_error > 0
            assert result.n_paths == 2000
            # ATM call should be roughly 10-15
            assert 5 < result.value < 20

    def test_price_terminal_with_threads(self):
        """Test price_terminal method using thread executor."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=2, batch_size=2000, chunk_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price_terminal(
                payoff=_call_payoff_terminals,
                path_generator=path_gen,
                T=1.0,
                discount_factor=np.exp(-0.05),
                n_paths=2000,
                antithetic=True,
            )

            assert result.value > 0
            assert result.std_error > 0
            assert result.n_paths == 2000

    def test_price_default_n_paths(self):
        """Test price method with default n_paths."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=2, batch_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            # n_paths defaults to batch_size
            result = engine.price(
                payoff=_call_payoff_paths,
                path_generator=path_gen,
                T=1.0,
                discount_factor=0.95,
            )

            assert result.n_paths == 1000

    def test_price_terminal_default_n_paths(self):
        """Test price_terminal method with default n_paths."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=2, batch_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price_terminal(
                payoff=_call_payoff_terminals,
                path_generator=path_gen,
                T=1.0,
                discount_factor=0.95,
            )

            assert result.n_paths == 1000


class TestExtractGeneratorParams:
    """Tests for _extract_generator_params method."""

    def test_extract_params_with_get_params_method(self):
        """Test parameter extraction when generator has get_params() method."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        class MockGeneratorWithGetParams:
            def __init__(self):
                self.dynamics_type = "mock_gbm"
                self.spot = 100.0

            def get_params(self):
                return {"spot": 100.0, "r": 0.05, "sigma": 0.2}

        engine = ParallelMCEngine()
        mock_gen = MockGeneratorWithGetParams()
        params = engine._extract_generator_params(mock_gen)

        assert params["dynamics"] == "mock_gbm"
        assert params["spot"] == 100.0
        assert params["r"] == 0.05
        assert params["sigma"] == 0.2
        engine.close()

    def test_extract_params_fallback_public_attributes(self):
        """Test parameter extraction fallback with public attributes."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        class MockGeneratorPublicAttrs:
            def __init__(self):
                self.dynamics_type = "mock_gbm"
                self.spot = 100.0
                self.r = 0.05
                self.sigma = 0.2
                self.q = 0.02

        engine = ParallelMCEngine()
        mock_gen = MockGeneratorPublicAttrs()
        params = engine._extract_generator_params(mock_gen)

        assert params["dynamics"] == "mock_gbm"
        assert params["spot"] == 100.0
        assert params["r"] == 0.05
        assert params["sigma"] == 0.2
        assert params["q"] == 0.02
        engine.close()

    def test_extract_params_fallback_private_attributes(self):
        """Test parameter extraction fallback with private attributes."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        class MockGeneratorPrivateAttrs:
            def __init__(self):
                self.dynamics_type = "mock_heston"
                self.spot = 100.0
                self._v0 = 0.04
                self._kappa = 2.0
                self._theta = 0.04
                self._xi = 0.3
                self._rho = -0.7

        engine = ParallelMCEngine()
        mock_gen = MockGeneratorPrivateAttrs()
        params = engine._extract_generator_params(mock_gen)

        assert params["dynamics"] == "mock_heston"
        assert params["spot"] == 100.0
        assert params["v0"] == 0.04
        assert params["kappa"] == 2.0
        assert params["theta"] == 0.04
        assert params["xi"] == 0.3
        assert params["rho"] == -0.7
        engine.close()

    def test_extract_params_ignores_non_numeric(self):
        """Test that non-numeric attributes are ignored."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine

        class MockGeneratorMixedAttrs:
            def __init__(self):
                self.dynamics_type = "mock"
                self.spot = 100.0
                self.r = 0.05
                self.sigma = "not_a_number"  # Should be ignored

        engine = ParallelMCEngine()
        mock_gen = MockGeneratorMixedAttrs()
        params = engine._extract_generator_params(mock_gen)

        assert params["r"] == 0.05
        assert "sigma" not in params  # String should be ignored
        engine.close()


class TestWorkerFunctions:
    """Tests for worker functions (called directly for unit testing)."""

    def test_worker_price_batch_direct(self):
        """Test _worker_price_batch function directly."""
        from quantpricer.numerics.monte_carlo.parallel import _worker_price_batch
        import pickle

        payoff_serialized = pickle.dumps(_call_payoff_paths)
        path_gen_params = {"dynamics": "gbm", "spot": 100.0, "r": 0.05, "sigma": 0.2}

        batch_id, sum_payoffs, sum_sq_payoffs, n_paths = _worker_price_batch(
            batch_id=0,
            n_paths=1000,
            seed=42,
            path_gen_params=path_gen_params,
            T=1.0,
            n_steps=50,
            antithetic=True,
            payoff_serialized=payoff_serialized,
        )

        assert batch_id == 0
        assert n_paths == 1000
        assert sum_payoffs > 0  # ATM call should have positive value
        assert sum_sq_payoffs > 0

    def test_worker_price_terminal_batch_direct(self):
        """Test _worker_price_terminal_batch function directly."""
        from quantpricer.numerics.monte_carlo.parallel import _worker_price_terminal_batch
        import pickle

        payoff_serialized = pickle.dumps(_call_payoff_terminals)
        path_gen_params = {"dynamics": "gbm", "spot": 100.0, "r": 0.05, "sigma": 0.2}

        batch_id, sum_payoffs, sum_sq_payoffs, n_paths = _worker_price_terminal_batch(
            batch_id=0,
            n_paths=1000,
            seed=42,
            path_gen_params=path_gen_params,
            T=1.0,
            antithetic=True,
            payoff_serialized=payoff_serialized,
        )

        assert batch_id == 0
        assert n_paths == 1000
        assert sum_payoffs > 0
        assert sum_sq_payoffs > 0


class TestParallelMCEdgeCases:
    """Edge case tests for parallel MC."""

    def test_single_batch(self):
        """Test pricing with a single batch."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=1, batch_size=1000, chunk_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price(
                payoff=_call_payoff_paths,
                path_generator=path_gen,
                T=1.0,
                discount_factor=0.95,
                n_paths=500,  # Less than chunk_size
            )

            assert result.value > 0
            assert result.n_paths == 500

    def test_multiple_batches(self):
        """Test pricing with multiple batches."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=2, batch_size=3000, chunk_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price(
                payoff=_call_payoff_paths,
                path_generator=path_gen,
                T=1.0,
                discount_factor=0.95,
                n_paths=3000,  # Will create 3 batches
            )

            assert result.value > 0
            assert result.n_paths == 3000

    def test_zero_variance_payoff(self):
        """Test with constant payoff (zero variance)."""
        from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
        from quantpricer.numerics.monte_carlo.generators import GBMPathGenerator

        config = ParallelConfig(n_workers=2, batch_size=1000, use_threads=True, seed=42)

        with ParallelMCEngine(config) as engine:
            path_gen = GBMPathGenerator(spot=100.0, sigma=0.2, r=0.05)

            result = engine.price(
                payoff=_constant_payoff,
                path_generator=path_gen,
                T=1.0,
                discount_factor=0.95,
                n_paths=1000,
            )

            assert result.value == pytest.approx(9.5, rel=1e-10)  # 10 * 0.95
            assert result.std_error == 0.0  # Zero variance
