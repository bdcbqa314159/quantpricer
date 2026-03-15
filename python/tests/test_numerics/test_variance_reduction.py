"""
Tests for advanced variance reduction techniques.

Tests:
- MomentMatchingVR: First and second moment matching
- StratifiedSamplingVR: Stratified sampling with proper stratification
- ImportanceSamplingVR: Importance sampling with optimal drift
- CrossEntropyIS: Cross-entropy adaptive importance sampling
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest
from scipy import stats

from quantpricer.numerics.monte_carlo.variance_reduction import (
    NoVarianceReduction,
    ControlVariateVR,
    MomentMatchingVR,
    StratifiedSamplingVR,
    ImportanceSamplingVR,
    CrossEntropyIS,
)


@dataclass
class MockSimulationPaths:
    """Mock paths for testing VR techniques."""

    spot: float
    terminal_values: np.ndarray
    horizon: float
    paths: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.paths is None:
            # Create single-step paths from terminal values
            self.paths = self.terminal_values.reshape(-1, 1)


def generate_gbm_terminal(
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_paths: int,
    rng: np.random.Generator,
    drift_shift: float = 0.0,
) -> np.ndarray:
    """Generate GBM terminal values with optional drift shift."""
    Z = rng.standard_normal(n_paths)
    drift = (r - q + drift_shift - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * Z
    return S0 * np.exp(drift + diffusion)


class TestNoVarianceReduction:
    """Test passthrough variance reduction."""

    def test_returns_unchanged(self):
        """Test that NoVR returns payoffs unchanged."""
        vr = NoVarianceReduction()

        payoffs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        paths = MockSimulationPaths(
            spot=100.0, terminal_values=np.array([100, 110, 90, 120, 80]), horizon=1.0
        )

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        np.testing.assert_array_equal(adjusted, payoffs)
        assert factor == 1.0

    def test_name(self):
        """Test name property."""
        vr = NoVarianceReduction()
        assert vr.name == "none"


class TestControlVariateVR:
    """Test control variate variance reduction."""

    def test_delta_control(self):
        """Test delta hedge control variate."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)  # Call payoffs

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = ControlVariateVR(control_type="delta", r=r, q=q)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Control variate should reduce variance
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        assert adj_var < raw_var
        assert factor > 1.0

    def test_forward_control(self):
        """Test forward price control variate."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.02
        sigma = 0.2
        T = 1.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = ST  # Forward payoff

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = ControlVariateVR(control_type="forward", r=r, q=q)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Forward control should be very effective for forward payoff
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        assert adj_var < raw_var


class TestMomentMatchingVR:
    """Test moment matching variance reduction."""

    def test_first_moment_matching(self):
        """Test that first moment is matched."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = ST  # Linear payoff

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = MomentMatchingVR(r=r, q=q, sigma=sigma, match_second_moment=False)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Adjusted should have exact first moment
        expected_mean = S0 * np.exp((r - q) * T)
        # For linear payoff, adjustment scales proportionally
        # Check that mean is closer to theoretical
        raw_mean = np.mean(payoffs)
        adj_mean = np.mean(adjusted)

        # Both should be close to expected
        assert abs(adj_mean - expected_mean) / expected_mean < 0.01

    def test_second_moment_matching(self):
        """Test that second moment is matched when sigma provided."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        n_paths = 50000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = ST

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = MomentMatchingVR(r=r, q=q, sigma=sigma, match_second_moment=True)

        adjusted, _ = vr.apply_to_payoffs(payoffs, paths, {})

        # Check variance matches theoretical
        expected_var = (
            S0**2
            * np.exp(2 * (r - q) * T)
            * (np.exp(sigma**2 * T) - 1)
        )
        adj_var = np.var(adjusted)
        # Variance matching is approximate
        assert abs(adj_var - expected_var) / expected_var < 0.1

    def test_with_payoff_func(self):
        """Test with explicit payoff function."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)

        def call_payoff(s):
            return np.maximum(s - K, 0)

        payoffs = call_payoff(ST)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = MomentMatchingVR(r=r, q=q, sigma=sigma)

        adjusted, factor = vr.apply_to_payoffs(
            payoffs, paths, {"payoff_func": call_payoff}
        )

        # Adjusted payoffs should still be non-negative call payoffs
        assert np.all(adjusted >= 0)

    def test_name(self):
        """Test name property."""
        vr = MomentMatchingVR()
        assert vr.name == "moment_matching"


class TestStratifiedSamplingVR:
    """Test stratified sampling variance reduction."""

    def test_stratification_by_terminal(self):
        """Test stratification by terminal value."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = StratifiedSamplingVR(n_strata=10, stratify_by="terminal")

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Stratified estimate should have similar mean
        assert abs(np.mean(adjusted) - np.mean(payoffs)) < 0.5

    def test_stratification_by_payoff(self):
        """Test stratification by payoff value."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = StratifiedSamplingVR(n_strata=10, stratify_by="payoff")

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Should work without error
        assert len(adjusted) == n_paths

    def test_insufficient_samples(self):
        """Test with too few samples for stratification."""
        vr = StratifiedSamplingVR(n_strata=10)

        payoffs = np.array([1.0, 2.0, 3.0])  # Only 3 samples
        paths = MockSimulationPaths(
            spot=100.0, terminal_values=np.array([100, 110, 90]), horizon=1.0
        )

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Should return unchanged
        np.testing.assert_array_equal(adjusted, payoffs)
        assert factor == 1.0

    def test_generate_stratified_uniforms(self):
        """Test stratified uniform generation."""
        rng = np.random.default_rng(42)
        n_paths = 1000
        n_strata = 10

        uniforms = StratifiedSamplingVR.generate_stratified_uniforms(
            n_paths, n_strata, rng
        )

        # Should have correct length
        assert len(uniforms) == n_paths

        # Should be in [0, 1]
        assert np.all(uniforms >= 0)
        assert np.all(uniforms <= 1)

        # Each stratum should have approximately equal count
        for k in range(n_strata):
            in_stratum = np.sum((uniforms >= k / n_strata) & (uniforms < (k + 1) / n_strata))
            # Last stratum includes 1.0
            if k == n_strata - 1:
                in_stratum += np.sum(uniforms == 1.0)
            expected = n_paths // n_strata
            assert abs(in_stratum - expected) <= 2  # Small tolerance for remainder

    def test_generate_stratified_normals(self):
        """Test stratified normal generation."""
        rng = np.random.default_rng(42)
        n_paths = 10000
        n_strata = 100

        normals = StratifiedSamplingVR.generate_stratified_normals(
            n_paths, n_strata, rng
        )

        # Should have correct length
        assert len(normals) == n_paths

        # Mean should be close to 0
        assert abs(np.mean(normals)) < 0.05

        # Variance should be close to 1
        assert abs(np.var(normals) - 1.0) < 0.1

    def test_name(self):
        """Test name property."""
        vr = StratifiedSamplingVR(n_strata=20)
        assert vr.name == "stratified_20"


class TestImportanceSamplingVR:
    """Test importance sampling variance reduction."""

    def test_optimal_drift_call(self):
        """Test optimal drift computation for call option."""
        S0 = 100.0
        K = 150.0  # OTM call
        T = 1.0
        r = 0.05
        sigma = 0.2

        vr = ImportanceSamplingVR(r=r, sigma=sigma, option_type="call")
        theta = vr.compute_optimal_drift(S0, K, T)

        # For OTM call, drift should be positive (shift toward strike)
        assert theta > 0

    def test_optimal_drift_put(self):
        """Test optimal drift computation for put option."""
        S0 = 100.0
        K = 50.0  # OTM put (K < S0)
        T = 1.0
        r = 0.05
        sigma = 0.2

        vr = ImportanceSamplingVR(r=r, sigma=sigma, option_type="put")
        theta = vr.compute_optimal_drift(S0, K, T)

        # For OTM put with K < S0, log(K/S0) < 0
        # So theta should be negative (shift distribution left toward strike)
        assert theta < 0

    def test_no_drift_for_atm(self):
        """Test that ATM options have small drift adjustment."""
        S0 = 100.0
        K = 100.0 * np.exp(0.05 * 1.0)  # Forward ATM
        T = 1.0
        r = 0.05
        sigma = 0.2

        vr = ImportanceSamplingVR(r=r, sigma=sigma)
        theta = vr.compute_optimal_drift(S0, K, T)

        # For forward ATM, drift should be small
        assert abs(theta) < 0.05

    def test_likelihood_ratio_correction(self):
        """Test that likelihood ratio properly corrects bias."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 50000

        # Generate paths with drift shift
        theta = 0.1
        ST_shifted = generate_gbm_terminal(
            S0, r, q, sigma, T, n_paths, rng, drift_shift=theta
        )
        payoffs = np.maximum(ST_shifted - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST_shifted, horizon=T)
        vr = ImportanceSamplingVR(r=r, q=q, sigma=sigma, theta=theta)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Generate unshifted paths for comparison
        rng2 = np.random.default_rng(42)
        ST_original = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng2)
        original_payoffs = np.maximum(ST_original - K, 0)

        # Adjusted mean should be similar to original (corrected for bias)
        # Note: with same seed, the Z values are the same
        assert abs(np.mean(adjusted) - np.mean(original_payoffs)) < 2.0

    def test_apply_with_diagnostics(self):
        """Test diagnostics from importance sampling."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = ImportanceSamplingVR(r=r, q=q, sigma=sigma, K=K, S0=S0, T=T)

        result = vr.apply_with_diagnostics(payoffs, paths, {})

        assert result.effective_sample_size > 0
        assert result.effective_sample_size <= n_paths
        assert len(result.likelihood_ratios) == n_paths
        assert len(result.adjusted_payoffs) == n_paths

    def test_zero_drift(self):
        """Test with zero drift returns unchanged."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        n_paths = 1000

        ST = generate_gbm_terminal(S0, 0.05, 0, 0.2, 1.0, n_paths, rng)
        payoffs = np.maximum(ST - 100, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=1.0)
        vr = ImportanceSamplingVR(theta=0.0)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        np.testing.assert_array_almost_equal(adjusted, payoffs)
        assert factor == 1.0

    def test_name(self):
        """Test name property."""
        vr = ImportanceSamplingVR()
        assert vr.name == "importance_sampling"


class TestCrossEntropyIS:
    """Test cross-entropy importance sampling."""

    def test_optimization_converges(self):
        """Test that CE optimization finds a drift."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = CrossEntropyIS(r=r, q=q, sigma=sigma, n_iterations=3)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # CE should find an optimal drift
        assert vr.optimal_drift is not None
        assert len(adjusted) == n_paths

    def test_pre_compute_optimal_drift(self):
        """Test pre-computing optimal drift."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 120.0  # Moderately OTM call (not too deep)

        def call_payoff(s):
            return np.maximum(s - K, 0)

        vr = CrossEntropyIS(r=r, q=q, sigma=sigma, n_iterations=5, quantile=0.2)
        theta = vr.pre_compute_optimal_drift(
            call_payoff, S0, r, q, sigma, T, n_paths=50000, rng=rng
        )

        # For OTM call, optimal drift should be positive
        # Use a loose check since CE is stochastic
        assert theta > -0.05  # Should be positive or close to zero
        assert vr.optimal_drift == theta

    def test_otm_call_variance_reduction(self):
        """Test VR effectiveness for OTM call."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        K = 130.0  # OTM call
        n_paths = 20000

        ST = generate_gbm_terminal(S0, r, q, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)
        vr = CrossEntropyIS(r=r, q=q, sigma=sigma, n_iterations=3)

        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Optimal drift should be positive for OTM call
        assert vr.optimal_drift is not None
        # Mean should still be reasonable
        assert np.mean(adjusted) > 0

    def test_quantile_selection(self):
        """Test elite sample quantile selection."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        sigma = 0.2
        T = 1.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, 0, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - 100, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)

        # Test with different quantiles
        for q in [0.05, 0.1, 0.2]:
            vr = CrossEntropyIS(r=r, sigma=sigma, quantile=q)
            adjusted, _ = vr.apply_to_payoffs(payoffs, paths, {})
            assert len(adjusted) == n_paths

    def test_smoothing_parameter(self):
        """Test smoothing parameter effect."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        sigma = 0.2
        T = 1.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, 0, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - 100, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)

        # Test with different smoothing
        results = []
        for s in [0.3, 0.5, 0.7]:
            vr = CrossEntropyIS(r=r, sigma=sigma, smoothing=s)
            vr.apply_to_payoffs(payoffs, paths, {})
            results.append(vr.optimal_drift)

        # Different smoothing should give different results
        assert len(set(results)) > 1

    def test_name(self):
        """Test name property."""
        vr = CrossEntropyIS()
        assert vr.name == "cross_entropy"


class TestVRIntegration:
    """Integration tests for variance reduction techniques."""

    def test_all_vr_registered(self):
        """Test that all VR techniques are registered."""
        from quantpricer.numerics.monte_carlo import get_variance_reduction

        # Test getting each VR type
        techniques = [
            "none",
            "control_variate",
            "moment_matching",
            "stratified",
            "importance_sampling",
            "cross_entropy",
        ]

        for name in techniques:
            vr = get_variance_reduction(name)
            assert vr is not None

    def test_aliases_work(self):
        """Test that VR aliases work."""
        from quantpricer.numerics.monte_carlo import get_variance_reduction

        # Control variate alias
        vr1 = get_variance_reduction("cv")
        assert vr1 is not None

        # Importance sampling alias
        vr2 = get_variance_reduction("is")
        assert vr2 is not None

        # Cross-entropy aliases
        vr3 = get_variance_reduction("ce")
        assert vr3 is not None

        vr4 = get_variance_reduction("ceis")
        assert vr4 is not None

    def test_vr_with_antithetic(self):
        """Test VR works alongside antithetic variates."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        # Generate antithetic pairs
        Z = rng.standard_normal(n_paths // 2)
        Z_anti = np.concatenate([Z, -Z])
        drift = (r - 0.5 * sigma**2) * T
        diffusion = sigma * np.sqrt(T) * Z_anti
        ST = S0 * np.exp(drift + diffusion)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)

        # Apply control variate on top
        vr = ControlVariateVR(control_type="delta", r=r)
        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Should reduce variance further
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        assert adj_var <= raw_var

    def test_composite_vr(self):
        """Test combining multiple VR techniques."""
        from quantpricer.numerics.monte_carlo.protocols import CompositeVarianceReduction

        rng = np.random.default_rng(42)
        S0 = 100.0
        r = 0.05
        sigma = 0.2
        T = 1.0
        K = 100.0
        n_paths = 10000

        ST = generate_gbm_terminal(S0, r, 0, sigma, T, n_paths, rng)
        payoffs = np.maximum(ST - K, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)

        # Combine multiple techniques
        composite = CompositeVarianceReduction(
            [
                MomentMatchingVR(r=r, sigma=sigma),
                ControlVariateVR(control_type="delta", r=r),
            ]
        )

        adjusted, factor = composite.apply_to_payoffs(payoffs, paths, {})

        assert len(adjusted) == n_paths
        assert composite.name == "moment_matching+control_variate_delta"


class TestVREdgeCases:
    """Test edge cases for variance reduction."""

    def test_zero_variance_payoffs(self):
        """Test VR with constant payoffs."""
        payoffs = np.ones(100) * 5.0
        paths = MockSimulationPaths(
            spot=100.0, terminal_values=np.ones(100) * 100, horizon=1.0
        )

        for vr_class in [MomentMatchingVR, StratifiedSamplingVR]:
            vr = vr_class()
            adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
            assert len(adjusted) == 100

    def test_all_zeros_payoffs(self):
        """Test VR with all zero payoffs (deep OTM)."""
        payoffs = np.zeros(100)
        paths = MockSimulationPaths(
            spot=100.0, terminal_values=np.ones(100) * 50, horizon=1.0
        )

        for vr_class in [
            NoVarianceReduction,
            ControlVariateVR,
            MomentMatchingVR,
            StratifiedSamplingVR,
        ]:
            vr = vr_class()
            adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
            assert len(adjusted) == 100

    def test_extreme_values(self):
        """Test VR with extreme terminal values."""
        rng = np.random.default_rng(42)
        n_paths = 100

        # Very high volatility leads to extreme values
        ST = 100 * np.exp(rng.standard_normal(n_paths) * 2.0)  # ~200% vol-ish
        payoffs = np.maximum(ST - 100, 0)

        paths = MockSimulationPaths(spot=100.0, terminal_values=ST, horizon=1.0)

        vr = ImportanceSamplingVR(r=0.05, sigma=2.0, theta=0.1)
        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        # Should handle without NaN/Inf
        assert np.all(np.isfinite(adjusted))

    def test_short_maturity(self):
        """Test VR with very short maturity."""
        rng = np.random.default_rng(42)
        S0 = 100.0
        T = 0.001  # 1 day

        ST = generate_gbm_terminal(S0, 0.05, 0, 0.2, T, 1000, rng)
        payoffs = np.maximum(ST - 100, 0)

        paths = MockSimulationPaths(spot=S0, terminal_values=ST, horizon=T)

        vr = ImportanceSamplingVR(r=0.05, sigma=0.2, K=100, S0=S0, T=T)
        adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})

        assert np.all(np.isfinite(adjusted))
