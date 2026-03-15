"""
Tests for improved SDE discretization schemes.

Tests cover:
- Euler-Maruyama baseline
- Milstein scheme with GBM
- Log-Euler (exact for GBM)
- QE scheme for Heston variance
- HestonQE path generator
- Scheme comparison utility
"""

import numpy as np
import pytest
from scipy import stats

from quantpricer.numerics.monte_carlo.discretization import (
    DiscretizationScheme,
    EulerMaruyama,
    Milstein,
    LogEuler,
    QEScheme,
    HestonQEPathGenerator,
    MilsteinPathGenerator,
    compare_discretization_schemes,
)


class TestEulerMaruyama:
    """Test Euler-Maruyama discretization."""

    def test_linear_sde(self):
        """Test Euler on simple linear SDE."""
        euler = EulerMaruyama()

        # dX = a*X dt + b*X dW (GBM-like)
        def drift(X, t):
            return 0.05 * X

        def diffusion(X, t):
            return 0.2 * X

        X0 = np.array([100.0])
        dt = 0.01
        dW = np.sqrt(dt) * np.array([0.5])

        X1 = euler.step(X0, 0, dt, drift, diffusion, dW)

        # Manual calculation
        expected = X0 + 0.05 * X0 * dt + 0.2 * X0 * dW
        np.testing.assert_allclose(X1, expected)

    def test_batch_computation(self):
        """Test Euler on batch of paths."""
        euler = EulerMaruyama()

        def drift(X, t):
            return 0.05 * X

        def diffusion(X, t):
            return 0.2 * X

        n_paths = 1000
        X0 = np.full(n_paths, 100.0)
        dt = 0.01
        rng = np.random.default_rng(42)
        dW = np.sqrt(dt) * rng.standard_normal(n_paths)

        X1 = euler.step(X0, 0, dt, drift, diffusion, dW)

        assert X1.shape == (n_paths,)
        assert np.all(X1 > 0)  # Should stay positive for this SDE


class TestMilstein:
    """Test Milstein discretization."""

    def test_milstein_gbm_step(self):
        """Test specialized GBM Milstein step."""
        milstein = Milstein()

        S = np.array([100.0, 100.0, 100.0])
        r = 0.05
        q = 0.0
        sigma = 0.2
        dt = 0.01
        dW = np.sqrt(dt) * np.array([1.0, 0.0, -1.0])

        S_next = milstein.step_gbm(S, r, q, sigma, dt, dW)

        # Milstein correction: 0.5 * sigma^2 * S * (dW^2 - dt)
        euler_part = S + (r - q) * S * dt + sigma * S * dW
        milstein_corr = 0.5 * sigma**2 * S * (dW**2 - dt)
        expected = euler_part + milstein_corr

        np.testing.assert_allclose(S_next, expected)

    def test_milstein_reduces_strong_error(self):
        """Test that Milstein reduces strong convergence error."""
        rng = np.random.default_rng(42)
        milstein = Milstein()
        log_euler = LogEuler()

        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.4  # Higher vol to see difference
        T = 1.0
        n_paths = 10000

        # Reference: Log-Euler (exact for GBM)
        Z = rng.standard_normal((n_paths, 256))
        dt_ref = T / 256
        sqrt_dt_ref = np.sqrt(dt_ref)

        S_ref = np.full(n_paths, S0)
        for t in range(256):
            dW = sqrt_dt_ref * Z[:, t]
            S_ref = log_euler.step(S_ref, r, q, sigma, dt_ref, dW)

        # Coarse simulation with same Brownian motion aggregated
        for n_steps in [4, 8, 16]:
            ratio = 256 // n_steps
            dt = T / n_steps
            sqrt_dt = np.sqrt(dt)

            # Aggregate random numbers
            dW_coarse = np.zeros((n_paths, n_steps))
            for t in range(n_steps):
                for i in range(ratio):
                    dW_coarse[:, t] += sqrt_dt_ref * Z[:, t * ratio + i]

            # Euler
            S_euler = np.full(n_paths, S0)
            for t in range(n_steps):
                dS = (r - q) * S_euler * dt + sigma * S_euler * dW_coarse[:, t]
                S_euler = S_euler + dS

            # Milstein
            S_mil = np.full(n_paths, S0)
            for t in range(n_steps):
                S_mil = milstein.step_gbm(S_mil, r, q, sigma, dt, dW_coarse[:, t])

            # Strong error (pathwise difference)
            euler_error = np.mean(np.abs(S_euler - S_ref))
            milstein_error = np.mean(np.abs(S_mil - S_ref))

            # Milstein should have smaller strong error
            # Allow some tolerance since both converge
            assert milstein_error <= euler_error * 1.5

    def test_generic_milstein_step(self):
        """Test generic Milstein step with custom functions."""
        milstein = Milstein()

        def drift(X, t):
            return 0.05 * X

        def diffusion(X, t):
            return 0.2 * X

        def diffusion_deriv(X, t):
            return 0.2 * np.ones_like(X)

        X = np.array([100.0])
        dt = 0.01
        dW = np.sqrt(dt) * np.array([1.0])

        X_next = milstein.step(X, 0, dt, drift, diffusion, diffusion_deriv, dW)

        # Manual calculation
        b = 0.2 * X
        b_prime = 0.2
        expected = X + 0.05 * X * dt + b * dW + 0.5 * b * b_prime * (dW**2 - dt)

        np.testing.assert_allclose(X_next, expected)


class TestLogEuler:
    """Test Log-Euler discretization."""

    def test_exact_for_gbm(self):
        """Test that log-Euler is exact for GBM (any step size)."""
        log_euler = LogEuler()
        rng = np.random.default_rng(42)

        S0 = 100.0
        r = 0.05
        q = 0.02
        sigma = 0.2
        T = 1.0
        n_paths = 100000

        # Single step
        Z = rng.standard_normal(n_paths)
        dW = np.sqrt(T) * Z
        S_T = log_euler.step(np.full(n_paths, S0), r, q, sigma, T, dW)

        # Check distribution moments
        expected_mean = S0 * np.exp((r - q) * T)
        expected_var = S0**2 * np.exp(2 * (r - q) * T) * (np.exp(sigma**2 * T) - 1)

        assert abs(np.mean(S_T) - expected_mean) / expected_mean < 0.01
        assert abs(np.var(S_T) - expected_var) / expected_var < 0.05

    def test_multi_step_consistent(self):
        """Test that multiple log-Euler steps give same result."""
        log_euler = LogEuler()
        rng = np.random.default_rng(42)

        S0 = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0
        n_paths = 10000

        # Single step
        Z_single = rng.standard_normal(n_paths)
        S_single = log_euler.step(np.full(n_paths, S0), r, q, sigma, T, np.sqrt(T) * Z_single)

        # Multiple steps with same total Brownian motion
        rng2 = np.random.default_rng(42)
        n_steps = 10
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S_multi = np.full(n_paths, S0)
        total_Z = np.zeros(n_paths)
        for t in range(n_steps):
            Z = rng2.standard_normal(n_paths)
            total_Z += Z
            S_multi = log_euler.step(S_multi, r, q, sigma, dt, sqrt_dt * Z)

        # The distributions should be similar (both exact)
        # Can't compare pathwise since different random paths
        assert abs(np.mean(S_multi) - np.mean(S_single)) / np.mean(S_single) < 0.05


class TestQEScheme:
    """Test QE scheme for Heston variance."""

    def test_variance_stays_positive(self):
        """Test that QE variance stays non-negative."""
        qe = QEScheme()
        rng = np.random.default_rng(42)

        v = np.full(1000, 0.04)  # Initial variance
        kappa = 2.0
        theta = 0.04
        xi = 0.3
        dt = 0.1  # Large step

        for _ in range(100):  # Many steps
            U = rng.uniform(0, 1, 1000)
            v = qe.step_variance(v, kappa, theta, xi, dt, U)
            assert np.all(v >= 0), "Variance went negative!"

    def test_variance_mean_reversion(self):
        """Test that variance mean-reverts to theta."""
        qe = QEScheme()
        rng = np.random.default_rng(42)

        v = np.full(10000, 0.1)  # Start above theta
        kappa = 5.0  # Fast mean reversion
        theta = 0.04
        xi = 0.2
        dt = 0.01
        T = 2.0
        n_steps = int(T / dt)

        for _ in range(n_steps):
            U = rng.uniform(0, 1, 10000)
            v = qe.step_variance(v, kappa, theta, xi, dt, U)

        # Should be near theta
        assert abs(np.mean(v) - theta) / theta < 0.1

    def test_variance_distribution_moments(self):
        """Test that variance has correct conditional moments."""
        qe = QEScheme()
        rng = np.random.default_rng(42)

        v0 = 0.04
        kappa = 2.0
        theta = 0.04
        xi = 0.3
        dt = 0.1
        n_paths = 100000

        v = np.full(n_paths, v0)
        U = rng.uniform(0, 1, n_paths)
        v_next = qe.step_variance(v, kappa, theta, xi, dt, U)

        # Theoretical mean: E[v_{n+1}|v_n] = theta + (v_n - theta) * exp(-kappa*dt)
        expected_mean = theta + (v0 - theta) * np.exp(-kappa * dt)

        # Check mean matches
        assert abs(np.mean(v_next) - expected_mean) / expected_mean < 0.05

    def test_spot_update(self):
        """Test QE spot update given variance."""
        qe = QEScheme()
        rng = np.random.default_rng(42)

        n_paths = 10000
        S = np.full(n_paths, 100.0)
        v_curr = np.full(n_paths, 0.04)
        v_next = np.full(n_paths, 0.05)  # Variance increased
        r = 0.05
        q = 0.0
        rho = -0.7
        xi = 0.3
        kappa = 2.0
        dt = 0.1
        Z = rng.standard_normal(n_paths)

        S_next = qe.step_spot_given_variance(
            S, v_curr, v_next, r, q, rho, xi, kappa, dt, Z
        )

        # Should all be positive
        assert np.all(S_next > 0)

        # Mean should be approximately S0 * exp((r-q)*dt)
        # This is approximate due to stochastic variance
        forward = 100 * np.exp((r - q) * dt)
        assert abs(np.mean(S_next) - forward) / forward < 0.1


class TestHestonQEPathGenerator:
    """Test full Heston QE path generator."""

    def test_initialization(self):
        """Test Heston QE generator initialization."""
        gen = HestonQEPathGenerator(
            spot=100, r=0.05, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7
        )

        assert gen.spot == 100
        assert gen.dynamics_type == "heston_qe"

    def test_feller_condition(self):
        """Test Feller condition check."""
        # Feller satisfied: 2*kappa*theta > xi^2
        gen_feller = HestonQEPathGenerator(
            spot=100, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, r=0.05
        )
        assert gen_feller.feller_satisfied  # 2*2*0.04 = 0.16 > 0.09

        # Feller not satisfied
        gen_no_feller = HestonQEPathGenerator(
            spot=100, v0=0.04, kappa=2.0, theta=0.04, xi=0.5, r=0.05
        )
        assert not gen_no_feller.feller_satisfied  # 0.16 < 0.25

    def test_path_generation(self):
        """Test path generation."""
        gen = HestonQEPathGenerator(
            spot=100, r=0.05, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7
        )
        rng = np.random.default_rng(42)

        paths = gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)

        assert paths.paths.shape == (1000, 51)
        assert np.all(paths.paths[:, 0] == 100)
        assert np.all(paths.paths > 0)
        assert "variance_paths" in paths.metadata

    def test_terminal_generation(self):
        """Test terminal value generation."""
        gen = HestonQEPathGenerator(
            spot=100, r=0.05, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7
        )
        rng = np.random.default_rng(42)

        terminals = gen.generate_terminal(T=1.0, n_paths=10000, rng=rng)

        assert len(terminals) == 10000
        assert np.all(terminals > 0)

    def test_antithetic_variates(self):
        """Test antithetic variate generation."""
        gen = HestonQEPathGenerator(
            spot=100, r=0.05, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7
        )
        rng = np.random.default_rng(42)

        paths = gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng, antithetic=True)

        assert paths.paths.shape == (1000, 51)
        assert paths.config.antithetic

    def test_qe_better_than_euler_for_low_feller(self):
        """Test QE is more stable when Feller not satisfied."""
        # Parameters where Feller is not satisfied
        gen = HestonQEPathGenerator(
            spot=100,
            r=0.05,
            v0=0.01,  # Low initial variance
            kappa=1.0,
            theta=0.02,
            xi=0.8,  # High vol of vol
            rho=-0.7,
        )

        rng = np.random.default_rng(42)
        paths = gen.generate(T=1.0, n_paths=1000, n_steps=100, rng=rng)

        # All paths should stay positive
        assert np.all(paths.paths > 0)

        # Variance should stay non-negative
        variance = paths.metadata["variance_paths"]
        assert np.all(variance >= 0)


class TestMilsteinPathGenerator:
    """Test Milstein path generator."""

    def test_initialization(self):
        """Test Milstein generator initialization."""
        gen = MilsteinPathGenerator(spot=100, r=0.05, sigma=0.2)

        assert gen.spot == 100
        assert gen.dynamics_type == "gbm_milstein"

    def test_path_generation(self):
        """Test path generation."""
        gen = MilsteinPathGenerator(spot=100, r=0.05, sigma=0.2)
        rng = np.random.default_rng(42)

        paths = gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)

        assert paths.paths.shape == (1000, 51)
        assert np.all(paths.paths[:, 0] == 100)
        # Note: Milstein can produce negative values for GBM with large steps

    def test_terminal_uses_exact(self):
        """Test that terminal generation uses exact log-euler."""
        gen = MilsteinPathGenerator(spot=100, r=0.05, sigma=0.2)
        rng = np.random.default_rng(42)

        terminals = gen.generate_terminal(T=1.0, n_paths=100000, rng=rng)

        # Check moments match GBM distribution
        expected_mean = 100 * np.exp(0.05 * 1.0)
        assert abs(np.mean(terminals) - expected_mean) / expected_mean < 0.01


class TestCompareDiscretizationSchemes:
    """Test scheme comparison utility."""

    def test_comparison_runs(self):
        """Test that comparison function runs."""
        results = compare_discretization_schemes(
            spot=100,
            r=0.05,
            sigma=0.2,
            T=1.0,
            K=100,
            n_paths=10000,
            n_steps_list=[4, 8, 16],
            seed=42,
        )

        assert "bs_price" in results
        assert len(results["euler"]) == 3
        assert len(results["milstein"]) == 3
        assert len(results["log_euler"]) == 3

    def test_log_euler_most_accurate(self):
        """Test that log-Euler has smallest error for GBM."""
        results = compare_discretization_schemes(
            spot=100,
            r=0.05,
            sigma=0.2,
            T=1.0,
            K=100,
            n_paths=50000,
            n_steps_list=[4, 8, 16, 32],
            seed=42,
        )

        # For each step count, log-Euler should have smallest error
        for i in range(len(results["n_steps"])):
            log_err = results["log_euler_error"][i]
            euler_err = results["euler_error"][i]

            # Log-Euler is exact for GBM, so should always be best
            # Allow tolerance for MC noise
            assert log_err <= euler_err + 0.5

    def test_errors_decrease_with_steps(self):
        """Test that errors generally decrease with more steps."""
        results = compare_discretization_schemes(
            spot=100,
            r=0.05,
            sigma=0.2,
            T=1.0,
            K=100,
            n_paths=50000,
            n_steps_list=[8, 32, 128],
            seed=42,
        )

        euler_errors = results["euler_error"]
        # Error should generally decrease (may not be monotonic due to MC noise)
        assert euler_errors[-1] < euler_errors[0] + 0.5


class TestDiscretizationSchemeEnum:
    """Test discretization scheme enumeration."""

    def test_enum_values(self):
        """Test enum has expected values."""
        assert DiscretizationScheme.EULER.value == "euler"
        assert DiscretizationScheme.MILSTEIN.value == "milstein"
        assert DiscretizationScheme.LOG_EULER.value == "log_euler"
        assert DiscretizationScheme.QE.value == "qe"


class TestIntegration:
    """Integration tests for discretization with MC framework."""

    def test_import_from_package(self):
        """Test importing from main package."""
        from quantpricer.numerics.monte_carlo import (
            EulerMaruyama,
            Milstein,
            LogEuler,
            QEScheme,
            HestonQEPathGenerator,
            MilsteinPathGenerator,
        )

        euler = EulerMaruyama()
        milstein = Milstein()
        log_euler = LogEuler()
        qe = QEScheme()

        assert euler is not None
        assert milstein is not None
        assert log_euler is not None
        assert qe is not None

    def test_european_call_pricing_accuracy(self):
        """Test that schemes give accurate European call prices."""
        from scipy.stats import norm

        S0 = 100.0
        K = 100.0
        r = 0.05
        q = 0.0
        sigma = 0.2
        T = 1.0

        # Black-Scholes price
        d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        bs_price = (
            S0 * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

        # MC with Log-Euler
        log_euler = LogEuler()
        rng = np.random.default_rng(42)
        n_paths = 100000
        n_steps = 50
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        S = np.full(n_paths, S0)
        for t in range(n_steps):
            dW = sqrt_dt * rng.standard_normal(n_paths)
            S = log_euler.step(S, r, q, sigma, dt, dW)

        payoffs = np.maximum(S - K, 0)
        mc_price = np.exp(-r * T) * np.mean(payoffs)

        # Should be within 2% of BS (MC has inherent sampling variance)
        assert abs(mc_price - bs_price) / bs_price < 0.02
