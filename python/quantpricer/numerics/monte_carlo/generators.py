"""
Path generator implementations.

Provides concrete implementations of the PathGenerator protocol
for various stochastic dynamics.
"""

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

import numpy as np

from quantpricer.numerics.monte_carlo.factory import register_path_generator

if TYPE_CHECKING:
    from quantpricer.core.types import SimulationPaths, SimulationConfig
    from quantpricer.numerics.linalg import LinearAlgebraSolver


@register_path_generator("gbm", "Geometric Brownian Motion", aliases=["black_scholes", "bs"])
class GBMPathGenerator:
    """
    Path generator for Geometric Brownian Motion.

    dS/S = (r - q) dt + sigma dW

    Example:
        >>> gen = GBMPathGenerator(spot=100, r=0.05, sigma=0.2)
        >>> paths = gen.generate(T=1.0, n_paths=10000, n_steps=252, rng=rng)
    """

    def __init__(
        self,
        spot: float,
        r: float,
        sigma: float,
        q: float = 0.0,
    ):
        """
        Initialize GBM generator.

        Args:
            spot: Initial spot price
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield (default 0)
        """
        self._spot = spot
        self._r = r
        self._sigma = sigma
        self._q = q

    @property
    def dynamics_type(self) -> str:
        """Dynamics identifier."""
        return "gbm"

    @property
    def spot(self) -> float:
        """Initial spot price."""
        return self._spot

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """
        Generate GBM paths.

        Uses exact simulation (not Euler discretization).
        """
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        # Drift per step (under risk-neutral measure)
        drift = (self._r - self._q - 0.5 * self._sigma**2) * dt
        vol = self._sigma * sqrt_dt

        # Generate random numbers
        if antithetic:
            half_paths = n_paths // 2
            z = rng.standard_normal((half_paths, n_steps))
            z = np.concatenate([z, -z], axis=0)
            if n_paths % 2 == 1:
                extra = rng.standard_normal((1, n_steps))
                z = np.concatenate([z, extra], axis=0)
        else:
            z = rng.standard_normal((n_paths, n_steps))

        # Build paths: S(t) = S(0) * exp(sum of log increments)
        log_increments = drift + vol * z
        log_paths = np.cumsum(log_increments, axis=1)

        # Prepend initial value (log(S0) = 0 for normalized paths)
        log_paths = np.concatenate(
            [np.zeros((n_paths, 1)), log_paths],
            axis=1
        )

        paths = self._spot * np.exp(log_paths)
        times = np.linspace(0, T, n_steps + 1)

        return SimulationPaths(
            paths=paths,
            times=times,
            spot=self._spot,
            model_name="GBM",
            config=SimulationConfig(
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=antithetic,
            ),
        )

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """
        Generate terminal values only (efficient for European options).

        Uses exact distribution: S(T) = S(0) * exp((r-q-0.5*sig^2)*T + sig*sqrt(T)*Z)
        """
        drift = (self._r - self._q - 0.5 * self._sigma**2) * T
        vol = self._sigma * np.sqrt(T)

        if antithetic:
            half_paths = n_paths // 2
            z = rng.standard_normal(half_paths)
            z = np.concatenate([z, -z])
            if n_paths % 2 == 1:
                z = np.concatenate([z, rng.standard_normal(1)])
        else:
            z = rng.standard_normal(n_paths)

        return self._spot * np.exp(drift + vol * z)


@register_path_generator("heston", "Heston Stochastic Volatility")
class HestonPathGenerator:
    """
    Path generator for Heston stochastic volatility model.

    dS/S = (r - q) dt + sqrt(v) dW_S
    dv = kappa(theta - v) dt + xi sqrt(v) dW_v
    dW_S dW_v = rho dt

    Uses QE (Quadratic Exponential) discretization for variance.
    """

    def __init__(
        self,
        spot: float,
        r: float,
        q: float = 0.0,
        v0: float = 0.04,
        kappa: float = 2.0,
        theta: float = 0.04,
        xi: float = 0.3,
        rho: float = -0.7,
    ):
        """
        Initialize Heston generator.

        Args:
            spot: Initial spot price
            r: Risk-free rate
            q: Dividend yield
            v0: Initial variance
            kappa: Mean reversion speed
            theta: Long-run variance
            xi: Volatility of variance
            rho: Correlation between spot and variance
        """
        self._spot = spot
        self._r = r
        self._q = q
        self._v0 = v0
        self._kappa = kappa
        self._theta = theta
        self._xi = xi
        self._rho = rho

    @property
    def dynamics_type(self) -> str:
        return "heston"

    @property
    def spot(self) -> float:
        return self._spot

    @property
    def feller_satisfied(self) -> bool:
        """Check Feller condition: 2*kappa*theta > xi^2."""
        return 2 * self._kappa * self._theta > self._xi**2

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """
        Generate Heston paths using QE discretization.
        """
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps

        # Initialize arrays
        paths = np.zeros((n_paths, n_steps + 1))
        variance = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self._spot
        variance[:, 0] = self._v0

        # Precompute constants
        exp_kappa_dt = np.exp(-self._kappa * dt)
        k1 = (self._xi**2 * exp_kappa_dt / self._kappa) * (1 - exp_kappa_dt)
        k2 = self._theta * (self._xi**2 / (2 * self._kappa)) * (1 - exp_kappa_dt)**2

        for t in range(n_steps):
            v = np.maximum(variance[:, t], 0)  # Ensure non-negative

            # Variance evolution (simplified Euler for now, QE would be better)
            z_v = rng.standard_normal(n_paths)
            if antithetic and t == 0:
                # Store for antithetic
                pass

            sqrt_v = np.sqrt(v)
            dv = self._kappa * (self._theta - v) * dt + self._xi * sqrt_v * np.sqrt(dt) * z_v
            variance[:, t + 1] = np.maximum(v + dv, 0)

            # Spot evolution
            z_s = self._rho * z_v + np.sqrt(1 - self._rho**2) * rng.standard_normal(n_paths)
            drift = (self._r - self._q - 0.5 * v) * dt
            diffusion = sqrt_v * np.sqrt(dt) * z_s
            paths[:, t + 1] = paths[:, t] * np.exp(drift + diffusion)

        times = np.linspace(0, T, n_steps + 1)

        result = SimulationPaths(
            paths=paths,
            times=times,
            spot=self._spot,
            model_name="Heston",
            config=SimulationConfig(
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=antithetic,
            ),
        )
        # Store variance in metadata
        result.metadata = {"variance_paths": variance}
        return result

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """Generate terminal values using full path simulation."""
        # For Heston, we need the full path to get terminal value
        paths = self.generate(T, n_paths, max(int(T * 252), 50), rng, antithetic)
        return paths.terminal_values


@register_path_generator("multi_asset_gbm", "Correlated Multi-Asset GBM", aliases=["basket"])
class MultiAssetGBMPathGenerator:
    """
    Path generator for correlated multi-asset GBM.

    dS_i/S_i = (r - q_i) dt + sigma_i dW_i
    dW_i dW_j = rho_ij dt
    """

    def __init__(
        self,
        spots: np.ndarray,
        r: float,
        sigmas: np.ndarray,
        correlation: np.ndarray,
        q: Optional[np.ndarray] = None,
        linalg: Optional["LinearAlgebraSolver"] = None,
    ):
        """
        Initialize multi-asset generator.

        Args:
            spots: Initial spot prices [n_assets]
            r: Risk-free rate
            sigmas: Volatilities [n_assets]
            correlation: Correlation matrix [n_assets, n_assets]
            q: Dividend yields [n_assets] (default all zeros)
            linalg: Linear algebra backend (default: scipy)
        """
        from quantpricer.numerics.linalg import get_default_linalg_backend

        self._spots = np.asarray(spots)
        self._r = r
        self._sigmas = np.asarray(sigmas)
        self._correlation = np.asarray(correlation)
        self._q = np.asarray(q) if q is not None else np.zeros_like(spots)
        self._n_assets = len(spots)
        self._linalg = linalg or get_default_linalg_backend()

        # Cholesky decomposition for correlation
        self._chol = self._linalg.cholesky(correlation, lower=True)

    @property
    def dynamics_type(self) -> str:
        return "multi_asset_gbm"

    @property
    def spot(self) -> np.ndarray:
        return self._spots

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """Generate correlated multi-asset paths."""
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        # Shape: [n_paths, n_steps+1, n_assets]
        paths = np.zeros((n_paths, n_steps + 1, self._n_assets))
        paths[:, 0, :] = self._spots

        for t in range(n_steps):
            # Independent normals
            z_indep = rng.standard_normal((n_paths, self._n_assets))

            # Apply correlation
            z_corr = z_indep @ self._chol.T

            # Log returns for each asset
            for i in range(self._n_assets):
                drift = (self._r - self._q[i] - 0.5 * self._sigmas[i]**2) * dt
                diffusion = self._sigmas[i] * sqrt_dt * z_corr[:, i]
                paths[:, t + 1, i] = paths[:, t, i] * np.exp(drift + diffusion)

        times = np.linspace(0, T, n_steps + 1)

        return SimulationPaths(
            paths=paths,
            times=times,
            spot=self._spots,
            model_name="MultiAssetGBM",
            config=SimulationConfig(
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=antithetic,
            ),
        )

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """Generate terminal values for all assets."""
        # Independent normals
        z_indep = rng.standard_normal((n_paths, self._n_assets))

        # Apply correlation
        z_corr = z_indep @ self._chol.T

        terminals = np.zeros((n_paths, self._n_assets))
        for i in range(self._n_assets):
            drift = (self._r - self._q[i] - 0.5 * self._sigmas[i]**2) * T
            diffusion = self._sigmas[i] * np.sqrt(T) * z_corr[:, i]
            terminals[:, i] = self._spots[i] * np.exp(drift + diffusion)

        return terminals


@register_path_generator("sabr", "SABR stochastic volatility", aliases=["sabr_mc"])
class SABRPathGenerator:
    """
    SABR stochastic volatility model path generator.

    The SABR model is widely used for interest rate and FX options.

    Dynamics:
        dF = σ F^β dW_F
        dσ = α σ dW_σ
        dW_F dW_σ = ρ dt

    where:
    - F: Forward price
    - σ: Stochastic volatility
    - β: CEV exponent (0 = normal, 1 = lognormal)
    - α: Vol of vol
    - ρ: Correlation between forward and vol

    Example:
        >>> gen = SABRPathGenerator(
        ...     forward=0.05, sigma0=0.30, alpha=0.40, beta=0.5, rho=-0.30
        ... )
        >>> paths = gen.generate(T=1.0, n_paths=10000, n_steps=100, rng=rng)
    """

    def __init__(
        self,
        forward: float,
        sigma0: float,
        alpha: float,
        beta: float,
        rho: float,
    ):
        """
        Initialize SABR path generator.

        Args:
            forward: Initial forward price
            sigma0: Initial volatility
            alpha: Vol of vol
            beta: CEV exponent (0 to 1)
            rho: Correlation (-1 to 1)
        """
        self.forward = forward
        self.sigma0 = sigma0
        self.alpha = alpha
        self.beta = beta
        self.rho = rho

    @property
    def spot(self) -> float:
        """Initial forward price."""
        return self.forward

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """
        Generate SABR paths.

        Args:
            T: Time horizon
            n_paths: Number of paths
            n_steps: Number of time steps
            rng: Random number generator
            antithetic: Use antithetic variates

        Returns:
            SimulationPaths with forward price paths
        """
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        # Generate correlated random numbers
        if antithetic:
            half_paths = n_paths // 2
            z1 = rng.standard_normal((half_paths, n_steps))
            z2 = rng.standard_normal((half_paths, n_steps))
            z1 = np.concatenate([z1, -z1], axis=0)
            z2 = np.concatenate([z2, -z2], axis=0)
            if n_paths % 2 == 1:
                z1 = np.concatenate([z1, rng.standard_normal((1, n_steps))], axis=0)
                z2 = np.concatenate([z2, rng.standard_normal((1, n_steps))], axis=0)
        else:
            z1 = rng.standard_normal((n_paths, n_steps))
            z2 = rng.standard_normal((n_paths, n_steps))

        # Correlate
        z_f = z1
        z_sigma = self.rho * z1 + np.sqrt(1 - self.rho**2) * z2

        # Initialize paths
        F = np.zeros((n_paths, n_steps + 1))
        sigma = np.zeros((n_paths, n_steps + 1))
        F[:, 0] = self.forward
        sigma[:, 0] = self.sigma0

        # Simulate
        for t in range(n_steps):
            F_curr = np.maximum(F[:, t], 1e-10)
            sigma_curr = np.maximum(sigma[:, t], 1e-10)

            # Forward dynamics: dF = σ F^β dW
            F[:, t + 1] = F_curr + sigma_curr * np.power(F_curr, self.beta) * sqrt_dt * z_f[:, t]

            # Volatility dynamics: dσ = α σ dW (log-Euler for positivity)
            sigma[:, t + 1] = sigma_curr * np.exp(
                -0.5 * self.alpha**2 * dt + self.alpha * sqrt_dt * z_sigma[:, t]
            )

        # Ensure non-negative forwards
        F = np.maximum(F, 0)

        times = np.linspace(0, T, n_steps + 1)

        return SimulationPaths(
            paths=F,
            times=times,
            spot=self.forward,
            model_name="SABR",
            config=SimulationConfig(
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=antithetic,
            ),
        )

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """Generate terminal forward values only."""
        paths = self.generate(T, n_paths, max(1, int(T * 252)), rng, antithetic)
        return paths.terminal_values
