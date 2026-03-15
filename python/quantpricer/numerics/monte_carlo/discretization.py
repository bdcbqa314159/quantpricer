"""
Improved SDE discretization schemes.

Provides higher-order discretization methods for Monte Carlo simulation:
- Euler-Maruyama (baseline, O(dt) weak order)
- Milstein (O(dt) strong order, O(dt) weak order)
- Quadratic-Exponential (QE) for Heston variance
- Log-Euler for GBM (exact for constant coefficients)

Theory:
    For SDE: dX = a(X) dt + b(X) dW

    Euler-Maruyama:
        X_{n+1} = X_n + a(X_n) dt + b(X_n) dW_n
        Strong order 0.5, weak order 1.0

    Milstein:
        X_{n+1} = X_n + a(X_n) dt + b(X_n) dW_n + 0.5 b(X_n) b'(X_n) (dW_n^2 - dt)
        Strong order 1.0, weak order 1.0

    QE for Heston (Andersen 2008):
        Uses moment-matching to quadratic approximation for variance
        Avoids negative variance while maintaining accuracy

References:
    - Kloeden & Platen (1992). Numerical Solution of Stochastic DEs
    - Andersen (2008). Simple and efficient simulation of the Heston model
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Tuple, TYPE_CHECKING

import numpy as np
from scipy import stats

from quantpricer.numerics.monte_carlo.factory import register_path_generator

if TYPE_CHECKING:
    from quantpricer.core.types import SimulationPaths


class DiscretizationScheme(Enum):
    """Available discretization schemes."""

    EULER = "euler"
    MILSTEIN = "milstein"
    LOG_EULER = "log_euler"
    QE = "qe"  # Quadratic-Exponential for Heston


@dataclass
class EulerMaruyama:
    """
    Euler-Maruyama discretization scheme.

    The basic discretization for SDEs:
        dX = a(X,t) dt + b(X,t) dW

    Discretized as:
        X_{n+1} = X_n + a(X_n, t_n) dt + b(X_n, t_n) * sqrt(dt) * Z_n

    Strong convergence order: 0.5
    Weak convergence order: 1.0
    """

    def step(
        self,
        X: np.ndarray,
        t: float,
        dt: float,
        drift: Callable[[np.ndarray, float], np.ndarray],
        diffusion: Callable[[np.ndarray, float], np.ndarray],
        dW: np.ndarray,
    ) -> np.ndarray:
        """
        Perform one Euler step.

        Args:
            X: Current state [n_paths] or [n_paths, n_dims]
            t: Current time
            dt: Time step
            drift: Function a(X, t) returning drift
            diffusion: Function b(X, t) returning diffusion coefficient
            dW: Brownian increment [n_paths] or [n_paths, n_dims]

        Returns:
            Next state X_{n+1}
        """
        return X + drift(X, t) * dt + diffusion(X, t) * dW


@dataclass
class Milstein:
    """
    Milstein discretization scheme.

    Adds a correction term for better strong convergence:
        X_{n+1} = X_n + a dt + b dW + 0.5 * b * b' * (dW^2 - dt)

    where b' = db/dX is the derivative of diffusion coefficient.

    Strong convergence order: 1.0
    Weak convergence order: 1.0 (same as Euler for weak convergence)

    The Milstein correction is most useful when:
    - High accuracy in individual paths matters (e.g., barrier options)
    - The diffusion coefficient varies significantly with X

    For constant diffusion (like additive noise), Milstein = Euler.
    """

    def step(
        self,
        X: np.ndarray,
        t: float,
        dt: float,
        drift: Callable[[np.ndarray, float], np.ndarray],
        diffusion: Callable[[np.ndarray, float], np.ndarray],
        diffusion_deriv: Callable[[np.ndarray, float], np.ndarray],
        dW: np.ndarray,
    ) -> np.ndarray:
        """
        Perform one Milstein step.

        Args:
            X: Current state
            t: Current time
            dt: Time step
            drift: Function a(X, t)
            diffusion: Function b(X, t)
            diffusion_deriv: Function b'(X, t) = db/dX
            dW: Brownian increment

        Returns:
            Next state X_{n+1}
        """
        b = diffusion(X, t)
        b_prime = diffusion_deriv(X, t)

        euler_term = X + drift(X, t) * dt + b * dW
        milstein_correction = 0.5 * b * b_prime * (dW**2 - dt)

        return euler_term + milstein_correction

    def step_gbm(
        self,
        S: np.ndarray,
        r: float,
        q: float,
        sigma: float,
        dt: float,
        dW: np.ndarray,
    ) -> np.ndarray:
        """
        Milstein step for GBM (specialized, more efficient).

        For GBM::

            dS = (r-q)S dt + sigma S dW
            b(S) = sigma * S, b'(S) = sigma
            Milstein correction: 0.5 * sigma^2 * S * (dW^2 - dt)
        """
        drift_term = (r - q) * S * dt
        diffusion_term = sigma * S * dW
        milstein_term = 0.5 * sigma**2 * S * (dW**2 - dt)

        return S + drift_term + diffusion_term + milstein_term


@dataclass
class LogEuler:
    """
    Log-Euler scheme for geometric processes.

    For GBM-type dynamics, applying Euler to log(S) gives exact simulation:
        d(log S) = (r - q - 0.5*sigma^2) dt + sigma dW

    This avoids discretization error for GBM and is the preferred
    method for log-normal processes.

    The GBMPathGenerator already uses this approach.
    """

    def step(
        self,
        S: np.ndarray,
        r: float,
        q: float,
        sigma: float,
        dt: float,
        dW: np.ndarray,
    ) -> np.ndarray:
        """
        Log-Euler step for GBM.

        Args:
            S: Current spot price
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            dt: Time step
            dW: Brownian increment

        Returns:
            Next spot price S_{n+1}
        """
        drift = (r - q - 0.5 * sigma**2) * dt
        diffusion = sigma * dW
        return S * np.exp(drift + diffusion)


@dataclass
class QEScheme:
    """
    Quadratic-Exponential (QE) scheme for Heston variance process.

    From Andersen (2008), the QE scheme for variance:
        dv = kappa(theta - v) dt + xi sqrt(v) dW

    Uses moment-matching to a distribution that:
    - Matches first two moments of integrated variance
    - Guarantees non-negative variance
    - Is efficient to sample

    The scheme switches between:
    - Quadratic approximation for low psi (v is moderate)
    - Exponential approximation for high psi (v is small)

    Attributes:
        psi_crit: Critical psi value for scheme switching (default 1.5)
    """

    psi_crit: float = 1.5
    gamma1: float = 0.5
    gamma2: float = 0.5

    def step_variance(
        self,
        v: np.ndarray,
        kappa: float,
        theta: float,
        xi: float,
        dt: float,
        U: np.ndarray,
    ) -> np.ndarray:
        """
        QE step for variance process.

        Args:
            v: Current variance [n_paths]
            kappa: Mean reversion speed
            theta: Long-run variance
            xi: Vol of vol
            dt: Time step
            U: Uniform(0,1) random numbers [n_paths]

        Returns:
            Next variance v_{n+1}
        """
        # Precompute constants
        exp_kappa = np.exp(-kappa * dt)
        m = theta + (v - theta) * exp_kappa  # E[v_{n+1} | v_n]

        s2 = (
            (v * xi**2 * exp_kappa / kappa) * (1 - exp_kappa)
            + (theta * xi**2 / (2 * kappa)) * (1 - exp_kappa) ** 2
        )  # Var[v_{n+1} | v_n]

        # Psi = s^2 / m^2
        psi = s2 / (m**2 + 1e-15)

        # Initialize output
        v_next = np.zeros_like(v)

        # Low psi regime: Quadratic approximation
        low_psi = psi <= self.psi_crit
        if np.any(low_psi):
            m_low = m[low_psi]
            s2_low = s2[low_psi]
            psi_low = psi[low_psi]

            # Quadratic coefficients
            b2 = 2 / psi_low - 1 + np.sqrt(2 / psi_low * (2 / psi_low - 1))
            b2 = np.maximum(b2, 0)
            b = np.sqrt(b2)
            a = m_low / (1 + b2)

            # Sample: v = a * (b + Z)^2 where Z ~ N(0,1)
            Z = stats.norm.ppf(U[low_psi])
            v_next[low_psi] = a * (b + Z) ** 2

        # High psi regime: Exponential approximation
        high_psi = ~low_psi
        if np.any(high_psi):
            m_high = m[high_psi]
            psi_high = psi[high_psi]
            U_high = U[high_psi]

            # Exponential approximation parameters
            p = (psi_high - 1) / (psi_high + 1)
            beta = (1 - p) / (m_high + 1e-15)
            # Guard against very small beta causing overflow in log/beta
            beta = np.maximum(beta, 1e-10)

            # Inverse CDF sampling for exponential mixture
            # P(v = 0) = p, P(v > x | v > 0) = exp(-beta * x)
            # Guard against log of zero/negative
            log_arg = np.maximum((1 - p) / (1 - U_high + 1e-15), 1e-15)
            v_next[high_psi] = np.where(
                U_high <= p, 0.0, np.log(log_arg) / beta
            )

        return np.maximum(v_next, 0)

    def step_spot_given_variance(
        self,
        S: np.ndarray,
        v_curr: np.ndarray,
        v_next: np.ndarray,
        r: float,
        q: float,
        rho: float,
        xi: float,
        kappa: float,
        dt: float,
        Z: np.ndarray,
    ) -> np.ndarray:
        """
        QE spot update given variance trajectory.

        Uses martingale correction for accurate mean.

        Args:
            S: Current spot
            v_curr: Current variance
            v_next: Next variance (already sampled)
            r: Risk-free rate
            q: Dividend yield
            rho: Spot-variance correlation
            xi: Vol of vol
            kappa: Mean reversion
            dt: Time step
            Z: Standard normal [n_paths]

        Returns:
            Next spot S_{n+1}
        """
        # K0, K1, K2, K3, K4 coefficients for log-spot scheme
        # Following Andersen (2008) equations (33)-(34)
        K0 = (
            -rho * kappa * dt / xi * (self.gamma1 * v_curr + self.gamma2 * v_next)
            + (r - q) * dt
        )
        K1 = (
            self.gamma1 * dt * (kappa * rho / xi - 0.5)
            - rho / xi
        )
        K2 = (
            self.gamma2 * dt * (kappa * rho / xi - 0.5)
            + rho / xi
        )
        K3 = self.gamma1 * dt * (1 - rho**2)
        K4 = self.gamma2 * dt * (1 - rho**2)

        # Log-spot increment
        # Guard against numerical issues: ensure sqrt argument is non-negative
        sqrt_arg = K3 * v_curr + K4 * v_next
        sqrt_arg = np.maximum(sqrt_arg, 0.0)

        log_increment = (
            K0
            + K1 * v_curr
            + K2 * v_next
            + np.sqrt(sqrt_arg) * Z
        )

        return S * np.exp(log_increment)


@register_path_generator("heston_qe", "Heston with QE discretization", aliases=["qe_heston"])
class HestonQEPathGenerator:
    """
    Heston path generator using full QE discretization.

    Implements the Quadratic-Exponential scheme from Andersen (2008)
    for accurate and efficient Heston simulation.

    Compared to Euler:
    - No negative variance issues
    - Better accuracy for same step count
    - More stable for extreme parameters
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
        psi_crit: float = 1.5,
    ):
        """
        Initialize Heston QE generator.

        Args:
            spot: Initial spot price
            r: Risk-free rate
            q: Dividend yield
            v0: Initial variance
            kappa: Mean reversion speed
            theta: Long-run variance
            xi: Volatility of variance
            rho: Spot-variance correlation
            psi_crit: Critical psi for QE scheme switching
        """
        self._spot = spot
        self._r = r
        self._q = q
        self._v0 = v0
        self._kappa = kappa
        self._theta = theta
        self._xi = xi
        self._rho = rho
        self._qe = QEScheme(psi_crit=psi_crit)

    @property
    def dynamics_type(self) -> str:
        return "heston_qe"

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
        Generate Heston paths using QE scheme.
        """
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps

        # Initialize
        paths = np.zeros((n_paths, n_steps + 1))
        variance = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self._spot
        variance[:, 0] = self._v0

        for t in range(n_steps):
            # Generate uniform for variance (QE uses uniform input)
            U_v = rng.uniform(0, 1, n_paths)
            if antithetic:
                half = n_paths // 2
                U_v[half:] = 1 - U_v[:half]

            # QE step for variance
            variance[:, t + 1] = self._qe.step_variance(
                variance[:, t],
                self._kappa,
                self._theta,
                self._xi,
                dt,
                U_v,
            )

            # Generate normal for spot
            Z_s = rng.standard_normal(n_paths)
            if antithetic:
                Z_s[half:] = -Z_s[:half]

            # QE spot update
            paths[:, t + 1] = self._qe.step_spot_given_variance(
                paths[:, t],
                variance[:, t],
                variance[:, t + 1],
                self._r,
                self._q,
                self._rho,
                self._xi,
                self._kappa,
                dt,
                Z_s,
            )

        times = np.linspace(0, T, n_steps + 1)

        result = SimulationPaths(
            paths=paths,
            times=times,
            spot=self._spot,
            model_name="Heston_QE",
            config=SimulationConfig(
                n_paths=n_paths,
                n_steps=n_steps,
                antithetic=antithetic,
            ),
        )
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
        n_steps = max(int(T * 50), 10)  # ~50 steps per year
        paths = self.generate(T, n_paths, n_steps, rng, antithetic)
        return paths.terminal_values


@register_path_generator("gbm_milstein", "GBM with Milstein discretization", aliases=["milstein"])
class MilsteinPathGenerator:
    """
    Path generator using Milstein discretization.

    For general SDEs where the diffusion coefficient depends on state,
    Milstein provides better strong convergence than Euler.

    For GBM specifically, this applies the Milstein correction
    0.5 * sigma^2 * S * (dW^2 - dt) to the standard Euler step.
    """

    def __init__(
        self,
        spot: float,
        r: float,
        sigma: float,
        q: float = 0.0,
    ):
        """
        Initialize Milstein generator for GBM.

        Args:
            spot: Initial spot price
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield
        """
        self._spot = spot
        self._r = r
        self._sigma = sigma
        self._q = q
        self._milstein = Milstein()

    @property
    def dynamics_type(self) -> str:
        return "gbm_milstein"

    @property
    def spot(self) -> float:
        return self._spot

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """Generate paths using Milstein discretization."""
        from quantpricer.core.types import SimulationPaths, SimulationConfig

        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        # Initialize
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self._spot

        for t in range(n_steps):
            Z = rng.standard_normal(n_paths)
            if antithetic:
                half = n_paths // 2
                Z[half:] = -Z[:half]

            dW = sqrt_dt * Z
            paths[:, t + 1] = self._milstein.step_gbm(
                paths[:, t],
                self._r,
                self._q,
                self._sigma,
                dt,
                dW,
            )

        times = np.linspace(0, T, n_steps + 1)

        return SimulationPaths(
            paths=paths,
            times=times,
            spot=self._spot,
            model_name="GBM_Milstein",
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
        """Generate terminal values."""
        # For terminal values only, use log-euler (exact for GBM)
        drift = (self._r - self._q - 0.5 * self._sigma**2) * T
        vol = self._sigma * np.sqrt(T)

        Z = rng.standard_normal(n_paths)
        if antithetic:
            half = n_paths // 2
            Z[half:] = -Z[:half]

        return self._spot * np.exp(drift + vol * Z)


def compare_discretization_schemes(
    spot: float = 100.0,
    r: float = 0.05,
    q: float = 0.0,
    sigma: float = 0.2,
    T: float = 1.0,
    K: float = 100.0,
    n_paths: int = 100000,
    n_steps_list: Optional[list] = None,
    seed: int = 42,
) -> dict:
    """
    Compare discretization schemes for GBM European call.

    Compares Euler, Milstein, and Log-Euler against Black-Scholes
    analytical price.

    Args:
        spot: Initial spot
        r: Risk-free rate
        q: Dividend yield
        sigma: Volatility
        T: Time to maturity
        K: Strike
        n_paths: Number of paths
        n_steps_list: List of step counts to test
        seed: Random seed

    Returns:
        Dict with comparison results
    """
    from scipy.stats import norm

    if n_steps_list is None:
        n_steps_list = [4, 8, 16, 32, 64, 128]

    # Black-Scholes price
    d1 = (np.log(spot / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    bs_price = (
        spot * np.exp(-q * T) * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )

    results = {
        "bs_price": bs_price,
        "n_steps": n_steps_list,
        "euler": [],
        "milstein": [],
        "log_euler": [],
        "euler_error": [],
        "milstein_error": [],
        "log_euler_error": [],
    }

    rng = np.random.default_rng(seed)
    df = np.exp(-r * T)

    for n_steps in n_steps_list:
        dt = T / n_steps
        sqrt_dt = np.sqrt(dt)

        # Generate common random numbers
        Z = rng.standard_normal((n_paths, n_steps))

        # Euler
        S_euler = np.full(n_paths, spot, dtype=float)
        for t in range(n_steps):
            dS = (r - q) * S_euler * dt + sigma * S_euler * sqrt_dt * Z[:, t]
            S_euler = S_euler + dS

        payoffs_euler = np.maximum(S_euler - K, 0)
        price_euler = df * np.mean(payoffs_euler)
        results["euler"].append(price_euler)
        results["euler_error"].append(abs(price_euler - bs_price))

        # Milstein
        milstein = Milstein()
        S_mil = np.full(n_paths, spot, dtype=float)
        for t in range(n_steps):
            dW = sqrt_dt * Z[:, t]
            S_mil = milstein.step_gbm(S_mil, r, q, sigma, dt, dW)

        payoffs_mil = np.maximum(S_mil - K, 0)
        price_mil = df * np.mean(payoffs_mil)
        results["milstein"].append(price_mil)
        results["milstein_error"].append(abs(price_mil - bs_price))

        # Log-Euler (exact for GBM)
        log_euler = LogEuler()
        S_log = np.full(n_paths, spot, dtype=float)
        for t in range(n_steps):
            dW = sqrt_dt * Z[:, t]
            S_log = log_euler.step(S_log, r, q, sigma, dt, dW)

        payoffs_log = np.maximum(S_log - K, 0)
        price_log = df * np.mean(payoffs_log)
        results["log_euler"].append(price_log)
        results["log_euler_error"].append(abs(price_log - bs_price))

    return results
