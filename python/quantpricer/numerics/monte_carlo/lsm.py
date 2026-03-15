"""
Longstaff-Schwartz Monte Carlo (LSM) for American/Bermudan Options.

The LSM algorithm prices American-style options by:
1. Simulating paths of the underlying
2. Working backwards from maturity
3. At each exercise date, regressing continuation value on state variables
4. Comparing exercise value to continuation value

Key Features:
- Works for any number of exercise dates
- Handles multiple state variables (e.g., stochastic vol)
- Basis function customization
- Variance reduction techniques

References:
    - Longstaff & Schwartz (2001). "Valuing American Options by Simulation"
    - Glasserman (2003). "Monte Carlo Methods in Financial Engineering"
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Tuple, Union, TYPE_CHECKING

import numpy as np
from numpy.polynomial import polynomial as P

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver


class BasisFunctionType(Enum):
    """Type of basis functions for regression."""
    POLYNOMIAL = "polynomial"   # 1, x, x², x³, ...
    LAGUERRE = "laguerre"       # Laguerre polynomials
    HERMITE = "hermite"         # Hermite polynomials
    CHEBYSHEV = "chebyshev"     # Chebyshev polynomials


@dataclass
class LSMConfig:
    """
    Configuration for LSM algorithm.
    """
    n_paths: int = 100_000
    n_steps: int = 100
    basis_type: BasisFunctionType = BasisFunctionType.POLYNOMIAL
    n_basis: int = 4
    seed: Optional[int] = None
    antithetic: bool = True
    use_itm_only: bool = True


@dataclass
class LSMResult:
    """
    Result from LSM pricing.
    """
    price: float
    std_error: float = 0.0
    exercise_boundary: Optional[np.ndarray] = None
    exercise_prob: Optional[np.ndarray] = None
    optimal_exercise_times: Optional[np.ndarray] = None
    delta: float = 0.0
    gamma: float = 0.0
    n_paths: int = 0


class LSMPricer:
    """
    Longstaff-Schwartz Monte Carlo pricer.

    Prices American and Bermudan options using regression-based
    early exercise estimation.

    Example:
        >>> pricer = LSMPricer(config=LSMConfig(n_paths=50000))
        >>> result = pricer.price_american_put(
        ...     S0=100, K=100, T=1.0, r=0.05, sigma=0.2
        ... )
        >>> print(f"Price: {result.price:.4f} ± {result.std_error:.4f}")
    """

    def __init__(
        self,
        config: Optional[LSMConfig] = None,
        linalg: Optional["LinearAlgebraSolver"] = None,
    ):
        """
        Initialize LSM pricer.

        Args:
            config: LSM configuration
            linalg: Optional linear algebra solver backend
        """
        from quantpricer.numerics.linalg import get_default_linalg_backend
        self._linalg = linalg or get_default_linalg_backend()
        self.config = config or LSMConfig()

    def price_american_put(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0,
    ) -> LSMResult:
        """
        Price an American put option.

        Args:
            S0: Initial spot price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield

        Returns:
            LSMResult
        """
        return self._price_option(S0, K, T, r, sigma, q, is_call=False)

    def price_american_call(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float = 0.0,
    ) -> LSMResult:
        """
        Price an American call option.

        Args:
            S0: Initial spot price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            q: Dividend yield

        Returns:
            LSMResult
        """
        return self._price_option(S0, K, T, r, sigma, q, is_call=True)

    def _price_option(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        q: float,
        is_call: bool,
    ) -> LSMResult:
        """
        Price American option using LSM.
        """
        n_paths = self.config.n_paths
        n_steps = self.config.n_steps
        dt = T / n_steps

        # Generate paths
        paths = self._simulate_gbm(S0, r, q, sigma, T, n_paths, n_steps)

        # Payoff function
        if is_call:
            payoff = lambda S: np.maximum(S - K, 0)
        else:
            payoff = lambda S: np.maximum(K - S, 0)

        # Initialize with payoff at maturity
        cashflows = payoff(paths[:, -1])
        exercise_time = np.full(n_paths, n_steps)

        # Exercise boundary tracking
        exercise_boundary = np.zeros(n_steps)

        # Backward induction
        for t in range(n_steps - 1, 0, -1):
            S_t = paths[:, t]
            exercise_value = payoff(S_t)

            # Identify ITM paths
            if self.config.use_itm_only:
                if is_call:
                    itm = S_t > K
                else:
                    itm = S_t < K
            else:
                itm = exercise_value > 0

            if np.sum(itm) < self.config.n_basis:
                continue

            # Discounted future cashflows for ITM paths
            disc_cf = cashflows[itm] * np.exp(-r * (exercise_time[itm] - t) * dt)

            # Regression to estimate continuation value
            S_itm = S_t[itm]
            continuation = self._regression_fit(S_itm, disc_cf)

            # Exercise decision
            exercise = (exercise_value[itm] > continuation)

            # Update cashflows and exercise times
            itm_indices = np.where(itm)[0]
            exercise_indices = itm_indices[exercise]

            cashflows[exercise_indices] = exercise_value[exercise_indices]
            exercise_time[exercise_indices] = t

            # Estimate exercise boundary
            if np.any(exercise) and np.any(~exercise):
                boundary_candidates = S_itm[exercise]
                if is_call:
                    exercise_boundary[t] = np.min(boundary_candidates)
                else:
                    exercise_boundary[t] = np.max(boundary_candidates)

        # Final price: discounted average of cashflows
        discounted_cf = cashflows * np.exp(-r * exercise_time * dt)
        price = np.mean(discounted_cf)
        std_error = np.std(discounted_cf) / np.sqrt(n_paths)

        # Exercise probability at each time
        exercise_prob = np.zeros(n_steps + 1)
        for t in range(n_steps + 1):
            exercise_prob[t] = np.mean(exercise_time == t)

        return LSMResult(
            price=price,
            std_error=std_error,
            exercise_boundary=exercise_boundary,
            exercise_prob=exercise_prob,
            optimal_exercise_times=exercise_time,
            n_paths=n_paths,
        )

    def price_bermudan(
        self,
        S0: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        exercise_times: List[float],
        is_call: bool = False,
        q: float = 0.0,
    ) -> LSMResult:
        """
        Price a Bermudan option with specific exercise dates.

        Args:
            S0: Initial spot price
            K: Strike price
            T: Final maturity
            r: Risk-free rate
            sigma: Volatility
            exercise_times: List of exercise times (as fractions of T)
            is_call: True for call, False for put
            q: Dividend yield

        Returns:
            LSMResult
        """
        n_paths = self.config.n_paths
        n_steps = self.config.n_steps
        dt = T / n_steps

        # Map exercise times to step indices
        exercise_steps = [int(round(t * n_steps / T)) for t in exercise_times]
        exercise_steps = sorted(set(exercise_steps))

        # Generate paths
        paths = self._simulate_gbm(S0, r, q, sigma, T, n_paths, n_steps)

        # Payoff function
        if is_call:
            payoff = lambda S: np.maximum(S - K, 0)
        else:
            payoff = lambda S: np.maximum(K - S, 0)

        # Initialize at last exercise
        last_ex = exercise_steps[-1]
        cashflows = payoff(paths[:, last_ex])
        exercise_time = np.full(n_paths, last_ex)

        # Backward through exercise dates
        for i in range(len(exercise_steps) - 2, -1, -1):
            t = exercise_steps[i]
            S_t = paths[:, t]
            exercise_value = payoff(S_t)

            # ITM paths
            if is_call:
                itm = S_t > K
            else:
                itm = S_t < K

            if np.sum(itm) < self.config.n_basis:
                continue

            # Discounted future cashflows
            disc_cf = cashflows[itm] * np.exp(-r * (exercise_time[itm] - t) * dt)

            # Regression
            S_itm = S_t[itm]
            continuation = self._regression_fit(S_itm, disc_cf)

            # Exercise decision
            exercise = (exercise_value[itm] > continuation)

            # Update
            itm_indices = np.where(itm)[0]
            exercise_indices = itm_indices[exercise]

            cashflows[exercise_indices] = exercise_value[exercise_indices]
            exercise_time[exercise_indices] = t

        # Final price
        discounted_cf = cashflows * np.exp(-r * exercise_time * dt)
        price = np.mean(discounted_cf)
        std_error = np.std(discounted_cf) / np.sqrt(n_paths)

        # Compute exercise probability at each exercise step
        exercise_prob = np.zeros(len(exercise_steps))
        for i, step in enumerate(exercise_steps):
            exercise_prob[i] = np.mean(exercise_time == step)

        # Convert exercise step indices to times
        optimal_exercise_times = exercise_time * dt

        return LSMResult(
            price=price,
            std_error=std_error,
            exercise_prob=exercise_prob,
            optimal_exercise_times=optimal_exercise_times,
            n_paths=n_paths,
        )

    def _simulate_gbm(
        self,
        S0: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_paths: int,
        n_steps: int,
    ) -> np.ndarray:
        """
        Simulate GBM paths.

        Args:
            S0: Initial price
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            T: Time horizon
            n_paths: Number of paths
            n_steps: Number of steps

        Returns:
            Array of shape (n_paths, n_steps + 1)
        """
        rng = np.random.default_rng(self.config.seed)
        dt = T / n_steps

        # Generate random increments
        if self.config.antithetic:
            half_paths = n_paths // 2
            Z = rng.standard_normal((half_paths, n_steps))
            Z = np.vstack([Z, -Z])  # Antithetic
        else:
            Z = rng.standard_normal((n_paths, n_steps))

        # GBM: S(t+dt) = S(t) * exp((r-q-0.5σ²)dt + σ√dt Z)
        drift = (r - q - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt)

        log_returns = drift + diffusion * Z

        # Cumulative sum for log prices
        log_S = np.zeros((n_paths, n_steps + 1))
        log_S[:, 0] = np.log(S0)
        log_S[:, 1:] = np.log(S0) + np.cumsum(log_returns, axis=1)

        return np.exp(log_S)

    def _regression_fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
    ) -> np.ndarray:
        """
        Fit regression and return predicted values.

        Args:
            X: State variables (spot prices)
            Y: Target values (continuation values)

        Returns:
            Predicted continuation values
        """
        n_basis = self.config.n_basis

        # Build basis functions
        basis = self._build_basis(X, n_basis)

        # Least squares regression
        try:
            coeffs, _, _, _ = self._linalg.lstsq(basis, Y)
            predictions = basis @ coeffs
        except np.linalg.LinAlgError as e:
            # Regression failed - matrix is singular or ill-conditioned
            import warnings
            warnings.warn(
                f"LSM regression failed (LinAlgError: {e}). "
                "Falling back to mean. Results may be biased.",
                RuntimeWarning,
                stacklevel=2,
            )
            predictions = np.full_like(Y, np.mean(Y))
        except Exception as e:
            # Other unexpected errors
            import warnings
            warnings.warn(
                f"LSM regression failed unexpectedly ({type(e).__name__}: {e}). "
                "Falling back to mean. Results may be biased.",
                RuntimeWarning,
                stacklevel=2,
            )
            predictions = np.full_like(Y, np.mean(Y))

        return predictions

    def _build_basis(
        self,
        X: np.ndarray,
        n_basis: int,
    ) -> np.ndarray:
        """
        Build basis function matrix.

        Args:
            X: State variables
            n_basis: Number of basis functions

        Returns:
            Basis function matrix (n_samples, n_basis)
        """
        n = len(X)
        basis = np.zeros((n, n_basis))

        if self.config.basis_type == BasisFunctionType.POLYNOMIAL:
            # Simple polynomials: 1, x, x², x³, ...
            for i in range(n_basis):
                basis[:, i] = X ** i

        elif self.config.basis_type == BasisFunctionType.LAGUERRE:
            # Laguerre polynomials
            # L_0(x) = 1
            # L_1(x) = 1 - x
            # L_2(x) = 0.5(x² - 4x + 2)
            # L_n(x) = ((2n-1-x)L_{n-1} - (n-1)L_{n-2}) / n

            X_scaled = X / np.mean(X)  # Scale for numerical stability

            if n_basis >= 1:
                basis[:, 0] = np.exp(-X_scaled / 2)
            if n_basis >= 2:
                basis[:, 1] = np.exp(-X_scaled / 2) * (1 - X_scaled)
            if n_basis >= 3:
                basis[:, 2] = np.exp(-X_scaled / 2) * (1 - 2*X_scaled + X_scaled**2/2)
            if n_basis >= 4:
                basis[:, 3] = np.exp(-X_scaled / 2) * (1 - 3*X_scaled + 3*X_scaled**2/2 - X_scaled**3/6)

        elif self.config.basis_type == BasisFunctionType.HERMITE:
            # Hermite polynomials
            # Guard against zero std (constant data)
            std_X = np.std(X)
            if std_X < 1e-10:
                # Constant data: use simple polynomial basis instead
                X_scaled = np.zeros_like(X)
            else:
                X_scaled = (X - np.mean(X)) / std_X

            if n_basis >= 1:
                basis[:, 0] = np.ones(n)
            if n_basis >= 2:
                basis[:, 1] = X_scaled
            if n_basis >= 3:
                basis[:, 2] = X_scaled**2 - 1
            if n_basis >= 4:
                basis[:, 3] = X_scaled**3 - 3*X_scaled

        elif self.config.basis_type == BasisFunctionType.CHEBYSHEV:
            # Chebyshev polynomials
            # Guard against zero range (constant data)
            X_range = X.max() - X.min()
            if X_range < 1e-10:
                X_scaled = np.zeros_like(X)
            else:
                X_scaled = 2 * (X - X.min()) / X_range - 1

            if n_basis >= 1:
                basis[:, 0] = np.ones(n)
            if n_basis >= 2:
                basis[:, 1] = X_scaled
            if n_basis >= 3:
                basis[:, 2] = 2*X_scaled**2 - 1
            if n_basis >= 4:
                basis[:, 3] = 4*X_scaled**3 - 3*X_scaled

        return basis


def price_american_option_lsm(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    is_call: bool = False,
    q: float = 0.0,
    n_paths: int = 100_000,
    n_steps: int = 100,
    seed: Optional[int] = None,
) -> LSMResult:
    """
    Price an American option using LSM.

    Args:
        S0: Spot price
        K: Strike price
        T: Time to maturity
        r: Risk-free rate
        sigma: Volatility
        is_call: True for call, False for put
        q: Dividend yield
        n_paths: Number of MC paths
        n_steps: Number of time steps
        seed: Random seed

    Returns:
        LSMResult
    """
    config = LSMConfig(n_paths=n_paths, n_steps=n_steps, seed=seed)
    pricer = LSMPricer(config)

    if is_call:
        return pricer.price_american_call(S0, K, T, r, sigma, q)
    else:
        return pricer.price_american_put(S0, K, T, r, sigma, q)


def price_bermudan_option_lsm(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    exercise_times: List[float],
    is_call: bool = False,
    q: float = 0.0,
    n_paths: int = 100_000,
    seed: Optional[int] = None,
) -> LSMResult:
    """
    Price a Bermudan option using LSM.

    Args:
        S0: Spot price
        K: Strike price
        T: Final maturity
        r: Risk-free rate
        sigma: Volatility
        exercise_times: List of exercise times
        is_call: True for call
        q: Dividend yield
        n_paths: Number of MC paths
        seed: Random seed

    Returns:
        LSMResult
    """
    config = LSMConfig(n_paths=n_paths, seed=seed)
    pricer = LSMPricer(config)

    return pricer.price_bermudan(S0, K, T, r, sigma, exercise_times, is_call, q)
