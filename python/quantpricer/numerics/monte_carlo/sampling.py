"""
Advanced Monte Carlo sampling methods.

Provides variance reduction through improved sampling:
- Latin Hypercube Sampling (LHS)
- Randomized Quasi-Monte Carlo (RQMC)
- Importance Sampling

Use Cases:
- Multi-asset option pricing
- Risk factor simulation
- Rare event estimation (tail risk)

Example:
    >>> from quantpricer.numerics.monte_carlo.sampling import latin_hypercube, rqmc_sobol
    >>> import numpy as np
    >>>
    >>> # Latin Hypercube for better space-filling
    >>> samples = latin_hypercube(1000, 5, rng=np.random.default_rng(42))
    >>>
    >>> # Scrambled Sobol for quasi-random with error estimation
    >>> samples, error = rqmc_sobol(lambda x: np.sum(x**2, axis=1), 10000, 5)
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class ImportanceSamplingResult:
    """Result of importance sampling estimation.

    Attributes:
        estimate: Weighted mean estimate
        variance: Variance of the estimate
        ess: Effective sample size
        weights: Importance weights (optional)
    """
    estimate: float
    variance: float
    ess: float
    weights: Optional[NDArray[np.float64]] = None


def latin_hypercube(
    n_samples: int,
    dim: int,
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.float64]:
    """
    Generate Latin Hypercube samples in [0, 1]^d.

    Divides each dimension into n equal strata and places exactly
    one sample in each stratum, then randomly permutes.

    Advantages over pure random:
    - Better space-filling (each marginal is uniform)
    - Lower variance for additive functions
    - Simple to implement

    Args:
        n_samples: Number of samples
        dim: Dimension
        rng: Random number generator

    Returns:
        Array of shape (n_samples, dim) with samples in [0, 1]^d

    Example:
        >>> samples = latin_hypercube(100, 3)
        >>> # Each dimension has exactly one point in each of 100 strata
    """
    if rng is None:
        rng = np.random.default_rng()

    # Create stratified samples
    samples = np.zeros((n_samples, dim))

    for d in range(dim):
        # Generate random point within each stratum
        strata = np.arange(n_samples)
        rng.shuffle(strata)

        # Random position within each stratum
        u = rng.uniform(0, 1, n_samples)
        samples[:, d] = (strata + u) / n_samples

    return samples


def latin_hypercube_centered(
    n_samples: int,
    dim: int,
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.float64]:
    """
    Generate centered Latin Hypercube samples.

    Places samples at the center of each stratum rather than
    randomly within the stratum. Lower variance but less randomness.

    Args:
        n_samples: Number of samples
        dim: Dimension
        rng: Random number generator (for permutation only)

    Returns:
        Array of shape (n_samples, dim) with samples in [0, 1]^d
    """
    if rng is None:
        rng = np.random.default_rng()

    samples = np.zeros((n_samples, dim))

    for d in range(dim):
        strata = np.arange(n_samples)
        rng.shuffle(strata)
        # Center of each stratum
        samples[:, d] = (strata + 0.5) / n_samples

    return samples


def latin_hypercube_maximin(
    n_samples: int,
    dim: int,
    n_iterations: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.float64]:
    """
    Generate maximin-optimized Latin Hypercube samples.

    Optimizes the LHS design to maximize the minimum distance
    between any two points, improving space-filling properties.

    Args:
        n_samples: Number of samples
        dim: Dimension
        n_iterations: Number of optimization iterations
        rng: Random number generator

    Returns:
        Optimized LHS samples in [0, 1]^d
    """
    if rng is None:
        rng = np.random.default_rng()

    # Start with random LHS
    best_samples = latin_hypercube(n_samples, dim, rng)
    best_min_dist = _min_distance(best_samples)

    for _ in range(n_iterations):
        # Generate candidate
        candidate = latin_hypercube(n_samples, dim, rng)
        min_dist = _min_distance(candidate)

        if min_dist > best_min_dist:
            best_samples = candidate
            best_min_dist = min_dist

    return best_samples


def _min_distance(samples: NDArray[np.float64]) -> float:
    """Compute minimum pairwise distance."""
    from scipy.spatial.distance import pdist
    if len(samples) < 2:
        return np.inf
    return np.min(pdist(samples))


def scrambled_sobol(
    n_samples: int,
    dim: int,
    scramble: str = "owen",
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.float64]:
    """
    Generate scrambled Sobol sequence (Randomized Quasi-Monte Carlo).

    Combines the low-discrepancy properties of Sobol sequences
    with randomization for unbiased error estimation.

    Args:
        n_samples: Number of samples
        dim: Dimension
        scramble: Scrambling method ("owen", "shift", "none")
        rng: Random number generator

    Returns:
        Scrambled Sobol points in [0, 1]^d

    References:
        - Owen, A.B. (1998) "Scrambling Sobol and Niederreiter-Xing Points"
    """
    from scipy.stats import qmc

    if rng is None:
        rng = np.random.default_rng()

    sampler = qmc.Sobol(d=dim, scramble=(scramble != "none"), seed=rng)

    # Generate samples
    samples = sampler.random(n_samples)

    if scramble == "shift":
        # Random shift (digital shift)
        shift = rng.uniform(0, 1, dim)
        samples = (samples + shift) % 1.0

    return samples


def rqmc_sobol(
    f: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    n_samples: int,
    dim: int,
    n_replications: int = 16,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """
    Randomized Quasi-Monte Carlo estimation with error estimate.

    Runs multiple independent scrambled Sobol sequences and uses
    the variance across replications to estimate the error.

    Args:
        f: Function to integrate (vectorized, takes (n, d) returns (n,))
        n_samples: Samples per replication
        dim: Dimension
        n_replications: Number of independent replications
        rng: Random number generator

    Returns:
        (estimate, standard_error)

    Example:
        >>> def f(x):
        ...     return np.sum(x**2, axis=1)
        >>> est, se = rqmc_sobol(f, 10000, 5, n_replications=32)
        >>> print(f"Estimate: {est:.6f} +/- {1.96*se:.6f}")
    """
    if rng is None:
        rng = np.random.default_rng()

    estimates = []

    for _ in range(n_replications):
        # Generate scrambled Sobol points
        samples = scrambled_sobol(n_samples, dim, scramble="owen", rng=rng)

        # Evaluate and average
        values = f(samples)
        estimates.append(np.mean(values))

    estimates = np.array(estimates)

    estimate = np.mean(estimates)
    std_error = np.std(estimates, ddof=1) / np.sqrt(n_replications)

    return estimate, std_error


class ImportanceSampler:
    """
    Importance sampling for Monte Carlo integration.

    Estimates E_p[f(X)] using samples from proposal distribution q:
        E_p[f(X)] = E_q[f(X) * p(X) / q(X)]

    Useful for:
    - Rare event simulation (tail probabilities)
    - Variance reduction when proposal is well-chosen
    - Likelihood ratio methods

    Example:
        >>> # Estimate P(X > 3) where X ~ N(0, 1)
        >>> from scipy.stats import norm
        >>>
        >>> # Target: standard normal
        >>> target = norm(0, 1)
        >>>
        >>> # Proposal: shifted normal (better for tail)
        >>> proposal = norm(3, 1)
        >>>
        >>> sampler = ImportanceSampler(
        ...     target_log_pdf=lambda x: norm.logpdf(x, 0, 1),
        ...     proposal_log_pdf=lambda x: norm.logpdf(x, 3, 1),
        ...     proposal_sample=lambda n, rng: rng.normal(3, 1, n),
        ... )
        >>>
        >>> # Estimate P(X > 3)
        >>> f = lambda x: (x > 3).astype(float)
        >>> result = sampler.estimate(f, n_samples=10000)
    """

    def __init__(
        self,
        target_log_pdf: Callable[[NDArray], NDArray],
        proposal_log_pdf: Callable[[NDArray], NDArray],
        proposal_sample: Callable[[int, np.random.Generator], NDArray],
    ):
        """
        Initialize importance sampler.

        Args:
            target_log_pdf: Log density of target distribution
            proposal_log_pdf: Log density of proposal distribution
            proposal_sample: Function to sample from proposal (n, rng) -> samples
        """
        self.target_log_pdf = target_log_pdf
        self.proposal_log_pdf = proposal_log_pdf
        self.proposal_sample = proposal_sample

    def sample(
        self,
        n_samples: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Generate samples and compute importance weights.

        Args:
            n_samples: Number of samples
            rng: Random number generator

        Returns:
            (samples, weights) where weights are normalized
        """
        if rng is None:
            rng = np.random.default_rng()

        # Sample from proposal
        samples = self.proposal_sample(n_samples, rng)

        # Compute log weights
        log_target = self.target_log_pdf(samples)
        log_proposal = self.proposal_log_pdf(samples)
        log_weights = log_target - log_proposal

        # Normalize weights (self-normalized importance sampling)
        log_weights -= np.max(log_weights)  # Numerical stability
        weights = np.exp(log_weights)
        weights /= np.sum(weights)

        return samples, weights

    def estimate(
        self,
        f: Callable[[NDArray], NDArray],
        n_samples: int,
        rng: Optional[np.random.Generator] = None,
        return_diagnostics: bool = False,
    ) -> ImportanceSamplingResult:
        """
        Estimate E[f(X)] under target distribution.

        Args:
            f: Function to evaluate
            n_samples: Number of samples
            rng: Random number generator
            return_diagnostics: Include weights in result

        Returns:
            ImportanceSamplingResult with estimate and variance
        """
        samples, weights = self.sample(n_samples, rng)

        # Evaluate function
        f_values = f(samples)

        # Weighted mean (self-normalized estimator)
        estimate = np.sum(weights * f_values)

        # Variance estimate (accounting for weight variability)
        # Using the formula for self-normalized estimator
        weighted_sq = np.sum(weights * f_values ** 2)
        variance = (weighted_sq - estimate ** 2) / n_samples

        # Effective sample size
        ess = 1.0 / np.sum(weights ** 2)

        return ImportanceSamplingResult(
            estimate=estimate,
            variance=variance,
            ess=ess,
            weights=weights if return_diagnostics else None,
        )


def importance_sampling_optimal_shift(
    f: Callable[[NDArray], NDArray],
    target_mean: float,
    target_std: float,
    n_samples: int,
    shift_optimization_samples: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """
    Importance sampling with optimal exponential tilting for Gaussian.

    Finds the optimal shift for sampling from N(μ, σ²) when estimating
    E[f(X)] and f is large in the tails.

    Uses cross-entropy method to find optimal proposal parameters.

    Args:
        f: Function to integrate
        target_mean: Mean of target normal distribution
        target_std: Std of target normal distribution
        n_samples: Samples for final estimate
        shift_optimization_samples: Samples for finding optimal shift
        rng: Random number generator

    Returns:
        (estimate, standard_error)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Find optimal shift using preliminary samples
    # Start with target distribution
    proposal_mean = target_mean

    for _ in range(5):  # Cross-entropy iterations
        # Sample from current proposal
        samples = rng.normal(proposal_mean, target_std, shift_optimization_samples)

        # Compute f * likelihood ratio
        f_values = f(samples)
        log_ratio = -0.5 * ((samples - target_mean) ** 2 - (samples - proposal_mean) ** 2) / target_std ** 2
        weights = f_values * np.exp(log_ratio)

        # Update proposal mean (weighted mean)
        if np.sum(np.abs(weights)) > 1e-10:
            proposal_mean = np.sum(weights * samples) / np.sum(weights)

    # Final estimate with optimal proposal
    samples = rng.normal(proposal_mean, target_std, n_samples)
    f_values = f(samples)

    # Likelihood ratio
    log_ratio = -0.5 * ((samples - target_mean) ** 2 - (samples - proposal_mean) ** 2) / target_std ** 2
    weights = np.exp(log_ratio)

    estimate = np.mean(f_values * weights)
    variance = np.var(f_values * weights) / n_samples
    std_error = np.sqrt(variance)

    return estimate, std_error


def stratified_sampling(
    f: Callable[[NDArray], NDArray],
    n_samples: int,
    dim: int,
    n_strata_per_dim: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """
    Stratified sampling over [0, 1]^d.

    Divides the domain into strata and samples proportionally
    from each stratum, reducing variance.

    Args:
        f: Function to integrate (vectorized)
        n_samples: Total number of samples
        dim: Dimension
        n_strata_per_dim: Strata per dimension
        rng: Random number generator

    Returns:
        (estimate, standard_error)
    """
    if rng is None:
        rng = np.random.default_rng()

    total_strata = n_strata_per_dim ** dim
    samples_per_stratum = max(1, n_samples // total_strata)

    estimates = []

    # Generate stratum indices
    for stratum_idx in range(total_strata):
        # Convert linear index to multi-index
        multi_idx = []
        temp = stratum_idx
        for _ in range(dim):
            multi_idx.append(temp % n_strata_per_dim)
            temp //= n_strata_per_dim

        # Sample within this stratum
        samples = np.zeros((samples_per_stratum, dim))
        for d in range(dim):
            lower = multi_idx[d] / n_strata_per_dim
            upper = (multi_idx[d] + 1) / n_strata_per_dim
            samples[:, d] = rng.uniform(lower, upper, samples_per_stratum)

        # Evaluate and store mean
        values = f(samples)
        estimates.append(np.mean(values))

    estimates = np.array(estimates)

    estimate = np.mean(estimates)
    std_error = np.std(estimates, ddof=1) / np.sqrt(len(estimates))

    return estimate, std_error
