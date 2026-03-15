"""
Covariance matrix estimation methods.

Provides robust covariance estimation including:
- Ledoit-Wolf shrinkage estimator
- Oracle Approximating Shrinkage (OAS)
- Factor model covariance
- EWMA covariance

Use Cases:
- High-dimensional portfolio optimization
- Risk model estimation with limited data
- Regularization of sample covariance

Example:
    >>> from quantpricer.numerics.stats.covariance import ledoit_wolf_shrinkage
    >>> import numpy as np
    >>>
    >>> # Returns data: 100 observations, 50 assets
    >>> returns = np.random.randn(100, 50) * 0.01
    >>>
    >>> # Sample covariance is poorly conditioned
    >>> sample_cov = np.cov(returns.T)
    >>> np.linalg.cond(sample_cov)  # Very large
    >>>
    >>> # Shrinkage gives better-conditioned estimate
    >>> shrunk_cov = ledoit_wolf_shrinkage(returns)
    >>> np.linalg.cond(shrunk_cov)  # Much smaller
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class ShrinkageResult:
    """Result of shrinkage estimation.

    Attributes:
        covariance: Shrunk covariance matrix
        shrinkage_intensity: Optimal shrinkage parameter (0 = sample, 1 = target)
        target: The shrinkage target matrix
        sample: The original sample covariance
    """
    covariance: NDArray[np.float64]
    shrinkage_intensity: float
    target: NDArray[np.float64]
    sample: NDArray[np.float64]


def ledoit_wolf_shrinkage(
    X: NDArray[np.float64],
    assume_centered: bool = False,
    return_info: bool = False,
) -> NDArray[np.float64] | ShrinkageResult:
    """
    Ledoit-Wolf shrinkage estimator toward scaled identity.

    Computes the optimal linear shrinkage between sample covariance
    and a scaled identity matrix:

        Σ_shrunk = (1 - α) * S + α * μ * I

    where:
    - S is the sample covariance
    - μ is the average eigenvalue (trace(S)/p)
    - α is the optimal shrinkage intensity
    - I is the identity matrix

    The shrinkage intensity α minimizes the expected squared Frobenius
    norm between the estimator and the true covariance matrix.

    Args:
        X: Data matrix (n_samples, n_features)
        assume_centered: If True, data is assumed to have zero mean
        return_info: If True, return ShrinkageResult with metadata

    Returns:
        Shrunk covariance matrix, or ShrinkageResult if return_info=True

    References:
        - Ledoit, O. and Wolf, M. (2004) "A well-conditioned estimator for
          large-dimensional covariance matrices"

    Example:
        >>> returns = np.random.randn(252, 100) * 0.01  # 252 days, 100 assets
        >>> cov = ledoit_wolf_shrinkage(returns)
    """
    X = np.asarray(X)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n, p = X.shape

    if n < 2:
        raise ValueError(f"Need at least 2 samples, got {n}")
    if p < 1:
        raise ValueError(f"Need at least 1 feature, got {p}")

    # Center data
    if not assume_centered:
        X = X - X.mean(axis=0)

    # Sample covariance (unbiased)
    S = X.T @ X / (n - 1)

    # Shrinkage target: scaled identity
    mu = np.trace(S) / p
    target = mu * np.eye(p)

    # Compute optimal shrinkage intensity
    # Following Ledoit-Wolf (2004) analytical formula

    # Sum of squared elements of centered data
    X2 = X ** 2

    # Estimate of E[||X_i X_i^T - Σ||^2]
    # This uses the identity:
    # E[||X X^T - Σ||^2] = E[||X X^T||^2] - ||Σ||^2

    # Sample fourth moments
    sum_of_squared_cov = np.sum(S ** 2)

    # Estimate of π (sum of asymptotic variances)
    # π_ij = E[(x_i x_j - σ_ij)^2] for each element
    pi_matrix = (X2.T @ X2) / (n - 1) - S ** 2
    pi_sum = np.sum(pi_matrix)

    # Estimate of ρ (sum of asymptotic covariances with target)
    # For identity target, this simplifies
    rho_diag = np.sum(np.diag(pi_matrix))  # Diagonal contributes differently

    # Gamma: squared Frobenius norm of (S - target)
    delta = S - target
    gamma = np.sum(delta ** 2)

    # Kappa: adjustment term
    # For identity target: trace(S)^2 / p
    kappa = (np.trace(S) ** 2) / p

    # Optimal shrinkage intensity
    # α = (π - ρ) / (n * γ)
    # Simplified formula for identity target

    # Numerator: sum of squared estimation errors
    pi_hat = np.sum((X2.T @ X2) / n - S ** 2 * (n - 1) / n)

    # Denominator: n * ||S - μI||^2
    denominator = n * gamma

    if denominator > 0:
        alpha = max(0, min(1, pi_hat / denominator))
    else:
        alpha = 1.0  # If S == target, full shrinkage is fine

    # Compute shrunk covariance
    shrunk = (1 - alpha) * S + alpha * target

    if return_info:
        return ShrinkageResult(
            covariance=shrunk,
            shrinkage_intensity=alpha,
            target=target,
            sample=S,
        )

    return shrunk


def oracle_approximating_shrinkage(
    X: NDArray[np.float64],
    assume_centered: bool = False,
    return_info: bool = False,
) -> NDArray[np.float64] | ShrinkageResult:
    """
    Oracle Approximating Shrinkage (OAS) estimator.

    An improved version of Ledoit-Wolf that provides better shrinkage
    intensity estimation, especially for small samples.

    Uses an iterative refinement of the shrinkage intensity that
    better approximates the oracle (optimal) shrinkage.

    Args:
        X: Data matrix (n_samples, n_features)
        assume_centered: If True, data is assumed to have zero mean
        return_info: If True, return ShrinkageResult with metadata

    Returns:
        Shrunk covariance matrix, or ShrinkageResult if return_info=True

    References:
        - Chen, Y., et al. (2010) "Shrinkage Algorithms for MMSE Covariance
          Estimation"

    Example:
        >>> returns = np.random.randn(50, 100) * 0.01  # Small sample
        >>> cov = oracle_approximating_shrinkage(returns)
    """
    X = np.asarray(X)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n, p = X.shape

    if n < 2:
        raise ValueError(f"Need at least 2 samples, got {n}")
    if p < 1:
        raise ValueError(f"Need at least 1 feature, got {p}")

    # Center data
    if not assume_centered:
        X = X - X.mean(axis=0)

    # Sample covariance
    S = X.T @ X / n  # MLE estimator (not unbiased)

    # Shrinkage target
    mu = np.trace(S) / p
    target = mu * np.eye(p)

    # OAS-specific shrinkage intensity
    # Uses improved formula from Chen et al.

    # Squared Frobenius norm of S
    S_norm_sq = np.sum(S ** 2)

    # Trace of S squared
    trace_S = np.trace(S)
    trace_S_sq = trace_S ** 2

    # OAS shrinkage formula
    # α = (1 - 2/p) * trace(S^2) + trace(S)^2
    #     / ((n + 1 - 2/p) * (trace(S^2) - trace(S)^2/p))

    numerator = (1 - 2.0 / p) * S_norm_sq + trace_S_sq
    denominator = (n + 1 - 2.0 / p) * (S_norm_sq - trace_S_sq / p)

    if denominator > 0 and abs(denominator) > 1e-10:
        alpha = max(0, min(1, numerator / denominator))
    else:
        alpha = 1.0

    # Compute shrunk covariance
    shrunk = (1 - alpha) * S + alpha * target

    # Convert to unbiased estimator scale
    shrunk = shrunk * n / (n - 1)

    if return_info:
        return ShrinkageResult(
            covariance=shrunk,
            shrinkage_intensity=alpha,
            target=target * n / (n - 1),
            sample=S * n / (n - 1),
        )

    return shrunk


def shrinkage_to_constant_correlation(
    X: NDArray[np.float64],
    assume_centered: bool = False,
    return_info: bool = False,
) -> NDArray[np.float64] | ShrinkageResult:
    """
    Ledoit-Wolf shrinkage toward constant correlation model.

    Shrinks toward a target where all correlations are equal to the
    average correlation, while preserving individual variances.

    This is often more appropriate for financial returns than
    shrinkage toward identity.

    Args:
        X: Data matrix (n_samples, n_features)
        assume_centered: If True, data is assumed to have zero mean
        return_info: If True, return ShrinkageResult with metadata

    Returns:
        Shrunk covariance matrix

    References:
        - Ledoit, O. and Wolf, M. (2004) "Honey, I Shrunk the Sample
          Covariance Matrix"
    """
    X = np.asarray(X)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    n, p = X.shape

    if n < 2:
        raise ValueError(f"Need at least 2 samples, got {n}")
    if p < 1:
        raise ValueError(f"Need at least 1 feature, got {p}")

    # Center data
    if not assume_centered:
        X = X - X.mean(axis=0)

    # Sample covariance
    S = X.T @ X / (n - 1)

    # Sample correlation and standard deviations
    std = np.sqrt(np.diag(S))
    std[std < 1e-10] = 1e-10  # Avoid division by zero
    D_inv = np.diag(1.0 / std)
    corr = D_inv @ S @ D_inv

    # Average correlation (off-diagonal)
    mask = ~np.eye(p, dtype=bool)
    avg_corr = np.mean(corr[mask])

    # Target: constant correlation matrix with same variances
    target_corr = avg_corr * np.ones((p, p))
    np.fill_diagonal(target_corr, 1.0)
    D = np.diag(std)
    target = D @ target_corr @ D

    # Compute optimal shrinkage intensity
    # This requires more complex formulas; using simplified version

    # Simplified: use same logic as identity shrinkage
    delta = S - target
    gamma = np.sum(delta ** 2)

    X2 = X ** 2
    pi_matrix = (X2.T @ X2) / (n - 1) - S ** 2
    pi_hat = np.sum((X2.T @ X2) / n - S ** 2 * (n - 1) / n)

    denominator = n * gamma
    if denominator > 0:
        alpha = max(0, min(1, pi_hat / denominator))
    else:
        alpha = 0.0

    # Compute shrunk covariance
    shrunk = (1 - alpha) * S + alpha * target

    if return_info:
        return ShrinkageResult(
            covariance=shrunk,
            shrinkage_intensity=alpha,
            target=target,
            sample=S,
        )

    return shrunk


def factor_covariance(
    X: NDArray[np.float64],
    n_factors: int,
    method: str = "pca",
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Factor model covariance estimation.

    Decomposes covariance into:
        Σ = B @ F @ B.T + D

    where:
    - B: Factor loadings (p x k)
    - F: Factor covariance (k x k)
    - D: Specific (idiosyncratic) variance (diagonal)

    This provides a parsimonious representation that avoids overfitting
    and ensures positive definiteness.

    Args:
        X: Data matrix (n_samples, n_features)
        n_factors: Number of factors
        method: "pca" (default) or "factor_analysis"

    Returns:
        (covariance, loadings, specific_variance)

    Example:
        >>> cov, loadings, specific = factor_covariance(returns, n_factors=5)
    """
    X = np.asarray(X)
    n, p = X.shape

    if p < 2:
        raise ValueError(f"Need at least 2 features for factor model, got {p}")
    if n_factors < 1 or n_factors >= p:
        raise ValueError(f"n_factors must be in [1, {p-1}], got {n_factors}")

    # Center data
    X_centered = X - X.mean(axis=0)

    # Sample covariance
    S = X_centered.T @ X_centered / (n - 1)

    if method == "pca":
        # PCA-based factor model
        eigenvalues, eigenvectors = np.linalg.eigh(S)

        # Take top k eigenvalues (sorted ascending, so from end)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Factor loadings: scaled eigenvectors
        # Guard against small negative eigenvalues from numerical precision
        safe_eigenvalues = np.maximum(eigenvalues[:n_factors], 0.0)
        loadings = eigenvectors[:, :n_factors] * np.sqrt(safe_eigenvalues)

        # Factor covariance is identity for PCA
        factor_cov = np.eye(n_factors)

        # Specific variance: residual from factor model
        factor_contribution = loadings @ loadings.T
        specific_variance = np.maximum(np.diag(S - factor_contribution), 1e-10)

        # Reconstruct covariance
        covariance = loadings @ loadings.T + np.diag(specific_variance)

    elif method == "factor_analysis":
        # Iterative factor analysis (simplified EM-like approach)
        # Start with PCA solution
        eigenvalues, eigenvectors = np.linalg.eigh(S)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Guard against small negative eigenvalues from numerical precision
        safe_eigenvalues = np.maximum(eigenvalues[:n_factors], 0.0)
        loadings = eigenvectors[:, :n_factors] * np.sqrt(safe_eigenvalues)
        specific_variance = np.maximum(np.diag(S) - np.sum(loadings ** 2, axis=1), 1e-10)

        # Iterate to refine
        for _ in range(10):
            # E-step: factor scores (conceptually)
            # M-step: update loadings

            # Reduced covariance with specific variance removed
            D_inv = np.diag(1.0 / specific_variance)
            S_reduced = D_inv @ S @ D_inv

            eigenvalues, eigenvectors = np.linalg.eigh(S_reduced)
            idx = np.argsort(eigenvalues)[::-1]

            loadings = eigenvectors[:, :n_factors] * np.sqrt(
                np.maximum(eigenvalues[idx[:n_factors]] - 1, 0)
            )
            loadings = np.diag(np.sqrt(specific_variance)) @ loadings

            specific_variance = np.maximum(
                np.diag(S) - np.sum(loadings ** 2, axis=1),
                1e-10
            )

        factor_cov = np.eye(n_factors)
        covariance = loadings @ loadings.T + np.diag(specific_variance)

    else:
        raise ValueError(f"Unknown method: {method}")

    return covariance, loadings, specific_variance


def ewma_covariance(
    X: NDArray[np.float64],
    halflife: Optional[float] = None,
    span: Optional[float] = None,
    min_periods: int = 1,
) -> NDArray[np.float64]:
    """
    Exponentially weighted moving average covariance.

    Gives more weight to recent observations, useful for capturing
    time-varying volatility and correlations.

    Specify either halflife or span:
    - halflife: Half-life of weights (in number of observations)
    - span: Span of weights (effective window size)

    The decay factor λ is computed as:
    - From halflife: λ = exp(log(0.5) / halflife)
    - From span: λ = 1 - 2 / (span + 1)

    Args:
        X: Data matrix (n_samples, n_features), oldest first
        halflife: Half-life in number of observations
        span: Span (alternative to halflife)
        min_periods: Minimum observations before computing

    Returns:
        EWMA covariance matrix (based on most recent data)

    Example:
        >>> # 20-day half-life EWMA
        >>> cov = ewma_covariance(returns, halflife=20)
    """
    X = np.asarray(X)
    n, p = X.shape

    if n < 2:
        raise ValueError(f"Need at least 2 samples, got {n}")
    if p < 1:
        raise ValueError(f"Need at least 1 feature, got {p}")

    if halflife is not None and span is not None:
        raise ValueError("Specify either halflife or span, not both")

    if halflife is not None:
        decay = np.exp(np.log(0.5) / halflife)
    elif span is not None:
        decay = 1 - 2 / (span + 1)
    else:
        # Default: RiskMetrics convention (λ = 0.94)
        decay = 0.94

    # Compute EWMA covariance
    # Use recursive formula: Σ_t = λ * Σ_{t-1} + (1-λ) * r_t * r_t^T

    # Center data (use expanding mean for EWMA consistency)
    X_centered = X - X.mean(axis=0)

    # Initialize
    cov = np.zeros((p, p))

    for t in range(n):
        if t == 0:
            cov = np.outer(X_centered[t], X_centered[t])
        else:
            cov = decay * cov + (1 - decay) * np.outer(X_centered[t], X_centered[t])

    return cov
