"""
Correlation estimation methods.

Provides correlation and covariance estimation including:
- Pearson (linear) correlation
- Spearman (rank) correlation
- Kendall (concordance) correlation
- Correlation matrices

All methods implement the CorrelationEstimator protocol.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import CorrelationResult
from quantpricer.numerics.stats.factory import register_correlation


@register_correlation("pearson", "Pearson linear correlation")
@dataclass
class PearsonCorrelation:
    """
    Pearson product-moment correlation coefficient.

    Measures the linear relationship between two variables.

    r = cov(X, Y) / (σ_X * σ_Y)

    Properties:
    - Range: [-1, 1]
    - r = 1: Perfect positive linear relationship
    - r = -1: Perfect negative linear relationship
    - r = 0: No linear relationship (not necessarily independent)

    Assumptions:
    - Variables are continuous
    - Relationship is linear
    - Bivariate normality (for inference)

    Example:
        >>> corr = PearsonCorrelation()
        >>> result = corr.correlation(x, y)
        >>> print(f"r = {result.coefficient:.4f}, p = {result.p_value:.4f}")
    """

    @property
    def name(self) -> str:
        return "pearson"

    def correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        confidence_level: float = 0.95,
        **kwargs,
    ) -> CorrelationResult:
        """
        Compute Pearson correlation between two variables.

        Args:
            x: First variable
            y: Second variable
            confidence_level: Confidence level for CI

        Returns:
            CorrelationResult with coefficient, p-value, and CI
        """
        x = np.asarray(x).flatten()
        y = np.asarray(y).flatten()

        # Remove pairs with NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]

        n = len(x)
        if n < 3:
            raise ValueError(f"Need at least 3 observations, got {n}")

        r, p_value = scipy.stats.pearsonr(x, y)

        # Fisher z-transformation for CI
        # Handle near-perfect correlation edge case (|r| close to 1 causes arctanh instability)
        # Use larger threshold (1e-6) to avoid numerical instability
        if abs(r) >= 1.0 - 1e-6:
            # Near-perfect correlation: CI collapses to the point
            ci_lower = float(r)
            ci_upper = float(r)
        elif n == 3:
            # With exactly 3 observations, Fisher z SE is undefined (division by sqrt(0))
            # Use a wide CI based on the coefficient itself
            ci_lower = float(max(-1.0, r - 0.5))
            ci_upper = float(min(1.0, r + 0.5))
        else:
            z = np.arctanh(r)
            se = 1 / np.sqrt(n - 3)
            alpha = 1 - confidence_level
            z_crit = scipy.stats.norm.ppf(1 - alpha / 2)
            ci_lower = float(np.tanh(z - z_crit * se))
            ci_upper = float(np.tanh(z + z_crit * se))

        return CorrelationResult(
            coefficient=float(r),
            p_value=float(p_value),
            method="pearson",
            n=n,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_level=confidence_level,
        )

    def correlation_matrix(
        self,
        data: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        Compute Pearson correlation matrix.

        Args:
            data: Data matrix, shape (n_obs, n_vars)

        Returns:
            Correlation matrix, shape (n_vars, n_vars)
        """
        data = np.asarray(data)
        if data.ndim == 1:
            return np.array([[1.0]])
        return np.corrcoef(data.T)


@register_correlation("spearman", "Spearman rank correlation")
@dataclass
class SpearmanCorrelation:
    """
    Spearman rank correlation coefficient.

    Non-parametric measure of monotonic relationship between variables.
    Computed as Pearson correlation of the ranks.

    ρ = 1 - (6 Σ d²) / (n(n²-1))

    where d is the difference between ranks.

    Properties:
    - Range: [-1, 1]
    - Robust to outliers
    - Detects any monotonic relationship (not just linear)
    - Does not require normality

    Example:
        >>> corr = SpearmanCorrelation()
        >>> result = corr.correlation(x, y)
    """

    @property
    def name(self) -> str:
        return "spearman"

    def correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        confidence_level: float = 0.95,
        **kwargs,
    ) -> CorrelationResult:
        """
        Compute Spearman rank correlation.

        Args:
            x: First variable
            y: Second variable
            confidence_level: Confidence level for CI

        Returns:
            CorrelationResult with coefficient and p-value
        """
        x = np.asarray(x).flatten()
        y = np.asarray(y).flatten()

        # Remove pairs with NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]

        n = len(x)
        if n < 3:
            raise ValueError(f"Need at least 3 observations, got {n}")

        rho, p_value = scipy.stats.spearmanr(x, y)

        # Approximate CI using Fisher transformation
        # (less accurate than Pearson but commonly used)
        # Handle near-perfect correlation and n=3 edge cases
        if abs(rho) >= 1.0 - 1e-6:
            # Near-perfect correlation: CI collapses to the point
            ci_lower = float(rho)
            ci_upper = float(rho)
        elif n == 3:
            # With exactly 3 observations, Fisher z SE is undefined (sqrt(0))
            # Use a wide CI based on the coefficient itself
            ci_lower = float(max(-1.0, rho - 0.5))
            ci_upper = float(min(1.0, rho + 0.5))
        else:
            z = np.arctanh(rho)
            se = 1.03 / np.sqrt(n - 3)  # Slightly larger SE for Spearman
            alpha = 1 - confidence_level
            z_crit = scipy.stats.norm.ppf(1 - alpha / 2)
            ci_lower = float(np.tanh(z - z_crit * se))
            ci_upper = float(np.tanh(z + z_crit * se))

        return CorrelationResult(
            coefficient=float(rho),
            p_value=float(p_value),
            method="spearman",
            n=n,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_level=confidence_level,
        )

    def correlation_matrix(
        self,
        data: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        Compute Spearman rank correlation matrix.

        Args:
            data: Data matrix, shape (n_obs, n_vars)

        Returns:
            Correlation matrix, shape (n_vars, n_vars)
        """
        data = np.asarray(data)
        if data.ndim == 1:
            return np.array([[1.0]])

        rho, _ = scipy.stats.spearmanr(data)

        # spearmanr returns scalar for 2 variables
        if np.isscalar(rho):
            return np.array([[1.0, rho], [rho, 1.0]])

        return rho


@register_correlation("kendall", "Kendall tau correlation")
@dataclass
class KendallCorrelation:
    """
    Kendall's tau correlation coefficient.

    Non-parametric measure based on concordant and discordant pairs.

    τ = (C - D) / (n(n-1)/2)

    where C = concordant pairs, D = discordant pairs.

    Properties:
    - Range: [-1, 1]
    - More robust than Spearman for small samples
    - Less sensitive to outliers
    - Easier to interpret as probability

    Interpretation:
        τ = P(concordant) - P(discordant)

    Example:
        >>> corr = KendallCorrelation()
        >>> result = corr.correlation(x, y)
    """

    @property
    def name(self) -> str:
        return "kendall"

    def correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        confidence_level: float = 0.95,
        **kwargs,
    ) -> CorrelationResult:
        """
        Compute Kendall's tau correlation.

        Args:
            x: First variable
            y: Second variable
            confidence_level: Confidence level for CI

        Returns:
            CorrelationResult with tau coefficient and p-value
        """
        x = np.asarray(x).flatten()
        y = np.asarray(y).flatten()

        # Remove pairs with NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]

        n = len(x)
        if n < 2:
            raise ValueError(f"Need at least 2 observations, got {n}")

        tau, p_value = scipy.stats.kendalltau(x, y)

        # Approximate CI for Kendall's tau
        # Standard error: sqrt(2(2n+5) / 9n(n-1))
        # Guard against n=1 (already caught above) and handle small n
        if n < 3:
            # With n<3, use wide CI since SE formula is unstable
            ci_lower = float(max(-1, tau - 0.5))
            ci_upper = float(min(1, tau + 0.5))
        else:
            se = np.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))
            alpha = 1 - confidence_level
            z_crit = scipy.stats.norm.ppf(1 - alpha / 2)
            ci_lower = float(max(-1, tau - z_crit * se))
            ci_upper = float(min(1, tau + z_crit * se))

        return CorrelationResult(
            coefficient=float(tau),
            p_value=float(p_value),
            method="kendall",
            n=n,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            confidence_level=confidence_level,
        )

    def correlation_matrix(
        self,
        data: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        Compute Kendall tau correlation matrix.

        Args:
            data: Data matrix, shape (n_obs, n_vars)

        Returns:
            Correlation matrix, shape (n_vars, n_vars)
        """
        data = np.asarray(data)
        if data.ndim == 1:
            return np.array([[1.0]])

        n_vars = data.shape[1]
        corr_matrix = np.eye(n_vars)

        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                tau, _ = scipy.stats.kendalltau(data[:, i], data[:, j])
                corr_matrix[i, j] = tau
                corr_matrix[j, i] = tau

        return corr_matrix


# =============================================================================
# Covariance Estimation
# =============================================================================


def covariance_matrix(
    data: np.ndarray,
    method: str = "sample",
    **kwargs,
) -> np.ndarray:
    """
    Compute covariance matrix.

    Args:
        data: Data matrix, shape (n_obs, n_vars)
        method: Estimation method ('sample', 'unbiased')

    Returns:
        Covariance matrix, shape (n_vars, n_vars)

    Example:
        >>> cov = covariance_matrix(returns)
    """
    data = np.asarray(data)

    if method == "sample":
        return np.cov(data.T, ddof=1)
    elif method == "mle":
        return np.cov(data.T, ddof=0)
    else:
        raise ValueError(f"Unknown method: {method}")


def partial_correlation(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    method: str = "pearson",
) -> CorrelationResult:
    """
    Compute partial correlation between x and y, controlling for z.

    The partial correlation measures the relationship between x and y
    after removing the linear effects of z from both.

    r_xy.z = (r_xy - r_xz * r_yz) / sqrt((1 - r_xz²)(1 - r_yz²))

    Args:
        x: First variable
        y: Second variable
        z: Control variable(s) - 1D or 2D array
        method: Correlation method ('pearson', 'spearman')

    Returns:
        CorrelationResult with partial correlation

    Example:
        >>> # Correlation between returns and volume, controlling for market
        >>> result = partial_correlation(returns, volume, market_returns)
    """
    x = np.asarray(x).flatten()
    y = np.asarray(y).flatten()
    z = np.asarray(z)

    if z.ndim == 1:
        z = z.reshape(-1, 1)

    # Remove NaN
    mask = ~(np.isnan(x) | np.isnan(y) | np.any(np.isnan(z), axis=1))
    x, y, z = x[mask], y[mask], z[mask]

    n = len(x)
    if n < 4:
        raise ValueError(f"Need at least 4 observations, got {n}")

    # Regress out z from both x and y
    # x_residual = x - z @ beta_x
    # y_residual = y - z @ beta_y

    # Add constant for regression
    z_with_const = np.column_stack([np.ones(n), z])

    # OLS for x on z
    beta_x = np.linalg.lstsq(z_with_const, x, rcond=None)[0]
    x_resid = x - z_with_const @ beta_x

    # OLS for y on z
    beta_y = np.linalg.lstsq(z_with_const, y, rcond=None)[0]
    y_resid = y - z_with_const @ beta_y

    # Correlation of residuals
    from quantpricer.numerics.stats.factory import get_correlation

    corr_estimator = get_correlation(method)
    result = corr_estimator.correlation(x_resid, y_resid)

    # Adjust degrees of freedom for p-value
    # This is approximate; exact method is more complex
    k = z.shape[1]  # Number of control variables
    df = n - k - 2

    # Return with adjusted method name
    return CorrelationResult(
        coefficient=result.coefficient,
        p_value=result.p_value,  # Approximate
        method=f"partial_{method}",
        n=n,
        ci_lower=result.ci_lower,
        ci_upper=result.ci_upper,
        confidence_level=result.confidence_level,
    )


def correlation(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "pearson",
    confidence_level: float = 0.95,
) -> CorrelationResult:
    """
    Convenience function for correlation estimation.

    Args:
        x: First variable
        y: Second variable
        method: Correlation method ('pearson', 'spearman', 'kendall')
        confidence_level: Confidence level for CI

    Returns:
        CorrelationResult with coefficient, p-value, and CI

    Example:
        >>> from quantpricer.numerics.stats import correlation
        >>> result = correlation(x, y, method="spearman")
        >>> print(f"ρ = {result.coefficient:.4f}")
    """
    from quantpricer.numerics.stats.factory import get_correlation

    corr_estimator = get_correlation(method)
    return corr_estimator.correlation(x, y, confidence_level=confidence_level)
