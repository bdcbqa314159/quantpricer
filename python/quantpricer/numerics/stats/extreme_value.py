"""
Extreme Value Theory (EVT) methods.

Provides tools for tail risk analysis including:
- Peaks Over Threshold (POT) method with GPD fitting
- Block Maxima method with GEV fitting
- VaR and CVaR (Expected Shortfall) estimation
- Return level calculation

EVT provides theoretically grounded methods for modeling rare events
and extreme losses in financial applications.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import warnings

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import EVTResult


@dataclass
class PeaksOverThreshold:
    """
    Peaks Over Threshold (POT) method for tail risk.

    Fits a Generalized Pareto Distribution (GPD) to exceedances over
    a threshold, providing consistent tail risk estimates.

    The GPD arises as the limiting distribution of excesses over a
    high threshold, making it theoretically appropriate for tail modeling.

    Threshold selection:
    - Too low: GPD approximation may be poor
    - Too high: Few exceedances, high variance
    - Rule of thumb: 90th-95th percentile for daily returns

    Example:
        >>> pot = PeaksOverThreshold(threshold_quantile=0.95)
        >>> result = pot.fit(-returns, confidence=0.99)  # Losses
        >>> print(f"99% VaR: {result.var:.4f}")
        >>> print(f"99% CVaR: {result.cvar:.4f}")
        >>> print(f"GPD shape: {result.shape:.4f}")
    """

    threshold: Optional[float] = None
    threshold_quantile: float = 0.95

    def fit(
        self,
        data: np.ndarray,
        confidence: float = 0.99,
    ) -> EVTResult:
        """
        Fit GPD to tail exceedances and compute risk measures.

        Args:
            data: Sample data (typically losses, i.e., negative returns)
            confidence: Confidence level for VaR/CVaR (e.g., 0.99)

        Returns:
            EVTResult with VaR, CVaR, and GPD parameters

        Note:
            For left tail risk (losses), pass -returns as data.
            The result gives VaR/CVaR as positive loss values.
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]
        n_total = len(data)

        # Determine threshold
        if self.threshold is None:
            threshold = float(np.percentile(data, 100 * self.threshold_quantile))
        else:
            threshold = self.threshold

        # Extract exceedances (values above threshold)
        exceedances = data[data > threshold] - threshold
        n_exceed = len(exceedances)

        if n_exceed < 10:
            raise ValueError(
                f"Too few exceedances ({n_exceed}) for reliable GPD fit. "
                f"Lower the threshold or use more data."
            )

        # Fit GPD to exceedances (location fixed at 0)
        shape, loc, scale = scipy.stats.genpareto.fit(exceedances, floc=0)

        # Exceedance probability
        exceed_prob = n_exceed / n_total

        # VaR calculation using GPD
        # P(X > VaR) = exceed_prob * (1 - F_GPD((VaR - threshold) / scale))
        # Solving for VaR at confidence level (1 - p)
        p = 1 - confidence

        if abs(shape) > 1e-8:
            # General case
            # Guard against overflow: for shape < 0, the power term can overflow
            ratio = exceed_prob / p
            if shape < 0 and ratio > 1e10:
                # Extreme case: ratio is very large with negative shape
                # Use log-form to avoid overflow
                log_power = shape * np.log(ratio)
                if log_power > 700:  # exp(700) ≈ 1e304, near overflow
                    var = float("inf")
                else:
                    var = threshold + (scale / shape) * (np.exp(log_power) - 1)
            else:
                var = threshold + (scale / shape) * (ratio ** shape - 1)
        else:
            # Exponential case (shape ~ 0)
            var = threshold + scale * np.log(exceed_prob / p)

        # CVaR (Expected Shortfall)
        # E[X | X > VaR] for GPD
        if shape < 1:  # Mean exists only for shape < 1
            cvar = (var + scale - shape * threshold) / (1 - shape)
        else:
            cvar = float("inf")  # Mean doesn't exist for shape >= 1
            warnings.warn(
                f"GPD shape parameter ({shape:.4f}) >= 1 implies infinite expected "
                f"shortfall. CVaR is set to infinity. Consider using a lower "
                f"threshold or alternative risk measures.",
                RuntimeWarning,
            )

        return EVTResult(
            var=float(var),
            cvar=float(cvar),
            threshold=float(threshold),
            n_exceedances=n_exceed,
            exceedance_rate=float(exceed_prob),
            shape=float(shape),
            scale=float(scale),
            confidence=confidence,
            info={
                "n_total": n_total,
                "method": "POT",
            },
        )

    def return_level(
        self,
        data: np.ndarray,
        period: float,
        n_obs_per_period: int = 252,
    ) -> Tuple[float, EVTResult]:
        """
        Compute return level for given return period.

        The return level is the value expected to be exceeded once
        every `period` periods on average.

        Args:
            data: Sample data
            period: Return period (e.g., 10 for "10-year event")
            n_obs_per_period: Observations per period (252 for daily data)

        Returns:
            Tuple of (return_level, EVTResult with full fit details)

        Example:
            >>> pot = PeaksOverThreshold(threshold_quantile=0.95)
            >>> level, result = pot.return_level(-returns, period=10)
            >>> print(f"10-year loss: {level:.4f}")
        """
        # First fit the model
        result = self.fit(data, confidence=0.99)

        # Return period in terms of observations
        m = period * n_obs_per_period

        # Probability of exceedance per observation
        p = 1 / m

        # Return level calculation
        shape, scale = result.shape, result.scale
        threshold = result.threshold
        exceed_prob = result.exceedance_rate

        if abs(shape) > 1e-8:
            return_level = threshold + (scale / shape) * (
                (exceed_prob * m) ** shape - 1
            )
        else:
            return_level = threshold + scale * np.log(exceed_prob * m)

        # Update result with return level info
        result.return_level = float(return_level)
        result.return_period = period

        return float(return_level), result

    def threshold_stability_plot(
        self,
        data: np.ndarray,
        n_thresholds: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data for threshold stability plot.

        A stable threshold shows roughly constant shape and scale
        parameters as the threshold increases.

        Args:
            data: Sample data
            n_thresholds: Number of threshold values to test

        Returns:
            Tuple of (thresholds, shapes, scales) arrays

        Example:
            >>> thresholds, shapes, scales = pot.threshold_stability_plot(data)
            >>> import matplotlib.pyplot as plt
            >>> plt.plot(thresholds, shapes)
            >>> plt.xlabel('Threshold')
            >>> plt.ylabel('Shape parameter')
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        # Test thresholds from 80th to 99th percentile
        percentiles = np.linspace(80, 99, n_thresholds)
        thresholds = np.percentile(data, percentiles)

        shapes = np.zeros(n_thresholds)
        scales = np.zeros(n_thresholds)

        for i, thresh in enumerate(thresholds):
            exceedances = data[data > thresh] - thresh

            if len(exceedances) < 10:
                shapes[i] = np.nan
                scales[i] = np.nan
                continue

            try:
                shape, _, scale = scipy.stats.genpareto.fit(exceedances, floc=0)
                shapes[i] = shape
                # Modified scale: sigma - xi * threshold
                scales[i] = scale - shape * thresh
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                shapes[i] = np.nan
                scales[i] = np.nan

        return thresholds, shapes, scales


@dataclass
class BlockMaxima:
    """
    Block Maxima method for extreme value analysis.

    Fits a Generalized Extreme Value (GEV) distribution to block
    maxima (e.g., annual maxima).

    The GEV distribution is the limiting distribution of properly
    normalized maxima of i.i.d. random variables.

    Example:
        >>> bm = BlockMaxima(block_size=252)  # Annual blocks
        >>> result = bm.fit(-returns)  # Annual max losses
        >>> print(f"GEV shape: {result.shape:.4f}")
    """

    block_size: int = 252  # Default: annual blocks for daily data

    def fit(
        self,
        data: np.ndarray,
        confidence: float = 0.99,
    ) -> EVTResult:
        """
        Fit GEV to block maxima.

        Args:
            data: Sample data
            confidence: Confidence level for risk measures

        Returns:
            EVTResult with GEV parameters and risk measures
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]
        n_total = len(data)

        # Compute block maxima
        n_blocks = n_total // self.block_size
        if n_blocks < 5:
            raise ValueError(
                f"Too few blocks ({n_blocks}) for reliable GEV fit. "
                f"Need at least 5 blocks."
            )

        block_maxima = np.zeros(n_blocks)
        for i in range(n_blocks):
            start = i * self.block_size
            end = start + self.block_size
            block_maxima[i] = np.max(data[start:end])

        # Fit GEV
        shape, loc, scale = scipy.stats.genextreme.fit(block_maxima)

        # Risk measures at given confidence
        # VaR: quantile of annual maximum
        p = 1 - confidence
        var = float(scipy.stats.genextreme.ppf(1 - p, shape, loc, scale))

        # CVaR: expected value above VaR (approximate)
        # For GEV, E[X | X > q] is complex; use simulation
        n_sim = 100000
        rng = np.random.default_rng(42)
        samples = scipy.stats.genextreme.rvs(
            shape, loc, scale, size=n_sim, random_state=rng
        )
        cvar = float(np.mean(samples[samples > var]))

        return EVTResult(
            var=var,
            cvar=cvar,
            threshold=float(loc),  # GEV location as "threshold"
            n_exceedances=n_blocks,
            exceedance_rate=1.0,  # All blocks contribute
            shape=float(shape),
            scale=float(scale),
            loc=float(loc),
            confidence=confidence,
            info={
                "n_total": n_total,
                "n_blocks": n_blocks,
                "block_size": self.block_size,
                "method": "Block Maxima",
            },
        )

    def return_level(
        self,
        data: np.ndarray,
        period: float,
    ) -> Tuple[float, EVTResult]:
        """
        Compute return level for given return period.

        For block maxima, the return level is directly:
            x_p = μ - (σ/ξ) * (1 - (-log(1-1/m))^(-ξ))

        Args:
            data: Sample data
            period: Return period in blocks (e.g., 10 for "10-block event")

        Returns:
            Tuple of (return_level, EVTResult)
        """
        # Validate period: must be > 1 to avoid division by zero and log of non-positive
        if period <= 1:
            raise ValueError(f"Return period must be > 1, got {period}")

        result = self.fit(data)

        shape, loc, scale = result.shape, result.loc, result.scale
        m = period

        # GEV return level formula
        y_p = -np.log(1 - 1 / m)

        if abs(shape) > 1e-8:
            return_level = loc - (scale / shape) * (1 - y_p ** (-shape))
        else:
            return_level = loc - scale * np.log(y_p)

        result.return_level = float(return_level)
        result.return_period = period

        return float(return_level), result


def pot_var(
    data: np.ndarray,
    confidence: float = 0.99,
    threshold_quantile: float = 0.95,
) -> float:
    """
    Convenience function for POT-based VaR.

    Args:
        data: Loss data (positive = loss)
        confidence: Confidence level
        threshold_quantile: Quantile for threshold selection

    Returns:
        Value at Risk at given confidence level

    Example:
        >>> var_99 = pot_var(-returns, confidence=0.99)
        >>> print(f"99% VaR: {var_99:.4f}")
    """
    pot = PeaksOverThreshold(threshold_quantile=threshold_quantile)
    result = pot.fit(data, confidence=confidence)
    return result.var


def pot_cvar(
    data: np.ndarray,
    confidence: float = 0.99,
    threshold_quantile: float = 0.95,
) -> float:
    """
    Convenience function for POT-based CVaR (Expected Shortfall).

    Args:
        data: Loss data (positive = loss)
        confidence: Confidence level
        threshold_quantile: Quantile for threshold selection

    Returns:
        Conditional Value at Risk (Expected Shortfall)

    Example:
        >>> cvar_99 = pot_cvar(-returns, confidence=0.99)
        >>> print(f"99% CVaR: {cvar_99:.4f}")
    """
    pot = PeaksOverThreshold(threshold_quantile=threshold_quantile)
    result = pot.fit(data, confidence=confidence)
    return result.cvar


def historical_var(
    data: np.ndarray,
    confidence: float = 0.99,
) -> float:
    """
    Historical (empirical) VaR.

    Simple non-parametric VaR as the quantile of the data.

    Args:
        data: Loss data (positive = loss)
        confidence: Confidence level

    Returns:
        Historical VaR

    Example:
        >>> var_99 = historical_var(-returns, confidence=0.99)
    """
    data = np.asarray(data).flatten()
    data = data[~np.isnan(data)]
    return float(np.percentile(data, 100 * confidence))


def historical_cvar(
    data: np.ndarray,
    confidence: float = 0.99,
) -> float:
    """
    Historical (empirical) CVaR (Expected Shortfall).

    Simple non-parametric CVaR as the mean of values exceeding VaR.

    Args:
        data: Loss data (positive = loss)
        confidence: Confidence level

    Returns:
        Historical CVaR

    Example:
        >>> cvar_99 = historical_cvar(-returns, confidence=0.99)
    """
    data = np.asarray(data).flatten()
    data = data[~np.isnan(data)]

    if len(data) == 0:
        return float("nan")

    var = np.percentile(data, 100 * confidence)
    exceedances = data[data >= var]

    if len(exceedances) == 0:
        # No exceedances - return VaR as fallback
        return float(var)

    return float(np.mean(exceedances))
