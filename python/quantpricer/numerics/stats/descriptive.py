"""
Descriptive statistics calculator.

Provides comprehensive descriptive statistics computation including:
- Central tendency (mean, median, mode)
- Dispersion (std, variance, range, IQR, MAD)
- Shape (skewness, kurtosis)
- Percentiles and quantiles
- Weighted statistics
"""

from dataclasses import dataclass
from typing import Optional, Dict, List

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import DescriptiveStats


@dataclass
class DescriptiveStatsCalculator:
    """
    Comprehensive descriptive statistics calculator.

    Computes a wide range of descriptive statistics for univariate data,
    handling NaN values appropriately.

    Example:
        >>> calc = DescriptiveStatsCalculator()
        >>> data = np.random.randn(1000)
        >>> stats = calc.compute(data)
        >>> print(f"Mean: {stats.mean:.4f}, Std: {stats.std:.4f}")
        >>> print(f"Skewness: {stats.skewness:.4f}, Kurtosis: {stats.kurtosis:.4f}")

        >>> # Custom percentiles
        >>> percs = calc.percentiles(data, [1, 5, 10, 90, 95, 99])
        >>> print(f"1st percentile: {percs[1]:.4f}")
    """

    nan_policy: str = "omit"  # 'omit', 'raise', or 'propagate'

    def _clean_data(self, data: np.ndarray) -> np.ndarray:
        """
        Clean input data according to nan_policy.

        Args:
            data: Input array

        Returns:
            Cleaned 1D array

        Raises:
            ValueError: If nan_policy='raise' and NaN found
        """
        data = np.asarray(data).flatten()

        if self.nan_policy == "omit":
            data = data[~np.isnan(data)]
        elif self.nan_policy == "raise":
            if np.any(np.isnan(data)):
                raise ValueError("Data contains NaN values")
        # 'propagate' leaves NaNs in place

        return data

    def compute(self, data: np.ndarray) -> DescriptiveStats:
        """
        Compute comprehensive descriptive statistics.

        Args:
            data: Sample data (1D array or will be flattened)

        Returns:
            DescriptiveStats with all computed statistics

        Example:
            >>> stats = calc.compute(returns)
            >>> print(f"n={stats.n}, mean={stats.mean:.4f}")
        """
        data = self._clean_data(data)
        n = len(data)

        if n == 0:
            return DescriptiveStats(
                n=0,
                mean=float("nan"),
                std=float("nan"),
                variance=float("nan"),
                skewness=float("nan"),
                kurtosis=float("nan"),
                min=float("nan"),
                max=float("nan"),
                median=float("nan"),
                q1=float("nan"),
                q3=float("nan"),
                iqr=float("nan"),
                mad=float("nan"),
                sem=float("nan"),
            )

        # Central tendency
        mean = float(np.mean(data))
        median = float(np.median(data))

        # Dispersion
        variance = float(np.var(data, ddof=1)) if n > 1 else float("nan")
        std = float(np.std(data, ddof=1)) if n > 1 else float("nan")
        sem = std / np.sqrt(n) if n > 1 else float("nan")

        # Shape
        skewness = float(scipy.stats.skew(data)) if n > 2 else float("nan")
        kurtosis = float(scipy.stats.kurtosis(data)) if n > 3 else float("nan")

        # Range and percentiles
        data_min = float(np.min(data))
        data_max = float(np.max(data))
        q1, q3 = np.percentile(data, [25, 75])
        iqr = float(q3 - q1)

        # Robust measures
        mad = float(np.median(np.abs(data - median)))

        return DescriptiveStats(
            n=n,
            mean=mean,
            std=std,
            variance=variance,
            skewness=skewness,
            kurtosis=kurtosis,
            min=data_min,
            max=data_max,
            median=median,
            q1=float(q1),
            q3=float(q3),
            iqr=iqr,
            mad=mad,
            sem=sem,
        )

    def percentiles(
        self,
        data: np.ndarray,
        q: List[float],
    ) -> Dict[float, float]:
        """
        Compute arbitrary percentiles.

        Args:
            data: Sample data
            q: List of percentiles to compute (0-100 scale)

        Returns:
            Dict mapping percentile to value

        Example:
            >>> percs = calc.percentiles(data, [1, 5, 95, 99])
            >>> print(f"5th percentile: {percs[5]:.4f}")
        """
        data = self._clean_data(data)
        values = np.percentile(data, q)
        return {float(qi): float(vi) for qi, vi in zip(q, values)}

    def quantiles(
        self,
        data: np.ndarray,
        q: List[float],
    ) -> Dict[float, float]:
        """
        Compute arbitrary quantiles.

        Args:
            data: Sample data
            q: List of quantiles to compute (0-1 scale)

        Returns:
            Dict mapping quantile to value

        Example:
            >>> quants = calc.quantiles(data, [0.01, 0.05, 0.95, 0.99])
        """
        data = self._clean_data(data)
        values = np.quantile(data, q)
        return {float(qi): float(vi) for qi, vi in zip(q, values)}

    def moments(
        self,
        data: np.ndarray,
        order: int = 4,
        central: bool = True,
        standardized: bool = False,
    ) -> Dict[int, float]:
        """
        Compute moments up to given order.

        Args:
            data: Sample data
            order: Maximum moment order (default 4)
            central: If True, compute central moments (default True)
            standardized: If True, standardize by std^k (default False)

        Returns:
            Dict mapping moment order to value

        Example:
            >>> moms = calc.moments(data, order=4, standardized=True)
            >>> print(f"3rd standardized moment (skewness): {moms[3]:.4f}")
        """
        data = self._clean_data(data)
        result = {}

        mean = np.mean(data)
        std = np.std(data, ddof=0)  # population std to match population central moments

        for k in range(1, order + 1):
            if central:
                moment = float(np.mean((data - mean) ** k))
            else:
                moment = float(np.mean(data**k))

            if standardized and k > 1:
                if std > 0:
                    moment = moment / (std**k)
                else:
                    # std=0 means constant data, standardized moments undefined
                    moment = float("nan")

            result[k] = moment

        return result

    def weighted_stats(
        self,
        data: np.ndarray,
        weights: np.ndarray,
    ) -> DescriptiveStats:
        """
        Compute weighted descriptive statistics.

        Args:
            data: Sample data
            weights: Weights for each observation (must be positive)

        Returns:
            DescriptiveStats computed with weights

        Example:
            >>> weights = np.exp(-np.arange(len(data)) / 100)  # Exponential decay
            >>> stats = calc.weighted_stats(data, weights)
        """
        data = np.asarray(data).flatten()
        weights = np.asarray(weights).flatten()

        if len(data) != len(weights):
            raise ValueError(
                f"Data and weights must have same length, "
                f"got {len(data)} and {len(weights)}"
            )

        # Remove NaN and non-positive weights
        mask = ~np.isnan(data) & ~np.isnan(weights) & (weights > 0)
        data = data[mask]
        weights = weights[mask]

        n = len(data)
        if n == 0:
            return self.compute(np.array([]))  # Return empty stats

        # Normalize weights
        weights = weights / np.sum(weights)

        # Weighted mean
        mean = float(np.sum(weights * data))

        # Weighted variance (reliability weights)
        variance = float(np.sum(weights * (data - mean) ** 2))
        # Bessel correction for weighted variance
        sum_w_sq = np.sum(weights**2)
        if 1 - sum_w_sq > 0:
            variance = variance / (1 - sum_w_sq)
        std = float(np.sqrt(variance)) if variance > 0 else 0.0

        # Weighted higher moments
        if std > 0:
            skewness = float(np.sum(weights * ((data - mean) / std) ** 3))
            kurtosis = float(np.sum(weights * ((data - mean) / std) ** 4) - 3)
        else:
            skewness = float("nan")
            kurtosis = float("nan")

        # For percentiles, use unweighted (no standard weighted percentile)
        data_min = float(np.min(data))
        data_max = float(np.max(data))
        median = float(np.median(data))
        q1, q3 = np.percentile(data, [25, 75])
        iqr = float(q3 - q1)
        mad = float(np.median(np.abs(data - median)))
        sem = std / np.sqrt(n) if n > 1 else float("nan")

        return DescriptiveStats(
            n=n,
            mean=mean,
            std=std,
            variance=variance,
            skewness=skewness,
            kurtosis=kurtosis,
            min=data_min,
            max=data_max,
            median=median,
            q1=float(q1),
            q3=float(q3),
            iqr=iqr,
            mad=mad,
            sem=sem,
        )

    def rolling_stats(
        self,
        data: np.ndarray,
        window: int,
        min_periods: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Compute rolling descriptive statistics.

        Args:
            data: Time series data
            window: Window size
            min_periods: Minimum observations required (default: window)

        Returns:
            Dict with arrays for each statistic

        Example:
            >>> rolling = calc.rolling_stats(returns, window=20)
            >>> plt.plot(rolling['mean'])
        """
        data = np.asarray(data)
        n = len(data)
        min_periods = min_periods or window

        # Initialize output arrays
        result = {
            "mean": np.full(n, np.nan),
            "std": np.full(n, np.nan),
            "min": np.full(n, np.nan),
            "max": np.full(n, np.nan),
            "median": np.full(n, np.nan),
        }

        for i in range(min_periods - 1, n):
            start = max(0, i - window + 1)
            window_data = data[start : i + 1]
            valid_data = window_data[~np.isnan(window_data)]

            if len(valid_data) >= min_periods:
                result["mean"][i] = np.mean(valid_data)
                result["std"][i] = np.std(valid_data, ddof=1) if len(valid_data) > 1 else 0
                result["min"][i] = np.min(valid_data)
                result["max"][i] = np.max(valid_data)
                result["median"][i] = np.median(valid_data)

        return result


def describe(data: np.ndarray, nan_policy: str = "omit") -> DescriptiveStats:
    """
    Convenience function for computing descriptive statistics.

    Args:
        data: Sample data
        nan_policy: How to handle NaN ('omit', 'raise', 'propagate')

    Returns:
        DescriptiveStats with comprehensive statistics

    Example:
        >>> from quantpricer.numerics.stats import describe
        >>> stats = describe(returns)
        >>> print(f"Mean: {stats.mean:.4f}, Skew: {stats.skewness:.4f}")
    """
    calc = DescriptiveStatsCalculator(nan_policy=nan_policy)
    return calc.compute(data)
