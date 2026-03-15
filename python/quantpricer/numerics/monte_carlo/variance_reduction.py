"""
Variance reduction technique implementations.

Provides concrete implementations of the VarianceReduction protocol:
- NoVarianceReduction: Passthrough
- ControlVariateVR: Control variate with delta/geometric asian/forward
- MomentMatchingVR: First and second moment matching
- StratifiedSamplingVR: Stratified sampling with proper stratification
- ImportanceSamplingVR: Importance sampling with optimal drift
- CrossEntropyIS: Cross-entropy adaptive importance sampling
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from quantpricer.numerics.monte_carlo.factory import register_variance_reduction

if TYPE_CHECKING:
    from quantpricer.core.types import SimulationPaths


@register_variance_reduction("none", "No variance reduction")
class NoVarianceReduction:
    """Passthrough - no variance reduction applied."""

    @property
    def name(self) -> str:
        return "none"

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """Return payoffs unchanged."""
        return payoffs, 1.0


@register_variance_reduction("control_variate", "Control variate technique", aliases=["cv"])
class ControlVariateVR:
    """
    Control variate variance reduction.

    Uses a correlated variable with known expectation to reduce variance.

    Supported control types:
    - "delta": Use discounted stock as control
    - "geometric_asian": Use geometric average (closed-form) as control
    - "forward": Use forward price as control

    Example:
        >>> vr = ControlVariateVR(control_type="delta", r=0.05)
        >>> adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    def __init__(
        self,
        control_type: str = "delta",
        r: float = 0.05,
        q: float = 0.0,
        K: Optional[float] = None,
        **kwargs,
    ):
        """
        Initialize control variate.

        Args:
            control_type: Type of control ("delta", "geometric_asian", "forward")
            r: Risk-free rate
            q: Dividend yield
            K: Strike (for geometric Asian control)
            **kwargs: Additional parameters
        """
        self.control_type = control_type
        self.r = r
        self.q = q
        self.K = K
        self.params = kwargs

    @property
    def name(self) -> str:
        return f"control_variate_{self.control_type}"

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """Apply control variate to payoffs."""
        if self.control_type == "delta":
            return self._apply_delta_control(payoffs, paths)
        elif self.control_type == "geometric_asian":
            return self._apply_geometric_asian_control(payoffs, paths)
        elif self.control_type == "forward":
            return self._apply_forward_control(payoffs, paths)
        else:
            # Unknown control type, return unchanged
            return payoffs, 1.0

    def _apply_delta_control(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
    ) -> Tuple[np.ndarray, float]:
        """
        Use discounted terminal stock as control.

        Control: C = exp(-rT) * S(T)
        E[C] = S(0) * exp(-qT)
        """
        S0 = float(paths.spot) if np.isscalar(paths.spot) else paths.spot[0]
        ST = paths.terminal_values
        if ST.ndim > 1:
            ST = ST[:, 0]

        T = paths.horizon

        # Control variate
        control = np.exp(-self.r * T) * ST
        expected_control = S0 * np.exp(-self.q * T)

        # Optimal beta via regression
        cov = np.cov(payoffs, control)[0, 1]
        var_control = np.var(control)
        # Use more reasonable threshold and warn if variance is suspiciously small
        min_var_threshold = 1e-10
        if var_control < min_var_threshold:
            import warnings
            warnings.warn(
                f"Control variate variance ({var_control:.2e}) is very small. "
                "Control variate may be ineffective.",
                RuntimeWarning,
            )
            beta = 0.0
        else:
            beta = cov / var_control

        # Adjusted payoffs
        adjusted = payoffs - beta * (control - expected_control)

        # VR factor
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        vr_factor = raw_var / adj_var if adj_var > min_var_threshold else 1.0

        return adjusted, vr_factor

    def _apply_geometric_asian_control(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
    ) -> Tuple[np.ndarray, float]:
        """
        Use geometric average option as control.

        Geometric Asian has closed-form solution under GBM.
        """
        if self.K is None:
            # Can't apply without strike
            return payoffs, 1.0

        # Geometric average of paths
        # Guard against non-positive path values
        safe_paths = np.maximum(paths.paths, 1e-15)
        log_paths = np.log(safe_paths)
        geo_avg = np.exp(np.mean(log_paths, axis=1))

        # Control: geometric Asian call payoff
        control = np.maximum(geo_avg - self.K, 0)

        # For expected control, we'd need the closed-form formula
        # This is an approximation - using sample mean
        # In production, use proper geometric Asian formula
        expected_control = np.mean(control)

        # Optimal beta
        cov = np.cov(payoffs, control)[0, 1]
        var_control = np.var(control)
        beta = cov / var_control if var_control > 1e-15 else 0.0

        adjusted = payoffs - beta * (control - expected_control)

        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        vr_factor = raw_var / adj_var if adj_var > 1e-15 else 1.0

        return adjusted, vr_factor

    def _apply_forward_control(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
    ) -> Tuple[np.ndarray, float]:
        """Use forward price as control."""
        S0 = float(paths.spot) if np.isscalar(paths.spot) else paths.spot[0]
        ST = paths.terminal_values
        if ST.ndim > 1:
            ST = ST[:, 0]

        T = paths.horizon

        # Forward price control
        control = ST
        expected_control = S0 * np.exp((self.r - self.q) * T)

        cov = np.cov(payoffs, control)[0, 1]
        var_control = np.var(control)
        beta = cov / var_control if var_control > 1e-15 else 0.0

        adjusted = payoffs - beta * (control - expected_control)

        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted)
        vr_factor = raw_var / adj_var if adj_var > 1e-15 else 1.0

        return adjusted, vr_factor


@register_variance_reduction("moment_matching", "Moment matching technique")
class MomentMatchingVR:
    """
    Moment matching variance reduction.

    Rescales terminal values to match theoretical first and second moments
    under the risk-neutral measure. For GBM:
    - E[S_T] = S_0 * exp((r-q)*T)
    - E[S_T^2] = S_0^2 * exp(2*(r-q)*T + sigma^2*T)

    This reduces bias from finite sample approximation of moments.

    Example:
        >>> vr = MomentMatchingVR(r=0.05, q=0.0, sigma=0.2)
        >>> adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    def __init__(
        self,
        r: float = 0.05,
        q: float = 0.0,
        sigma: Optional[float] = None,
        match_second_moment: bool = True,
        **kwargs,
    ):
        """
        Initialize moment matching.

        Args:
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility (for second moment matching)
            match_second_moment: Whether to match second moment too
        """
        self.r = r
        self.q = q
        self.sigma = sigma
        self.match_second_moment = match_second_moment

    @property
    def name(self) -> str:
        return "moment_matching"

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply moment matching to payoffs.

        Rescales terminal values to match theoretical moments, then
        recomputes payoffs. Works with auxiliary_data containing:
        - 'payoff_func': callable(terminal_values) -> payoffs
        - 'strike': strike price (for call/put detection)
        """
        S0 = float(paths.spot) if np.isscalar(paths.spot) else paths.spot[0]
        ST = paths.terminal_values
        if ST.ndim > 1:
            ST = ST[:, 0]

        T = paths.horizon

        # Theoretical first moment: E[S_T] = S_0 * exp((r-q)*T)
        expected_first = S0 * np.exp((self.r - self.q) * T)
        sample_mean = np.mean(ST)

        # Guard against division by near-zero or negative sample mean
        if abs(sample_mean) < 1e-15:
            return payoffs, 1.0

        # First moment adjustment: scale to match mean
        scale_first = expected_first / sample_mean
        ST_adjusted = ST * scale_first

        # Second moment matching if sigma is provided
        if self.match_second_moment and self.sigma is not None:
            # E[S_T^2] = S_0^2 * exp(2*(r-q)*T + sigma^2*T)
            expected_second = S0**2 * np.exp(2 * (self.r - self.q) * T + self.sigma**2 * T)
            sample_second = np.mean(ST_adjusted**2)

            if sample_second > 1e-15:
                # Adjust variance while preserving mean
                # ST_new = mean + c * (ST - mean) where c adjusts variance
                current_var = np.var(ST_adjusted)
                target_var = expected_second - expected_first**2

                if current_var > 1e-15 and target_var > 0:
                    c = np.sqrt(target_var / current_var)
                    ST_adjusted = expected_first + c * (ST_adjusted - expected_first)

        # If we have a payoff function, recompute payoffs
        payoff_func = auxiliary_data.get("payoff_func")
        if payoff_func is not None:
            adjusted_payoffs = payoff_func(ST_adjusted)
        else:
            # Approximate: scale payoffs proportionally
            # This works well for linear payoffs, less so for options
            # Handle zero ST values by computing safe ratio first
            safe_ST = np.where(np.abs(ST) > 1e-15, ST, 1.0)  # Replace near-zero with 1 for division
            ratio = ST_adjusted / safe_ST
            adjusted_payoffs = np.where(np.abs(ST) > 1e-15, payoffs * ratio, payoffs)

        # Compute VR factor
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted_payoffs)
        vr_factor = raw_var / adj_var if adj_var > 1e-15 else 1.0

        return adjusted_payoffs, vr_factor


@register_variance_reduction("stratified", "Stratified sampling")
class StratifiedSamplingVR:
    """
    Stratified sampling variance reduction.

    Divides terminal values into strata and reweights to ensure
    proper representation from each stratum.

    While ideally stratification happens during path generation,
    this implementation provides post-hoc stratification by:
    1. Binning paths by terminal value
    2. Computing per-stratum means
    3. Combining with equal weights

    This reduces variance from uneven sampling of the distribution.

    Example:
        >>> vr = StratifiedSamplingVR(n_strata=10)
        >>> adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    def __init__(self, n_strata: int = 10, stratify_by: str = "terminal", **kwargs):
        """
        Initialize stratified sampling.

        Args:
            n_strata: Number of strata
            stratify_by: What to stratify by ("terminal", "payoff", "uniform")
        """
        self.n_strata = n_strata
        self.stratify_by = stratify_by

    @property
    def name(self) -> str:
        return f"stratified_{self.n_strata}"

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply post-hoc stratification to payoffs.

        Uses stratified mean estimation:
        E[Y] ≈ (1/K) * sum_k mean(Y | stratum k)

        This reduces variance when the payoff varies systematically
        across strata.
        """
        n_paths = len(payoffs)
        if n_paths < self.n_strata * 2:
            # Not enough samples for meaningful stratification
            return payoffs, 1.0

        # Get stratification variable
        if self.stratify_by == "terminal":
            ST = paths.terminal_values
            if ST.ndim > 1:
                ST = ST[:, 0]
            strat_var = ST
        elif self.stratify_by == "payoff":
            strat_var = payoffs
        else:  # uniform - use path indices
            strat_var = np.arange(n_paths)

        # Create strata based on quantiles for equal expected counts
        quantiles = np.linspace(0, 1, self.n_strata + 1)
        boundaries = np.quantile(strat_var, quantiles)

        # Assign paths to strata
        strata_idx = np.digitize(strat_var, boundaries[1:-1])

        # Compute stratified mean
        strata_means = []
        strata_vars = []
        strata_counts = []

        for k in range(self.n_strata):
            mask = strata_idx == k
            count = np.sum(mask)
            if count > 0:
                strata_means.append(np.mean(payoffs[mask]))
                strata_vars.append(np.var(payoffs[mask]) if count > 1 else 0.0)
                strata_counts.append(count)
            else:
                strata_means.append(0.0)
                strata_vars.append(0.0)
                strata_counts.append(0)

        strata_means = np.array(strata_means)
        strata_vars = np.array(strata_vars)
        strata_counts = np.array(strata_counts)

        # Stratified mean (equal stratum weights)
        valid_strata = strata_counts > 0
        n_valid = np.sum(valid_strata)
        if n_valid == 0:
            return payoffs, 1.0

        stratified_mean = np.mean(strata_means[valid_strata])

        # Create adjusted payoffs by shifting to match stratified mean
        raw_mean = np.mean(payoffs)
        adjustment = stratified_mean - raw_mean
        adjusted_payoffs = payoffs + adjustment

        # VR factor: compare stratified variance to raw variance
        # Stratified variance = (1/K^2) * sum_k Var[Y | stratum k] / n_k
        raw_var = np.var(payoffs)
        if raw_var < 1e-15:
            return adjusted_payoffs, 1.0

        # Estimated variance of stratified mean
        strat_var_est = np.sum(
            strata_vars[valid_strata] / np.maximum(strata_counts[valid_strata], 1)
        ) / (n_valid**2)

        # Compare to raw variance of mean
        raw_var_mean = raw_var / n_paths
        vr_factor = raw_var_mean / strat_var_est if strat_var_est > 1e-15 else 1.0
        vr_factor = max(1.0, vr_factor)  # VR factor should be >= 1

        return adjusted_payoffs, vr_factor

    @staticmethod
    def generate_stratified_uniforms(
        n_paths: int, n_strata: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Generate stratified uniform random numbers.

        Divides [0,1] into n_strata equal intervals and samples
        uniformly within each stratum.

        Args:
            n_paths: Total number of samples
            n_strata: Number of strata
            rng: Random generator

        Returns:
            Stratified uniform samples of shape [n_paths]
        """
        samples_per_stratum = n_paths // n_strata
        remainder = n_paths % n_strata

        uniforms = []
        for k in range(n_strata):
            n_samples = samples_per_stratum + (1 if k < remainder else 0)
            if n_samples > 0:
                # Uniform within stratum [k/K, (k+1)/K]
                u = rng.uniform(0, 1, n_samples)
                stratified = (k + u) / n_strata
                uniforms.append(stratified)

        result = np.concatenate(uniforms)
        # Shuffle to remove ordering
        rng.shuffle(result)
        return result

    @staticmethod
    def generate_stratified_normals(
        n_paths: int, n_strata: int, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Generate stratified normal random numbers via inverse CDF.

        Args:
            n_paths: Total number of samples
            n_strata: Number of strata
            rng: Random generator

        Returns:
            Stratified normal samples of shape [n_paths]
        """
        uniforms = StratifiedSamplingVR.generate_stratified_uniforms(
            n_paths, n_strata, rng
        )
        return stats.norm.ppf(uniforms)


@dataclass
class ImportanceSamplingResult:
    """Result of importance sampling with diagnostics."""

    adjusted_payoffs: np.ndarray
    likelihood_ratios: np.ndarray
    effective_sample_size: float
    vr_factor: float
    optimal_drift: float


@register_variance_reduction("importance_sampling", "Importance sampling", aliases=["is"])
class ImportanceSamplingVR:
    """
    Importance sampling variance reduction.

    Changes the sampling measure to concentrate samples where payoffs
    are large, then corrects via likelihood ratio. Particularly useful
    for pricing deep out-of-the-money options (rare events).

    For GBM, we shift the drift:
    - Original: dS = (r-q)S dt + sigma S dW
    - Shifted:  dS = (r-q+theta)S dt + sigma S dW*

    The optimal drift shift for a call option is approximately:
    theta* = sigma * (log(K/S0) - (r-q-0.5*sigma^2)*T) / (sigma^2 * T)

    Example:
        >>> vr = ImportanceSamplingVR(r=0.05, sigma=0.2, K=150, S0=100, T=1.0)
        >>> adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    def __init__(
        self,
        r: float = 0.05,
        q: float = 0.0,
        sigma: float = 0.2,
        K: Optional[float] = None,
        S0: Optional[float] = None,
        T: Optional[float] = None,
        theta: Optional[float] = None,
        option_type: str = "call",
        **kwargs,
    ):
        """
        Initialize importance sampling.

        Args:
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            K: Strike (for auto-computing optimal drift)
            S0: Spot price (for auto-computing optimal drift)
            T: Time to maturity (for auto-computing optimal drift)
            theta: Manual drift shift (overrides auto-computation)
            option_type: "call" or "put" for optimal drift direction
        """
        self.r = r
        self.q = q
        self.sigma = sigma
        self.K = K
        self.S0 = S0
        self.T = T
        self.theta = theta
        self.option_type = option_type.lower()

    @property
    def name(self) -> str:
        return "importance_sampling"

    def compute_optimal_drift(
        self, S0: float, K: float, T: float
    ) -> float:
        """
        Compute optimal drift shift for option pricing.

        For a call option, shifts distribution toward strike.
        For a put option, shifts in opposite direction.

        Args:
            S0: Spot price
            K: Strike
            T: Time to maturity

        Returns:
            Optimal drift shift theta
        """
        if T <= 0 or self.sigma <= 0:
            return 0.0

        # Guard against non-positive S0 or K
        if S0 <= 0 or K <= 0:
            return 0.0

        # Log-moneyness
        log_moneyness = np.log(K / S0)

        # Under risk-neutral measure with drift shift theta:
        # E[S_T] = S0 * exp((r-q+theta)*T)
        # We want the mode to be near K for calls
        # log(S_T) ~ N((r-q-0.5*sigma^2)*T + log(S0), sigma^2*T)
        # After drift shift: mean becomes (r-q+theta-0.5*sigma^2)*T + log(S0)
        # Set mean of log(S_T) = log(K):
        # theta = (log(K/S0) - (r-q-0.5*sigma^2)*T) / T
        #
        # For calls (K > S0): log(K/S0) > 0 → theta > 0 (shift right)
        # For puts (K < S0): log(K/S0) < 0 → theta < 0 (shift left)
        # The formula naturally handles both cases.

        base_drift = (self.r - self.q - 0.5 * self.sigma**2) * T
        target = log_moneyness

        theta = (target - base_drift) / T

        # Limit drift to avoid numerical issues
        max_theta = 2 * self.sigma
        theta = np.clip(theta, -max_theta, max_theta)

        return theta

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply importance sampling correction.

        Assumes paths were generated with drift shift theta.
        Corrects payoffs by multiplying by likelihood ratio.
        """
        result = self.apply_with_diagnostics(payoffs, paths, auxiliary_data)
        return result.adjusted_payoffs, result.vr_factor

    def apply_with_diagnostics(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> ImportanceSamplingResult:
        """
        Apply importance sampling with full diagnostics.

        Returns:
            ImportanceSamplingResult with adjusted payoffs and diagnostics
        """
        S0 = float(paths.spot) if np.isscalar(paths.spot) else paths.spot[0]
        ST = paths.terminal_values
        if ST.ndim > 1:
            ST = ST[:, 0]

        T = paths.horizon

        # Get drift shift
        theta = self.theta
        if theta is None:
            K = self.K or auxiliary_data.get("strike", S0)
            theta = self.compute_optimal_drift(S0, K, T)

        if abs(theta) < 1e-10:
            # No drift shift, return unchanged
            return ImportanceSamplingResult(
                adjusted_payoffs=payoffs,
                likelihood_ratios=np.ones_like(payoffs),
                effective_sample_size=float(len(payoffs)),
                vr_factor=1.0,
                optimal_drift=0.0,
            )

        # Compute likelihood ratio
        # Under shifted measure: Z* = Z - theta * sqrt(T) / sigma
        # where Z is standard normal driving terminal value
        # Likelihood ratio: exp(theta*Z*sqrt(T)/sigma - 0.5*theta^2*T/sigma^2)

        # From terminal value: log(ST/S0) = (r-q+theta-0.5*sigma^2)*T + sigma*sqrt(T)*Z*
        # Solve for Z*:
        # Guard against sigma = 0 or T = 0 which would cause division by zero
        if self.sigma <= 0 or T <= 0:
            return ImportanceSamplingResult(
                adjusted_payoffs=payoffs,
                likelihood_ratios=np.ones_like(payoffs),
                effective_sample_size=float(len(payoffs)),
                vr_factor=1.0,
                optimal_drift=theta,
            )

        log_return = np.log(ST / S0)
        drift_shifted = (self.r - self.q + theta - 0.5 * self.sigma**2) * T
        Z_star = (log_return - drift_shifted) / (self.sigma * np.sqrt(T))

        # Original Z would be:
        drift_original = (self.r - self.q - 0.5 * self.sigma**2) * T
        Z = (log_return - drift_original) / (self.sigma * np.sqrt(T))

        # Likelihood ratio = p(Z)/q(Z*) where q is shifted measure
        # = exp(-0.5*Z^2) / exp(-0.5*Z*^2) * (change of variable factor)
        # For shifted measure, Z* = Z - mu_shift where mu_shift = theta*sqrt(T)/sigma
        mu_shift = theta * np.sqrt(T) / self.sigma
        likelihood_ratio = np.exp(
            -mu_shift * Z_star - 0.5 * mu_shift**2
        )

        # Clamp extreme likelihood ratios for stability
        max_ratio = 100.0
        likelihood_ratio = np.clip(likelihood_ratio, 1 / max_ratio, max_ratio)

        # Adjusted payoffs
        adjusted_payoffs = payoffs * likelihood_ratio

        # Effective sample size: ESS = (sum w_i)^2 / sum w_i^2
        ess = np.sum(likelihood_ratio)**2 / np.sum(likelihood_ratio**2)
        ess = min(ess, len(payoffs))

        # VR factor
        raw_var = np.var(payoffs)
        adj_var = np.var(adjusted_payoffs)
        vr_factor = raw_var / adj_var if adj_var > 1e-15 else 1.0
        vr_factor = max(1.0, vr_factor)

        return ImportanceSamplingResult(
            adjusted_payoffs=adjusted_payoffs,
            likelihood_ratios=likelihood_ratio,
            effective_sample_size=ess,
            vr_factor=vr_factor,
            optimal_drift=theta,
        )


@register_variance_reduction("cross_entropy", "Cross-entropy importance sampling", aliases=["ce", "ceis"])
class CrossEntropyIS:
    """
    Cross-entropy method for adaptive importance sampling.

    Iteratively optimizes the sampling distribution to minimize
    variance of the importance sampling estimator. Uses the
    cross-entropy criterion to find optimal parameters.

    Algorithm:
    1. Start with nominal distribution (no drift shift)
    2. Generate samples and compute payoffs with likelihood ratios
    3. Update drift parameter using weighted MLE
    4. Repeat until convergence

    Particularly effective for rare event simulation where the
    optimal drift is not known analytically.

    Example:
        >>> vr = CrossEntropyIS(r=0.05, sigma=0.2, n_iterations=3)
        >>> adjusted, factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    def __init__(
        self,
        r: float = 0.05,
        q: float = 0.0,
        sigma: float = 0.2,
        n_iterations: int = 3,
        quantile: float = 0.1,
        smoothing: float = 0.5,
        **kwargs,
    ):
        """
        Initialize cross-entropy IS.

        Args:
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            n_iterations: Number of CE iterations
            quantile: Quantile for elite sample selection
            smoothing: Smoothing parameter for drift update
        """
        self.r = r
        self.q = q
        self.sigma = sigma
        self.n_iterations = n_iterations
        self.quantile = quantile
        self.smoothing = smoothing
        self._optimal_theta = None

    @property
    def name(self) -> str:
        return "cross_entropy"

    @property
    def optimal_drift(self) -> Optional[float]:
        """Optimal drift found by CE optimization."""
        return self._optimal_theta

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply cross-entropy importance sampling.

        Note: For best results, paths should be generated with the
        optimal drift found by prior CE optimization. This method
        finds the optimal drift from the given samples.
        """
        S0 = float(paths.spot) if np.isscalar(paths.spot) else paths.spot[0]
        ST = paths.terminal_values
        if ST.ndim > 1:
            ST = ST[:, 0]

        T = paths.horizon

        # Extract log-returns for CE optimization
        # Guard against non-positive values
        if S0 <= 0:
            return payoffs, 1.0
        safe_ST = np.maximum(ST, 1e-15)
        log_returns = np.log(safe_ST / S0)

        # Run CE optimization to find optimal drift
        theta_optimal = self._optimize_drift_ce(
            log_returns, payoffs, T
        )
        self._optimal_theta = theta_optimal

        # Apply importance sampling with optimal drift
        is_vr = ImportanceSamplingVR(
            r=self.r,
            q=self.q,
            sigma=self.sigma,
            theta=theta_optimal,
        )

        return is_vr.apply_to_payoffs(payoffs, paths, auxiliary_data)

    def _optimize_drift_ce(
        self,
        log_returns: np.ndarray,
        payoffs: np.ndarray,
        T: float,
    ) -> float:
        """
        Optimize drift using cross-entropy method.

        Args:
            log_returns: Log of S_T/S_0
            payoffs: Option payoffs
            T: Time to maturity

        Returns:
            Optimal drift shift
        """
        n_paths = len(payoffs)
        theta = 0.0  # Start with no drift

        for iteration in range(self.n_iterations):
            # Compute likelihood ratios for current theta
            drift_shifted = (self.r - self.q + theta - 0.5 * self.sigma**2) * T
            Z_star = (log_returns - drift_shifted) / (self.sigma * np.sqrt(T))

            mu_shift = theta * np.sqrt(T) / self.sigma
            likelihood_ratio = np.exp(-mu_shift * Z_star - 0.5 * mu_shift**2)
            likelihood_ratio = np.clip(likelihood_ratio, 1e-10, 1e10)

            # Importance sampling estimate
            weighted_payoffs = payoffs * likelihood_ratio

            # Select elite samples (top quantile by weighted payoff)
            threshold = np.quantile(weighted_payoffs, 1 - self.quantile)
            elite_mask = weighted_payoffs >= threshold

            if np.sum(elite_mask) < 2:
                # Not enough elite samples
                break

            # Update theta using weighted MLE on elite samples
            # Optimal drift shifts mean of log-return to center of elite samples
            elite_log_returns = log_returns[elite_mask]
            elite_weights = likelihood_ratio[elite_mask]
            elite_weights = elite_weights / np.sum(elite_weights)

            target_mean = np.sum(elite_weights * elite_log_returns)
            current_mean = (self.r - self.q - 0.5 * self.sigma**2) * T

            # New theta would shift mean from current_mean to target_mean
            theta_new = (target_mean - current_mean) / T

            # Smoothing update
            theta = (1 - self.smoothing) * theta + self.smoothing * theta_new

            # Limit drift
            max_theta = 2 * self.sigma
            theta = np.clip(theta, -max_theta, max_theta)

        return theta

    def pre_compute_optimal_drift(
        self,
        payoff_func: Callable[[np.ndarray], np.ndarray],
        S0: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_paths: int = 10000,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """
        Pre-compute optimal drift using CE method.

        Useful for caching optimal drift before main simulation.

        Args:
            payoff_func: Function mapping terminal values to payoffs
            S0: Initial spot
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            T: Time to maturity
            n_paths: Paths for optimization
            rng: Random generator

        Returns:
            Optimal drift shift theta
        """
        if rng is None:
            rng = np.random.default_rng()

        # Generate paths with no drift shift
        Z = rng.standard_normal(n_paths)
        log_returns = (r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z
        ST = S0 * np.exp(log_returns)
        payoffs = payoff_func(ST)

        # Run CE optimization
        theta = self._optimize_drift_ce(log_returns, payoffs, T)
        self._optimal_theta = theta

        return theta
