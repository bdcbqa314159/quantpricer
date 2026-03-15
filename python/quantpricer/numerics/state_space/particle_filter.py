"""
Particle Filter (Sequential Monte Carlo) for general nonlinear/non-Gaussian systems.

Approximates the posterior distribution using a set of weighted particles.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Union
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.state_space.models import NonlinearStateSpace


class ResamplingMethod(Enum):
    """Resampling methods for particle filter."""
    MULTINOMIAL = "multinomial"
    SYSTEMATIC = "systematic"
    STRATIFIED = "stratified"
    RESIDUAL = "residual"


@dataclass
class ParticleFilterResult:
    """
    Particle filter result.

    Attributes:
        filtered_states: Weighted mean state estimates (n_steps, n_states)
        filtered_covs: Estimated covariances (n_steps, n_states, n_states)
        particles: Final particle set (n_particles, n_states)
        weights: Final particle weights (n_particles,)
        log_likelihood: Marginal log-likelihood estimate
        effective_sample_sizes: ESS at each time step (n_steps,)
        resampled: Whether resampling occurred at each step (n_steps,)
    """
    filtered_states: NDArray[np.float64]
    filtered_covs: NDArray[np.float64]
    particles: NDArray[np.float64]
    weights: NDArray[np.float64]
    log_likelihood: float
    effective_sample_sizes: NDArray[np.float64]
    resampled: NDArray[np.bool_]


class ParticleFilter:
    """
    Particle Filter (Sequential Monte Carlo) for nonlinear/non-Gaussian systems.

    Represents the posterior p(x_t | y_1:t) using a weighted set of particles:

        p(x_t | y_1:t) ≈ Σ w_i δ(x_t - x_t^(i))

    Algorithm (Bootstrap Particle Filter):
    1. Resample particles based on weights (if ESS too low)
    2. Propagate particles through state transition with noise
    3. Weight particles by observation likelihood
    4. Normalize weights

    Advantages:
    - Handles arbitrary nonlinearities and non-Gaussian distributions
    - Can represent multimodal posteriors
    - No approximations beyond Monte Carlo error

    Limitations:
    - Computational cost scales with number of particles
    - Weight degeneracy in high dimensions (curse of dimensionality)
    - Requires ability to sample from state transition density

    Example:
        >>> pf = ParticleFilter(model, n_particles=1000)
        >>> result = pf.filter(observations)
        >>> print(f"ESS: {result.effective_sample_sizes.mean():.0f}")
    """

    def __init__(
        self,
        model: NonlinearStateSpace,
        n_particles: int = 1000,
        resampling_method: ResamplingMethod = ResamplingMethod.SYSTEMATIC,
        resampling_threshold: float = 0.5,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize Particle Filter.

        Args:
            model: Nonlinear state space model
            n_particles: Number of particles
            resampling_method: Method for resampling
            resampling_threshold: Resample when ESS < threshold * n_particles
            rng: Random number generator
        """
        self.model = model
        self.n_particles = n_particles
        self.resampling_method = resampling_method
        self.resampling_threshold = resampling_threshold
        self.rng = rng if rng is not None else np.random.default_rng()

    def _initialize_particles(
        self,
        x0: NDArray[np.float64],
        P0: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Initialize particles from prior distribution."""
        particles = self.rng.multivariate_normal(x0, P0, self.n_particles)
        weights = np.ones(self.n_particles) / self.n_particles
        return particles, weights

    def _effective_sample_size(self, weights: NDArray[np.float64]) -> float:
        """Compute effective sample size."""
        sum_sq = np.sum(weights ** 2)
        if sum_sq < 1e-300:
            # All weights are essentially zero - return 0 ESS
            return 0.0
        return 1.0 / sum_sq

    def _resample(
        self,
        particles: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Resample particles according to weights."""
        n = self.n_particles

        if self.resampling_method == ResamplingMethod.MULTINOMIAL:
            indices = self.rng.choice(n, size=n, p=weights)

        elif self.resampling_method == ResamplingMethod.SYSTEMATIC:
            indices = self._systematic_resample(weights)

        elif self.resampling_method == ResamplingMethod.STRATIFIED:
            indices = self._stratified_resample(weights)

        elif self.resampling_method == ResamplingMethod.RESIDUAL:
            indices = self._residual_resample(weights)

        else:
            raise ValueError(f"Unknown resampling method: {self.resampling_method}")

        new_particles = particles[indices].copy()
        new_weights = np.ones(n) / n

        return new_particles, new_weights

    def _systematic_resample(self, weights: NDArray[np.float64]) -> NDArray[np.int64]:
        """Systematic resampling."""
        n = len(weights)
        cumsum = np.cumsum(weights)
        cumsum[-1] = 1.0  # Ensure it sums to 1

        u0 = self.rng.uniform(0, 1.0 / n)
        u = u0 + np.arange(n) / n

        indices = np.searchsorted(cumsum, u)
        indices = np.clip(indices, 0, n - 1)

        return indices

    def _stratified_resample(self, weights: NDArray[np.float64]) -> NDArray[np.int64]:
        """Stratified resampling."""
        n = len(weights)
        cumsum = np.cumsum(weights)
        cumsum[-1] = 1.0

        u = (self.rng.uniform(0, 1, n) + np.arange(n)) / n

        indices = np.searchsorted(cumsum, u)
        indices = np.clip(indices, 0, n - 1)

        return indices

    def _residual_resample(self, weights: NDArray[np.float64]) -> NDArray[np.int64]:
        """Residual resampling."""
        n = len(weights)

        # Deterministic part
        counts = np.floor(n * weights).astype(int)
        indices = []
        for i, count in enumerate(counts):
            indices.extend([i] * count)

        # Residual part
        residual_weights = n * weights - counts
        residual_sum = residual_weights.sum()
        n_residual = n - len(indices)

        if n_residual > 0:
            if residual_sum > 1e-300:
                residual_weights = residual_weights / residual_sum
                residual_indices = self.rng.choice(
                    n, size=n_residual, p=residual_weights
                )
            else:
                # Uniform sampling as fallback if residual weights are zero
                residual_indices = self.rng.choice(n, size=n_residual)
            indices.extend(residual_indices)

        return np.array(indices)

    def _log_observation_likelihood(
        self,
        particles: NDArray[np.float64],
        y: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """
        Compute log p(y | x) for each particle.

        Assumes Gaussian observation noise.
        """
        n_obs = self.model.n_obs
        R = self.model.R

        # Cholesky for efficient computation
        L = np.linalg.cholesky(R)
        log_det = 2 * np.sum(np.log(np.diag(L)))

        log_likelihoods = np.zeros(self.n_particles)

        for i, x in enumerate(particles):
            y_pred = self.model.observe(x, u)
            diff = y - y_pred
            v = np.linalg.solve(L, diff)
            mahal = v @ v

            log_likelihoods[i] = -0.5 * (n_obs * np.log(2 * np.pi) + log_det + mahal)

        return log_likelihoods

    def _propagate_particles(
        self,
        particles: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """Propagate particles through state transition with noise."""
        new_particles = np.zeros_like(particles)

        # Sample process noise
        noise = self.rng.multivariate_normal(
            np.zeros(self.model.n_states),
            self.model.Q,
            self.n_particles
        )

        for i, x in enumerate(particles):
            new_particles[i] = self.model.predict_state(x, u) + noise[i]

        return new_particles

    def filter(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
    ) -> ParticleFilterResult:
        """
        Run Particle Filter on observation sequence.

        Args:
            observations: Observations (n_steps, n_obs)
            u: Control inputs (optional)
            x0: Initial state mean
            P0: Initial state covariance

        Returns:
            ParticleFilterResult with filtered estimates
        """
        observations = np.atleast_2d(observations)
        n_steps = observations.shape[0]
        n_states = self.model.n_states

        if x0 is None:
            x0 = self.model.x0
        if P0 is None:
            P0 = self.model.P0

        # Initialize
        particles, weights = self._initialize_particles(x0, P0)

        # Storage
        filtered_states = np.zeros((n_steps, n_states))
        filtered_covs = np.zeros((n_steps, n_states, n_states))
        effective_sample_sizes = np.zeros(n_steps)
        resampled = np.zeros(n_steps, dtype=bool)

        log_likelihood = 0.0

        for t in range(n_steps):
            u_t = u[t] if u is not None else None
            y_t = observations[t]

            # Resample if ESS is too low
            ess = self._effective_sample_size(weights)
            if ess < self.resampling_threshold * self.n_particles:
                particles, weights = self._resample(particles, weights)
                resampled[t] = True

            # Propagate particles
            particles = self._propagate_particles(particles, u_t)

            # Weight by observation likelihood
            log_likelihoods = self._log_observation_likelihood(particles, y_t, u_t)

            # Log-sum-exp for numerical stability
            max_ll = np.max(log_likelihoods)
            weights_unnorm = weights * np.exp(log_likelihoods - max_ll)

            # Normalize
            weight_sum = np.sum(weights_unnorm)
            if weight_sum > 0:
                weights = weights_unnorm / weight_sum
                # Log-likelihood contribution
                log_likelihood += np.log(weight_sum) + max_ll
            else:
                # All particles have zero weight - reinitialize
                particles, weights = self._initialize_particles(x0, P0)
                log_likelihood += -np.inf

            # Compute estimates
            filtered_states[t] = np.sum(weights[:, np.newaxis] * particles, axis=0)

            # Covariance estimate
            diff = particles - filtered_states[t]
            filtered_covs[t] = np.einsum('i,ij,ik->jk', weights, diff, diff)

            effective_sample_sizes[t] = self._effective_sample_size(weights)

        return ParticleFilterResult(
            filtered_states=filtered_states,
            filtered_covs=filtered_covs,
            particles=particles,
            weights=weights,
            log_likelihood=log_likelihood,
            effective_sample_sizes=effective_sample_sizes,
            resampled=resampled,
        )

    def smooth(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
        n_backward_samples: int = 100,
    ) -> NDArray[np.float64]:
        """
        Run backward simulation smoother.

        Uses forward filtering backward simulation (FFBSi) to
        sample from the smoothing distribution p(x_0:T | y_1:T).

        Args:
            observations: Observations
            u: Control inputs
            x0: Initial state mean
            P0: Initial state covariance
            n_backward_samples: Number of backward trajectories

        Returns:
            Smoothed state trajectories (n_backward_samples, n_steps, n_states)
        """
        observations = np.atleast_2d(observations)
        n_steps = observations.shape[0]
        n_states = self.model.n_states

        if x0 is None:
            x0 = self.model.x0
        if P0 is None:
            P0 = self.model.P0

        # Forward pass - store all particles and weights
        all_particles = []
        all_weights = []

        particles, weights = self._initialize_particles(x0, P0)

        for t in range(n_steps):
            u_t = u[t] if u is not None else None
            y_t = observations[t]

            ess = self._effective_sample_size(weights)
            if ess < self.resampling_threshold * self.n_particles:
                particles, weights = self._resample(particles, weights)

            particles = self._propagate_particles(particles, u_t)

            log_likelihoods = self._log_observation_likelihood(particles, y_t, u_t)
            max_ll = np.max(log_likelihoods)
            weights_unnorm = weights * np.exp(log_likelihoods - max_ll)
            weight_sum = np.sum(weights_unnorm)
            if weight_sum > 0:
                weights = weights_unnorm / weight_sum

            all_particles.append(particles.copy())
            all_weights.append(weights.copy())

        # Backward simulation
        smoothed_trajectories = np.zeros((n_backward_samples, n_steps, n_states))

        for b in range(n_backward_samples):
            # Sample from final time
            idx = self.rng.choice(self.n_particles, p=all_weights[-1])
            smoothed_trajectories[b, -1] = all_particles[-1][idx]

            # Backward pass
            for t in range(n_steps - 2, -1, -1):
                x_next = smoothed_trajectories[b, t + 1]

                # Compute backward weights
                backward_weights = np.zeros(self.n_particles)
                for i in range(self.n_particles):
                    x_curr = all_particles[t][i]
                    # Transition density p(x_{t+1} | x_t)
                    x_pred = self.model.predict_state(x_curr, u[t] if u is not None else None)
                    diff = x_next - x_pred
                    v = np.linalg.solve(self.model.Q, diff)
                    backward_weights[i] = all_weights[t][i] * np.exp(-0.5 * diff @ v)

                backward_weights /= backward_weights.sum()

                idx = self.rng.choice(self.n_particles, p=backward_weights)
                smoothed_trajectories[b, t] = all_particles[t][idx]

        return smoothed_trajectories
