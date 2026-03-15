"""
State Space Models and Filtering.

Provides state space model representations and filtering algorithms
for time series analysis and estimation.

Components:
- LinearStateSpace: Linear state space model representation
- KalmanFilter: Standard Kalman filter for linear systems
- SquareRootKalmanFilter: Numerically stable square-root formulation
- ExtendedKalmanFilter: For nonlinear systems with linearization
- UnscentedKalmanFilter: Sigma-point filter for nonlinear systems
- ParticleFilter: Sequential Monte Carlo for general nonlinear/non-Gaussian

Use Cases:
- Interest rate model calibration (Vasicek, CIR state estimation)
- Stochastic volatility filtering (Heston latent variance)
- Factor model state estimation
- Real-time parameter tracking

Example:
    >>> from quantpricer.numerics.state_space import LinearStateSpace, KalmanFilter
    >>> import numpy as np
    >>>
    >>> # Define AR(1) model as state space
    >>> model = LinearStateSpace(
    ...     A=np.array([[0.9]]),      # State transition
    ...     C=np.array([[1.0]]),       # Observation matrix
    ...     Q=np.array([[0.1]]),       # State noise covariance
    ...     R=np.array([[0.5]]),       # Observation noise covariance
    ... )
    >>>
    >>> # Run Kalman filter
    >>> kf = KalmanFilter(model)
    >>> observations = np.random.randn(100, 1)
    >>> result = kf.filter(observations)
    >>> print(f"Log-likelihood: {result.log_likelihood:.2f}")
"""

from quantpricer.numerics.state_space.models import (
    LinearStateSpace,
    NonlinearStateSpace,
)

from quantpricer.numerics.state_space.kalman import (
    KalmanFilter,
    KalmanResult,
    KalmanState,
    SquareRootKalmanFilter,
)

from quantpricer.numerics.state_space.extended_kalman import (
    ExtendedKalmanFilter,
    EKFResult,
)

from quantpricer.numerics.state_space.unscented_kalman import (
    UnscentedKalmanFilter,
    UKFResult,
    sigma_points_merwe,
    sigma_points_julier,
)

from quantpricer.numerics.state_space.particle_filter import (
    ParticleFilter,
    ParticleFilterResult,
    ResamplingMethod,
)

__all__ = [
    # Models
    "LinearStateSpace",
    "NonlinearStateSpace",
    # Kalman Filter
    "KalmanFilter",
    "KalmanResult",
    "KalmanState",
    "SquareRootKalmanFilter",
    # Extended Kalman
    "ExtendedKalmanFilter",
    "EKFResult",
    # Unscented Kalman
    "UnscentedKalmanFilter",
    "UKFResult",
    "sigma_points_merwe",
    "sigma_points_julier",
    # Particle Filter
    "ParticleFilter",
    "ParticleFilterResult",
    "ResamplingMethod",
]
