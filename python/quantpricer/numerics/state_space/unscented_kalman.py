"""
Unscented Kalman Filter for nonlinear systems.

Uses sigma points to capture the mean and covariance of the state
distribution as it propagates through nonlinear functions.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky

from quantpricer.numerics.state_space.models import NonlinearStateSpace


@dataclass
class UKFResult:
    """
    Unscented Kalman filter result.

    Attributes:
        filtered_states: Filtered state estimates (n_steps, n_states)
        filtered_covs: Filtered state covariances
        predicted_states: One-step-ahead predictions
        predicted_covs: Prediction covariances
        log_likelihood: Approximate log-likelihood
        innovations: Innovation sequence
    """
    filtered_states: NDArray[np.float64]
    filtered_covs: NDArray[np.float64]
    predicted_states: NDArray[np.float64]
    predicted_covs: NDArray[np.float64]
    log_likelihood: float
    innovations: NDArray[np.float64]


def sigma_points_merwe(
    x: NDArray[np.float64],
    P: NDArray[np.float64],
    alpha: float = 1e-3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Generate sigma points using Merwe's scaled method.

    This is the most commonly used sigma point selection scheme.

    Args:
        x: Mean state (n,)
        P: Covariance (n, n)
        alpha: Spread of sigma points (typically 1e-4 to 1)
        beta: Prior knowledge about distribution (2 is optimal for Gaussian)
        kappa: Secondary scaling parameter (usually 0 or 3-n)

    Returns:
        (sigma_points, weights_mean, weights_cov)
        - sigma_points: (2n+1, n) array of sigma points
        - weights_mean: (2n+1,) weights for mean calculation
        - weights_cov: (2n+1,) weights for covariance calculation
    """
    n = len(x)
    lambda_ = alpha ** 2 * (n + kappa) - n

    # Generate sigma points
    sigma_points = np.zeros((2 * n + 1, n))
    sigma_points[0] = x

    try:
        sqrt_P = cholesky((n + lambda_) * P, lower=True)
    except np.linalg.LinAlgError:
        # If Cholesky fails, use eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(P)
        eigvals = np.maximum(eigvals, 0)  # Ensure non-negative
        sqrt_P = eigvecs @ np.diag(np.sqrt(eigvals * (n + lambda_))) @ eigvecs.T

    for i in range(n):
        sigma_points[i + 1] = x + sqrt_P[:, i]
        sigma_points[n + i + 1] = x - sqrt_P[:, i]

    # Weights
    weights_mean = np.zeros(2 * n + 1)
    weights_cov = np.zeros(2 * n + 1)

    weights_mean[0] = lambda_ / (n + lambda_)
    weights_cov[0] = lambda_ / (n + lambda_) + (1 - alpha ** 2 + beta)

    for i in range(1, 2 * n + 1):
        weights_mean[i] = 1 / (2 * (n + lambda_))
        weights_cov[i] = 1 / (2 * (n + lambda_))

    return sigma_points, weights_mean, weights_cov


def sigma_points_julier(
    x: NDArray[np.float64],
    P: NDArray[np.float64],
    kappa: float = 0.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Generate sigma points using Julier's original method.

    Simpler than Merwe's method but can have numerical issues
    for high-dimensional problems.

    Args:
        x: Mean state (n,)
        P: Covariance (n, n)
        kappa: Scaling parameter (usually 3-n for Gaussian)

    Returns:
        (sigma_points, weights_mean, weights_cov)
    """
    n = len(x)

    sigma_points = np.zeros((2 * n + 1, n))
    sigma_points[0] = x

    sqrt_P = cholesky((n + kappa) * P, lower=True)

    for i in range(n):
        sigma_points[i + 1] = x + sqrt_P[:, i]
        sigma_points[n + i + 1] = x - sqrt_P[:, i]

    # Uniform weights except for center point
    weights = np.full(2 * n + 1, 1 / (2 * (n + kappa)))
    weights[0] = kappa / (n + kappa)

    return sigma_points, weights, weights.copy()


class UnscentedKalmanFilter:
    """
    Unscented Kalman Filter (UKF) for nonlinear state space models.

    The UKF uses a deterministic sampling technique (sigma points) to
    capture the mean and covariance of the state distribution as it
    propagates through nonlinear functions. This avoids the need for
    Jacobians required by the EKF.

    Advantages over EKF:
    - No Jacobians required
    - Captures higher-order moments of the nonlinearity
    - More accurate for highly nonlinear systems
    - Derivative-free

    Algorithm:
    1. Generate sigma points from current estimate
    2. Propagate sigma points through nonlinear function
    3. Compute weighted mean and covariance from transformed points
    4. Update with observation using standard Kalman equations

    Example:
        >>> def f(x, u):
        ...     return np.array([x[0] ** 2, x[1] * 0.9])
        >>> def h(x, u):
        ...     return np.array([x[0] + x[1]])
        >>>
        >>> model = NonlinearStateSpace(
        ...     f=f, h=h, Q=np.eye(2) * 0.01, R=np.array([[0.1]]),
        ...     n_states=2, n_obs=1
        ... )
        >>> ukf = UnscentedKalmanFilter(model, alpha=1e-3, beta=2.0)
        >>> result = ukf.filter(observations)
    """

    def __init__(
        self,
        model: NonlinearStateSpace,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0,
    ):
        """
        Initialize Unscented Kalman Filter.

        Args:
            model: Nonlinear state space model
            alpha: Spread parameter for sigma points (1e-4 to 1)
            beta: Distribution parameter (2 for Gaussian)
            kappa: Secondary scaling (usually 0 or 3-n)
        """
        self.model = model
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa

    def _generate_sigma_points(
        self,
        x: NDArray[np.float64],
        P: NDArray[np.float64],
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Generate sigma points using Merwe's method."""
        return sigma_points_merwe(x, P, self.alpha, self.beta, self.kappa)

    def predict(
        self,
        x: NDArray[np.float64],
        P: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        UKF prediction step.

        Args:
            x: Current state estimate
            P: Current covariance
            u: Control input

        Returns:
            (x_pred, P_pred, sigma_points_pred)
        """
        n_states = self.model.n_states

        # Generate sigma points
        sigma_pts, w_m, w_c = self._generate_sigma_points(x, P)

        # Propagate through state transition
        sigma_pts_pred = np.zeros_like(sigma_pts)
        for i, pt in enumerate(sigma_pts):
            sigma_pts_pred[i] = self.model.predict_state(pt, u)

        # Compute predicted mean
        x_pred = np.sum(w_m[:, np.newaxis] * sigma_pts_pred, axis=0)

        # Compute predicted covariance
        P_pred = self.model.Q.copy()
        for i, pt in enumerate(sigma_pts_pred):
            diff = pt - x_pred
            P_pred += w_c[i] * np.outer(diff, diff)

        return x_pred, P_pred, sigma_pts_pred

    def update(
        self,
        x_pred: NDArray[np.float64],
        P_pred: NDArray[np.float64],
        y: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        UKF update step.

        Args:
            x_pred: Predicted state
            P_pred: Predicted covariance
            y: Observation
            u: Control input

        Returns:
            (x_updated, P_updated, innovation)
        """
        n_states = self.model.n_states
        n_obs = self.model.n_obs

        # Generate sigma points from predicted distribution
        sigma_pts, w_m, w_c = self._generate_sigma_points(x_pred, P_pred)

        # Propagate through observation function
        sigma_pts_obs = np.zeros((len(sigma_pts), n_obs))
        for i, pt in enumerate(sigma_pts):
            sigma_pts_obs[i] = self.model.observe(pt, u)

        # Predicted observation
        y_pred = np.sum(w_m[:, np.newaxis] * sigma_pts_obs, axis=0)

        # Innovation
        innovation = y - y_pred

        # Innovation covariance
        S = self.model.R.copy()
        for i, pt in enumerate(sigma_pts_obs):
            diff = pt - y_pred
            S += w_c[i] * np.outer(diff, diff)

        # Cross-covariance
        Pxy = np.zeros((n_states, n_obs))
        for i, (pt_x, pt_y) in enumerate(zip(sigma_pts, sigma_pts_obs)):
            diff_x = pt_x - x_pred
            diff_y = pt_y - y_pred
            Pxy += w_c[i] * np.outer(diff_x, diff_y)

        # Kalman gain
        K = np.linalg.solve(S.T, Pxy.T).T

        # Update
        x = x_pred + K @ innovation
        P = P_pred - K @ S @ K.T

        return x, P, innovation

    def filter(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
    ) -> UKFResult:
        """
        Run Unscented Kalman Filter on observation sequence.

        Args:
            observations: Observations (n_steps, n_obs)
            u: Control inputs (optional)
            x0: Initial state
            P0: Initial covariance

        Returns:
            UKFResult with filtered states and covariances
        """
        observations = np.atleast_2d(observations)
        n_steps = observations.shape[0]
        n_states = self.model.n_states
        n_obs = self.model.n_obs

        if x0 is None:
            x0 = self.model.x0
        if P0 is None:
            P0 = self.model.P0

        # Storage
        filtered_states = np.zeros((n_steps, n_states))
        filtered_covs = np.zeros((n_steps, n_states, n_states))
        predicted_states = np.zeros((n_steps, n_states))
        predicted_covs = np.zeros((n_steps, n_states, n_states))
        innovations = np.zeros((n_steps, n_obs))

        log_likelihood = 0.0
        x = x0.copy()
        P = P0.copy()

        for t in range(n_steps):
            u_t = u[t] if u is not None else None

            # Predict
            x_pred, P_pred, _ = self.predict(x, P, u_t)
            predicted_states[t] = x_pred
            predicted_covs[t] = P_pred

            # Update
            y_t = observations[t]
            x, P, innovation = self.update(x_pred, P_pred, y_t, u_t)

            filtered_states[t] = x
            filtered_covs[t] = P
            innovations[t] = innovation

            # Log-likelihood (approximate)
            # Recompute S for log-likelihood
            sigma_pts, w_m, w_c = self._generate_sigma_points(x_pred, P_pred)
            sigma_pts_obs = np.array([self.model.observe(pt, u_t) for pt in sigma_pts])
            y_pred = np.sum(w_m[:, np.newaxis] * sigma_pts_obs, axis=0)
            S = self.model.R.copy()
            for i, pt in enumerate(sigma_pts_obs):
                diff = pt - y_pred
                S += w_c[i] * np.outer(diff, diff)

            log_likelihood += self._log_likelihood_contribution(innovation, S)

        return UKFResult(
            filtered_states=filtered_states,
            filtered_covs=filtered_covs,
            predicted_states=predicted_states,
            predicted_covs=predicted_covs,
            log_likelihood=log_likelihood,
            innovations=innovations,
        )

    def _log_likelihood_contribution(
        self,
        innovation: NDArray[np.float64],
        S: NDArray[np.float64],
    ) -> float:
        """Compute log-likelihood contribution."""
        n = len(innovation)
        sign, logdet = np.linalg.slogdet(S)

        if sign <= 0:
            return -np.inf

        v = np.linalg.solve(S, innovation)
        mahal = innovation @ v

        return -0.5 * (n * np.log(2 * np.pi) + logdet + mahal)
