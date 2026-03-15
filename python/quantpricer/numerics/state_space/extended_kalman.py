"""
Extended Kalman Filter for nonlinear systems.

Linearizes the nonlinear functions around the current estimate
at each time step.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.state_space.models import NonlinearStateSpace


@dataclass
class EKFResult:
    """
    Extended Kalman filter result.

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


class ExtendedKalmanFilter:
    """
    Extended Kalman Filter (EKF) for nonlinear state space models.

    The EKF linearizes the state transition and observation functions
    around the current state estimate using first-order Taylor expansion:

        f(x) ≈ f(x̂) + F @ (x - x̂)
        h(x) ≈ h(x̂) + H @ (x - x̂)

    where F and H are the Jacobians of f and h.

    This allows using the standard Kalman filter equations with
    time-varying linearized system matrices.

    Advantages:
    - Simple extension of Kalman filter to nonlinear systems
    - Computationally efficient

    Limitations:
    - Only accurate for mildly nonlinear systems
    - Can diverge if nonlinearity is strong
    - Requires Jacobians (computed analytically or via finite differences)

    Example:
        >>> def f(x, u):
        ...     return np.array([x[0] + 0.1 * x[1], x[1] * 0.95])
        >>> def h(x, u):
        ...     return np.array([x[0] ** 2 + x[1]])
        >>>
        >>> model = NonlinearStateSpace(
        ...     f=f, h=h, Q=np.eye(2) * 0.01, R=np.array([[0.1]]),
        ...     n_states=2, n_obs=1
        ... )
        >>> ekf = ExtendedKalmanFilter(model)
        >>> result = ekf.filter(observations)
    """

    def __init__(self, model: NonlinearStateSpace):
        """
        Initialize Extended Kalman Filter.

        Args:
            model: Nonlinear state space model
        """
        self.model = model

    def predict(
        self,
        x: NDArray[np.float64],
        P: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        EKF prediction step.

        Args:
            x: Current state estimate
            P: Current state covariance
            u: Control input

        Returns:
            (x_pred, P_pred): Predicted state and covariance
        """
        # Predicted state
        x_pred = self.model.predict_state(x, u)

        # Linearized state transition
        F = self.model.get_f_jacobian(x, u)

        # Predicted covariance
        P_pred = F @ P @ F.T + self.model.Q

        return x_pred, P_pred

    def update(
        self,
        x_pred: NDArray[np.float64],
        P_pred: NDArray[np.float64],
        y: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        EKF update step.

        Args:
            x_pred: Predicted state
            P_pred: Predicted covariance
            y: Observation
            u: Control input

        Returns:
            (x_updated, P_updated, innovation)
        """
        # Linearized observation
        H = self.model.get_h_jacobian(x_pred, u)

        # Predicted observation
        y_pred = self.model.observe(x_pred, u)
        innovation = y - y_pred

        # Innovation covariance
        S = H @ P_pred @ H.T + self.model.R

        # Kalman gain
        K = np.linalg.solve(S.T, (P_pred @ H.T).T).T

        # Update state
        x = x_pred + K @ innovation

        # Update covariance (Joseph form)
        n_states = self.model.n_states
        I_KH = np.eye(n_states) - K @ H
        P = I_KH @ P_pred @ I_KH.T + K @ self.model.R @ K.T

        return x, P, innovation

    def filter(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
    ) -> EKFResult:
        """
        Run Extended Kalman Filter on observation sequence.

        Args:
            observations: Observations (n_steps, n_obs)
            u: Control inputs (optional)
            x0: Initial state
            P0: Initial covariance

        Returns:
            EKFResult with filtered states and covariances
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
            x_pred, P_pred = self.predict(x, P, u_t)
            predicted_states[t] = x_pred
            predicted_covs[t] = P_pred

            # Update
            y_t = observations[t]
            x, P, innovation = self.update(x_pred, P_pred, y_t, u_t)

            filtered_states[t] = x
            filtered_covs[t] = P
            innovations[t] = innovation

            # Approximate log-likelihood
            H = self.model.get_h_jacobian(x_pred, u_t)
            S = H @ P_pred @ H.T + self.model.R
            log_likelihood += self._log_likelihood_contribution(innovation, S)

        return EKFResult(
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
