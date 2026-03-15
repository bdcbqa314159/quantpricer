"""
Kalman Filter implementations.

Provides standard and square-root Kalman filters for linear state space models.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cholesky, solve_triangular

from quantpricer.numerics.state_space.models import LinearStateSpace


@dataclass
class KalmanState:
    """
    Kalman filter state at a single time step.

    Attributes:
        x: State estimate (filtered or predicted)
        P: State covariance
        x_pred: Predicted state (before update)
        P_pred: Predicted covariance (before update)
        K: Kalman gain
        innovation: Observation residual (y - y_pred)
        S: Innovation covariance
    """
    x: NDArray[np.float64]
    P: NDArray[np.float64]
    x_pred: Optional[NDArray[np.float64]] = None
    P_pred: Optional[NDArray[np.float64]] = None
    K: Optional[NDArray[np.float64]] = None
    innovation: Optional[NDArray[np.float64]] = None
    S: Optional[NDArray[np.float64]] = None


@dataclass
class KalmanResult:
    """
    Complete Kalman filter result.

    Attributes:
        filtered_states: Filtered state estimates (n_steps, n_states)
        filtered_covs: Filtered state covariances (n_steps, n_states, n_states)
        predicted_states: One-step-ahead predictions (n_steps, n_states)
        predicted_covs: Prediction covariances (n_steps, n_states, n_states)
        log_likelihood: Total log-likelihood of observations
        innovations: Innovation sequence (n_steps, n_obs)
        innovation_covs: Innovation covariances (n_steps, n_obs, n_obs)
        kalman_gains: Kalman gains at each step (n_steps, n_states, n_obs)
        smoothed_states: Smoothed states if smoother was run (n_steps, n_states)
        smoothed_covs: Smoothed covariances if smoother was run
    """
    filtered_states: NDArray[np.float64]
    filtered_covs: NDArray[np.float64]
    predicted_states: NDArray[np.float64]
    predicted_covs: NDArray[np.float64]
    log_likelihood: float
    innovations: NDArray[np.float64]
    innovation_covs: NDArray[np.float64]
    kalman_gains: NDArray[np.float64]
    smoothed_states: Optional[NDArray[np.float64]] = None
    smoothed_covs: Optional[NDArray[np.float64]] = None


class KalmanFilter:
    """
    Standard Kalman filter for linear state space models.

    Implements the predict-update cycle:

    Predict:
        x_pred = A @ x + B @ u
        P_pred = A @ P @ A.T + Q

    Update:
        y_pred = C @ x_pred + D @ u
        innovation = y - y_pred
        S = C @ P_pred @ C.T + R
        K = P_pred @ C.T @ inv(S)
        x = x_pred + K @ innovation
        P = (I - K @ C) @ P_pred

    Example:
        >>> model = LinearStateSpace(
        ...     A=np.array([[0.9]]),
        ...     C=np.array([[1.0]]),
        ...     Q=np.array([[0.1]]),
        ...     R=np.array([[0.5]]),
        ... )
        >>> kf = KalmanFilter(model)
        >>> result = kf.filter(observations)
    """

    def __init__(self, model: LinearStateSpace):
        """
        Initialize Kalman filter.

        Args:
            model: Linear state space model
        """
        self.model = model

    def predict(
        self,
        x: NDArray[np.float64],
        P: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Prediction step.

        Args:
            x: Current state estimate
            P: Current state covariance
            u: Control input (optional)

        Returns:
            (x_pred, P_pred): Predicted state and covariance
        """
        A = self.model.A
        Q = self.model.Q

        x_pred = self.model.predict_state(x, u)
        P_pred = A @ P @ A.T + Q

        return x_pred, P_pred

    def update(
        self,
        x_pred: NDArray[np.float64],
        P_pred: NDArray[np.float64],
        y: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> KalmanState:
        """
        Update step.

        Args:
            x_pred: Predicted state
            P_pred: Predicted covariance
            y: Observation
            u: Control input (optional)

        Returns:
            KalmanState with updated estimates
        """
        C = self.model.C
        R = self.model.R

        # Innovation
        y_pred = self.model.observe(x_pred, u)
        innovation = y - y_pred

        # Innovation covariance
        S = C @ P_pred @ C.T + R

        # Kalman gain
        K = np.linalg.solve(S.T, (P_pred @ C.T).T).T

        # Update state and covariance
        x = x_pred + K @ innovation

        # Joseph form for numerical stability
        I_KC = np.eye(self.model.n_states) - K @ C
        P = I_KC @ P_pred @ I_KC.T + K @ R @ K.T

        return KalmanState(
            x=x, P=P,
            x_pred=x_pred, P_pred=P_pred,
            K=K, innovation=innovation, S=S
        )

    def filter(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
    ) -> KalmanResult:
        """
        Run Kalman filter on observation sequence.

        Args:
            observations: Observations (n_steps, n_obs)
            u: Control inputs (n_steps, n_inputs) or None
            x0: Initial state (uses model default if None)
            P0: Initial covariance (uses model default if None)

        Returns:
            KalmanResult with filtered states and statistics
        """
        observations = np.atleast_2d(observations)
        n_steps = observations.shape[0]

        # Validate observation dimensions
        if observations.shape[1] != self.model.n_obs:
            raise ValueError(
                f"Observations have {observations.shape[1]} features but model "
                f"expects {self.model.n_obs} observations"
            )

        if x0 is None:
            x0 = self.model.x0
        if P0 is None:
            P0 = self.model.P0

        # Storage
        filtered_states = np.zeros((n_steps, self.model.n_states))
        filtered_covs = np.zeros((n_steps, self.model.n_states, self.model.n_states))
        predicted_states = np.zeros((n_steps, self.model.n_states))
        predicted_covs = np.zeros((n_steps, self.model.n_states, self.model.n_states))
        innovations = np.zeros((n_steps, self.model.n_obs))
        innovation_covs = np.zeros((n_steps, self.model.n_obs, self.model.n_obs))
        kalman_gains = np.zeros((n_steps, self.model.n_states, self.model.n_obs))

        log_likelihood = 0.0
        x = x0.copy()
        P = P0.copy()

        for t in range(n_steps):
            # Predict
            u_t = u[t] if u is not None else None
            x_pred, P_pred = self.predict(x, P, u_t)

            predicted_states[t] = x_pred
            predicted_covs[t] = P_pred

            # Update
            y_t = observations[t]
            state = self.update(x_pred, P_pred, y_t, u_t)

            filtered_states[t] = state.x
            filtered_covs[t] = state.P
            innovations[t] = state.innovation
            innovation_covs[t] = state.S
            kalman_gains[t] = state.K

            # Log-likelihood contribution
            log_likelihood += self._log_likelihood_contribution(
                state.innovation, state.S
            )

            x = state.x
            P = state.P

        return KalmanResult(
            filtered_states=filtered_states,
            filtered_covs=filtered_covs,
            predicted_states=predicted_states,
            predicted_covs=predicted_covs,
            log_likelihood=log_likelihood,
            innovations=innovations,
            innovation_covs=innovation_covs,
            kalman_gains=kalman_gains,
        )

    def smooth(
        self,
        filter_result: KalmanResult,
        u: Optional[NDArray[np.float64]] = None,
    ) -> KalmanResult:
        """
        Run Rauch-Tung-Striebel (RTS) smoother.

        Computes E[x_t | y_1:T] for all t, using future observations.

        Args:
            filter_result: Result from filter() call
            u: Control inputs

        Returns:
            KalmanResult with smoothed_states and smoothed_covs filled in
        """
        n_steps = filter_result.filtered_states.shape[0]
        n_states = self.model.n_states
        A = self.model.A

        smoothed_states = np.zeros((n_steps, n_states))
        smoothed_covs = np.zeros((n_steps, n_states, n_states))

        # Initialize with last filtered state
        smoothed_states[-1] = filter_result.filtered_states[-1]
        smoothed_covs[-1] = filter_result.filtered_covs[-1]

        # Backward pass
        for t in range(n_steps - 2, -1, -1):
            x_filt = filter_result.filtered_states[t]
            P_filt = filter_result.filtered_covs[t]
            x_pred = filter_result.predicted_states[t + 1]
            P_pred = filter_result.predicted_covs[t + 1]

            # Smoother gain
            G = np.linalg.solve(P_pred.T, (P_filt @ A.T).T).T

            # Smoothed estimates
            smoothed_states[t] = x_filt + G @ (smoothed_states[t + 1] - x_pred)
            smoothed_covs[t] = P_filt + G @ (smoothed_covs[t + 1] - P_pred) @ G.T

        # Return updated result
        return KalmanResult(
            filtered_states=filter_result.filtered_states,
            filtered_covs=filter_result.filtered_covs,
            predicted_states=filter_result.predicted_states,
            predicted_covs=filter_result.predicted_covs,
            log_likelihood=filter_result.log_likelihood,
            innovations=filter_result.innovations,
            innovation_covs=filter_result.innovation_covs,
            kalman_gains=filter_result.kalman_gains,
            smoothed_states=smoothed_states,
            smoothed_covs=smoothed_covs,
        )

    def _log_likelihood_contribution(
        self,
        innovation: NDArray[np.float64],
        S: NDArray[np.float64],
    ) -> float:
        """Compute log-likelihood contribution from one observation."""
        n = len(innovation)
        sign, logdet = np.linalg.slogdet(S)

        if sign <= 0:
            return -np.inf

        # Mahalanobis distance
        v = np.linalg.solve(S, innovation)
        mahal = innovation @ v

        return -0.5 * (n * np.log(2 * np.pi) + logdet + mahal)


class SquareRootKalmanFilter:
    """
    Square-root Kalman filter for improved numerical stability.

    Instead of propagating the covariance P, propagates its Cholesky
    factor L where P = L @ L.T. This ensures P remains positive
    semi-definite even with numerical errors.

    Uses the Potter algorithm for the update step.

    Example:
        >>> kf = SquareRootKalmanFilter(model)
        >>> result = kf.filter(observations)
    """

    def __init__(self, model: LinearStateSpace):
        """
        Initialize square-root Kalman filter.

        Args:
            model: Linear state space model
        """
        self.model = model

        # Pre-compute Cholesky factors of noise covariances
        self._L_Q = cholesky(model.Q, lower=True)
        self._L_R = cholesky(model.R, lower=True)

    def filter(
        self,
        observations: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        x0: Optional[NDArray[np.float64]] = None,
        P0: Optional[NDArray[np.float64]] = None,
    ) -> KalmanResult:
        """
        Run square-root Kalman filter.

        Args:
            observations: Observations (n_steps, n_obs)
            u: Control inputs (optional)
            x0: Initial state
            P0: Initial covariance

        Returns:
            KalmanResult
        """
        observations = np.atleast_2d(observations)
        n_steps = observations.shape[0]
        n_states = self.model.n_states
        n_obs = self.model.n_obs

        # Validate observation dimensions
        if observations.shape[1] != n_obs:
            raise ValueError(
                f"Observations have {observations.shape[1]} features but model "
                f"expects {n_obs} observations"
            )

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
        innovation_covs = np.zeros((n_steps, n_obs, n_obs))
        kalman_gains = np.zeros((n_steps, n_states, n_obs))

        log_likelihood = 0.0
        x = x0.copy()
        L_P = cholesky(P0, lower=True)

        A = self.model.A
        C = self.model.C

        for t in range(n_steps):
            u_t = u[t] if u is not None else None

            # Predict (square-root form)
            x_pred = self.model.predict_state(x, u_t)

            # P_pred = A @ P @ A.T + Q
            # Form the augmented matrix and take QR
            temp = np.vstack([
                (A @ L_P).T,
                self._L_Q.T
            ])
            _, L_P_pred_T = np.linalg.qr(temp, mode='reduced')
            L_P_pred = L_P_pred_T.T
            # Ensure lower triangular with positive diagonal
            for i in range(n_states):
                if L_P_pred[i, i] < 0:
                    L_P_pred[i, :] *= -1

            P_pred = L_P_pred @ L_P_pred.T

            predicted_states[t] = x_pred
            predicted_covs[t] = P_pred

            # Update (square-root form)
            y_t = observations[t]
            y_pred = self.model.observe(x_pred, u_t)
            innovation = y_t - y_pred

            # Innovation covariance via QR
            temp = np.vstack([
                (C @ L_P_pred).T,
                self._L_R.T
            ])
            _, L_S_T = np.linalg.qr(temp, mode='reduced')
            L_S = L_S_T.T
            for i in range(n_obs):
                if L_S[i, i] < 0:
                    L_S[i, :] *= -1

            S = L_S @ L_S.T

            # Kalman gain: K = P_pred @ C.T @ inv(S)
            # P_pred @ C.T is (n_states, n_obs), we need to solve S @ K.T = (P_pred @ C.T).T
            P_pred_CT = L_P_pred @ L_P_pred.T @ C.T  # (n_states, n_obs)
            K = solve_triangular(
                L_S.T,
                solve_triangular(L_S, P_pred_CT.T, lower=True),
                lower=False
            ).T

            # State update
            x = x_pred + K @ innovation

            # Covariance update (Joseph form with square root)
            I_KC = np.eye(n_states) - K @ C
            temp = np.vstack([
                (I_KC @ L_P_pred).T,
                (K @ self._L_R).T
            ])
            _, L_P_T = np.linalg.qr(temp, mode='reduced')
            L_P = L_P_T.T
            for i in range(n_states):
                if L_P[i, i] < 0:
                    L_P[i, :] *= -1

            P = L_P @ L_P.T

            # Store
            filtered_states[t] = x
            filtered_covs[t] = P
            innovations[t] = innovation
            innovation_covs[t] = S
            kalman_gains[t] = K

            # Log-likelihood
            log_likelihood += self._log_likelihood_contribution(innovation, L_S)

        return KalmanResult(
            filtered_states=filtered_states,
            filtered_covs=filtered_covs,
            predicted_states=predicted_states,
            predicted_covs=predicted_covs,
            log_likelihood=log_likelihood,
            innovations=innovations,
            innovation_covs=innovation_covs,
            kalman_gains=kalman_gains,
        )

    def _log_likelihood_contribution(
        self,
        innovation: NDArray[np.float64],
        L_S: NDArray[np.float64],
    ) -> float:
        """Compute log-likelihood using Cholesky factor."""
        n = len(innovation)

        # log|S| = 2 * sum(log(diag(L_S)))
        logdet = 2 * np.sum(np.log(np.abs(np.diag(L_S))))

        # Mahalanobis distance using Cholesky solve
        v = solve_triangular(L_S, innovation, lower=True)
        mahal = v @ v

        return -0.5 * (n * np.log(2 * np.pi) + logdet + mahal)
