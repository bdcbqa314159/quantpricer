"""
State space model representations.

Provides classes for representing linear and nonlinear state space models
used in filtering algorithms.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Union
import numpy as np
from numpy.typing import NDArray


@dataclass
class LinearStateSpace:
    """
    Linear state space model.

    Represents the system:
        x[t+1] = A @ x[t] + B @ u[t] + w[t],  w[t] ~ N(0, Q)
        y[t]   = C @ x[t] + D @ u[t] + v[t],  v[t] ~ N(0, R)

    where:
        x[t] is the state vector (n_states,)
        y[t] is the observation vector (n_obs,)
        u[t] is the control input (n_inputs,) - optional
        w[t] is process noise
        v[t] is observation noise

    Attributes:
        A: State transition matrix (n_states, n_states)
        C: Observation matrix (n_obs, n_states)
        Q: Process noise covariance (n_states, n_states)
        R: Observation noise covariance (n_obs, n_obs)
        B: Control input matrix (n_states, n_inputs) - optional
        D: Feedthrough matrix (n_obs, n_inputs) - optional
        x0: Initial state mean (n_states,) - optional
        P0: Initial state covariance (n_states, n_states) - optional

    Example:
        >>> # AR(1) model: x[t+1] = 0.9*x[t] + w[t], y[t] = x[t] + v[t]
        >>> model = LinearStateSpace(
        ...     A=np.array([[0.9]]),
        ...     C=np.array([[1.0]]),
        ...     Q=np.array([[0.1]]),
        ...     R=np.array([[0.5]]),
        ... )
    """
    A: NDArray[np.float64]  # State transition
    C: NDArray[np.float64]  # Observation matrix
    Q: NDArray[np.float64]  # Process noise covariance
    R: NDArray[np.float64]  # Observation noise covariance
    B: Optional[NDArray[np.float64]] = None  # Control input matrix
    D: Optional[NDArray[np.float64]] = None  # Feedthrough matrix
    x0: Optional[NDArray[np.float64]] = None  # Initial state mean
    P0: Optional[NDArray[np.float64]] = None  # Initial state covariance

    def __post_init__(self):
        """Validate dimensions and set defaults."""
        self.A = np.atleast_2d(self.A).astype(np.float64)
        self.C = np.atleast_2d(self.C).astype(np.float64)
        self.Q = np.atleast_2d(self.Q).astype(np.float64)
        self.R = np.atleast_2d(self.R).astype(np.float64)

        # Validate dimensions
        n_states = self.A.shape[0]
        if self.A.shape != (n_states, n_states):
            raise ValueError(f"A must be square, got shape {self.A.shape}")

        n_obs = self.C.shape[0]
        if self.C.shape[1] != n_states:
            raise ValueError(
                f"C has {self.C.shape[1]} columns but A has {n_states} states"
            )

        if self.Q.shape != (n_states, n_states):
            raise ValueError(f"Q must be ({n_states}, {n_states}), got {self.Q.shape}")

        if self.R.shape != (n_obs, n_obs):
            raise ValueError(f"R must be ({n_obs}, {n_obs}), got {self.R.shape}")

        # Set default initial conditions
        if self.x0 is None:
            self.x0 = np.zeros(n_states)
        else:
            self.x0 = np.atleast_1d(self.x0).astype(np.float64)

        if self.P0 is None:
            # Use steady-state covariance or identity
            self.P0 = np.eye(n_states)
        else:
            self.P0 = np.atleast_2d(self.P0).astype(np.float64)

    @property
    def n_states(self) -> int:
        """Number of state variables."""
        return self.A.shape[0]

    @property
    def n_obs(self) -> int:
        """Number of observations."""
        return self.C.shape[0]

    @property
    def n_inputs(self) -> int:
        """Number of control inputs."""
        if self.B is None:
            return 0
        return self.B.shape[1]

    def predict_state(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """
        Predict next state (without noise).

        Args:
            x: Current state
            u: Control input (optional)

        Returns:
            Predicted next state
        """
        x_next = self.A @ x
        if self.B is not None and u is not None:
            x_next = x_next + self.B @ u
        return x_next

    def observe(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """
        Compute expected observation (without noise).

        Args:
            x: Current state
            u: Control input (optional)

        Returns:
            Expected observation
        """
        y = self.C @ x
        if self.D is not None and u is not None:
            y = y + self.D @ u
        return y

    def simulate(
        self,
        n_steps: int,
        x0: Optional[NDArray[np.float64]] = None,
        u: Optional[NDArray[np.float64]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Simulate state and observation trajectories.

        Args:
            n_steps: Number of time steps
            x0: Initial state (uses model default if None)
            u: Control inputs (n_steps, n_inputs) or None
            rng: Random number generator

        Returns:
            (states, observations) arrays of shape (n_steps, n_states/n_obs)
        """
        if rng is None:
            rng = np.random.default_rng()

        if x0 is None:
            x0 = self.x0

        states = np.zeros((n_steps, self.n_states))
        observations = np.zeros((n_steps, self.n_obs))

        x = x0.copy()

        for t in range(n_steps):
            # Process noise
            w = rng.multivariate_normal(np.zeros(self.n_states), self.Q)

            # Control input
            u_t = u[t] if u is not None else None

            # State update
            x = self.predict_state(x, u_t) + w
            states[t] = x

            # Observation noise
            v = rng.multivariate_normal(np.zeros(self.n_obs), self.R)

            # Observation
            observations[t] = self.observe(x, u_t) + v

        return states, observations


@dataclass
class NonlinearStateSpace:
    """
    Nonlinear state space model.

    Represents the system:
        x[t+1] = f(x[t], u[t]) + w[t],  w[t] ~ N(0, Q)
        y[t]   = h(x[t], u[t]) + v[t],  v[t] ~ N(0, R)

    where f and h are (potentially) nonlinear functions.

    Attributes:
        f: State transition function f(x, u) -> x_next
        h: Observation function h(x, u) -> y
        Q: Process noise covariance (n_states, n_states)
        R: Observation noise covariance (n_obs, n_obs)
        n_states: Number of state variables
        n_obs: Number of observations
        f_jacobian: Jacobian of f with respect to x (optional, for EKF)
        h_jacobian: Jacobian of h with respect to x (optional, for EKF)
        x0: Initial state mean
        P0: Initial state covariance

    Example:
        >>> # Simple nonlinear model
        >>> def f(x, u):
        ...     return np.array([x[0] + 0.1 * np.sin(x[1]), x[1] * 0.95])
        >>> def h(x, u):
        ...     return np.array([x[0] ** 2])
        >>>
        >>> model = NonlinearStateSpace(
        ...     f=f, h=h,
        ...     Q=np.eye(2) * 0.01,
        ...     R=np.array([[0.1]]),
        ...     n_states=2, n_obs=1,
        ... )
    """
    f: Callable[[NDArray[np.float64], Optional[NDArray[np.float64]]], NDArray[np.float64]]
    h: Callable[[NDArray[np.float64], Optional[NDArray[np.float64]]], NDArray[np.float64]]
    Q: NDArray[np.float64]
    R: NDArray[np.float64]
    n_states: int
    n_obs: int
    f_jacobian: Optional[Callable[[NDArray[np.float64], Optional[NDArray[np.float64]]], NDArray[np.float64]]] = None
    h_jacobian: Optional[Callable[[NDArray[np.float64], Optional[NDArray[np.float64]]], NDArray[np.float64]]] = None
    x0: Optional[NDArray[np.float64]] = None
    P0: Optional[NDArray[np.float64]] = None

    def __post_init__(self):
        """Validate and set defaults."""
        self.Q = np.atleast_2d(self.Q).astype(np.float64)
        self.R = np.atleast_2d(self.R).astype(np.float64)

        if self.Q.shape != (self.n_states, self.n_states):
            raise ValueError(f"Q shape {self.Q.shape} doesn't match n_states={self.n_states}")

        if self.R.shape != (self.n_obs, self.n_obs):
            raise ValueError(f"R shape {self.R.shape} doesn't match n_obs={self.n_obs}")

        if self.x0 is None:
            self.x0 = np.zeros(self.n_states)
        else:
            self.x0 = np.atleast_1d(self.x0).astype(np.float64)

        if self.P0 is None:
            self.P0 = np.eye(self.n_states)
        else:
            self.P0 = np.atleast_2d(self.P0).astype(np.float64)

    def predict_state(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """Predict next state using nonlinear function."""
        return self.f(x, u)

    def observe(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
    ) -> NDArray[np.float64]:
        """Compute expected observation using nonlinear function."""
        return self.h(x, u)

    def get_f_jacobian(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        eps: float = 1e-7,
    ) -> NDArray[np.float64]:
        """
        Get Jacobian of f at x (uses finite differences if not provided).

        Args:
            x: State vector
            u: Control input
            eps: Finite difference step size

        Returns:
            Jacobian matrix (n_states, n_states)
        """
        if self.f_jacobian is not None:
            return self.f_jacobian(x, u)

        # Finite difference approximation
        n = len(x)
        J = np.zeros((n, n))
        f0 = self.f(x, u)

        for i in range(n):
            x_plus = x.copy()
            x_plus[i] += eps
            J[:, i] = (self.f(x_plus, u) - f0) / eps

        return J

    def get_h_jacobian(
        self,
        x: NDArray[np.float64],
        u: Optional[NDArray[np.float64]] = None,
        eps: float = 1e-7,
    ) -> NDArray[np.float64]:
        """
        Get Jacobian of h at x (uses finite differences if not provided).

        Args:
            x: State vector
            u: Control input
            eps: Finite difference step size

        Returns:
            Jacobian matrix (n_obs, n_states)
        """
        if self.h_jacobian is not None:
            return self.h_jacobian(x, u)

        # Finite difference approximation
        n = len(x)
        m = self.n_obs
        H = np.zeros((m, n))
        h0 = self.h(x, u)

        for i in range(n):
            x_plus = x.copy()
            x_plus[i] += eps
            H[:, i] = (self.h(x_plus, u) - h0) / eps

        return H

    def simulate(
        self,
        n_steps: int,
        x0: Optional[NDArray[np.float64]] = None,
        u: Optional[NDArray[np.float64]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Simulate state and observation trajectories.

        Args:
            n_steps: Number of time steps
            x0: Initial state
            u: Control inputs (n_steps, n_inputs) or None
            rng: Random number generator

        Returns:
            (states, observations) arrays
        """
        if rng is None:
            rng = np.random.default_rng()

        if x0 is None:
            x0 = self.x0

        states = np.zeros((n_steps, self.n_states))
        observations = np.zeros((n_steps, self.n_obs))

        x = x0.copy()

        for t in range(n_steps):
            w = rng.multivariate_normal(np.zeros(self.n_states), self.Q)
            u_t = u[t] if u is not None else None

            x = self.predict_state(x, u_t) + w
            states[t] = x

            v = rng.multivariate_normal(np.zeros(self.n_obs), self.R)
            observations[t] = self.observe(x, u_t) + v

        return states, observations
