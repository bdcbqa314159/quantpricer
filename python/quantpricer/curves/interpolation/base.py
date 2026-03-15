"""
Base interpolator protocol and abstract class.

Provides the interface all interpolators must implement.
"""

from abc import ABC, abstractmethod
from typing import Protocol, Sequence, runtime_checkable

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.exceptions import CurveError


# Default extrapolation methods for short and long ends
DEFAULT_SHORT_END_EXTRAPOLATION = ExtrapolationMethod.FLAT
DEFAULT_LONG_END_EXTRAPOLATION = ExtrapolationMethod.FLAT


@runtime_checkable
class InterpolatorProtocol(Protocol):
    """
    Protocol for interpolation.

    Any class implementing this protocol can interpolate values
    between known data points. This enables swapping implementations
    based on smoothness requirements, curve shape, or performance.

    Example:
        >>> interp: InterpolatorProtocol = LinearInterpolator(x, y)
        >>> value = interp(0.5)
        >>> deriv = interp.derivative(0.5)
    """

    @property
    def x_min(self) -> float:
        """Minimum x value in the interpolation domain."""
        ...

    @property
    def x_max(self) -> float:
        """Maximum x value in the interpolation domain."""
        ...

    def __call__(self, x: float) -> float:
        """Interpolate at point x."""
        ...

    def derivative(self, x: float) -> float:
        """Compute derivative at point x."""
        ...


@runtime_checkable
class DifferentiableInterpolatorProtocol(InterpolatorProtocol, Protocol):
    """
    Extended protocol for interpolators with higher-order derivatives.

    Adds support for arbitrary derivative order and integration.
    Only some interpolators (e.g., BSpline) implement these features.
    """

    def derivative(self, x: float, order: int = 1) -> float:
        """Compute derivative of given order at point x."""
        ...

    def integral(self, a: float, b: float) -> float:
        """Compute definite integral from a to b."""
        ...


class Interpolator(ABC):
    """
    Abstract base class for interpolators.

    All interpolation methods implement this interface and support
    configurable extrapolation at both short and long ends.

    Attributes:
        short_end_extrapolation: Extrapolation method for x < min(nodes)
        long_end_extrapolation: Extrapolation method for x > max(nodes)
    """

    def __init__(
        self,
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
    ):
        """
        Initialize base interpolator.

        Args:
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
        """
        self._short_end_extrapolation = short_end_extrapolation
        self._long_end_extrapolation = long_end_extrapolation

    @property
    def short_end_extrapolation(self) -> ExtrapolationMethod:
        """Extrapolation method at short end."""
        return self._short_end_extrapolation

    @property
    def long_end_extrapolation(self) -> ExtrapolationMethod:
        """Extrapolation method at long end."""
        return self._long_end_extrapolation

    @property
    @abstractmethod
    def x_min(self) -> float:
        """Minimum x value in the interpolation domain."""
        ...

    @property
    @abstractmethod
    def x_max(self) -> float:
        """Maximum x value in the interpolation domain."""
        ...

    @abstractmethod
    def _interpolate(self, x: float) -> float:
        """
        Core interpolation logic for points within bounds.

        Args:
            x: Point to interpolate (guaranteed to be within bounds)

        Returns:
            Interpolated value
        """
        ...

    @abstractmethod
    def _extrapolate_short(self, x: float) -> float:
        """
        Extrapolation at short end (x < x_min).

        Args:
            x: Point to extrapolate

        Returns:
            Extrapolated value
        """
        ...

    @abstractmethod
    def _extrapolate_long(self, x: float) -> float:
        """
        Extrapolation at long end (x > x_max).

        Args:
            x: Point to extrapolate

        Returns:
            Extrapolated value
        """
        ...

    def __call__(self, x: float) -> float:
        """
        Interpolate at point x.

        Handles extrapolation according to configured methods.

        Args:
            x: Point to interpolate

        Returns:
            Interpolated value

        Raises:
            CurveError: If extrapolation method is NONE and x is out of bounds
        """
        if x < self.x_min:
            if self._short_end_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point {x} is below curve domain [{self.x_min}, {self.x_max}]"
                )
            return self._extrapolate_short(x)
        elif x > self.x_max:
            if self._long_end_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point {x} is above curve domain [{self.x_min}, {self.x_max}]"
                )
            return self._extrapolate_long(x)
        else:
            return self._interpolate(x)

    @abstractmethod
    def derivative(self, x: float) -> float:
        """
        Get the derivative at point x.

        Args:
            x: Point for derivative

        Returns:
            Derivative value
        """
        ...
