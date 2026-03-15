"""
Pricing conventions dataclass.

PricingConventions bundles the default model, volatility type, and day count
convention that apply to a specific instrument class in a given currency.

This enables convention-driven model selection (Strategy pattern injection),
where the instrument knows its default conventions and pricers can query them.

Note:
    The get_*_conventions() factory functions that instantiate specific models
    are in quantpricer.engine.pricing.conventions to maintain proper architectural
    layering (they import from models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Type

from quantpricer.core.enums import DayCountConvention, VolType

if TYPE_CHECKING:
    from quantpricer.core_engine.models.protocols import OptionModel


@dataclass(frozen=True)
class PricingConventions:
    """
    Convention bundle for pricing an instrument.

    Attributes:
        model_class: Default model class (implements OptionModel protocol)
        vol_type: Volatility type (LOGNORMAL, NORMAL, SHIFTED_LOGNORMAL)
        day_count: Day count convention for year fractions
        shift: Shift parameter for shifted lognormal models (default 0.0)

    Example:
        >>> # Get conventions from factory functions
        >>> from quantpricer.core_engine.engine.pricing.conventions import get_swaption_conventions
        >>> conv = get_swaption_conventions(Currency.EUR)
        >>> model = conv.create_model(forward=0.02, strike=0.02, vol=0.005, time=1.0)
    """
    model_class: Type["OptionModel"]
    vol_type: VolType
    day_count: DayCountConvention
    shift: float = 0.0

    def create_model(self, **kwargs) -> "OptionModel":
        """
        Instantiate the model with optional overrides.

        Args:
            **kwargs: Arguments passed to model constructor

        Returns:
            Model instance
        """
        return self.model_class(**kwargs)
