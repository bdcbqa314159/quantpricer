"""
Display representation utilities for QuantPricer objects.

Provides compact and detailed string representations via ReprMixin,
along with helper functions for formatting financial values.

This module contains:
- ReprMixin: Mixin class for consistent __repr__ and __str__
- format_number: Format numbers with appropriate precision
- format_rate: Format rates as percentages
- format_currency: Format currency amounts

Usage:
    >>> from quantpricer.core.repr import ReprMixin
    >>>
    >>> @dataclass
    >>> class MyInstrument(ReprMixin):
    ...     notional: float
    ...     rate: float
    ...     _repr_fields_compact = ('notional', 'rate')
    >>>
    >>> inst = MyInstrument(notional=1000000, rate=0.05)
    >>> repr(inst)  # Compact: MyInstrument(notional=1.00M, rate=5.00%)
    >>> str(inst)   # Detailed multi-line output
"""

from __future__ import annotations

import threading
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, TYPE_CHECKING, runtime_checkable


# =============================================================================
# Field Formatters
# =============================================================================

@runtime_checkable
class FieldFormatter(Protocol):
    """Protocol for custom field formatters."""

    def format(self, value: Any, compact: bool = True) -> str:
        """
        Format a value for display.

        Args:
            value: The value to format
            compact: If True, use compact format; else detailed format

        Returns:
            Formatted string
        """
        ...  # pragma: no cover


# Global registry for custom field formatters
_field_formatters: Dict[str, FieldFormatter | Callable[[Any, bool], str]] = {}
_formatters_lock = threading.Lock()


def register_formatter(
    field_name: str,
    formatter: FieldFormatter | Callable[[Any, bool], str],
) -> None:
    """
    Register a custom formatter for a field name.

    The formatter will be used by ReprMixin for any field matching the name.

    Args:
        field_name: Name of the field to format
        formatter: Either a FieldFormatter instance or a callable(value, compact) -> str

    Example:
        >>> def format_isin(value: str, compact: bool) -> str:
        ...     return value if compact else f"ISIN: {value}"
        >>> register_formatter("isin", format_isin)
    """
    with _formatters_lock:
        _field_formatters[field_name] = formatter


def unregister_formatter(field_name: str) -> bool:
    """
    Unregister a custom formatter for a field name.

    Args:
        field_name: Name of the field

    Returns:
        True if a formatter was removed, False if none existed
    """
    with _formatters_lock:
        if field_name in _field_formatters:
            del _field_formatters[field_name]
            return True
        return False


def get_formatter(field_name: str) -> FieldFormatter | Callable[[Any, bool], str] | None:
    """
    Get the registered formatter for a field name.

    Args:
        field_name: Name of the field

    Returns:
        The formatter if registered, None otherwise
    """
    with _formatters_lock:
        return _field_formatters.get(field_name)


def clear_formatters() -> None:
    """Clear all registered formatters."""
    with _formatters_lock:
        _field_formatters.clear()


class ReprMixin:
    """
    Mixin providing compact and detailed string representations.

    Subclasses can customize representation by setting class attributes:
    - _repr_fields_compact: Tuple of field names for compact __repr__
    - _repr_fields_detailed: Tuple of field names for detailed __str__
    - _repr_max_items: Max items to show in lists/dicts (default: 5)
    - _repr_precision: Float precision (default: 6)

    Or by implementing the _repr_fields() method for dynamic field selection.

    Example:
        >>> @dataclass
        >>> class Swaption(InstrumentBase, ReprMixin):
        ...     _repr_fields_compact = ('currency', 'expiry', 'strike', 'option_type')
        ...     _repr_fields_detailed = ('currency', 'expiry', 'strike', 'option_type',
        ...                               'underlying_tenor', 'notional')
        >>>
        >>> swaption = Swaption(currency='EUR', expiry=date(2025, 6, 15), strike=0.025, ...)
        >>> repr(swaption)
        'Swaption(ccy=EUR, expiry=2025-06-15, strike=2.50%, type=PAYER)'
        >>> print(swaption)
        Swaption:
          currency: EUR
          expiry: 2025-06-15
          strike: 2.50%
          option_type: PAYER
          underlying_tenor: 10Y
          notional: 10,000,000.00
    """

    # Subclasses can override these to control representation
    _repr_fields_compact: Optional[Tuple[str, ...]] = None
    _repr_fields_detailed: Optional[Tuple[str, ...]] = None
    _repr_max_items: int = 5
    _repr_precision: int = 6
    _repr_max_depth: int = 3  # Max recursion depth for nested objects

    # Field name mappings for compact repr
    _repr_short_names: dict = {
        "coupon_rate": "coupon",
        "maturity_date": "maturity",
        "valuation_date": "val_date",
        "expiry_date": "expiry",
        "strike_price": "strike",
        "option_type": "type",
        "discount_factor": "df",
        "yield_to_maturity": "ytm",
        "currency": "ccy",
        "underlying_tenor": "tenor",
        "forward_rate": "fwd",
        "notional_amount": "notional",
        "settlement_date": "settle",
        "effective_date": "eff_date",
        "termination_date": "term_date",
        "fixing_date": "fixing",
        "payment_date": "payment",
    }

    # Fields that should be formatted as rates (percentages)
    _repr_rate_fields: set = {
        "coupon_rate",
        "rate",
        "spread",
        "yield_to_maturity",
        "ytm",
        "strike",
        "strike_price",
        "forward_rate",
        "swap_rate",
        "fixed_rate",
        "float_spread",
        "discount_rate",
        "repo_rate",
        "funding_rate",
        "hazard_rate",
        "recovery_rate",
        "par_spread",
        "z_spread",
        "oas",
        "vol",
        "volatility",
        "implied_vol",
    }

    def __repr__(self) -> str:
        """Compact one-line representation."""
        return self._repr_compact()

    def __str__(self) -> str:
        """Detailed multi-line representation."""
        return self._repr_detailed()

    def repr(self, compact: bool = True) -> str:
        """
        Get string representation.

        Args:
            compact: If True, return one-line repr; if False, detailed multi-line

        Returns:
            String representation
        """
        return self._repr_compact() if compact else self._repr_detailed()

    def _repr_compact(self) -> str:
        """Generate compact one-line representation."""
        class_name = self.__class__.__name__
        field_values = self._get_repr_fields(compact=True)

        if not field_values:
            return f"{class_name}()"

        parts = []
        for name, value in field_values:
            formatted = self._format_value_compact(value, name)
            short_name = self._get_short_name(name)
            parts.append(f"{short_name}={formatted}")

        return f"{class_name}({', '.join(parts)})"

    def _repr_detailed(self, depth: int = 0) -> str:
        """Generate detailed multi-line representation.

        Args:
            depth: Current recursion depth (to prevent stack overflow)
        """
        class_name = self.__class__.__name__

        # Check depth limit
        if depth >= self._repr_max_depth:
            return f"{class_name}: <max depth reached>"

        field_values = self._get_repr_fields(compact=False)

        if not field_values:
            return f"{class_name}: (empty)"

        lines = [f"{class_name}:"]
        max_name_len = max(len(name) for name, _ in field_values)

        for name, value in field_values:
            formatted = self._format_value_detailed(value, name, indent=2, depth=depth)
            # Align values for readability
            padding = " " * (max_name_len - len(name))
            lines.append(f"  {name}:{padding} {formatted}")

        return "\n".join(lines)

    def _get_repr_fields(self, compact: bool = True) -> List[Tuple[str, Any]]:
        """
        Get fields for representation.

        Order of precedence:
        1. _repr_fields_compact/_repr_fields_detailed if defined
        2. _repr_fields() method if defined (for dynamic selection)
        3. Dataclass fields if applicable
        4. __dict__ items (excluding private attributes)
        """
        field_names = None

        # Check for explicit field list
        if compact and self._repr_fields_compact:
            field_names = self._repr_fields_compact
        elif not compact and self._repr_fields_detailed:
            field_names = self._repr_fields_detailed
        elif hasattr(self, "_repr_fields") and callable(getattr(self, "_repr_fields")):
            field_names = self._repr_fields()

        if field_names:
            return [
                (name, self._get_field_value(name))
                for name in field_names
                if self._get_field_value(name) is not None or not compact
            ]

        # Fall back to dataclass fields or __dict__
        if is_dataclass(self) and not isinstance(self, type):
            all_fields = [(f.name, getattr(self, f.name)) for f in fields(self)]
        elif hasattr(self, "__dict__"):
            all_fields = [
                (k, v) for k, v in self.__dict__.items() if not k.startswith("_")
            ]
        else:
            return []  # pragma: no cover

        # For compact mode, filter out None values and limit fields
        if compact:
            all_fields = [(k, v) for k, v in all_fields if v is not None]
            # Limit to first 6 fields for compact repr
            all_fields = all_fields[:6]

        return all_fields

    def _get_field_value(self, name: str) -> Any:
        """Get field value, supporting both attributes and properties."""
        try:
            return getattr(self, name, None)
        except Exception:
            return None

    def _get_short_name(self, name: str) -> str:
        """Convert field name to short form for compact repr."""
        return self._repr_short_names.get(name, name)

    def _is_rate_field(self, name: str) -> bool:
        """Check if field should be formatted as a rate (percentage)."""
        return name in self._repr_rate_fields

    def _format_value_compact(self, value: Any, field_name: str = "", depth: int = 0) -> str:
        """Format value for compact representation.

        Args:
            value: Value to format
            field_name: Name of the field (for context-aware formatting)
            depth: Current recursion depth (to prevent stack overflow)
        """
        if value is None:
            return "None"

        # Check depth limit
        if depth >= self._repr_max_depth:
            return f"<{type(value).__name__}...>"

        # Check for custom formatter
        if field_name:
            formatter = get_formatter(field_name)
            if formatter is not None:
                if isinstance(formatter, FieldFormatter):
                    return formatter.format(value, compact=True)
                else:
                    return formatter(value, True)

        # Rates/percentages
        if self._is_rate_field(field_name) and isinstance(value, (int, float)):
            return format_rate(value)

        # Dates
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d %H:%M")
        if isinstance(value, date):
            return value.isoformat()

        # Enums
        if isinstance(value, Enum):
            return value.name

        # Booleans
        if isinstance(value, bool):
            return str(value)

        # Floats
        if isinstance(value, float):
            return format_number(value, precision=2)

        # Integers
        if isinstance(value, int):
            if abs(value) >= 1_000_000:
                return format_number(float(value), precision=2)
            elif abs(value) >= 1_000:
                return f"{value:,}"
            return str(value)

        # Decimals
        if isinstance(value, Decimal):
            return str(value)

        # Sequences
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return "[]"
            if len(value) > self._repr_max_items:
                return f"[{len(value)} items]"
            # Show first few items
            items = [self._format_value_compact(v, depth=depth + 1) for v in value[: self._repr_max_items]]
            return f"[{', '.join(items)}]"

        # Dicts
        if isinstance(value, dict):
            if len(value) == 0:
                return "{}"
            if len(value) > self._repr_max_items:
                return f"{{{len(value)} items}}"
            return str(value)

        # Strings
        if isinstance(value, str):
            if len(value) > 25:
                return f"'{value[:22]}...'"
            return f"'{value}'"

        # Objects with their own repr
        if hasattr(value, "__class__") and not isinstance(
            value, (str, int, float, bool, type(None))
        ):
            class_name = value.__class__.__name__
            return f"<{class_name}>"

        return str(value)  # pragma: no cover

    def _format_value_detailed(
        self,
        value: Any,
        field_name: str = "",
        indent: int = 0,
        depth: int = 0,
    ) -> str:
        """Format value for detailed representation.

        Args:
            value: Value to format
            field_name: Name of the field (for context-aware formatting)
            indent: Current indentation level
            depth: Current recursion depth (to prevent stack overflow)
        """
        if value is None:
            return "None"

        # Check depth limit to prevent infinite recursion
        if depth >= self._repr_max_depth:
            return f"<{type(value).__name__}...>"

        # Check for custom formatter
        if field_name:
            formatter = get_formatter(field_name)
            if formatter is not None:
                if isinstance(formatter, FieldFormatter):
                    return formatter.format(value, compact=False)
                else:
                    return formatter(value, False)

        # Rates/percentages - more precision in detailed view
        if self._is_rate_field(field_name) and isinstance(value, (int, float)):
            return format_rate(value, precision=4)

        # Dates
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(value, date):
            return value.isoformat()

        # Enums - show both name and value
        if isinstance(value, Enum):
            return f"{value.name}"

        # Floats - more precision
        if isinstance(value, float):
            return format_number(value, precision=4, use_thousands=True)

        # Integers
        if isinstance(value, int):
            return f"{value:,}"

        # Nested objects with ReprMixin
        if isinstance(value, ReprMixin):
            nested = value._repr_detailed(depth=depth + 1)
            lines = nested.split("\n")
            prefix = " " * (indent + 2)
            return "\n" + "\n".join(prefix + line for line in lines)

        # Dataclasses (without ReprMixin)
        if is_dataclass(value) and not isinstance(value, type):
            lines = []
            for f in fields(value):
                fval = getattr(value, f.name)
                fstr = self._format_value_detailed(fval, f.name, indent, depth + 1)
                lines.append(f"{f.name}: {fstr}")
            prefix = " " * (indent + 2)
            return "\n" + "\n".join(prefix + line for line in lines)

        # Sequences
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return "[]"
            if len(value) <= self._repr_max_items:
                items = [
                    self._format_value_detailed(v, "", indent, depth + 1) for v in value
                ]
                return f"[{', '.join(items)}]"
            else:
                return f"[{len(value)} items]"

        # Dicts
        if isinstance(value, dict):
            if len(value) == 0:
                return "{}"
            if len(value) <= self._repr_max_items * 2:
                items = [f"{k}: {self._format_value_compact(v, depth=depth + 1)}" for k, v in value.items()]
                return "{" + ", ".join(items) + "}"
            return f"{{{len(value)} items}}"

        # Strings
        if isinstance(value, str):
            if len(value) > 50:
                return f"'{value[:47]}...'"
            return f"'{value}'"

        return str(value)


# =============================================================================
# Helper Functions
# =============================================================================


def format_number(
    value: float,
    precision: int = 2,
    use_thousands: bool = True,
    use_suffix: bool = True,
) -> str:
    """
    Format a number for display.

    Args:
        value: The number to format
        precision: Decimal places
        use_thousands: Use thousand separators for smaller numbers
        use_suffix: Use B/M/K suffixes for large numbers

    Returns:
        Formatted string

    Examples:
        >>> format_number(1234567890)
        '1.23B'
        >>> format_number(1234567)
        '1.23M'
        >>> format_number(1234.56)
        '1,234.56'
        >>> format_number(0.001234)
        '0.001234'
    """
    if value is None:
        return "None"

    abs_val = abs(value)

    if use_suffix:
        if abs_val >= 1e12:
            return f"{value / 1e12:.{precision}f}T"
        elif abs_val >= 1e9:
            return f"{value / 1e9:.{precision}f}B"
        elif abs_val >= 1e6:
            return f"{value / 1e6:.{precision}f}M"
        elif abs_val >= 1e3 and use_thousands:
            return f"{value:,.{precision}f}"

    if abs_val >= 1:
        if use_thousands:
            return f"{value:,.{precision}f}"
        return f"{value:.{precision}f}"
    elif abs_val >= 1e-6:
        # Small numbers - show more precision
        return f"{value:.{max(precision, 6)}g}"
    elif abs_val == 0:
        return "0.00"
    else:
        # Very small numbers - use scientific notation
        return f"{value:.{precision}e}"


def format_rate(value: float, precision: int = 2) -> str:
    """
    Format a rate as percentage.

    Args:
        value: Rate as decimal (0.05 = 5%)
        precision: Decimal places for percentage

    Returns:
        Formatted percentage string

    Examples:
        >>> format_rate(0.05)
        '5.00%'
        >>> format_rate(0.0525, precision=3)
        '5.250%'
        >>> format_rate(-0.001)
        '-0.10%'
    """
    if value is None:
        return "None"
    return f"{value * 100:.{precision}f}%"


def format_currency(
    value: float,
    currency: str = "",
    precision: int = 2,
) -> str:
    """
    Format a currency amount.

    Args:
        value: Amount
        currency: Currency code (e.g., 'USD', 'EUR')
        precision: Decimal places

    Returns:
        Formatted currency string

    Examples:
        >>> format_currency(1234567.89, 'USD')
        'USD 1,234,567.89'
        >>> format_currency(1234567890, 'EUR')
        'EUR 1.23B'
    """
    if value is None:
        return "None"

    formatted = format_number(value, precision=precision, use_thousands=True)
    if currency:
        return f"{currency} {formatted}"
    return formatted


def format_date(value: date) -> str:
    """
    Format a date consistently.

    Args:
        value: Date to format

    Returns:
        ISO format date string

    Examples:
        >>> format_date(date(2025, 6, 15))
        '2025-06-15'
    """
    if value is None:
        return "None"
    return value.isoformat()


def format_tenor(years: float) -> str:
    """
    Format a tenor in years to standard notation.

    Args:
        years: Tenor in years

    Returns:
        Formatted tenor string

    Examples:
        >>> format_tenor(0.25)
        '3M'
        >>> format_tenor(1.5)
        '18M'
        >>> format_tenor(5.0)
        '5Y'
        >>> format_tenor(10.0)
        '10Y'
    """
    if years is None:
        return "None"

    months = int(years * 12)

    if months < 12:
        return f"{months}M"
    elif months % 12 == 0:
        return f"{months // 12}Y"
    else:
        return f"{months}M"


def parse_tenor(tenor: str) -> float:
    """
    Parse a tenor string to time in years.

    This is the inverse of format_tenor().

    Args:
        tenor: Tenor string (e.g., "ON", "TN", "1D", "1W", "3M", "1Y", "18M")

    Returns:
        Time in years

    Examples:
        >>> parse_tenor("ON")
        0.00273972602739726  # 1/365
        >>> parse_tenor("3M")
        0.25
        >>> parse_tenor("1Y")
        1.0
        >>> parse_tenor("18M")
        1.5
    """
    tenor = tenor.upper().strip()

    # Special overnight/tomorrow-next tenors
    if tenor in ("ON", "O/N", "OVERNIGHT"):
        return 1 / 365.0  # 1 day

    if tenor in ("TN", "T/N", "TOM/NEXT"):
        return 2 / 365.0  # 2 days

    if tenor in ("SN", "S/N", "SPOT/NEXT"):
        return 3 / 365.0  # 3 days (T+2 + 1)

    if tenor.endswith("D"):
        days = int(tenor[:-1])
        return days / 365.0

    if tenor.endswith("W"):
        weeks = int(tenor[:-1])
        return weeks * 7 / 365.0

    if tenor.endswith("M"):
        months = int(tenor[:-1])
        return months / 12.0

    if tenor.endswith("Y"):
        years = float(tenor[:-1])
        return years

    raise ValueError(f"Cannot parse tenor: {tenor}")


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Main class
    "ReprMixin",
    # Formatters
    "FieldFormatter",
    "register_formatter",
    "unregister_formatter",
    "get_formatter",
    "clear_formatters",
    # Format functions
    "format_number",
    "format_rate",
    "format_currency",
    "format_date",
    "format_tenor",
    "parse_tenor",
]
