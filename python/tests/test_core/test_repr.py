"""Tests for ReprMixin and formatting utilities."""

import pytest
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from quantpricer.core.repr import (
    ReprMixin,
    FieldFormatter,
    register_formatter,
    unregister_formatter,
    get_formatter,
    clear_formatters,
    format_number,
    format_rate,
    format_currency,
    format_date,
    format_tenor,
)


class TestFormatNumber:
    """Test format_number function."""

    def test_billions(self):
        """Test formatting billions."""
        assert format_number(1_234_567_890) == "1.23B"
        assert format_number(5_000_000_000) == "5.00B"

    def test_millions(self):
        """Test formatting millions."""
        assert format_number(1_234_567) == "1.23M"
        assert format_number(50_000_000) == "50.00M"

    def test_thousands(self):
        """Test formatting thousands with separators."""
        assert format_number(1_234.56) == "1,234.56"
        assert format_number(999_999.99) == "999,999.99"

    def test_small_numbers(self):
        """Test formatting small numbers."""
        assert format_number(0.001234) == "0.001234"
        assert format_number(0.0) == "0.00"

    def test_precision(self):
        """Test custom precision."""
        assert format_number(1_234_567, precision=3) == "1.235M"
        assert format_number(1_234.5678, precision=4) == "1,234.5678"

    def test_negative(self):
        """Test negative numbers."""
        assert format_number(-1_000_000) == "-1.00M"
        assert format_number(-1_234.56) == "-1,234.56"

    def test_none(self):
        """Test None input."""
        assert format_number(None) == "None"


class TestFormatRate:
    """Test format_rate function."""

    def test_basic_rate(self):
        """Test basic rate formatting."""
        assert format_rate(0.05) == "5.00%"
        assert format_rate(0.0525) == "5.25%"

    def test_precision(self):
        """Test custom precision."""
        assert format_rate(0.0525, precision=3) == "5.250%"
        assert format_rate(0.05, precision=4) == "5.0000%"

    def test_negative_rate(self):
        """Test negative rates."""
        assert format_rate(-0.001) == "-0.10%"

    def test_zero_rate(self):
        """Test zero rate."""
        assert format_rate(0.0) == "0.00%"

    def test_none(self):
        """Test None input."""
        assert format_rate(None) == "None"


class TestFormatCurrency:
    """Test format_currency function."""

    def test_with_currency_code(self):
        """Test formatting with currency code."""
        assert format_currency(1_234_567.89, "USD") == "USD 1.23M"
        assert format_currency(1_234.56, "EUR") == "EUR 1,234.56"

    def test_without_currency_code(self):
        """Test formatting without currency code."""
        assert format_currency(1_234_567.89) == "1.23M"

    def test_none(self):
        """Test None input."""
        assert format_currency(None) == "None"


class TestFormatDate:
    """Test format_date function."""

    def test_basic_date(self):
        """Test basic date formatting."""
        assert format_date(date(2025, 6, 15)) == "2025-06-15"
        assert format_date(date(2030, 1, 1)) == "2030-01-01"

    def test_none(self):
        """Test None input."""
        assert format_date(None) == "None"


class TestFormatTenor:
    """Test format_tenor function."""

    def test_months(self):
        """Test tenor in months."""
        assert format_tenor(0.25) == "3M"
        assert format_tenor(0.5) == "6M"
        assert format_tenor(0.75) == "9M"

    def test_years(self):
        """Test tenor in years."""
        assert format_tenor(1.0) == "1Y"
        assert format_tenor(5.0) == "5Y"
        assert format_tenor(10.0) == "10Y"

    def test_mixed(self):
        """Test mixed months and years."""
        assert format_tenor(1.5) == "18M"
        assert format_tenor(2.5) == "30M"

    def test_none(self):
        """Test None input."""
        assert format_tenor(None) == "None"


class TestParseTenor:
    """Test parse_tenor function."""

    def test_parse_overnight(self):
        """Test parsing overnight tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("ON") == pytest.approx(1 / 365.0)
        assert parse_tenor("O/N") == pytest.approx(1 / 365.0)
        assert parse_tenor("OVERNIGHT") == pytest.approx(1 / 365.0)

    def test_parse_tom_next(self):
        """Test parsing tom/next tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("TN") == pytest.approx(2 / 365.0)
        assert parse_tenor("T/N") == pytest.approx(2 / 365.0)
        assert parse_tenor("TOM/NEXT") == pytest.approx(2 / 365.0)

    def test_parse_spot_next(self):
        """Test parsing spot/next tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("SN") == pytest.approx(3 / 365.0)
        assert parse_tenor("S/N") == pytest.approx(3 / 365.0)
        assert parse_tenor("SPOT/NEXT") == pytest.approx(3 / 365.0)

    def test_parse_days(self):
        """Test parsing day tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("7D") == pytest.approx(7 / 365.0)
        assert parse_tenor("30D") == pytest.approx(30 / 365.0)
        assert parse_tenor("90D") == pytest.approx(90 / 365.0)

    def test_parse_weeks(self):
        """Test parsing week tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("1W") == pytest.approx(7 / 365.0)
        assert parse_tenor("2W") == pytest.approx(14 / 365.0)
        assert parse_tenor("4W") == pytest.approx(28 / 365.0)

    def test_parse_months(self):
        """Test parsing month tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("3M") == pytest.approx(0.25)
        assert parse_tenor("6M") == pytest.approx(0.5)
        assert parse_tenor("12M") == pytest.approx(1.0)
        assert parse_tenor("18M") == pytest.approx(1.5)

    def test_parse_years(self):
        """Test parsing year tenors."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("1Y") == pytest.approx(1.0)
        assert parse_tenor("5Y") == pytest.approx(5.0)
        assert parse_tenor("10Y") == pytest.approx(10.0)
        assert parse_tenor("30Y") == pytest.approx(30.0)

    def test_parse_case_insensitive(self):
        """Test parsing is case insensitive."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("3m") == parse_tenor("3M")
        assert parse_tenor("1y") == parse_tenor("1Y")
        assert parse_tenor("on") == parse_tenor("ON")

    def test_parse_with_whitespace(self):
        """Test parsing strips whitespace."""
        from quantpricer.core.repr import parse_tenor

        assert parse_tenor("  3M  ") == pytest.approx(0.25)
        assert parse_tenor("1Y  ") == pytest.approx(1.0)

    def test_parse_invalid_raises(self):
        """Test invalid tenor raises ValueError."""
        from quantpricer.core.repr import parse_tenor

        with pytest.raises(ValueError):
            parse_tenor("INVALID")

        with pytest.raises(ValueError):
            parse_tenor("XYZ")


class TestFormatNumberEdgeCases:
    """Test format_number edge cases."""

    def test_trillions(self):
        """Test formatting trillions."""
        assert format_number(1_234_567_890_123) == "1.23T"
        assert format_number(5_000_000_000_000) == "5.00T"

    def test_very_small_numbers(self):
        """Test very small numbers use scientific notation."""
        result = format_number(1e-10)
        assert "e" in result.lower()

    def test_no_suffix(self):
        """Test disabling suffix."""
        result = format_number(1_000_000, use_suffix=False, use_thousands=True)
        assert "1,000,000" in result
        assert "M" not in result

    def test_no_thousands(self):
        """Test disabling thousands separator."""
        result = format_number(1234.56, use_suffix=False, use_thousands=False)
        assert "," not in result

    def test_moderate_numbers(self):
        """Test numbers between 1 and 1000."""
        result = format_number(123.456, precision=2)
        assert result == "123.46"


class TestReprMixinFallback:
    """Test ReprMixin fallback behavior."""

    def test_no_fields_compact(self):
        """Test empty compact repr."""
        @dataclass(repr=False)
        class Empty(ReprMixin):
            pass

        obj = Empty()
        repr_str = repr(obj)
        assert "Empty()" in repr_str

    def test_no_fields_detailed(self):
        """Test empty detailed repr."""
        @dataclass(repr=False)
        class Empty(ReprMixin):
            pass

        obj = Empty()
        str_out = str(obj)
        assert "Empty:" in str_out
        assert "empty" in str_out.lower()

    def test_boolean_formatting(self):
        """Test boolean value formatting."""
        @dataclass(repr=False)
        class WithBool(ReprMixin):
            flag: bool

        obj = WithBool(flag=True)
        repr_str = repr(obj)
        assert "True" in repr_str

        obj = WithBool(flag=False)
        repr_str = repr(obj)
        assert "False" in repr_str

    def test_decimal_formatting(self):
        """Test Decimal value formatting."""
        @dataclass(repr=False)
        class WithDecimal(ReprMixin):
            value: Decimal

        obj = WithDecimal(value=Decimal("123.456"))
        repr_str = repr(obj)
        assert "123.456" in repr_str

    def test_datetime_formatting(self):
        """Test datetime formatting."""
        from datetime import datetime

        @dataclass(repr=False)
        class WithDatetime(ReprMixin):
            ts: datetime

        obj = WithDatetime(ts=datetime(2024, 6, 15, 10, 30))
        repr_str = repr(obj)
        assert "2024-06-15" in repr_str

    def test_large_integer_formatting(self):
        """Test large integer formatting."""
        @dataclass(repr=False)
        class WithLargeInt(ReprMixin):
            big: int
            medium: int
            small: int

        obj = WithLargeInt(big=1_500_000, medium=1_500, small=15)
        repr_str = repr(obj)
        # Large int should be formatted with suffix
        assert "1.50M" in repr_str or "1,500,000" in repr_str
        # Medium should have thousands separator
        assert "1,500" in repr_str
        # Small should be plain
        assert "15" in repr_str

    def test_object_class_name(self):
        """Test object formatting shows class name."""
        @dataclass(repr=False)
        class Container(ReprMixin):
            inner: object

        class CustomObject:
            pass

        obj = Container(inner=CustomObject())
        repr_str = repr(obj)
        assert "<CustomObject>" in repr_str

    def test_dynamic_repr_fields_method(self):
        """Test _repr_fields() method for dynamic selection."""
        @dataclass(repr=False)
        class Dynamic(ReprMixin):
            a: int
            b: int
            c: int

            def _repr_fields(self):
                return ('a', 'b')  # Dynamically select fields

        obj = Dynamic(a=1, b=2, c=3)
        repr_str = repr(obj)

        assert "a=" in repr_str
        assert "b=" in repr_str
        # c should not appear in dynamic selection
        assert "c=" not in repr_str

    def test_non_dataclass_with_dict(self):
        """Test non-dataclass object with __dict__."""
        class Regular(ReprMixin):
            def __init__(self, x, y):
                self.x = x
                self.y = y
                self._private = "hidden"

        obj = Regular(x=10, y=20)
        repr_str = repr(obj)

        assert "Regular" in repr_str
        assert "x=" in repr_str
        assert "y=" in repr_str
        # Private should be hidden
        assert "_private" not in repr_str

    def test_tuple_formatting(self):
        """Test tuple is formatted like list."""
        @dataclass(repr=False)
        class WithTuple(ReprMixin):
            coords: tuple

        obj = WithTuple(coords=(1, 2, 3))
        repr_str = repr(obj)
        assert "[1, 2, 3]" in repr_str

    def test_empty_list(self):
        """Test empty list formatting."""
        @dataclass(repr=False)
        class WithEmptyList(ReprMixin):
            items: list

        obj = WithEmptyList(items=[])
        repr_str = repr(obj)
        assert "[]" in repr_str

    def test_empty_dict(self):
        """Test empty dict formatting."""
        @dataclass(repr=False)
        class WithEmptyDict(ReprMixin):
            data: dict

        obj = WithEmptyDict(data={})
        repr_str = repr(obj)
        assert "{}" in repr_str


class Currency(Enum):
    """Test currency enum."""
    USD = "USD"
    EUR = "EUR"


@dataclass(repr=False)  # Disable dataclass __repr__ so ReprMixin is used
class SampleResult(ReprMixin):
    """Sample result class for testing."""
    npv: float
    valuation_date: date
    currency: Currency = Currency.USD

    _repr_fields_compact = ('npv', 'valuation_date', 'currency')


@dataclass(repr=False)  # Disable dataclass __repr__ so ReprMixin is used
class SampleInstrument(ReprMixin):
    """Sample instrument class for testing."""
    notional: float
    rate: float
    maturity_date: date
    currency: Currency = Currency.USD

    _repr_fields_compact = ('notional', 'rate', 'maturity_date')
    _repr_fields_detailed = ('notional', 'rate', 'maturity_date', 'currency')


class TestReprMixinCompact:
    """Test compact representation."""

    def test_basic_repr(self):
        """Test basic compact repr."""
        result = SampleResult(
            npv=1_000_000.0,
            valuation_date=date(2025, 1, 15),
        )
        repr_str = repr(result)

        assert "SampleResult" in repr_str
        assert "(" in repr_str
        assert ")" in repr_str

    def test_npv_formatting(self):
        """Test NPV formatting in repr."""
        result = SampleResult(
            npv=1_000_000.0,
            valuation_date=date(2025, 1, 15),
        )
        repr_str = repr(result)

        # Should be formatted as million
        assert "1.00M" in repr_str or "1,000,000" in repr_str

    def test_date_formatting(self):
        """Test date formatting in repr."""
        result = SampleResult(
            npv=100.0,
            valuation_date=date(2025, 1, 15),
        )
        repr_str = repr(result)

        assert "2025-01-15" in repr_str

    def test_enum_formatting(self):
        """Test enum formatting in repr."""
        result = SampleResult(
            npv=100.0,
            valuation_date=date(2025, 1, 15),
            currency=Currency.EUR,
        )
        repr_str = repr(result)

        assert "EUR" in repr_str

    def test_rate_formatting(self):
        """Test rate formatting in repr."""
        inst = SampleInstrument(
            notional=1_000_000,
            rate=0.05,
            maturity_date=date(2030, 1, 15),
        )
        repr_str = repr(inst)

        # Rate should be formatted as percentage
        assert "5.00%" in repr_str


class TestReprMixinDetailed:
    """Test detailed representation."""

    def test_detailed_str(self):
        """Test detailed str output."""
        result = SampleResult(
            npv=1_000_000.0,
            valuation_date=date(2025, 1, 15),
        )
        str_output = str(result)

        # Should be multi-line
        assert "\n" in str_output
        assert "SampleResult:" in str_output

    def test_detailed_fields(self):
        """Test that all fields appear in detailed output."""
        inst = SampleInstrument(
            notional=1_000_000,
            rate=0.05,
            maturity_date=date(2030, 1, 15),
            currency=Currency.EUR,
        )
        str_output = str(inst)

        assert "notional:" in str_output
        assert "rate:" in str_output
        assert "maturity_date:" in str_output
        assert "currency:" in str_output


class TestReprMixinMethod:
    """Test the repr() method."""

    def test_repr_compact(self):
        """Test repr() with compact=True."""
        result = SampleResult(
            npv=100.0,
            valuation_date=date(2025, 1, 15),
        )

        compact = result.repr(compact=True)
        detailed = result.repr(compact=False)

        # Compact should be one line
        assert "\n" not in compact

        # Detailed should be multi-line
        assert "\n" in detailed


class TestReprMixinEdgeCases:
    """Test edge cases."""

    def test_none_values(self):
        """Test handling of None values."""
        @dataclass(repr=False)
        class WithNone(ReprMixin):
            value: float
            optional: float = None

        obj = WithNone(value=100.0, optional=None)
        repr_str = repr(obj)

        # Should not crash
        assert "WithNone" in repr_str

    def test_nested_dataclass(self):
        """Test nested dataclass formatting."""
        @dataclass
        class Inner:
            x: int

        @dataclass(repr=False)
        class Outer(ReprMixin):
            inner: Inner

        obj = Outer(inner=Inner(x=42))
        str_output = str(obj)

        assert "Outer" in str_output

    def test_list_values(self):
        """Test list value formatting."""
        @dataclass(repr=False)
        class WithList(ReprMixin):
            items: list

        # Short list
        obj = WithList(items=[1, 2, 3])
        assert "[1, 2, 3]" in repr(obj)

        # Long list
        obj = WithList(items=list(range(100)))
        assert "[100 items]" in repr(obj)

    def test_dict_values(self):
        """Test dict value formatting."""
        @dataclass(repr=False)
        class WithDict(ReprMixin):
            data: dict

        # Short dict
        obj = WithDict(data={"a": 1, "b": 2})
        repr_str = repr(obj)
        assert "a" in repr_str or "{2 items}" in repr_str

        # Long dict
        obj = WithDict(data={str(i): i for i in range(100)})
        assert "{100 items}" in repr(obj)

    def test_long_string_truncation(self):
        """Test long string truncation."""
        @dataclass(repr=False)
        class WithString(ReprMixin):
            text: str

        obj = WithString(text="A" * 100)
        repr_str = repr(obj)

        # Should be truncated
        assert "..." in repr_str
        assert len(repr_str) < 150  # Much shorter than 100 chars


class TestReprMixinCustomization:
    """Test customization options."""

    def test_custom_short_names(self):
        """Test custom short name mapping."""
        @dataclass(repr=False)
        class CustomNames(ReprMixin):
            coupon_rate: float
            maturity_date: date

        obj = CustomNames(coupon_rate=0.05, maturity_date=date(2030, 1, 15))
        repr_str = repr(obj)

        # Should use short names
        assert "coupon=" in repr_str or "coupon_rate=" in repr_str

    def test_custom_repr_fields(self):
        """Test custom _repr_fields_compact."""
        @dataclass(repr=False)
        class CustomFields(ReprMixin):
            a: int
            b: int
            c: int
            _repr_fields_compact = ('a', 'c')  # Skip b

        obj = CustomFields(a=1, b=2, c=3)
        repr_str = repr(obj)

        assert "a=" in repr_str
        assert "c=" in repr_str


class TestReprMixinDepthLimit:
    """Tests for ReprMixin depth limiting."""

    def test_default_max_depth(self):
        """Test that default max depth is 3."""
        @dataclass(repr=False)
        class Simple(ReprMixin):
            value: int

        obj = Simple(value=1)
        assert obj._repr_max_depth == 3

    def test_depth_limit_prevents_deep_recursion(self):
        """Test that deeply nested structures are truncated."""
        @dataclass(repr=False)
        class Node(ReprMixin):
            value: int
            child: "Node | None" = None

        # Create deeply nested structure (depth 5)
        node = Node(value=5)
        for i in range(4, 0, -1):
            node = Node(value=i, child=node)

        # With default depth 3, should truncate
        str_repr = str(node)
        # Should contain "max depth reached" or similar truncation
        assert "..." in str_repr or "max depth" in str_repr

    def test_custom_max_depth(self):
        """Test that custom max depth can be set."""
        @dataclass(repr=False)
        class DeepNode(ReprMixin):
            value: int
            child: "DeepNode | None" = None
            _repr_max_depth = 5  # Allow deeper nesting

        node = DeepNode(value=3)
        for i in range(2, 0, -1):
            node = DeepNode(value=i, child=node)

        # With depth 5, 3 levels should be fine
        str_repr = str(node)
        assert "value:" in str_repr


class TestConfigurableFormatters:
    """Tests for configurable field formatters."""

    def setup_method(self):
        """Clear all formatters before each test."""
        clear_formatters()

    def teardown_method(self):
        """Clear all formatters after each test."""
        clear_formatters()

    def test_register_and_get_formatter(self):
        """Test registering and retrieving a formatter."""
        def my_formatter(value, compact):
            return f"formatted:{value}"

        register_formatter("my_field", my_formatter)
        formatter = get_formatter("my_field")

        assert formatter is not None
        assert formatter("test", True) == "formatted:test"

    def test_unregister_formatter(self):
        """Test unregistering a formatter."""
        def my_formatter(value, compact):
            return str(value)

        register_formatter("my_field", my_formatter)
        assert get_formatter("my_field") is not None

        result = unregister_formatter("my_field")
        assert result is True
        assert get_formatter("my_field") is None

    def test_unregister_nonexistent_formatter(self):
        """Test unregistering a formatter that doesn't exist."""
        result = unregister_formatter("nonexistent")
        assert result is False

    def test_clear_formatters(self):
        """Test clearing all formatters."""
        register_formatter("field1", lambda v, c: str(v))
        register_formatter("field2", lambda v, c: str(v))

        clear_formatters()

        assert get_formatter("field1") is None
        assert get_formatter("field2") is None

    def test_formatter_used_in_compact_repr(self):
        """Test that registered formatter is used in compact repr."""
        def isin_formatter(value, compact):
            if compact:
                return f"ISIN:{value[:4]}..."
            return f"ISIN: {value}"

        register_formatter("isin", isin_formatter)

        @dataclass(repr=False)
        class Security(ReprMixin):
            isin: str
            name: str
            _repr_fields_compact = ('isin', 'name')

        sec = Security(isin="US0378331005", name="Apple")
        repr_str = repr(sec)

        assert "ISIN:US03..." in repr_str

    def test_formatter_used_in_detailed_repr(self):
        """Test that registered formatter is used in detailed repr."""
        def isin_formatter(value, compact):
            if compact:
                return f"ISIN:{value[:4]}..."
            return f"International Securities ID: {value}"

        register_formatter("isin", isin_formatter)

        @dataclass(repr=False)
        class Security(ReprMixin):
            isin: str
            name: str
            _repr_fields_detailed = ('isin', 'name')

        sec = Security(isin="US0378331005", name="Apple")
        str_output = str(sec)

        assert "International Securities ID:" in str_output

    def test_formatter_protocol(self):
        """Test FieldFormatter protocol implementation."""
        class MyFormatter:
            def format(self, value, compact=True):
                return f"[{value}]"

        assert isinstance(MyFormatter(), FieldFormatter)

        register_formatter("bracketed", MyFormatter())

        @dataclass(repr=False)
        class Item(ReprMixin):
            bracketed: str
            _repr_fields_compact = ('bracketed',)

        item = Item(bracketed="test")
        repr_str = repr(item)

        assert "[test]" in repr_str

    def test_formatter_overrides_rate_field(self):
        """Test that custom formatter overrides rate field formatting."""
        def custom_rate_formatter(value, compact):
            return f"{value * 10000:.0f}bp"  # Format as basis points

        register_formatter("spread", custom_rate_formatter)

        @dataclass(repr=False)
        class Bond(ReprMixin):
            spread: float
            _repr_fields_compact = ('spread',)

        bond = Bond(spread=0.0050)  # 50 basis points
        repr_str = repr(bond)

        assert "50bp" in repr_str

    def test_formatter_with_none_value(self):
        """Test formatter handling None values."""
        def nullable_formatter(value, compact):
            if value is None:
                return "N/A"
            return str(value)

        register_formatter("optional_field", nullable_formatter)

        @dataclass(repr=False)
        class Data(ReprMixin):
            optional_field: str = None
            _repr_fields_compact = ('optional_field',)
            _repr_fields_detailed = ('optional_field',)

        data = Data(optional_field=None)
        # The formatter won't be called for None in compact mode
        # because None values are skipped before formatting
        str_output = str(data)
        # Should still produce valid output
        assert "Data" in str_output


class TestReprMixinEdgeCases:
    """Tests for edge cases in ReprMixin formatting."""

    def test_get_repr_fields_no_dict(self):
        """Test _get_repr_fields when object has no __dict__."""
        # Create a class with __slots__ and no __dict__
        class SlotOnlyMixin(ReprMixin):
            __slots__ = ['value']

            def __init__(self, val):
                self.value = val

        obj = SlotOnlyMixin(42)
        # Should return empty list when no __dict__ and not dataclass
        fields = obj._get_repr_fields(compact=True)
        assert fields == []

    def test_get_field_value_with_exception(self):
        """Test _get_field_value when getattr raises exception."""
        @dataclass(repr=False)
        class ProblematicData(ReprMixin):
            name: str

            @property
            def bad_property(self):
                raise RuntimeError("Access denied")

            _repr_fields_detailed = ('name', 'bad_property')

        data = ProblematicData(name="test")
        # _get_field_value should handle the exception
        val = data._get_field_value("bad_property")
        assert val is None

    def test_format_value_compact_none(self):
        """Test _format_value_compact with None value."""
        @dataclass(repr=False)
        class DataWithNone(ReprMixin):
            value: int = None
            _repr_fields_detailed = ('value',)

        data = DataWithNone(value=None)
        # Use detailed repr which includes None values
        result = data._format_value_compact(None)
        assert result == "None"

    def test_format_value_compact_max_depth(self):
        """Test _format_value_compact at max depth."""
        @dataclass(repr=False)
        class DeepData(ReprMixin):
            value: int
            _repr_max_depth = 2

        data = DeepData(value=42)
        nested = {"key": [1, 2, 3]}

        # At max depth, should return truncated form
        result = data._format_value_compact(nested, depth=2)
        assert "dict" in result or "{" in result

    def test_format_value_detailed_max_depth(self):
        """Test _format_value_detailed at max depth."""
        @dataclass(repr=False)
        class DeepData(ReprMixin):
            value: int
            _repr_max_depth = 2

        data = DeepData(value=42)
        nested = {"key": [1, 2, 3]}

        # At max depth, should return truncated form
        result = data._format_value_detailed(nested, depth=2)
        assert "<dict...>" in result

    def test_format_value_detailed_datetime(self):
        """Test _format_value_detailed with datetime object."""
        from datetime import datetime

        @dataclass(repr=False)
        class DataWithDatetime(ReprMixin):
            timestamp: datetime
            _repr_fields_detailed = ('timestamp',)

        dt = datetime(2024, 6, 15, 14, 30, 45)
        data = DataWithDatetime(timestamp=dt)

        result = data._format_value_detailed(dt)
        assert "2024-06-15 14:30:45" in result

    def test_format_value_detailed_empty_list(self):
        """Test _format_value_detailed with empty list."""
        @dataclass(repr=False)
        class DataWithList(ReprMixin):
            items: list
            _repr_fields_detailed = ('items',)

        data = DataWithList(items=[])
        result = data._format_value_detailed([])
        assert result == "[]"

    def test_format_value_detailed_long_list(self):
        """Test _format_value_detailed with list exceeding max items."""
        @dataclass(repr=False)
        class DataWithList(ReprMixin):
            items: list
            _repr_max_items = 3  # Only show 3 items

        data = DataWithList(items=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result = data._format_value_detailed([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        assert "10 items" in result

    def test_format_value_detailed_empty_dict(self):
        """Test _format_value_detailed with empty dict."""
        @dataclass(repr=False)
        class DataWithDict(ReprMixin):
            mapping: dict
            _repr_fields_detailed = ('mapping',)

        data = DataWithDict(mapping={})
        result = data._format_value_detailed({})
        assert result == "{}"

    def test_format_value_detailed_large_dict(self):
        """Test _format_value_detailed with dict exceeding max items."""
        @dataclass(repr=False)
        class DataWithDict(ReprMixin):
            mapping: dict
            _repr_max_items = 2  # Only 2 * 2 = 4 dict items

        data = DataWithDict(mapping={"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6})
        result = data._format_value_detailed({"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6})
        assert "6 items" in result

    def test_format_value_detailed_long_string(self):
        """Test _format_value_detailed with long string."""
        @dataclass(repr=False)
        class DataWithString(ReprMixin):
            description: str
            _repr_fields_detailed = ('description',)

        data = DataWithString(description="x" * 100)
        result = data._format_value_detailed("x" * 100)
        assert "..." in result
        assert len(result) < 60  # Should be truncated

    def test_format_value_detailed_short_string(self):
        """Test _format_value_detailed with short string."""
        @dataclass(repr=False)
        class DataWithString(ReprMixin):
            description: str

        data = DataWithString(description="short")
        result = data._format_value_detailed("short")
        assert result == "'short'"

    def test_format_value_detailed_callable_formatter(self):
        """Test _format_value_detailed with callable (non-FieldFormatter) formatter."""
        def custom_formatter(value, compact):
            return f"<<{value}>>" if compact else f"[[{value}]]"

        register_formatter("custom_field", custom_formatter)

        @dataclass(repr=False)
        class DataWithCustom(ReprMixin):
            custom_field: str
            _repr_fields_detailed = ('custom_field',)

        data = DataWithCustom(custom_field="test")
        # Test in detailed mode - should use the callable
        result = data._format_value_detailed("test", field_name="custom_field")
        assert result == "[[test]]"

        # Clean up
        unregister_formatter("custom_field")


class TestFormatValueCompactCollections:
    """Tests for collection formatting in compact mode."""

    def test_format_compact_tuple(self):
        """Test tuple formatting in compact repr."""
        @dataclass(repr=False)
        class DataWithTuple(ReprMixin):
            coords: tuple
            _repr_fields_compact = ('coords',)

        data = DataWithTuple(coords=(1, 2, 3))
        result = data._format_value_compact((1, 2, 3))
        # Tuples are formatted as lists in compact mode
        assert "[" in result and "]" in result
        assert "1" in result and "2" in result and "3" in result

    def test_format_compact_nested_dataclass(self):
        """Test nested dataclass formatting in compact repr."""
        @dataclass(repr=False)
        class Inner(ReprMixin):
            value: int

        @dataclass(repr=False)
        class Outer(ReprMixin):
            inner: Inner
            _repr_fields_compact = ('inner',)

        outer = Outer(inner=Inner(value=42))
        result = outer._format_value_compact(Inner(value=42))
        assert "Inner" in result


class TestFormatValueDetailedDataclass:
    """Tests for dataclass formatting in detailed mode."""

    def test_format_detailed_nested_dataclass_without_reprmixin(self):
        """Test nested dataclass without ReprMixin in detailed repr."""
        @dataclass
        class PlainInner:
            value: int
            name: str

        @dataclass(repr=False)
        class Outer(ReprMixin):
            inner: PlainInner
            _repr_fields_detailed = ('inner',)

        outer = Outer(inner=PlainInner(value=42, name="test"))
        result = outer._format_value_detailed(PlainInner(value=42, name="test"))
        assert "value:" in result
        assert "name:" in result


# =============================================================================
# Coverage gap tests
# =============================================================================


class TestReprCoverageGaps:
    """Tests targeting specific uncovered lines in repr.py."""

    def test_get_repr_fields_no_dict_no_dataclass(self):
        """Test _get_repr_fields returns [] for object without __dict__ or dataclass (line 302)."""

        class Minimal(ReprMixin):
            __slots__ = ()

        obj = Minimal()
        fields = obj._get_repr_fields(compact=True)
        assert fields == []

    def test_compact_dict_overflow(self):
        """Test compact formatting of large dict (lines 399-400)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            data: dict
            _repr_max_items = 3

        big_dict = {f"key{i}": i for i in range(10)}
        obj = Container(data=big_dict)
        result = obj._format_value_compact(big_dict)
        assert "10 items" in result

    def test_compact_empty_dict(self):
        """Test compact formatting of empty dict (line 398)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            data: dict

        obj = Container(data={})
        result = obj._format_value_compact({})
        assert result == "{}"

    def test_compact_long_string_truncation(self):
        """Test compact formatting of long string (lines 405-406)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            name: str

        obj = Container(name="x" * 50)
        result = obj._format_value_compact("x" * 50)
        assert "..." in result
        assert len(result) < 50

    def test_compact_short_string(self):
        """Test compact formatting of short string (line 407)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            name: str

        obj = Container(name="hello")
        result = obj._format_value_compact("hello")
        assert result == "'hello'"

    def test_compact_generic_object(self):
        """Test compact formatting of generic object with __class__ (lines 410-414)."""

        class Custom:
            pass

        @dataclass(repr=False)
        class Container(ReprMixin):
            obj: object

        c = Container(obj=Custom())
        result = c._format_value_compact(Custom())
        assert "<Custom>" in result

    def test_compact_fallthrough_none(self):
        """Test compact formatting fallthrough to str() for None (line 416)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            val: object

        obj = Container(val=None)
        # None passes all isinstance checks and fails the __class__ check
        # (isinstance(None, type(None)) is True), so it falls through to str()
        result = obj._format_value_compact(None)
        assert result == "None"

    def test_compact_large_list(self):
        """Test compact formatting of list exceeding max items (line 390)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            items: list
            _repr_max_items = 3

        obj = Container(items=list(range(10)))
        result = obj._format_value_compact(list(range(10)))
        assert "10 items" in result

    def test_compact_small_dict(self):
        """Test compact formatting of small non-empty dict (line 401)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            data: dict

        obj = Container(data={"a": 1, "b": 2})
        result = obj._format_value_compact({"a": 1, "b": 2})
        assert "a" in result
        assert "b" in result

    def test_detailed_callable_formatter(self):
        """Test detailed mode with callable formatter (line 445-447)."""
        def my_formatter(value, compact):
            return f"CUSTOM:{value}"

        register_formatter("special_field", my_formatter)
        try:
            @dataclass(repr=False)
            class Container(ReprMixin):
                special_field: float

            obj = Container(special_field=3.14)
            result = obj._format_value_detailed(3.14, field_name="special_field")
            assert "CUSTOM:3.14" in result
        finally:
            unregister_formatter("special_field")

    def test_detailed_large_list(self):
        """Test detailed formatting of list exceeding max items (lines 497-498)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            items: list
            _repr_max_items = 3

        obj = Container(items=list(range(10)))
        result = obj._format_value_detailed(list(range(10)), "")
        assert "10 items" in result

    def test_detailed_small_list(self):
        """Test detailed formatting of small list (lines 493-496)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            items: list
            _repr_max_items = 10

        obj = Container(items=[1, 2, 3])
        result = obj._format_value_detailed([1, 2, 3], "")
        assert "1" in result
        assert "2" in result

    def test_detailed_large_dict(self):
        """Test detailed formatting of dict with many items (line 504-507)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            data: dict
            _repr_max_items = 2

        big_dict = {f"k{i}": i for i in range(20)}
        obj = Container(data=big_dict)
        result = obj._format_value_detailed(big_dict, "")
        assert "20 items" in result

    def test_detailed_small_dict(self):
        """Test detailed formatting of small dict (lines 504-506)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            data: dict
            _repr_max_items = 10

        small_dict = {"a": 1, "b": 2}
        obj = Container(data=small_dict)
        result = obj._format_value_detailed(small_dict, "")
        assert "a:" in result or "a" in result

    def test_detailed_long_string(self):
        """Test detailed formatting of long string (lines 511-512)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            text: str

        obj = Container(text="x" * 100)
        result = obj._format_value_detailed("x" * 100, "")
        assert "..." in result

    def test_detailed_short_string(self):
        """Test detailed formatting of short string (line 513)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            text: str

        obj = Container(text="hello")
        result = obj._format_value_detailed("hello", "")
        assert result == "'hello'"

    def test_detailed_fallthrough_none(self):
        """Test detailed formatting fallthrough to str() for None (line 515)."""

        @dataclass(repr=False)
        class Container(ReprMixin):
            val: object

        obj = Container(val=None)
        # None passes all isinstance checks, falls through to str()
        result = obj._format_value_detailed(None, "")
        assert result == "None"

    def test_detailed_field_formatter_instance(self):
        """Test detailed mode with FieldFormatter instance (line 445)."""

        class MyFormatter:
            """Implements FieldFormatter protocol."""
            def format(self, value, compact=True):
                return f"FMT:{value}"

        register_formatter("fmt_field", MyFormatter())
        try:
            @dataclass(repr=False)
            class Container(ReprMixin):
                fmt_field: float

            obj = Container(fmt_field=3.14)
            result = obj._format_value_detailed(3.14, field_name="fmt_field")
            assert "FMT:3.14" in result
        finally:
            unregister_formatter("fmt_field")


class TestDetailedFallthroughBytes:
    """Test _format_value_detailed fallthrough to str(value) for bytes (line 515)."""

    def test_detailed_bytes_fallthrough(self):
        """bytes is not caught by any isinstance check in _format_value_detailed,
        so it falls through to the final return str(value) at line 515."""
        @dataclass(repr=False)
        class Container(ReprMixin):
            data: bytes

        obj = Container(data=b"hello")
        result = obj._format_value_detailed(b"hello")
        assert result == "b'hello'"
