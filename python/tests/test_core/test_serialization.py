"""Tests for the serialization framework."""

import pytest
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import List, Optional

from quantpricer.core.serialization import (
    serialize,
    deserialize,
    to_json,
    from_json,
    register_serializer,
    unregister_serializer,
    TYPE_KEY,
)


class Color(Enum):
    """Test enum."""
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


@dataclass
class Point:
    """Simple dataclass for testing."""
    x: float
    y: float


@dataclass
class Person:
    """Dataclass with various field types."""
    name: str
    birth_date: date
    age: int
    active: bool = True


@dataclass
class Container:
    """Nested dataclass."""
    label: str
    points: List[Point]
    metadata: Optional[dict] = None


class TestSerializePrimitives:
    """Tests for serializing primitive types."""

    def test_serialize_none(self):
        assert serialize(None) is None

    def test_serialize_string(self):
        assert serialize("hello") == "hello"

    def test_serialize_int(self):
        assert serialize(42) == 42

    def test_serialize_float(self):
        assert serialize(3.14) == 3.14

    def test_serialize_bool(self):
        assert serialize(True) is True
        assert serialize(False) is False


class TestSerializeDate:
    """Tests for date/datetime serialization."""

    def test_serialize_date(self):
        d = date(2024, 6, 15)
        assert serialize(d) == "2024-06-15"

    def test_serialize_datetime(self):
        dt = datetime(2024, 6, 15, 10, 30, 0)
        result = serialize(dt)
        assert result == {"__datetime__": "2024-06-15T10:30:00"}

    def test_deserialize_date(self):
        result = deserialize("2024-06-15")
        assert result == date(2024, 6, 15)

    def test_deserialize_datetime(self):
        data = {"__datetime__": "2024-06-15T10:30:00"}
        result = deserialize(data)
        assert result == datetime(2024, 6, 15, 10, 30, 0)


class TestSerializeDecimal:
    """Tests for Decimal serialization."""

    def test_serialize_decimal(self):
        d = Decimal("123.456")
        result = serialize(d)
        assert result == {"__decimal__": "123.456"}

    def test_deserialize_decimal(self):
        data = {"__decimal__": "123.456"}
        result = deserialize(data)
        assert result == Decimal("123.456")


class TestSerializeEnum:
    """Tests for enum serialization."""

    def test_serialize_enum(self):
        result = serialize(Color.RED)
        assert "__enum__" in result
        assert result["name"] == "RED"
        assert result["value"] == "red"

    def test_deserialize_enum(self):
        data = {
            "__enum__": "tests.test_core.test_serialization.Color",
            "name": "GREEN",
            "value": "green",
        }
        result = deserialize(data)
        assert result == Color.GREEN


class TestSerializeCollections:
    """Tests for list and dict serialization."""

    def test_serialize_list(self):
        data = [1, 2, "three"]
        assert serialize(data) == [1, 2, "three"]

    def test_serialize_list_with_dates(self):
        data = [date(2024, 1, 1), date(2024, 12, 31)]
        result = serialize(data)
        assert result == ["2024-01-01", "2024-12-31"]

    def test_serialize_dict(self):
        data = {"a": 1, "b": "two"}
        assert serialize(data) == {"a": 1, "b": "two"}

    def test_serialize_nested_dict(self):
        data = {"outer": {"inner": 42}}
        result = serialize(data)
        assert result == {"outer": {"inner": 42}}

    def test_deserialize_list(self):
        data = [1, 2, "three"]
        assert deserialize(data) == [1, 2, "three"]

    def test_deserialize_dict(self):
        data = {"a": 1, "b": "two"}
        result = deserialize(data)
        assert result == {"a": 1, "b": "two"}


class TestSerializeDataclass:
    """Tests for dataclass serialization."""

    def test_serialize_simple_dataclass(self):
        point = Point(x=1.0, y=2.0)
        result = serialize(point)
        assert result["x"] == 1.0
        assert result["y"] == 2.0
        assert TYPE_KEY in result

    def test_serialize_dataclass_with_date(self):
        person = Person(name="Alice", birth_date=date(1990, 5, 15), age=34)
        result = serialize(person)
        assert result["name"] == "Alice"
        assert result["birth_date"] == "1990-05-15"
        assert result["age"] == 34
        assert result["active"] is True

    def test_serialize_without_type_key(self):
        point = Point(x=1.0, y=2.0)
        result = serialize(point, include_type=False)
        assert TYPE_KEY not in result
        assert result["x"] == 1.0

    def test_deserialize_dataclass(self):
        data = {
            TYPE_KEY: "tests.test_core.test_serialization.Point",
            "x": 3.0,
            "y": 4.0,
        }
        result = deserialize(data)
        assert isinstance(result, Point)
        assert result.x == 3.0
        assert result.y == 4.0

    def test_deserialize_dataclass_with_target_type(self):
        data = {"x": 5.0, "y": 6.0}
        result = deserialize(data, target_type=Point)
        assert isinstance(result, Point)
        assert result.x == 5.0
        assert result.y == 6.0


class TestSerializeNestedDataclass:
    """Tests for nested dataclass serialization."""

    def test_serialize_nested(self):
        container = Container(
            label="test",
            points=[Point(x=1.0, y=2.0), Point(x=3.0, y=4.0)],
            metadata={"key": "value"},
        )
        result = serialize(container)
        assert result["label"] == "test"
        assert len(result["points"]) == 2
        assert result["points"][0]["x"] == 1.0
        assert result["metadata"] == {"key": "value"}

    def test_deserialize_nested(self):
        data = {
            TYPE_KEY: "tests.test_core.test_serialization.Container",
            "label": "restored",
            "points": [
                {TYPE_KEY: "tests.test_core.test_serialization.Point", "x": 1.0, "y": 2.0},
                {TYPE_KEY: "tests.test_core.test_serialization.Point", "x": 3.0, "y": 4.0},
            ],
            "metadata": {"restored": True},
        }
        result = deserialize(data)
        assert isinstance(result, Container)
        assert result.label == "restored"
        assert len(result.points) == 2
        assert result.metadata == {"restored": True}


class TestCustomSerializer:
    """Tests for custom serializer registration."""

    def test_register_and_use_custom_serializer(self):
        class CustomClass:
            def __init__(self, value: int):
                self.value = value

        def custom_serialize(obj: CustomClass) -> dict:
            return {"custom_value": obj.value * 2}

        def custom_deserialize(data: dict) -> CustomClass:
            return CustomClass(value=data["custom_value"] // 2)

        register_serializer(CustomClass, custom_serialize, custom_deserialize)

        obj = CustomClass(value=21)
        serialized = serialize(obj)
        assert serialized["custom_value"] == 42

        restored = deserialize(serialized)
        assert isinstance(restored, CustomClass)
        assert restored.value == 21

        # Cleanup
        unregister_serializer(CustomClass)

    def test_unregister_serializer(self):
        class TempClass:
            pass

        def temp_serialize(obj): return {}
        def temp_deserialize(data): return TempClass()

        register_serializer(TempClass, temp_serialize, temp_deserialize)
        assert unregister_serializer(TempClass) is True
        assert unregister_serializer(TempClass) is False  # Already removed


class TestJsonConvenience:
    """Tests for JSON convenience functions."""

    def test_to_json(self):
        point = Point(x=1.0, y=2.0)
        json_str = to_json(point)
        assert '"x": 1.0' in json_str
        assert '"y": 2.0' in json_str

    def test_from_json(self):
        json_str = '{"x": 3.0, "y": 4.0}'
        result = from_json(json_str, target_type=Point)
        assert isinstance(result, Point)
        assert result.x == 3.0
        assert result.y == 4.0

    def test_roundtrip_json(self):
        original = Person(name="Bob", birth_date=date(1985, 3, 20), age=39)
        json_str = to_json(original)
        restored = from_json(json_str)
        assert isinstance(restored, Person)
        assert restored.name == "Bob"
        assert restored.birth_date == date(1985, 3, 20)
        assert restored.age == 39


class TestSerializableProtocol:
    """Tests for classes implementing Serializable protocol."""

    def test_class_with_to_dict(self):
        class HasToDict:
            def __init__(self, value: int):
                self.value = value

            def to_dict(self):
                return {"val": self.value}

        obj = HasToDict(value=42)
        result = serialize(obj)
        assert result["val"] == 42
        assert TYPE_KEY in result

    def test_class_with_from_dict(self):
        @dataclass
        class HasFromDict:
            value: int

            @classmethod
            def from_dict(cls, data):
                return cls(value=data["value"] * 2)

        data = {
            TYPE_KEY: "tests.test_core.test_serialization.HasFromDict",
            "value": 21
        }
        # Note: This would need the class registered or type resolution working
        # For now, test with explicit target_type
        result = deserialize({"value": 21}, target_type=HasFromDict)
        assert result.value == 42


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_list(self):
        assert serialize([]) == []
        assert deserialize([]) == []

    def test_empty_dict(self):
        assert serialize({}) == {}
        assert deserialize({}) == {}

    def test_none_in_list(self):
        assert serialize([1, None, 3]) == [1, None, 3]
        assert deserialize([1, None, 3]) == [1, None, 3]

    def test_none_in_dict(self):
        data = {"a": 1, "b": None}
        assert serialize(data) == {"a": 1, "b": None}

    def test_optional_field_dataclass(self):
        @dataclass
        class WithOptional:
            required: str
            optional: Optional[str] = None

        obj = WithOptional(required="yes", optional=None)
        result = serialize(obj)
        assert result["required"] == "yes"
        assert result["optional"] is None


class TestGetSerializer:
    """Tests for get_serializer function."""

    def test_get_serializer_registered(self):
        from quantpricer.core.serialization import get_serializer

        class TestClass:
            pass

        def ser(obj): return {}
        def deser(data): return TestClass()

        register_serializer(TestClass, ser, deser)
        try:
            result = get_serializer(TestClass)
            assert result is not None
            assert result[0] == ser
            assert result[1] == deser
        finally:
            unregister_serializer(TestClass)

    def test_get_serializer_not_registered(self):
        from quantpricer.core.serialization import get_serializer

        class UnknownClass:
            pass

        result = get_serializer(UnknownClass)
        assert result is None


class TestSerializeObjectWithDict:
    """Tests for objects with __dict__ but not dataclass."""

    def test_serialize_regular_class(self):
        """Test serializing regular class with __dict__."""
        class RegularClass:
            def __init__(self, x, y):
                self.x = x
                self.y = y
                self._private = "hidden"

        obj = RegularClass(x=10, y=20)
        result = serialize(obj)

        assert result["x"] == 10
        assert result["y"] == 20
        assert "_private" not in result  # Private attributes excluded
        assert TYPE_KEY in result

    def test_serialize_excludes_private(self):
        """Test that private attributes are excluded."""
        class WithPrivate:
            def __init__(self):
                self.public = "visible"
                self._private = "hidden"
                self.__very_private = "very hidden"

        obj = WithPrivate()
        result = serialize(obj)

        assert "public" in result
        assert "_private" not in result
        assert "__very_private" not in result


class TestDeserializeEdgeCases:
    """Tests for deserialize edge cases."""

    def test_deserialize_non_dict_returns_as_is(self):
        """Test that non-dict, non-list data is returned as-is."""
        # Primitives that don't look like dates
        assert deserialize(42) == 42
        assert deserialize(3.14) == 3.14
        assert deserialize(True) is True
        assert deserialize("hello") == "hello"

    def test_deserialize_string_not_date(self):
        """Test that non-date strings are returned as-is."""
        # Strings that don't match date pattern
        assert deserialize("hello world") == "hello world"
        assert deserialize("12345") == "12345"
        assert deserialize("2024-13-45") == "2024-13-45"  # Invalid date

    def test_deserialize_invalid_date_string(self):
        """Test that invalid date strings don't crash."""
        # Matches pattern but invalid date
        result = deserialize("2024-02-30")  # Feb doesn't have 30 days
        assert result == "2024-02-30"  # Returns as string

    def test_deserialize_dict_without_type(self):
        """Test deserialize dict without type key returns plain dict."""
        data = {"a": 1, "b": "two", "c": ["three"]}
        result = deserialize(data)

        assert isinstance(result, dict)
        assert result["a"] == 1
        assert result["b"] == "two"
        assert result["c"] == ["three"]

    def test_deserialize_enum_by_value(self):
        """Test enum deserialization by value when name fails."""
        # This tests the fallback to value when name lookup fails
        data = {
            "__enum__": "tests.test_core.test_serialization.Color",
            "name": "NONEXISTENT",  # Invalid name
            "value": "green",
        }
        result = deserialize(data)
        assert result == Color.GREEN

    def test_deserialize_unknown_enum_raises(self):
        """Test unknown enum type raises ValueError."""
        data = {
            "__enum__": "nonexistent.module.UnknownEnum",
            "name": "VALUE",
            "value": "value",
        }
        with pytest.raises(ValueError, match="Unknown enum type"):
            deserialize(data)


class TestTypeResolution:
    """Tests for type resolution in deserialization."""

    def test_resolve_unknown_type_returns_dict(self):
        """Test that unknown type returns plain dict."""
        data = {
            TYPE_KEY: "nonexistent.module.UnknownClass",
            "x": 1,
            "y": 2,
        }
        result = deserialize(data)

        # Should return deserialized dict without type key
        assert isinstance(result, dict)
        assert result.get("x") == 1
        assert result.get("y") == 2
        assert TYPE_KEY not in result

    def test_deserialize_with_optional_field(self):
        """Test dataclass with Optional field."""
        @dataclass
        class OptionalFields:
            required: str
            optional: Optional[int] = None

        data = {
            "required": "hello",
            "optional": 42,
        }
        result = deserialize(data, target_type=OptionalFields)

        assert result.required == "hello"
        assert result.optional == 42


class TestSerializeTuple:
    """Tests for tuple serialization."""

    def test_serialize_tuple(self):
        """Test tuple is serialized like list."""
        data = (1, 2, 3)
        result = serialize(data)
        assert result == [1, 2, 3]

    def test_serialize_tuple_with_objects(self):
        """Test tuple with complex objects."""
        data = (date(2024, 1, 1), Point(x=1.0, y=2.0))
        result = serialize(data)
        assert result[0] == "2024-01-01"
        assert result[1]["x"] == 1.0


class TestQuantPricerTypes:
    """Tests for QuantPricer-specific types."""

    def test_serialize_currency_enum(self):
        from quantpricer.core.enums import Currency

        result = serialize(Currency.USD)
        assert "__enum__" in result
        assert result["name"] == "USD"
        assert result["value"] == "USD"

    def test_serialize_day_count_convention(self):
        from quantpricer.core.enums import DayCountConvention

        result = serialize(DayCountConvention.ACT_360)
        assert "__enum__" in result
        assert result["name"] == "ACT_360"

    def test_serialize_unified_cashflow(self):
        from quantpricer.core.cashflow import UnifiedCashflow, CashflowType

        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
        )
        # UnifiedCashflow has to_dict method
        result = cf.to_dict()
        assert result["payment_date"] == "2024-06-15"
        assert result["amount"] == 10000.0
        assert result["cashflow_type"] == "coupon"


class TestSerializationEdgeCases:
    """Tests for edge cases in serialization."""

    def test_serialize_object_without_dict_fallback(self):
        """Test serialization falls back to string for objects without __dict__."""
        # Create an object using __slots__ that truly has no __dict__
        # The key is to not define __dict__ and only use __slots__
        class PureSlotObject:
            __slots__ = ['_value']

            def __init__(self, val):
                self._value = val  # Private attribute

            def __str__(self):
                return f"PureSlotObject({self._value})"

        obj = PureSlotObject(42)

        # Verify it has no public __dict__ items
        assert not hasattr(obj, '__dict__') or not obj.__dict__

        # Serialize - should fall back to string since no __dict__
        result = serialize(obj, include_type=False)

        # String fallback triggered since object has no __dict__
        assert isinstance(result, str)
        assert "PureSlotObject(42)" in result

    def test_deserialize_enum_missing_name_and_value(self):
        """Test enum deserialization fails when both name and value are missing."""
        data = {
            "__enum__": "tests.test_core.test_serialization.Color",
            # No name or value
        }
        with pytest.raises(ValueError, match="Cannot deserialize enum"):
            deserialize(data)

    def test_deserialize_dataclass_with_missing_field(self):
        """Test dataclass deserialization with missing optional field."""
        @dataclass
        class PartialData:
            required: str
            optional: int = 100

        data = {
            "required": "hello",
            # optional is missing
        }
        result = deserialize(data, target_type=PartialData)

        assert result.required == "hello"
        assert result.optional == 100  # Default value

    def test_deserialize_dataclass_with_nested_type_key(self):
        """Test dataclass deserialization with nested objects containing TYPE_KEY."""
        @dataclass
        class Container:
            point: Point
            name: str

        data = {
            "name": "test",
            "point": {
                TYPE_KEY: "tests.test_core.test_serialization.Point",
                "x": 3.0,
                "y": 4.0,
            },
        }
        result = deserialize(data, target_type=Container)

        assert result.name == "test"
        assert isinstance(result.point, Point)
        assert result.point.x == 3.0
        assert result.point.y == 4.0

    def test_deserialize_target_type_instantiation_failure(self):
        """Test deserialization when target type instantiation fails."""
        class FailingInit:
            def __init__(self, **kwargs):
                raise RuntimeError("Cannot instantiate")

        data = {"a": 1, "b": 2}
        # Should fall back to returning the dict when instantiation fails
        result = deserialize(data, target_type=FailingInit)
        assert isinstance(result, dict)
        assert result["a"] == 1

    def test_deserialize_dataclass_list_field(self):
        """Test dataclass with list field containing nested items."""
        @dataclass
        class PointList:
            points: list

        data = {
            "points": [
                {TYPE_KEY: "tests.test_core.test_serialization.Point", "x": 1.0, "y": 2.0},
                {TYPE_KEY: "tests.test_core.test_serialization.Point", "x": 3.0, "y": 4.0},
            ]
        }
        result = deserialize(data, target_type=PointList)

        assert len(result.points) == 2
        assert isinstance(result.points[0], Point)
        assert result.points[0].x == 1.0


class TestTypeRegistration:
    """Tests for custom type registration."""

    def test_register_type_for_deserialization(self):
        """Test registering a type in the type registry."""
        from quantpricer.core.serialization import _type_registry

        @dataclass
        class CustomType:
            value: int

        # Register in type registry
        _type_registry["test.CustomType"] = CustomType

        data = {
            TYPE_KEY: "test.CustomType",
            "value": 42,
        }
        result = deserialize(data)

        assert isinstance(result, CustomType)
        assert result.value == 42

        # Cleanup
        del _type_registry["test.CustomType"]

    def test_deserialize_non_dict_non_list_non_primitive(self):
        """Test deserialize passthrough for unknown types (line 274)."""
        # A tuple is not str/int/float/bool, not list, not dict
        data = (1, 2, 3)
        result = deserialize(data)
        assert result == (1, 2, 3)

    def test_deserialize_set_passthrough(self):
        """Test deserialize passthrough for set (line 274)."""
        data = {1, 2, 3}
        result = deserialize(data)
        assert result == {1, 2, 3}

    def test_deserialize_bytes_passthrough(self):
        """Test deserialize passthrough for bytes (line 274)."""
        data = b"hello"
        result = deserialize(data)
        assert result == b"hello"

    def test_resolve_type_import_error(self):
        """Test type resolution with invalid module."""
        data = {
            TYPE_KEY: "nonexistent_module_12345.SomeClass",
            "x": 1,
        }
        # Should return dict when type can't be resolved
        result = deserialize(data)
        assert isinstance(result, dict)
        assert result.get("x") == 1


class TestCircularReferenceDetection:
    """Tests for circular reference detection in serialize."""

    def test_normal_nested_objects_serialize(self):
        """Test that normal nested objects still serialize."""
        data = {"a": {"b": {"c": 1}}}
        result = serialize(data)
        assert result["a"]["b"]["c"] == 1

    def test_self_referencing_dict_raises(self):
        """Test that self-referencing dict raises SerializationError."""
        from quantpricer.core.serialization import SerializationError

        d = {"key": "value"}
        d["self"] = d  # Circular reference

        with pytest.raises(SerializationError, match="[Cc]ircular"):
            serialize(d)

    def test_self_referencing_object_raises(self):
        """Test that self-referencing object raises SerializationError."""
        from quantpricer.core.serialization import SerializationError

        class Node:
            def __init__(self):
                self.child = None

        node = Node()
        node.child = node  # Circular reference

        with pytest.raises(SerializationError, match="[Cc]ircular"):
            serialize(node)

    def test_deep_nesting_without_cycles_works(self):
        """Test that deep nesting without cycles works fine."""
        data = {"level": 0}
        current = data
        for i in range(1, 50):
            current["nested"] = {"level": i}
            current = current["nested"]

        result = serialize(data)
        assert result["level"] == 0

    def test_distinct_equal_objects_work(self):
        """Test that distinct objects with equal content work fine."""
        obj1 = {"shared_key": "shared_value"}
        obj2 = {"shared_key": "shared_value"}
        data = [obj1, obj2]  # Different objects, same content

        result = serialize(data)
        assert len(result) == 2
        assert result[0]["shared_key"] == "shared_value"
        assert result[1]["shared_key"] == "shared_value"


class TestSerializeBranchCoverage:
    """Tests for serialize/deserialize branch partials."""

    def test_serialize_registered_without_type_key(self):
        """Test serialize with registered serializer and include_type=False (205->207)."""
        class Custom:
            def __init__(self, v):
                self.v = v

        def ser(obj):
            return {"v": obj.v}
        def deser(data):
            return Custom(data["v"])

        register_serializer(Custom, ser, deser)
        try:
            obj = Custom(42)
            result = serialize(obj, include_type=False)
            assert TYPE_KEY not in result
            assert result["v"] == 42
        finally:
            unregister_serializer(Custom)

    def test_serialize_to_dict_without_type_key(self):
        """Test serialize for Serializable (to_dict) with include_type=False (212->214)."""
        class HasToDict:
            def to_dict(self):
                return {"val": 99}

        obj = HasToDict()
        result = serialize(obj, include_type=False)
        assert TYPE_KEY not in result
        assert result["val"] == 99

    def test_serialize_dict_obj_without_type_key(self):
        """Test serialize for __dict__ object with include_type=False (230->232)."""
        class Plain:
            def __init__(self):
                self.x = 1
                self.y = 2

        obj = Plain()
        result = serialize(obj, include_type=False)
        assert TYPE_KEY not in result
        assert result["x"] == 1
        assert result["y"] == 2

    def test_unregister_not_in_type_registry(self):
        """Test unregister_serializer where type name not in _type_registry (117->119)."""
        class Ephemeral:
            pass

        def ser(obj):
            return {}
        def deser(data):
            return Ephemeral()

        register_serializer(Ephemeral, ser, deser)

        # Manually remove from _type_registry to simulate inconsistency
        from quantpricer.core.serialization import _type_registry
        type_name = f"{Ephemeral.__module__}.{Ephemeral.__name__}"
        if type_name in _type_registry:
            del _type_registry[type_name]

        # Now unregister - the if at line 117 should be False
        result = unregister_serializer(Ephemeral)
        assert result is True

    def test_deserialize_nested_dict_without_type_key(self):
        """Test deserialize dataclass with nested dict without TYPE_KEY (356->360)."""
        @dataclass
        class Container:
            metadata: dict

        data = {
            "metadata": {"key": "value", "count": 5},
        }
        result = deserialize(data, target_type=Container)
        assert isinstance(result, Container)
        assert result.metadata["key"] == "value"

    def test_deserialize_dataclass_union_field(self):
        """Test deserialize dataclass with Union[int, str] field (356->360).

        When a field is Union[int, str] (not Optional), len(args) > 1,
        so the branch at line 356 is False and we skip to line 360.
        """
        from typing import Union

        @dataclass
        class MultiUnion:
            value: Union[int, str]
            label: str = ""

        data = {"value": 42, "label": "test"}
        result = deserialize(data, target_type=MultiUnion)
        assert isinstance(result, MultiUnion)
        assert result.value == 42
        assert result.label == "test"

    def test_resolve_type_from_registry(self):
        """Test _resolve_type when type is already in _type_registry (381->389)."""
        from quantpricer.core.serialization import _type_registry

        # Point is already registered via register_serializer or previous tests
        type_name = f"{Point.__module__}.{Point.__name__}"
        _type_registry[type_name] = Point

        data = {
            TYPE_KEY: type_name,
            "x": 5.0,
            "y": 6.0,
        }
        result = deserialize(data)
        assert isinstance(result, Point)
        assert result.x == 5.0

        # Cleanup
        if type_name in _type_registry:
            del _type_registry[type_name]

    def test_resolve_type_no_dot_in_name(self):
        """Test _resolve_type with type name that has no dot (381->389).

        When TYPE_KEY is 'SomeClass' (no module prefix), len(parts) == 1,
        so the branch at line 381 is False and we fall through to return None.
        """
        data = {
            TYPE_KEY: "NoDotClassName",
            "x": 1,
        }
        # Should return dict since type can't be resolved
        result = deserialize(data)
        assert isinstance(result, dict)
        assert result.get("x") == 1
