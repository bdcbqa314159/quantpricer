"""
Serialization Framework for QuantPricer.

Provides a unified approach to serializing and deserializing domain objects
to/from dictionaries (suitable for JSON, databases, etc.).

Design Principles:
1. Protocol-based: Classes implement Serializable protocol
2. Registry-based: Custom serializers can be registered for any type
3. Recursive: Handles nested objects automatically
4. Type-preserving: Stores type information for deserialization

Usage:
    >>> from quantpricer.core.serialization import serialize, deserialize
    >>> data = serialize(my_object)
    >>> restored = deserialize(data)

    # Register custom serializer
    >>> from quantpricer.core.serialization import register_serializer
    >>> register_serializer(MyClass, my_serializer, my_deserializer)
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Protocol, Type, TypeVar, Union
import logging

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Type key used to store class information for deserialization
TYPE_KEY = "__type__"


# =============================================================================
# Serializable Protocol
# =============================================================================


class Serializable(Protocol):
    """
    Protocol for objects that can be serialized.

    Classes implementing this protocol provide custom serialization logic.
    """

    def to_dict(self) -> Dict[str, Any]:
        """Convert object to dictionary representation."""
        ...  # pragma: no cover

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Serializable":
        """Create object from dictionary representation."""
        ...  # pragma: no cover


# =============================================================================
# Serializer Registry
# =============================================================================


# Registry for custom serializers: type -> (serializer_func, deserializer_func)
_serializers: Dict[Type, tuple[Callable[[Any], Dict], Callable[[Dict], Any]]] = {}

# Registry for type name -> type class mapping (for deserialization)
_type_registry: Dict[str, Type] = {}


def register_serializer(
    target_type: Type[T],
    serializer: Callable[[T], Dict[str, Any]],
    deserializer: Callable[[Dict[str, Any]], T],
    type_name: Optional[str] = None,
) -> None:
    """
    Register custom serializer/deserializer for a type.

    Args:
        target_type: The type to serialize
        serializer: Function to convert object to dict
        deserializer: Function to create object from dict
        type_name: Optional custom name for the type (defaults to class name)

    Example:
        >>> def serialize_myclass(obj):
        ...     return {"value": obj.value}
        >>> def deserialize_myclass(data):
        ...     return MyClass(value=data["value"])
        >>> register_serializer(MyClass, serialize_myclass, deserialize_myclass)
    """
    _serializers[target_type] = (serializer, deserializer)

    # Register type name for deserialization
    name = type_name or f"{target_type.__module__}.{target_type.__name__}"
    _type_registry[name] = target_type


def unregister_serializer(target_type: Type) -> bool:
    """
    Unregister a serializer for a type.

    Args:
        target_type: The type to unregister

    Returns:
        True if found and removed, False otherwise
    """
    if target_type in _serializers:
        del _serializers[target_type]
        # Remove from type registry
        name = f"{target_type.__module__}.{target_type.__name__}"
        if name in _type_registry:
            del _type_registry[name]
        return True
    return False


def get_serializer(target_type: Type) -> Optional[tuple]:
    """Get registered serializer for a type."""
    return _serializers.get(target_type)


# =============================================================================
# Serialization Functions
# =============================================================================


class SerializationError(Exception):
    """Raised when serialization encounters an error such as circular references."""
    pass


def serialize(obj: Any, include_type: bool = True, _seen: set | None = None) -> Any:
    """
    Serialize an object to a JSON-compatible representation.

    Handles:
    - Primitives (str, int, float, bool, None)
    - date/datetime
    - Decimal
    - Enum
    - Dataclasses
    - Lists and dicts
    - Objects implementing Serializable protocol
    - Objects with registered serializers

    Args:
        obj: Object to serialize
        include_type: If True, includes type information for deserialization
        _seen: Internal set for circular reference detection (do not pass)

    Returns:
        JSON-compatible dict/list/primitive

    Raises:
        SerializationError: If a circular reference is detected

    Example:
        >>> from datetime import date
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class Person:
        ...     name: str
        ...     birth_date: date
        >>> p = Person(name="Alice", birth_date=date(1990, 5, 15))
        >>> serialize(p)
        {'__type__': '...Person', 'name': 'Alice', 'birth_date': '1990-05-15'}
    """
    if _seen is None:
        _seen = set()

    # None
    if obj is None:
        return None

    # Primitives
    if isinstance(obj, (str, int, float, bool)):
        return obj

    # Date/datetime
    if isinstance(obj, datetime):
        result = {"__datetime__": obj.isoformat()}
        return result
    if isinstance(obj, date):
        return obj.isoformat()

    # Decimal
    if isinstance(obj, Decimal):
        return {"__decimal__": str(obj)}

    # Enum
    if isinstance(obj, Enum):
        return {
            "__enum__": f"{type(obj).__module__}.{type(obj).__name__}",
            "value": obj.value,
            "name": obj.name,
        }

    # Circular reference detection for mutable compound objects
    obj_id = id(obj)
    if isinstance(obj, (list, dict, set)) or hasattr(obj, '__dict__'):
        if not isinstance(obj, (str, int, float, bool, type(None), date, Decimal, Enum)):
            if obj_id in _seen:
                raise SerializationError(
                    f"Circular reference detected: {type(obj).__name__}"
                )
            _seen.add(obj_id)

    # List/tuple
    if isinstance(obj, (list, tuple)):
        return [serialize(item, include_type, _seen) for item in obj]

    # Dict
    if isinstance(obj, dict):
        return {str(k): serialize(v, include_type, _seen) for k, v in obj.items()}

    # Check for registered serializer
    obj_type = type(obj)
    if obj_type in _serializers:
        serializer_func, _ = _serializers[obj_type]
        data = serializer_func(obj)
        if include_type:
            data[TYPE_KEY] = f"{obj_type.__module__}.{obj_type.__name__}"
        return data

    # Check for Serializable protocol (to_dict method)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        data = obj.to_dict()
        if include_type and TYPE_KEY not in data:
            data[TYPE_KEY] = f"{obj_type.__module__}.{obj_type.__name__}"
        return data

    # Dataclass
    if is_dataclass(obj) and not isinstance(obj, type):
        data = {}
        for field in fields(obj):
            value = getattr(obj, field.name)
            data[field.name] = serialize(value, include_type, _seen)
        if include_type:
            data[TYPE_KEY] = f"{obj_type.__module__}.{obj_type.__name__}"
        return data

    # Objects with __dict__
    if hasattr(obj, "__dict__"):
        data = {k: serialize(v, include_type, _seen) for k, v in obj.__dict__.items()
                if not k.startswith("_")}
        if include_type:
            data[TYPE_KEY] = f"{obj_type.__module__}.{obj_type.__name__}"
        return data

    # Fallback: convert to string
    logger.warning(f"Using string fallback for type {obj_type}")
    return str(obj)


def deserialize(data: Any, target_type: Optional[Type[T]] = None) -> T:
    """
    Deserialize data back to an object.

    Args:
        data: Serialized data (dict/list/primitive)
        target_type: Optional target type (if not embedded in data)

    Returns:
        Deserialized object

    Example:
        >>> data = {'__type__': '...Person', 'name': 'Alice', 'birth_date': '1990-05-15'}
        >>> person = deserialize(data)
    """
    # None
    if data is None:
        return None

    # Primitives
    if isinstance(data, (str, int, float, bool)):
        # Check if string is an ISO date
        if isinstance(data, str) and len(data) == 10 and data[4] == "-" and data[7] == "-":
            try:
                return date.fromisoformat(data)
            except ValueError:
                pass
        return data

    # List
    if isinstance(data, list):
        return [deserialize(item) for item in data]

    # Must be dict for remaining cases
    if not isinstance(data, dict):
        return data

    # Special markers
    if "__datetime__" in data:
        return datetime.fromisoformat(data["__datetime__"])

    if "__decimal__" in data:
        return Decimal(data["__decimal__"])

    if "__enum__" in data:
        return _deserialize_enum(data)

    # Determine target type
    if target_type is None and TYPE_KEY in data:
        type_name = data[TYPE_KEY]
        target_type = _resolve_type(type_name)

    if target_type is None:
        # Return as plain dict with deserialized values
        return {k: deserialize(v) for k, v in data.items() if k != TYPE_KEY}

    # Remove type key from data
    data_copy = {k: v for k, v in data.items() if k != TYPE_KEY}

    # Check for registered deserializer
    if target_type in _serializers:
        _, deserializer_func = _serializers[target_type]
        return deserializer_func(data_copy)

    # Check for from_dict class method
    if hasattr(target_type, "from_dict") and callable(getattr(target_type, "from_dict")):
        return target_type.from_dict(data_copy)

    # Dataclass
    if is_dataclass(target_type):
        return _deserialize_dataclass(data_copy, target_type)

    # Try direct instantiation
    try:
        return target_type(**data_copy)
    except Exception as e:
        logger.warning(f"Failed to instantiate {target_type}: {e}")
        return data_copy


def _deserialize_enum(data: Dict[str, Any]) -> Enum:
    """Deserialize an enum value."""
    enum_type_name = data["__enum__"]
    enum_type = _resolve_type(enum_type_name)

    if enum_type is None:
        raise ValueError(f"Unknown enum type: {enum_type_name}")

    # Try by name first, then by value
    name = data.get("name")
    value = data.get("value")

    if name and hasattr(enum_type, name):
        return getattr(enum_type, name)
    if value is not None:
        return enum_type(value)

    raise ValueError(f"Cannot deserialize enum: {data}")


def _deserialize_dataclass(data: Dict[str, Any], target_type: Type) -> Any:
    """Deserialize a dataclass."""
    field_types = {f.name: f.type for f in fields(target_type)}
    kwargs = {}

    for field_name, field_type in field_types.items():
        if field_name not in data:
            continue

        value = data[field_name]

        # Handle Optional types
        if hasattr(field_type, "__origin__"):
            origin = getattr(field_type, "__origin__")
            if origin is Union:
                # Get non-None types
                args = [a for a in field_type.__args__ if a is not type(None)]
                if len(args) == 1:
                    field_type = args[0]

        # Deserialize nested value
        if isinstance(value, dict) and TYPE_KEY in value:
            kwargs[field_name] = deserialize(value)
        elif isinstance(value, str) and field_type == date:
            kwargs[field_name] = date.fromisoformat(value)
        elif isinstance(value, list):
            kwargs[field_name] = [deserialize(item) for item in value]
        else:
            kwargs[field_name] = value

    return target_type(**kwargs)


def _resolve_type(type_name: str) -> Optional[Type]:
    """Resolve a type from its qualified name."""
    # Check registry first
    if type_name in _type_registry:
        return _type_registry[type_name]

    # Try to import
    try:
        parts = type_name.rsplit(".", 1)
        if len(parts) == 2:
            module_name, class_name = parts
            import importlib
            module = importlib.import_module(module_name)
            return getattr(module, class_name, None)
    except (ImportError, AttributeError) as e:
        logger.debug(f"Could not resolve type {type_name}: {e}")

    return None


# =============================================================================
# Convenience Functions
# =============================================================================


def to_json(obj: Any) -> str:
    """
    Serialize object to JSON string.

    Args:
        obj: Object to serialize

    Returns:
        JSON string
    """
    import json
    return json.dumps(serialize(obj), indent=2)


def from_json(json_str: str, target_type: Optional[Type[T]] = None) -> T:
    """
    Deserialize object from JSON string.

    Args:
        json_str: JSON string
        target_type: Optional target type

    Returns:
        Deserialized object
    """
    import json
    data = json.loads(json_str)
    return deserialize(data, target_type)


# =============================================================================
# Built-in Serializers for Core Types
# =============================================================================


def _register_builtin_serializers():
    """Register serializers for common QuantPricer types."""
    # These will be imported lazily to avoid circular imports

    # Register date explicitly (already handled in serialize, but for completeness)
    pass


# Initialize
_register_builtin_serializers()


# =============================================================================
# Exports
# =============================================================================


__all__ = [
    # Protocol
    "Serializable",
    # Functions
    "serialize",
    "deserialize",
    "to_json",
    "from_json",
    # Registration
    "register_serializer",
    "unregister_serializer",
    "get_serializer",
    # Exceptions
    "SerializationError",
    # Constants
    "TYPE_KEY",
]
