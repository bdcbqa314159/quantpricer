"""
QuantPricer Caching Module.

Provides caching for expensive computations like curve bootstrapping,
calibration results, and repeated pricing calculations.

Usage:
    >>> from quantpricer.core.cache import cached, clear_cache, get_cache_stats
    >>> @cached
    ... def expensive_calculation(x):
    ...     return x ** 2
"""

from __future__ import annotations

import functools
import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Optional,
    TypeVar,
    Tuple,
)
import logging

from quantpricer.core.config import get_config

logger = logging.getLogger(__name__)

T = TypeVar('T')
F = TypeVar('F', bound=Callable)


# =============================================================================
# Cache Statistics
# =============================================================================

@dataclass
class CacheStats:
    """Statistics for cache performance."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    size: int = 0
    max_size: int = 0
    memory_bytes: int = 0
    max_memory_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        """Cache hit rate as percentage."""
        total = self.hits + self.misses
        return (self.hits / total * 100) if total > 0 else 0.0

    @property
    def memory_mb(self) -> float:
        """Memory usage in MB."""
        return self.memory_bytes / (1024 * 1024)

    def __str__(self) -> str:
        mem_info = ""
        if self.max_memory_bytes > 0:
            mem_info = f", memory={self.memory_mb:.1f}MB"
        return (
            f"CacheStats(hits={self.hits}, misses={self.misses}, "
            f"hit_rate={self.hit_rate:.1f}%, size={self.size}/{self.max_size}{mem_info})"
        )


def _estimate_size(obj: Any) -> int:
    """
    Estimate memory size of an object in bytes.

    This is an approximation using sys.getsizeof with recursion for containers.
    For more accurate measurement, consider using pympler or objsize.
    """
    import sys

    seen = set()

    def sizeof(o):
        obj_id = id(o)
        if obj_id in seen:
            return 0
        seen.add(obj_id)

        size = sys.getsizeof(o)

        if isinstance(o, dict):
            size += sum(sizeof(k) + sizeof(v) for k, v in o.items())
        elif isinstance(o, (list, tuple, set, frozenset)):
            size += sum(sizeof(item) for item in o)
        elif hasattr(o, '__dict__'):
            size += sizeof(o.__dict__)
        elif hasattr(o, '__slots__'):
            size += sum(sizeof(getattr(o, slot, None))
                       for slot in o.__slots__ if hasattr(o, slot))

        return size

    return sizeof(obj)


# =============================================================================
# LRU Cache Implementation
# =============================================================================

class LRUCache(Generic[T]):
    """
    Thread-safe LRU cache with TTL and memory-based eviction support.

    Features:
    - Configurable max size (count-based)
    - Optional max memory (memory-based eviction)
    - Optional TTL (time-to-live)
    - Thread-safe operations
    - Statistics tracking
    - Readable key tracking for pattern-based invalidation

    Example:
        >>> # Count-based cache
        >>> cache = LRUCache(max_size=1000)

        >>> # Memory-based cache (100MB limit)
        >>> cache = LRUCache(max_memory_mb=100)

        >>> # Combined limits
        >>> cache = LRUCache(max_size=1000, max_memory_mb=100)
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: Optional[int] = None,
        max_memory_mb: Optional[float] = None,
    ):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.max_memory_bytes = int(max_memory_mb * 1024 * 1024) if max_memory_mb else 0
        self._cache: OrderedDict[str, Tuple[T, float, int]] = OrderedDict()  # key -> (value, timestamp, size_bytes)
        self._readable_keys: Dict[str, str] = {}  # hash -> readable key
        self._lock = threading.RLock()
        self._total_memory_bytes = 0
        self._stats = CacheStats(max_size=max_size, max_memory_bytes=self.max_memory_bytes)
        self._per_function_stats: Dict[str, CacheStats] = {}

    def _extract_function_name(self, readable_key: str | None) -> str:
        """Extract function name from readable key like 'module.func(args...)'."""
        if not readable_key:
            return "__unknown__"
        paren = readable_key.find('(')
        return readable_key[:paren] if paren > 0 else readable_key

    def _get_or_create_function_stats(self, func_name: str) -> CacheStats:
        """Get or create per-function CacheStats."""
        if func_name not in self._per_function_stats:
            self._per_function_stats[func_name] = CacheStats()
        return self._per_function_stats[func_name]

    def per_function_stats(self) -> Dict[str, CacheStats]:
        """Return cache stats broken down by function."""
        return dict(self._per_function_stats)

    def get(self, key: str) -> Optional[T]:
        """Get value from cache, or None if not found/expired."""
        with self._lock:
            func_name = self._extract_function_name(
                self._readable_keys.get(key)
            )

            if key not in self._cache:
                self._stats.misses += 1
                func_stats = self._get_or_create_function_stats(func_name)
                func_stats.misses += 1
                return None

            value, timestamp, size_bytes = self._cache[key]

            # Check TTL
            if self.ttl_seconds is not None:
                if time.time() - timestamp > self.ttl_seconds:
                    self._total_memory_bytes -= size_bytes
                    del self._cache[key]
                    self._stats.misses += 1
                    self._stats.memory_bytes = self._total_memory_bytes
                    func_stats = self._get_or_create_function_stats(func_name)
                    func_stats.misses += 1
                    return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            self._stats.hits += 1
            func_stats = self._get_or_create_function_stats(func_name)
            func_stats.hits += 1
            return value

    def set(self, key: str, value: T, readable_key: Optional[str] = None) -> None:
        """Set value in cache.

        Args:
            key: Hashed cache key
            value: Value to cache
            readable_key: Optional original key string for pattern matching
        """
        with self._lock:
            # Estimate size of the new value
            size_bytes = _estimate_size(value) if self.max_memory_bytes > 0 else 0

            # Remove if exists to update position
            if key in self._cache:
                _, _, old_size = self._cache[key]
                self._total_memory_bytes -= old_size
                del self._cache[key]
                if key in self._readable_keys:
                    del self._readable_keys[key]

            # Evict oldest entries if at count capacity
            while len(self._cache) >= self.max_size:
                evicted_key, (_, _, evicted_size) = self._cache.popitem(last=False)
                self._total_memory_bytes -= evicted_size
                if evicted_key in self._readable_keys:
                    del self._readable_keys[evicted_key]
                self._stats.evictions += 1

            # Evict oldest entries if at memory capacity
            while (self.max_memory_bytes > 0 and
                   self._total_memory_bytes + size_bytes > self.max_memory_bytes and
                   len(self._cache) > 0):
                evicted_key, (_, _, evicted_size) = self._cache.popitem(last=False)
                self._total_memory_bytes -= evicted_size
                if evicted_key in self._readable_keys:
                    del self._readable_keys[evicted_key]
                self._stats.evictions += 1

            self._cache[key] = (value, time.time(), size_bytes)
            self._total_memory_bytes += size_bytes
            if readable_key:
                self._readable_keys[key] = readable_key
            self._stats.size = len(self._cache)
            self._stats.memory_bytes = self._total_memory_bytes

    def clear(self) -> None:
        """Clear all cached values."""
        with self._lock:
            self._cache.clear()
            self._readable_keys.clear()
            self._total_memory_bytes = 0
            self._stats.size = 0
            self._stats.memory_bytes = 0

    def invalidate(self, key: str) -> bool:
        """Remove specific key from cache."""
        with self._lock:
            if key in self._cache:
                _, _, size_bytes = self._cache[key]
                self._total_memory_bytes -= size_bytes
                del self._cache[key]
                if key in self._readable_keys:
                    del self._readable_keys[key]
                self._stats.size = len(self._cache)
                self._stats.memory_bytes = self._total_memory_bytes
                return True
            return False

    @property
    def stats(self) -> CacheStats:
        """Get cache statistics."""
        return self._stats


# =============================================================================
# Global Cache Instances
# =============================================================================

_curve_cache: Optional[LRUCache] = None
_pricing_cache: Optional[LRUCache] = None
_calibration_cache: Optional[LRUCache] = None


def _get_curve_cache() -> LRUCache:
    """Get or create the curve cache."""
    global _curve_cache
    if _curve_cache is None:
        config = get_config()
        _curve_cache = LRUCache(
            max_size=config.performance.cache_max_size,
            ttl_seconds=config.performance.cache_ttl_seconds,
        )
    return _curve_cache


def _get_pricing_cache() -> LRUCache:
    """Get or create the pricing cache."""
    global _pricing_cache
    if _pricing_cache is None:
        config = get_config()
        _pricing_cache = LRUCache(
            max_size=config.performance.cache_max_size,
            ttl_seconds=config.performance.cache_ttl_seconds,
        )
    return _pricing_cache


def _get_calibration_cache() -> LRUCache:
    """Get or create the calibration cache."""
    global _calibration_cache
    if _calibration_cache is None:
        config = get_config()
        _calibration_cache = LRUCache(
            max_size=config.performance.cache_max_size // 4,  # Smaller for calibration
            ttl_seconds=config.performance.cache_ttl_seconds,
        )
    return _calibration_cache


# =============================================================================
# Cache Key Generation
# =============================================================================

def _generate_cache_key(*args, **kwargs) -> tuple[str, str]:
    """
    Generate a cache key from function arguments.

    Returns:
        Tuple of (hashed_key, readable_key) where:
        - hashed_key: MD5 hash for compact storage
        - readable_key: Original serialized string for pattern matching
    """
    key_parts = []

    for arg in args:
        key_parts.append(_serialize_for_key(arg))

    for k, v in sorted(kwargs.items()):
        key_parts.append(f"{k}={_serialize_for_key(v)}")

    key_string = "|".join(key_parts)
    hashed_key = hashlib.md5(key_string.encode()).hexdigest()
    return hashed_key, key_string


def _serialize_for_key(obj: Any) -> str:
    """
    Serialize an object for use in cache key.

    This function produces stable, deterministic keys that work across
    processes. Avoids using Python's hash() which is randomized per process.
    """
    if obj is None:
        return "None"
    if isinstance(obj, (str, int, float, bool)):
        return str(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, (list, tuple)):
        return f"[{','.join(_serialize_for_key(x) for x in obj)}]"
    if isinstance(obj, dict):
        items = sorted((k, _serialize_for_key(v)) for k, v in obj.items())
        return f"{{{','.join(f'{k}:{v}' for k, v in items)}}}"

    # For enums, use the name (check early to avoid __dict__ issues)
    if hasattr(obj, 'value') and hasattr(obj, 'name') and hasattr(obj, '_name_'):
        return f"{type(obj).__name__}.{obj.name}"

    # Check for cache_key method (preferred for custom objects)
    if hasattr(obj, 'cache_key'):
        try:
            return str(obj.cache_key())
        except Exception:
            pass

    # Check for __getstate__ (pickle-compatible serialization)
    if hasattr(obj, '__getstate__'):
        try:
            state = obj.__getstate__()
            return f"{type(obj).__name__}({_serialize_for_key(state)})"
        except Exception:
            pass

    # Check for __dict__ (dataclasses, regular objects)
    # Skip if it looks like an enum (has _name_ attribute)
    if hasattr(obj, '__dict__') and obj.__dict__ and not hasattr(obj, '_name_'):
        try:
            items = sorted((k, _serialize_for_key(v)) for k, v in obj.__dict__.items()
                          if not k.startswith('_'))
            return f"{type(obj).__name__}({','.join(f'{k}:{v}' for k, v in items)})"
        except Exception:
            pass

    # Fallback: use repr which should be deterministic for most objects
    # This is better than id() which changes across processes
    try:
        return f"{type(obj).__name__}({repr(obj)})"
    except Exception:
        # Last resort: type name only (may cause collisions but won't break)
        return f"{type(obj).__name__}"


# =============================================================================
# Caching Decorators
# =============================================================================

def cached(
    cache_type: str = 'pricing',
    key_func: Optional[Callable[..., str]] = None,
) -> Callable[[F], F]:
    """
    Decorator to cache function results.

    Args:
        cache_type: Type of cache to use ('pricing', 'curve', 'calibration').
        key_func: Optional custom function to generate cache key.

    Returns:
        Decorated function.

    Examples:
        >>> @cached()
        ... def expensive_calculation(x, y):
        ...     return x + y

        >>> @cached(cache_type='curve')
        ... def bootstrap_curve(quotes):
        ...     ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            config = get_config()
            if not config.performance.cache_enabled:
                return func(*args, **kwargs)

            # Get appropriate cache
            if cache_type == 'curve':
                cache = _get_curve_cache()
            elif cache_type == 'calibration':
                cache = _get_calibration_cache()
            else:
                cache = _get_pricing_cache()

            # Generate key
            if key_func is not None:
                key = key_func(*args, **kwargs)
                readable_key = key  # Custom key function returns readable key
            else:
                hashed_key, readable_key = _generate_cache_key(*args, **kwargs)
                key = f"{func.__module__}.{func.__name__}:{hashed_key}"
                readable_key = f"{func.__module__}.{func.__name__}:{readable_key}"

            # Check cache
            result = cache.get(key)
            if result is not None:
                logger.debug(f"Cache hit for {func.__name__}")
                return result

            # Compute and cache
            logger.debug(f"Cache miss for {func.__name__}")
            result = func(*args, **kwargs)
            cache.set(key, result, readable_key=readable_key)
            return result

        return wrapper  # type: ignore
    return decorator


def cached_method(
    cache_type: str = 'pricing',
) -> Callable[[F], F]:
    """
    Decorator to cache method results, including self in key.

    Args:
        cache_type: Type of cache to use.

    Returns:
        Decorated method.
    """
    def decorator(method: F) -> F:
        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            config = get_config()
            if not config.performance.cache_enabled:
                return method(self, *args, **kwargs)

            if cache_type == 'curve':
                cache = _get_curve_cache()
            elif cache_type == 'calibration':
                cache = _get_calibration_cache()
            else:
                cache = _get_pricing_cache()

            # Include self in key
            self_key = _serialize_for_key(self)
            hashed_key, readable_key = _generate_cache_key(*args, **kwargs)
            key = (
                f"{method.__module__}.{self.__class__.__name__}.{method.__name__}:"
                f"{self_key}:{hashed_key}"
            )
            readable_key = (
                f"{method.__module__}.{self.__class__.__name__}.{method.__name__}:"
                f"{self_key}:{readable_key}"
            )

            result = cache.get(key)
            if result is not None:
                return result

            result = method(self, *args, **kwargs)
            cache.set(key, result, readable_key=readable_key)
            return result

        return wrapper  # type: ignore
    return decorator


# =============================================================================
# Cache Management Functions
# =============================================================================

def clear_cache(cache_type: Optional[str] = None) -> None:
    """
    Clear cache(s).

    Args:
        cache_type: Specific cache to clear, or None for all.

    Examples:
        >>> clear_cache()  # Clear all
        >>> clear_cache('curve')  # Clear curve cache only
    """
    if cache_type is None or cache_type == 'pricing':
        _get_pricing_cache().clear()
    if cache_type is None or cache_type == 'curve':
        _get_curve_cache().clear()
    if cache_type is None or cache_type == 'calibration':
        _get_calibration_cache().clear()

    logger.info(f"Cleared cache: {cache_type or 'all'}")


def get_cache_stats(cache_type: str = 'pricing') -> CacheStats:
    """
    Get cache statistics.

    Args:
        cache_type: Which cache to get stats for.

    Returns:
        CacheStats object.
    """
    if cache_type == 'curve':
        return _get_curve_cache().stats
    elif cache_type == 'calibration':
        return _get_calibration_cache().stats
    else:
        return _get_pricing_cache().stats


def get_all_cache_stats() -> Dict[str, CacheStats]:
    """Get statistics for all caches."""
    return {
        'pricing': get_cache_stats('pricing'),
        'curve': get_cache_stats('curve'),
        'calibration': get_cache_stats('calibration'),
    }


def get_per_function_stats(cache_type: str = 'pricing') -> Dict[str, CacheStats]:
    """
    Get cache stats broken down by function.

    Args:
        cache_type: Which cache to get stats for ('pricing', 'curve', 'calibration').

    Returns:
        Dict mapping function name to CacheStats.
    """
    if cache_type == 'curve':
        return _get_curve_cache().per_function_stats()
    elif cache_type == 'calibration':
        return _get_calibration_cache().per_function_stats()
    else:
        return _get_pricing_cache().per_function_stats()


def invalidate_for_date(valuation_date: date) -> int:
    """
    Invalidate all cache entries for a specific valuation date.

    Scans cache keys for the date pattern (ISO format: YYYY-MM-DD) and
    removes matching entries. This is useful when market data for a
    specific date has been updated and cached prices need to be refreshed.

    Args:
        valuation_date: The date for which to invalidate cache entries

    Returns:
        Number of entries invalidated across all caches

    Example:
        >>> invalidate_for_date(date(2024, 1, 15))
        12  # Invalidated 12 entries containing 2024-01-15
    """
    date_str = valuation_date.isoformat()
    total_invalidated = 0

    for cache_type, cache in [
        ('pricing', _get_pricing_cache()),
        ('curve', _get_curve_cache()),
        ('calibration', _get_calibration_cache()),
    ]:
        invalidated = _invalidate_keys_containing(cache, date_str)
        if invalidated > 0:
            logger.info(f"Invalidated {invalidated} {cache_type} cache entries for {date_str}")
        total_invalidated += invalidated

    return total_invalidated


def _invalidate_keys_containing(cache: LRUCache, pattern: str) -> int:
    """
    Invalidate all cache entries whose readable keys contain the given pattern.

    Args:
        cache: The cache to scan
        pattern: String pattern to match in readable keys

    Returns:
        Number of entries invalidated
    """
    with cache._lock:
        # Find keys whose readable key contains the pattern
        keys_to_remove = [
            key for key, readable_key in cache._readable_keys.items()
            if pattern in readable_key
        ]
        for key in keys_to_remove:
            if key in cache._cache:
                _, _, size_bytes = cache._cache[key]
                cache._total_memory_bytes -= size_bytes
                del cache._cache[key]
            if key in cache._readable_keys:
                del cache._readable_keys[key]
        if keys_to_remove:
            cache._stats.size = len(cache._cache)
            cache._stats.memory_bytes = cache._total_memory_bytes
        return len(keys_to_remove)


# =============================================================================
# Context Manager
# =============================================================================

class disable_cache:
    """
    Context manager to temporarily disable caching.

    Examples:
        >>> with disable_cache():
        ...     result = expensive_calculation()  # Not cached
    """

    def __init__(self):
        self._original_value: Optional[bool] = None

    def __enter__(self):
        from quantpricer.core.config import get_config, set_config
        self._original_value = get_config().performance.cache_enabled
        set_config(cache_enabled=False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        from quantpricer.core.config import set_config
        set_config(cache_enabled=self._original_value)
        return False


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Cache classes
    "LRUCache",
    "CacheStats",
    # Decorators
    "cached",
    "cached_method",
    # Management functions
    "clear_cache",
    "get_cache_stats",
    "get_all_cache_stats",
    "invalidate_for_date",
    # Context manager
    "disable_cache",
]
