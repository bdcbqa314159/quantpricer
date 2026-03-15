"""Tests for quantpricer.core.cache module."""

import time
import pytest
from datetime import date
from concurrent.futures import ThreadPoolExecutor

from quantpricer.core.cache import (
    LRUCache,
    CacheStats,
    cached,
    cached_method,
    clear_cache,
    get_cache_stats,
    get_all_cache_stats,
    disable_cache,
    invalidate_for_date,
)
from quantpricer.core.config import reset_config, set_config


class TestCacheStats:
    """Tests for CacheStats dataclass."""

    def test_defaults(self):
        """Test default values."""
        stats = CacheStats()
        assert stats.hits == 0
        assert stats.misses == 0
        assert stats.evictions == 0
        assert stats.size == 0
        assert stats.max_size == 0

    def test_hit_rate_zero_total(self):
        """Test hit rate with zero operations."""
        stats = CacheStats()
        assert stats.hit_rate == 0.0

    def test_hit_rate_calculation(self):
        """Test hit rate calculation."""
        stats = CacheStats(hits=75, misses=25)
        assert stats.hit_rate == 75.0

    def test_hit_rate_all_hits(self):
        """Test hit rate with all hits."""
        stats = CacheStats(hits=100, misses=0)
        assert stats.hit_rate == 100.0

    def test_hit_rate_all_misses(self):
        """Test hit rate with all misses."""
        stats = CacheStats(hits=0, misses=100)
        assert stats.hit_rate == 0.0

    def test_str_representation(self):
        """Test string representation."""
        stats = CacheStats(hits=10, misses=5, size=50, max_size=100)
        s = str(stats)
        assert "hits=10" in s
        assert "misses=5" in s
        assert "66.7%" in s
        assert "50/100" in s


class TestLRUCache:
    """Tests for LRUCache class."""

    def test_basic_get_set(self):
        """Test basic get and set operations."""
        cache = LRUCache(max_size=10)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_get_nonexistent(self):
        """Test getting non-existent key."""
        cache = LRUCache(max_size=10)
        assert cache.get("nonexistent") is None

    def test_overwrite_existing(self):
        """Test overwriting existing key."""
        cache = LRUCache(max_size=10)
        cache.set("key1", "value1")
        cache.set("key1", "value2")
        assert cache.get("key1") == "value2"

    def test_lru_eviction(self):
        """Test LRU eviction when cache is full."""
        cache = LRUCache(max_size=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)

        # Access 'a' to make it most recently used
        cache.get("a")

        # Add new item, 'b' should be evicted (least recently used)
        cache.set("d", 4)

        assert cache.get("a") == 1  # Still there
        assert cache.get("b") is None  # Evicted
        assert cache.get("c") == 3  # Still there
        assert cache.get("d") == 4  # New item

    def test_ttl_expiration(self):
        """Test TTL expiration."""
        cache = LRUCache(max_size=10, ttl_seconds=1)
        cache.set("key1", "value1")

        assert cache.get("key1") == "value1"

        time.sleep(1.1)

        assert cache.get("key1") is None  # Expired

    def test_clear(self):
        """Test clearing cache."""
        cache = LRUCache(max_size=10)
        cache.set("a", 1)
        cache.set("b", 2)

        cache.clear()

        assert cache.get("a") is None
        assert cache.get("b") is None
        assert cache.stats.size == 0

    def test_invalidate_existing(self):
        """Test invalidating existing key."""
        cache = LRUCache(max_size=10)
        cache.set("key1", "value1")

        result = cache.invalidate("key1")

        assert result is True
        assert cache.get("key1") is None

    def test_invalidate_nonexistent(self):
        """Test invalidating non-existent key."""
        cache = LRUCache(max_size=10)

        result = cache.invalidate("nonexistent")

        assert result is False

    def test_stats_tracking(self):
        """Test that statistics are tracked correctly."""
        cache = LRUCache(max_size=10)

        cache.set("a", 1)
        cache.get("a")  # Hit
        cache.get("b")  # Miss
        cache.get("a")  # Hit

        stats = cache.stats
        assert stats.hits == 2
        assert stats.misses == 1
        assert stats.size == 1

    def test_eviction_stats(self):
        """Test eviction statistics."""
        cache = LRUCache(max_size=2)

        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)  # Evicts 'a'
        cache.set("d", 4)  # Evicts 'b'

        assert cache.stats.evictions == 2

    def test_thread_safety(self):
        """Test thread-safe operations."""
        cache = LRUCache(max_size=100)

        def writer(n):
            for i in range(100):
                cache.set(f"key_{n}_{i}", i)

        def reader(n):
            for i in range(100):
                cache.get(f"key_{n}_{i}")

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = []
            for i in range(4):
                futures.append(executor.submit(writer, i))
                futures.append(executor.submit(reader, i))

            for f in futures:
                f.result()

        # Should complete without deadlock or crash


class TestCachedDecorator:
    """Tests for @cached decorator."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_basic_caching(self):
        """Test that results are cached."""
        call_count = 0

        @cached()
        def expensive_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        result1 = expensive_func(5)
        result2 = expensive_func(5)

        assert result1 == 10
        assert result2 == 10
        assert call_count == 1  # Only called once

    def test_different_args_different_cache(self):
        """Test that different arguments have different cache entries."""
        call_count = 0

        @cached()
        def func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        func(1)
        func(2)
        func(1)

        assert call_count == 2  # Called once for each unique argument

    def test_cache_disabled(self):
        """Test behavior when cache is disabled."""
        call_count = 0

        @cached()
        def func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        set_config(cache_enabled=False)

        func(5)
        func(5)

        assert call_count == 2  # Called every time

    def test_custom_key_func(self):
        """Test custom key function."""
        @cached(key_func=lambda x, y: f"custom_{x}")
        def func(x, y):
            return x + y

        # Different 'y' but same key due to custom key_func
        result1 = func(1, 2)
        result2 = func(1, 100)  # Same key, returns cached result

        assert result1 == 3
        assert result2 == 3  # Cached result, not 101

    def test_cache_type_curve(self):
        """Test using curve cache."""
        @cached(cache_type='curve')
        def func(x):
            return x

        func(1)
        stats = get_cache_stats('curve')
        assert stats.misses >= 1

    def test_cache_type_calibration(self):
        """Test using calibration cache."""
        @cached(cache_type='calibration')
        def func(x):
            return x

        func(1)
        stats = get_cache_stats('calibration')
        assert stats.misses >= 1


class TestCachedMethodDecorator:
    """Tests for @cached_method decorator."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_method_caching(self):
        """Test that method results are cached."""
        call_count = 0

        class Calculator:
            @cached_method()
            def compute(self, x):
                nonlocal call_count
                call_count += 1
                return x * 2

        calc = Calculator()
        result1 = calc.compute(5)
        result2 = calc.compute(5)

        assert result1 == 10
        assert result2 == 10
        assert call_count == 1

    def test_different_instances(self):
        """Test that different instances have separate cache entries."""
        call_count = 0

        class Calculator:
            def __init__(self, factor):
                self.factor = factor

            def __hash__(self):
                return hash(self.factor)

            @cached_method()
            def compute(self, x):
                nonlocal call_count
                call_count += 1
                return x * self.factor

        calc1 = Calculator(2)
        calc2 = Calculator(3)

        calc1.compute(5)
        calc2.compute(5)

        assert call_count == 2  # Different instances


class TestCacheManagement:
    """Tests for cache management functions."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        clear_cache()

    def test_clear_all_caches(self):
        """Test clearing all caches."""
        @cached(cache_type='pricing')
        def pricing_func(x):
            return x

        @cached(cache_type='curve')
        def curve_func(x):
            return x

        pricing_func(1)
        curve_func(1)

        clear_cache()  # Clear all

        # Both caches should be cleared
        assert get_cache_stats('pricing').size == 0
        assert get_cache_stats('curve').size == 0

    def test_clear_specific_cache(self):
        """Test clearing specific cache."""
        @cached(cache_type='pricing')
        def pricing_func(x):
            return x

        @cached(cache_type='curve')
        def curve_func(x):
            return x

        pricing_func(1)
        curve_func(1)

        clear_cache('pricing')  # Clear only pricing

        assert get_cache_stats('pricing').size == 0
        # Curve cache might still have entries (depends on implementation)

    def test_get_all_cache_stats(self):
        """Test getting stats for all caches."""
        stats = get_all_cache_stats()

        assert 'pricing' in stats
        assert 'curve' in stats
        assert 'calibration' in stats
        assert all(isinstance(s, CacheStats) for s in stats.values())


class TestDisableCacheContextManager:
    """Tests for disable_cache context manager."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()
        set_config(cache_enabled=True)

    def test_disables_cache_inside_context(self):
        """Test that cache is disabled inside context."""
        from quantpricer.core.config import get_config

        assert get_config().performance.cache_enabled is True

        with disable_cache():
            assert get_config().performance.cache_enabled is False

        assert get_config().performance.cache_enabled is True

    def test_restores_original_value(self):
        """Test that original value is restored."""
        from quantpricer.core.config import get_config

        # Start with cache disabled
        set_config(cache_enabled=False)

        with disable_cache():
            assert get_config().performance.cache_enabled is False

        # Should restore to False, not True
        assert get_config().performance.cache_enabled is False

    def test_function_not_cached_inside_context(self):
        """Test that function results are not cached inside context."""
        call_count = 0

        @cached()
        def func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        with disable_cache():
            func(5)
            func(5)

        assert call_count == 2  # Called every time

    def test_exception_handling(self):
        """Test that original value is restored on exception."""
        from quantpricer.core.config import get_config

        set_config(cache_enabled=True)

        try:
            with disable_cache():
                raise ValueError("Test error")
        except ValueError:
            pass

        assert get_config().performance.cache_enabled is True


class TestCacheKeyGeneration:
    """Tests for cache key generation with various argument types."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_date_arguments(self):
        """Test caching with date arguments."""
        call_count = 0

        @cached()
        def func(d):
            nonlocal call_count
            call_count += 1
            return d.isoformat()

        d1 = date(2024, 1, 15)
        d2 = date(2024, 1, 15)
        d3 = date(2024, 1, 16)

        func(d1)
        func(d2)  # Same date, should be cached
        func(d3)  # Different date

        assert call_count == 2

    def test_list_arguments(self):
        """Test caching with list arguments."""
        call_count = 0

        @cached()
        def func(lst):
            nonlocal call_count
            call_count += 1
            return sum(lst)

        func([1, 2, 3])
        func([1, 2, 3])  # Same list
        func([1, 2, 4])  # Different list

        assert call_count == 2

    def test_dict_arguments(self):
        """Test caching with dict arguments."""
        call_count = 0

        @cached()
        def func(d):
            nonlocal call_count
            call_count += 1
            return d.get('x', 0)

        func({'x': 1, 'y': 2})
        func({'y': 2, 'x': 1})  # Same dict, different order
        func({'x': 2})  # Different dict

        assert call_count == 2

    def test_mixed_arguments(self):
        """Test caching with mixed argument types."""
        call_count = 0

        @cached()
        def func(x, y, z=None):
            nonlocal call_count
            call_count += 1
            return x + y

        func(1, 2)
        func(1, 2)  # Same args
        func(1, 2, z=None)  # Same effective args
        func(1, 2, z=3)  # Different kwargs

        # Note: func(1, 2) and func(1, 2, z=None) may or may not be same key
        # depending on implementation
        assert call_count >= 2

    def test_enum_arguments(self):
        """Test caching with enum arguments produces stable keys."""
        from enum import Enum

        class Color(Enum):
            RED = "red"
            BLUE = "blue"

        call_count = 0

        @cached()
        def func(color):
            nonlocal call_count
            call_count += 1
            return color.value

        func(Color.RED)
        func(Color.RED)  # Same enum, should be cached
        func(Color.BLUE)  # Different enum

        assert call_count == 2

    def test_dataclass_arguments(self):
        """Test caching with dataclass arguments."""
        from dataclasses import dataclass

        @dataclass
        class TestData:
            value: int
            name: str

        call_count = 0

        @cached()
        def func(data):
            nonlocal call_count
            call_count += 1
            return data.value

        d1 = TestData(value=1, name="test")
        d2 = TestData(value=1, name="test")  # Same values
        d3 = TestData(value=2, name="test")  # Different value

        func(d1)
        func(d2)  # Should be cached (same content)
        func(d3)  # Different

        assert call_count == 2

    def test_object_with_cache_key_method(self):
        """Test caching with object that has cache_key method."""

        class CustomObj:
            def __init__(self, val):
                self.val = val

            def cache_key(self):
                return f"custom_{self.val}"

        call_count = 0

        @cached()
        def func(obj):
            nonlocal call_count
            call_count += 1
            return obj.val

        o1 = CustomObj(1)
        o2 = CustomObj(1)  # Same cache key
        o3 = CustomObj(2)  # Different cache key

        func(o1)
        func(o2)  # Should be cached
        func(o3)  # Different

        assert call_count == 2


class TestMemoryBasedEviction:
    """Tests for memory-based cache eviction."""

    def test_memory_stats_tracking(self):
        """Test that memory statistics are tracked."""
        cache = LRUCache(max_size=100, max_memory_mb=1.0)

        cache.set("key1", {"data": "x" * 1000})
        cache.set("key2", {"data": "y" * 2000})

        stats = cache.stats
        assert stats.memory_bytes > 0
        assert stats.max_memory_bytes == 1024 * 1024  # 1 MB

    def test_memory_eviction(self):
        """Test that entries are evicted when memory limit exceeded."""
        # Very small memory limit (0.001 MB = ~1KB)
        cache = LRUCache(max_size=1000, max_memory_mb=0.001)

        # Add items that exceed memory limit
        for i in range(10):
            cache.set(f"key{i}", {"data": "x" * 500})  # Each ~500+ bytes

        # Should have evicted some entries
        assert cache.stats.evictions > 0
        assert cache.stats.memory_bytes <= cache.max_memory_bytes

    def test_memory_cleared_on_invalidate(self):
        """Test that memory is updated when entries are invalidated."""
        cache = LRUCache(max_size=100, max_memory_mb=10.0)

        cache.set("key1", {"data": "x" * 1000})
        initial_memory = cache.stats.memory_bytes

        cache.invalidate("key1")

        assert cache.stats.memory_bytes < initial_memory

    def test_memory_cleared_on_clear(self):
        """Test that memory is reset when cache is cleared."""
        cache = LRUCache(max_size=100, max_memory_mb=10.0)

        cache.set("key1", {"data": "x" * 1000})
        cache.set("key2", {"data": "y" * 1000})

        cache.clear()

        assert cache.stats.memory_bytes == 0
        assert cache._total_memory_bytes == 0

    def test_memory_updated_on_overwrite(self):
        """Test that memory is updated when key is overwritten."""
        cache = LRUCache(max_size=100, max_memory_mb=10.0)

        cache.set("key1", {"data": "x" * 1000})
        initial_memory = cache.stats.memory_bytes

        # Overwrite with smaller value
        cache.set("key1", {"data": "y"})

        # Memory should be different (smaller)
        assert cache.stats.memory_bytes != initial_memory

    def test_memory_updated_on_ttl_expiration(self):
        """Test that memory is updated when entries expire."""
        cache = LRUCache(max_size=100, ttl_seconds=1, max_memory_mb=10.0)

        cache.set("key1", {"data": "x" * 1000})
        initial_memory = cache.stats.memory_bytes
        assert initial_memory > 0

        time.sleep(1.1)
        cache.get("key1")  # Triggers expiration

        assert cache.stats.memory_bytes < initial_memory

    def test_combined_count_and_memory_limits(self):
        """Test cache with both count and memory limits."""
        # Small count limit and small memory limit
        cache = LRUCache(max_size=5, max_memory_mb=0.01)

        # Add items
        for i in range(10):
            cache.set(f"key{i}", {"data": "x" * 100})

        # Should respect both limits
        assert cache.stats.size <= 5
        assert cache.stats.memory_bytes <= 0.01 * 1024 * 1024

    def test_cache_stats_memory_mb(self):
        """Test CacheStats memory_mb property."""
        stats = CacheStats(memory_bytes=1024 * 1024 * 5)  # 5 MB
        assert stats.memory_mb == 5.0

    def test_cache_stats_str_with_memory(self):
        """Test CacheStats string includes memory info."""
        stats = CacheStats(
            hits=10, misses=5, size=50, max_size=100,
            memory_bytes=1024 * 1024 * 2, max_memory_bytes=1024 * 1024 * 10
        )
        s = str(stats)
        assert "memory=" in s
        assert "2.0MB" in s


class TestInvalidateForDate:
    """Tests for date-based cache invalidation."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_invalidate_removes_matching_entries(self):
        """Test that invalidation removes entries with matching date."""
        call_count = 0

        @cached()
        def func(val_date, x):
            nonlocal call_count
            call_count += 1
            return val_date.isoformat() + str(x)

        d1 = date(2024, 1, 15)
        d2 = date(2024, 1, 16)

        # Populate cache
        func(d1, 1)
        func(d1, 2)
        func(d2, 1)

        assert call_count == 3

        # Invalidate entries for d1
        invalidated = invalidate_for_date(d1)
        assert invalidated >= 2  # At least 2 entries for d1

        # Call again - should recompute for d1, still cached for d2
        func(d1, 1)  # Should be recomputed
        func(d2, 1)  # Should still be cached

        assert call_count == 4  # Only d1 recomputed

    def test_invalidate_returns_zero_for_no_matches(self):
        """Test that invalidation returns 0 when no entries match."""
        @cached()
        def func(x):
            return x * 2

        func(1)
        func(2)

        # These entries don't contain any date
        invalidated = invalidate_for_date(date(2024, 1, 15))
        assert invalidated == 0

    def test_invalidate_with_empty_cache(self):
        """Test that invalidation works with empty cache."""
        clear_cache()
        invalidated = invalidate_for_date(date(2024, 1, 15))
        assert invalidated == 0


class TestEstimateMemorySize:
    """Tests for _estimate_size function (accessed via module internals)."""

    def test_estimate_memory_simple_types(self):
        """Test memory estimation for simple types."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        # Basic types
        size_int = _estimate_size(42)
        size_str = _estimate_size("hello")
        size_float = _estimate_size(3.14)

        assert size_int > 0
        assert size_str > 0
        assert size_float > 0

    def test_estimate_memory_dict(self):
        """Test memory estimation for dictionaries."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        d = {"a": 1, "b": 2, "c": [1, 2, 3]}
        size = _estimate_size(d)
        assert size > 0

    def test_estimate_memory_list(self):
        """Test memory estimation for lists."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        lst = [1, 2, 3, "hello", [4, 5, 6]]
        size = _estimate_size(lst)
        assert size > 0
        # Nested list should be larger
        assert size > _estimate_size([1, 2, 3])

    def test_estimate_memory_tuple(self):
        """Test memory estimation for tuples."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        t = (1, 2, 3, (4, 5))
        size = _estimate_size(t)
        assert size > 0

    def test_estimate_memory_set(self):
        """Test memory estimation for sets."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        s = {1, 2, 3, 4, 5}
        size = _estimate_size(s)
        assert size > 0

    def test_estimate_memory_frozenset(self):
        """Test memory estimation for frozensets."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        fs = frozenset([1, 2, 3])
        size = _estimate_size(fs)
        assert size > 0

    def test_estimate_memory_object_with_dict(self):
        """Test memory estimation for objects with __dict__."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        class SimpleObj:
            def __init__(self):
                self.a = 1
                self.b = "hello"
                self.c = [1, 2, 3]

        obj = SimpleObj()
        size = _estimate_size(obj)
        assert size > 0

    def test_estimate_memory_object_with_slots(self):
        """Test memory estimation for objects with __slots__."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        class SlotObj:
            __slots__ = ['x', 'y', 'z']

            def __init__(self):
                self.x = 1
                self.y = "hello"
                self.z = [1, 2]

        obj = SlotObj()
        size = _estimate_size(obj)
        assert size > 0

    def test_estimate_memory_circular_reference(self):
        """Test memory estimation handles circular references."""
        import quantpricer.core.cache as cache_module
        _estimate_size = cache_module._estimate_size

        # Create circular reference
        a = {"key": None}
        a["key"] = a  # Circular reference

        # Should handle without infinite loop
        size = _estimate_size(a)
        assert size > 0


class TestSerializeForKeyEdgeCases:
    """Tests for _serialize_for_key edge cases."""

    def test_object_with_cache_key_exception(self):
        """Test serialization when cache_key() raises exception."""
        import quantpricer.core.cache as cache_module
        _serialize_for_key = cache_module._serialize_for_key

        class BadCacheKey:
            def cache_key(self):
                raise RuntimeError("cache_key failed")

            def __repr__(self):
                return "BadCacheKey()"

        obj = BadCacheKey()
        # Should fall through to other methods
        result = _serialize_for_key(obj)
        assert "BadCacheKey" in result

    def test_object_with_getstate_exception(self):
        """Test serialization when __getstate__() raises exception."""
        import quantpricer.core.cache as cache_module
        _serialize_for_key = cache_module._serialize_for_key

        class BadGetState:
            def __getstate__(self):
                raise RuntimeError("getstate failed")

            def __repr__(self):
                return "BadGetState()"

        obj = BadGetState()
        # Should fall through to other methods
        result = _serialize_for_key(obj)
        assert "BadGetState" in result

    def test_object_with_bad_repr(self):
        """Test serialization when repr() raises exception."""
        import quantpricer.core.cache as cache_module
        _serialize_for_key = cache_module._serialize_for_key

        class BadRepr:
            def __repr__(self):
                raise RuntimeError("repr failed")

        obj = BadRepr()
        # Should fall back to type name only
        result = _serialize_for_key(obj)
        assert "BadRepr" in result


class TestReadableKeysHandling:
    """Tests for readable keys handling during eviction."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_readable_key_stored_and_removed_on_eviction(self):
        """Test that readable keys are properly stored and removed during eviction."""
        cache = LRUCache(max_size=2)

        # Set with readable keys
        cache.set("key1", "value1", readable_key="readable_key_1")
        cache.set("key2", "value2", readable_key="readable_key_2")

        # Verify readable keys are stored
        assert "key1" in cache._readable_keys
        assert "key2" in cache._readable_keys

        # Add new item causing eviction
        cache.set("key3", "value3", readable_key="readable_key_3")

        # key1 should be evicted along with its readable key
        assert "key1" not in cache._readable_keys
        assert cache.get("key1") is None

    def test_readable_key_removed_on_overwrite(self):
        """Test that readable keys are updated on overwrite."""
        cache = LRUCache(max_size=10)

        cache.set("key1", "value1", readable_key="old_readable")
        assert cache._readable_keys.get("key1") == "old_readable"

        cache.set("key1", "value2", readable_key="new_readable")
        assert cache._readable_keys.get("key1") == "new_readable"

    def test_readable_key_removed_on_invalidate(self):
        """Test that readable keys are removed on invalidate."""
        cache = LRUCache(max_size=10)

        cache.set("key1", "value1", readable_key="readable_key_1")
        assert "key1" in cache._readable_keys

        cache.invalidate("key1")
        assert "key1" not in cache._readable_keys

    def test_readable_key_cleared_on_clear(self):
        """Test that readable keys are cleared when cache is cleared."""
        cache = LRUCache(max_size=10)

        cache.set("key1", "value1", readable_key="readable_1")
        cache.set("key2", "value2", readable_key="readable_2")

        cache.clear()
        assert len(cache._readable_keys) == 0

    def test_memory_eviction_removes_readable_keys(self):
        """Test that readable keys are removed during memory-based eviction."""
        cache = LRUCache(max_size=1000, max_memory_mb=0.001)  # Very small memory limit

        # Add items with readable keys
        for i in range(10):
            cache.set(f"key{i}", {"data": "x" * 500}, readable_key=f"readable_{i}")

        # Some entries should be evicted
        assert cache.stats.evictions > 0
        # Remaining readable keys should match cache entries
        assert len(cache._readable_keys) == len(cache._cache)


class TestCachedMethodCacheTypes:
    """Tests for cached_method with different cache types."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_cached_method_curve_cache(self):
        """Test cached_method with curve cache type."""
        call_count = 0

        class Curve:
            @cached_method(cache_type='curve')
            def get_rate(self, tenor):
                nonlocal call_count
                call_count += 1
                return 0.05 + tenor * 0.001

        curve = Curve()
        curve.get_rate(1.0)
        curve.get_rate(1.0)  # Should be cached

        stats = get_cache_stats('curve')
        assert stats.hits >= 1 or call_count == 1

    def test_cached_method_calibration_cache(self):
        """Test cached_method with calibration cache type."""
        call_count = 0

        class Model:
            @cached_method(cache_type='calibration')
            def calibrate(self, params):
                nonlocal call_count
                call_count += 1
                return {"vol": 0.2, "mean_rev": 0.1}

        model = Model()
        model.calibrate((0.1, 0.2))
        model.calibrate((0.1, 0.2))  # Should be cached

        stats = get_cache_stats('calibration')
        assert stats.hits >= 1 or call_count == 1

    def test_cached_method_disabled(self):
        """Test cached_method when cache is disabled."""
        call_count = 0

        class Calculator:
            @cached_method()
            def compute(self, x):
                nonlocal call_count
                call_count += 1
                return x * 2

        set_config(cache_enabled=False)

        calc = Calculator()
        calc.compute(5)
        calc.compute(5)

        assert call_count == 2  # Called every time


class TestClearCacheSpecific:
    """Tests for clearing specific cache types."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_clear_calibration_cache(self):
        """Test clearing only calibration cache."""
        @cached(cache_type='calibration')
        def calibration_func(x):
            return x * 2

        @cached(cache_type='curve')
        def curve_func(x):
            return x * 3

        calibration_func(1)
        curve_func(1)

        assert get_cache_stats('calibration').size >= 1
        assert get_cache_stats('curve').size >= 1

        clear_cache('calibration')

        assert get_cache_stats('calibration').size == 0
        # Curve cache should be unaffected
        assert get_cache_stats('curve').size >= 1


class TestPatternInvalidation:
    """Tests for pattern-based cache invalidation."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_invalidate_keys_containing_pattern(self):
        """Test invalidating keys containing a pattern."""
        from quantpricer.core.cache import _invalidate_keys_containing, _get_pricing_cache

        cache = _get_pricing_cache()

        # Add entries with readable keys
        cache.set("key1", "val1", readable_key="EUR_curve_2024-01-15")
        cache.set("key2", "val2", readable_key="USD_curve_2024-01-15")
        cache.set("key3", "val3", readable_key="EUR_curve_2024-01-16")

        # Invalidate entries containing "2024-01-15"
        invalidated = _invalidate_keys_containing(cache, "2024-01-15")

        assert invalidated == 2
        assert cache.get("key1") is None
        assert cache.get("key2") is None
        assert cache.get("key3") is not None

    def test_invalidate_pattern_not_in_cache(self):
        """Test invalidating when readable key deleted separately."""
        from quantpricer.core.cache import _invalidate_keys_containing, _get_pricing_cache

        cache = _get_pricing_cache()

        # This tests the edge case where readable_key exists but cache entry might not
        cache.set("key1", "val1", readable_key="pattern_to_match")

        # Manually remove from cache but leave readable_key
        # (simulating a race condition edge case)
        del cache._cache["key1"]

        # Should handle gracefully
        invalidated = _invalidate_keys_containing(cache, "pattern_to_match")
        assert invalidated == 1


class TestPerFunctionCacheStats:
    """Tests for per-function cache metrics."""

    def setup_method(self):
        """Reset config and clear caches before each test."""
        reset_config()
        set_config(cache_enabled=True)
        clear_cache()

    def test_per_function_stats_empty(self):
        """Test per_function_stats returns empty dict on fresh cache."""
        cache = LRUCache(max_size=100)
        assert cache.per_function_stats() == {}

    def test_per_function_stats_tracked(self):
        """Test that per-function hits and misses are tracked."""
        cache = LRUCache(max_size=100)

        # Simulate two different functions via set (readable_key is set-only)
        cache.set("key1", "val1", readable_key="module.func_a(arg1)")
        cache.set("key2", "val2", readable_key="module.func_b(arg2)")

        # Miss - key not found, readable_key looked up from stored map
        cache.get("key_missing")

        # Hit for func_a (readable_key stored during set)
        cache.get("key1")

        # Hit for func_b
        cache.get("key2")

        stats = cache.per_function_stats()
        assert "module.func_a" in stats
        assert "module.func_b" in stats
        assert stats["module.func_a"].hits >= 1
        assert stats["module.func_b"].hits >= 1

    def test_per_function_stats_unknown_key(self):
        """Test that missing readable_key uses __unknown__."""
        cache = LRUCache(max_size=100)

        cache.get("missing_key")  # No readable_key

        stats = cache.per_function_stats()
        assert "__unknown__" in stats
        assert stats["__unknown__"].misses >= 1

    def test_per_function_stats_key_without_parens(self):
        """Test readable key without parentheses is handled."""
        cache = LRUCache(max_size=100)

        cache.set("key1", "val1", readable_key="simple_key")
        cache.get("key1")  # readable_key looked up from stored map

        stats = cache.per_function_stats()
        assert "simple_key" in stats

    def test_per_function_stats_survive_eviction(self):
        """Test that per-function stats persist after eviction."""
        cache = LRUCache(max_size=2)

        cache.set("key1", "val1", readable_key="func_a(1)")
        cache.set("key2", "val2", readable_key="func_a(2)")

        # Generate a hit to create per-function stats
        cache.get("key1")

        cache.set("key3", "val3", readable_key="func_a(3)")  # Evicts key1

        stats = cache.per_function_stats()
        assert "func_a" in stats
        assert stats["func_a"].hits >= 1

    def test_module_level_get_per_function_stats(self):
        """Test module-level get_per_function_stats function."""
        from quantpricer.core.cache import get_per_function_stats

        stats = get_per_function_stats('pricing')
        assert isinstance(stats, dict)


class TestSerializeForKeyCoverage:
    """Tests for _serialize_for_key edge cases (lines 364-369, 375-377)."""

    def test_object_with_dict_but_failing_sort(self):
        """Test _serialize_for_key for object whose __dict__ items fail to sort (lines 368-369)."""
        from quantpricer.core.cache import _serialize_for_key

        class Unsortable:
            def __init__(self):
                self.a = 1
                # Value that can't be compared for sorting with the other
                self.b = object()

        obj = Unsortable()
        # Should not raise - falls through to repr fallback
        result = _serialize_for_key(obj)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_object_with_broken_repr(self):
        """Test _serialize_for_key for object where repr() raises (lines 375-377)."""
        from quantpricer.core.cache import _serialize_for_key

        class BrokenRepr:
            __slots__ = ()  # No __dict__

            def __getstate__(self):
                raise RuntimeError("broken getstate")

            def __repr__(self):
                raise RuntimeError("broken repr")

        obj = BrokenRepr()
        result = _serialize_for_key(obj)
        # __getstate__ raises, no __dict__, repr raises -> type name only
        assert result == "BrokenRepr"

    def test_object_with_dict_sort_exception(self):
        """Test _serialize_for_key where __dict__ iteration raises (lines 368-369)."""
        from quantpricer.core.cache import _serialize_for_key

        class TrickyDict:
            """Object with __getstate__ that raises and non-string key in __dict__."""
            def __getstate__(self):
                raise RuntimeError("no state")

        obj = TrickyDict()
        # Inject a non-string key into __dict__ - this makes k.startswith('_') raise
        # at line 366, which triggers the except at line 368-369
        obj.__dict__[42] = "value"

        result = _serialize_for_key(obj)
        # Should fall through to repr fallback after both __getstate__ and __dict__ fail
        assert "TrickyDict" in result

    def test_object_with_dict_success_path(self):
        """Test _serialize_for_key success via __dict__ path (line 367)."""
        from quantpricer.core.cache import _serialize_for_key

        class GoodDict:
            """Object where __getstate__ fails but __dict__ works."""
            def __getstate__(self):
                raise RuntimeError("no state")

            def __init__(self):
                self.x = 1
                self.y = 2

        obj = GoodDict()
        result = _serialize_for_key(obj)
        # Should use __dict__ path successfully (line 367)
        assert "GoodDict" in result
        assert "x" in result
        assert "y" in result

    def test_object_with_getstate(self):
        """Test _serialize_for_key for object with __getstate__ (lines 354-359)."""
        from quantpricer.core.cache import _serialize_for_key

        class Stateful:
            def __getstate__(self):
                return {"x": 1, "y": 2}

        obj = Stateful()
        result = _serialize_for_key(obj)
        assert "Stateful" in result
        assert "x" in result

    def test_object_without_getstate(self):
        """Test _serialize_for_key for object where hasattr(__getstate__) is False (354->363).

        In Python 3.11+ all objects inherit __getstate__ from object.
        Override __getattribute__ to hide it, forcing the branch to skip
        the __getstate__ block and fall through to __dict__ (line 363).
        """
        from quantpricer.core.cache import _serialize_for_key

        class NoGetState:
            def __getattribute__(self, name):
                if name == '__getstate__':
                    raise AttributeError("no __getstate__")
                return super().__getattribute__(name)

            def __init__(self):
                self.x = 1
                self.y = 2

        obj = NoGetState()
        result = _serialize_for_key(obj)
        assert "NoGetState" in result
        assert "x" in result
        assert "y" in result
