"""Tests for quantpricer.core.async_ module."""

import asyncio
import pytest
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch, MagicMock

from quantpricer.core.async_ import (
    AsyncPricer,
    PricingError,
    ProgressInfo,
    ProgressCallback,
    default_progress_callback,
    run_parallel,
    gather_with_concurrency,
    PricingQueue,
)
from quantpricer.core.config import reset_config


def run_async(coro):
    """Helper to run async code in tests."""
    return asyncio.run(coro)


class TestPricingError:
    """Tests for PricingError dataclass."""

    def test_creation(self):
        """Test creating a PricingError."""
        error = PricingError("Test error")
        assert error.message == "Test error"
        assert error.npv != error.npv  # NaN check

    def test_custom_npv(self):
        """Test PricingError with custom npv."""
        error = PricingError("Error", npv=0.0)
        assert error.message == "Error"
        assert error.npv == 0.0


class TestProgressInfo:
    """Tests for ProgressInfo dataclass."""

    def test_creation(self):
        """Test creating ProgressInfo."""
        progress = ProgressInfo(
            total=100,
            completed=50,
            failed=5,
            elapsed_seconds=10.0,
        )
        assert progress.total == 100
        assert progress.completed == 50
        assert progress.failed == 5
        assert progress.elapsed_seconds == 10.0

    def test_remaining(self):
        """Test remaining property."""
        progress = ProgressInfo(total=100, completed=50, failed=10, elapsed_seconds=5.0)
        assert progress.remaining == 40

    def test_percent_complete(self):
        """Test percent_complete property."""
        progress = ProgressInfo(total=100, completed=50, failed=10, elapsed_seconds=5.0)
        assert progress.percent_complete == 60.0

    def test_percent_complete_zero_total(self):
        """Test percent_complete with zero total."""
        progress = ProgressInfo(total=0, completed=0, failed=0, elapsed_seconds=0.0)
        assert progress.percent_complete == 0.0

    def test_items_per_second(self):
        """Test items_per_second property."""
        progress = ProgressInfo(total=100, completed=50, failed=10, elapsed_seconds=10.0)
        assert progress.items_per_second == 6.0  # (50 + 10) / 10

    def test_items_per_second_zero_elapsed(self):
        """Test items_per_second with zero elapsed time."""
        progress = ProgressInfo(total=100, completed=50, failed=10, elapsed_seconds=0.0)
        assert progress.items_per_second == 0.0

    def test_estimated_remaining_seconds(self):
        """Test estimated_remaining_seconds property."""
        progress = ProgressInfo(total=100, completed=50, failed=10, elapsed_seconds=10.0)
        # 40 remaining, 6 items/sec -> 40/6 = 6.67 seconds
        assert abs(progress.estimated_remaining_seconds - (40 / 6)) < 0.01

    def test_estimated_remaining_seconds_zero_rate(self):
        """Test estimated_remaining_seconds with zero rate."""
        progress = ProgressInfo(total=100, completed=0, failed=0, elapsed_seconds=0.0)
        assert progress.estimated_remaining_seconds is None

    def test_current_item(self):
        """Test current_item field."""
        progress = ProgressInfo(
            total=100, completed=50, failed=0, elapsed_seconds=5.0,
            current_item="instrument_xyz"
        )
        assert progress.current_item == "instrument_xyz"


class TestProgressCallback:
    """Tests for ProgressCallback protocol."""

    def test_callback_protocol(self):
        """Test that a function can implement ProgressCallback."""
        def my_callback(progress: ProgressInfo) -> None:
            pass

        assert isinstance(my_callback, ProgressCallback)

    def test_default_progress_callback(self):
        """Test default_progress_callback doesn't raise."""
        progress = ProgressInfo(total=100, completed=50, failed=5, elapsed_seconds=10.0)
        # Should not raise
        default_progress_callback(progress)


class TestAsyncPricer:
    """Tests for AsyncPricer class."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_init_defaults(self):
        """Test default initialization."""
        pricer = AsyncPricer()
        assert pricer.max_workers is not None
        assert pricer.max_workers > 0
        assert pricer.use_processes is False
        assert pricer._executor is None

    def test_init_custom_workers(self):
        """Test initialization with custom max_workers."""
        pricer = AsyncPricer(max_workers=4)
        assert pricer.max_workers == 4

    def test_init_use_processes(self):
        """Test initialization with process pool."""
        pricer = AsyncPricer(use_processes=True)
        assert pricer.use_processes is True

    def test_get_executor_thread_pool(self):
        """Test executor creation with thread pool."""
        pricer = AsyncPricer(max_workers=2, use_processes=False)
        executor = pricer._get_executor()
        assert isinstance(executor, ThreadPoolExecutor)
        pricer.shutdown()

    def test_get_executor_cached(self):
        """Test that executor is cached."""
        pricer = AsyncPricer(max_workers=2)
        executor1 = pricer._get_executor()
        executor2 = pricer._get_executor()
        assert executor1 is executor2
        pricer.shutdown()

    def test_shutdown(self):
        """Test shutdown clears executor."""
        pricer = AsyncPricer(max_workers=2)
        pricer._get_executor()
        assert pricer._executor is not None

        pricer.shutdown()
        assert pricer._executor is None

    def test_context_manager(self):
        """Test context manager protocol."""
        with AsyncPricer(max_workers=2) as pricer:
            pricer._get_executor()
            assert pricer._executor is not None

        # Executor should be shut down after exiting
        assert pricer._executor is None


class TestRunParallel:
    """Tests for run_parallel function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_basic_parallel_execution(self):
        """Test basic parallel execution."""
        def square(x):
            return x ** 2

        results = run_parallel(square, [1, 2, 3, 4, 5], max_workers=2)
        assert results == [1, 4, 9, 16, 25]

    def test_with_kwargs(self):
        """Test parallel execution with kwargs."""
        def multiply(x, factor=1):
            return x * factor

        results = run_parallel(multiply, [1, 2, 3], max_workers=2, factor=10)
        assert results == [10, 20, 30]

    def test_empty_items(self):
        """Test with empty items list."""
        def process(x):
            return x

        results = run_parallel(process, [], max_workers=2)
        assert results == []

    def test_single_item(self):
        """Test with single item."""
        def double(x):
            return x * 2

        results = run_parallel(double, [5], max_workers=2)
        assert results == [10]

    def test_uses_threads_by_default(self):
        """Test that threads are used by default."""
        import threading

        thread_ids = []

        def capture_thread(x):
            thread_ids.append(threading.current_thread().ident)
            return x

        run_parallel(capture_thread, [1, 2, 3], max_workers=2, use_processes=False)
        # Multiple threads should be used
        assert len(set(thread_ids)) >= 1


class TestGatherWithConcurrency:
    """Tests for gather_with_concurrency function."""

    def test_basic_gathering(self):
        """Test basic coroutine gathering."""
        async def async_square(x):
            return x ** 2

        async def run_test():
            coros = [async_square(i) for i in range(5)]
            return await gather_with_concurrency(10, *coros)

        results = run_async(run_test())
        assert results == [0, 1, 4, 9, 16]

    def test_concurrency_limit(self):
        """Test that concurrency is limited."""
        async def run_test():
            concurrent_count = 0
            max_concurrent = 0

            async def track_concurrency(x):
                nonlocal concurrent_count, max_concurrent
                concurrent_count += 1
                max_concurrent = max(max_concurrent, concurrent_count)
                await asyncio.sleep(0.01)  # Simulate work
                concurrent_count -= 1
                return x

            coros = [track_concurrency(i) for i in range(10)]
            await gather_with_concurrency(3, *coros)
            return max_concurrent

        max_concurrent = run_async(run_test())
        assert max_concurrent <= 3

    def test_empty_coroutines(self):
        """Test with no coroutines."""
        async def run_test():
            return await gather_with_concurrency(5)

        results = run_async(run_test())
        assert results == []

    def test_single_coroutine(self):
        """Test with single coroutine."""
        async def async_value():
            return 42

        async def run_test():
            return await gather_with_concurrency(1, async_value())

        results = run_async(run_test())
        assert results == [42]


class TestPricingQueue:
    """Tests for PricingQueue class."""

    def test_init(self):
        """Test initialization."""
        queue = PricingQueue(max_workers=4)
        assert queue.max_workers == 4
        assert queue._running is False
        assert queue._workers == []

    def test_start_stop(self):
        """Test start and stop."""
        async def run_test():
            queue = PricingQueue(max_workers=2)

            await queue.start()
            assert queue._running is True
            assert len(queue._workers) == 2

            await queue.stop()
            assert queue._running is False

        run_async(run_test())

    def test_submit_with_mock_price(self):
        """Test submitting a task with mocked price function."""
        async def run_test():
            queue = PricingQueue(max_workers=2)

            results = []

            def callback(result):
                results.append(result)

            # Mock the price function (imported inside _worker from quantpricer.applications.api.pricing)
            with patch('quantpricer.applications.api.pricing.price') as mock_price:
                mock_price.return_value = Mock(npv=100.0)

                await queue.start()

                await queue.submit("instrument", "market_data", callback)

                # Wait for processing
                await asyncio.sleep(0.2)

                await queue.stop()

            return results

        results = run_async(run_test())
        # Result should have been processed
        assert len(results) == 1

    def test_submit_with_injected_price_func(self):
        """Test PricingQueue with injected price_func."""
        async def run_test():
            mock_price = Mock(return_value=Mock(npv=77.0))
            queue = PricingQueue(max_workers=1, price_func=mock_price)

            results = []

            def callback(result):
                results.append(result)

            await queue.start()
            await queue.submit("instrument", "market_data", callback)
            await asyncio.sleep(0.2)
            await queue.stop()

            return results

        results = run_async(run_test())
        assert len(results) == 1


class TestAsyncPricerBatchPricing:
    """Tests for AsyncPricer batch pricing methods."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_price_batch_with_mock(self):
        """Test price_batch with mocked price function."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)

            mock_result = Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                results = await pricer.price_batch(
                    instruments=["inst1", "inst2"],
                    market_data="market_data",
                )

            pricer.shutdown()
            return results

        results = run_async(run_test())
        assert len(results) == 2

    def test_price_batch_handles_exceptions(self):
        """Test that exceptions are handled gracefully."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)

            def failing_wrapper(*args):
                raise ValueError("Test error")

            with patch('quantpricer.core.async_._price_wrapper', side_effect=failing_wrapper):
                results = await pricer.price_batch(
                    instruments=["inst1"],
                    market_data="market_data",
                )

            pricer.shutdown()
            return results

        results = run_async(run_test())
        assert len(results) == 1
        assert isinstance(results[0], PricingError)
        assert "Test error" in results[0].message

    def test_price_batch_sync(self):
        """Test synchronous batch pricing."""
        pricer = AsyncPricer(max_workers=2)

        mock_result = Mock(npv=100.0)

        with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
            results = pricer.price_batch_sync(
                instruments=["inst1", "inst2"],
                market_data="market_data",
            )

        assert len(results) == 2
        pricer.shutdown()


class TestPriceBatchWithProgress:
    """Tests for price_batch with progress callbacks."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_progress_callback_called(self):
        """Test that progress callback is called during batch pricing."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)
            progress_calls = []

            def track_progress(progress: ProgressInfo):
                progress_calls.append(progress)

            mock_result = Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                await pricer.price_batch(
                    instruments=["inst1", "inst2", "inst3"],
                    market_data="market_data",
                    progress_callback=track_progress,
                    progress_interval=0.0,  # Call callback frequently
                )

            pricer.shutdown()
            return progress_calls

        calls = run_async(run_test())
        # At least the final callback should be made
        assert len(calls) >= 1
        # Final callback should show completion
        final = calls[-1]
        assert final.total == 3
        assert final.completed + final.failed == 3

    def test_progress_callback_error_handled(self):
        """Test that errors in progress callback don't stop pricing."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)

            def failing_callback(progress: ProgressInfo):
                raise ValueError("Callback error")

            mock_result = Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                # Should complete without raising
                results = await pricer.price_batch(
                    instruments=["inst1", "inst2"],
                    market_data="market_data",
                    progress_callback=failing_callback,
                    progress_interval=0.0,
                )

            pricer.shutdown()
            return results

        results = run_async(run_test())
        assert len(results) == 2

    def test_no_progress_callback(self):
        """Test batch pricing without progress callback."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)
            mock_result = Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                results = await pricer.price_batch(
                    instruments=["inst1", "inst2"],
                    market_data="market_data",
                    progress_callback=None,  # Explicit None
                )

            pricer.shutdown()
            return results

        results = run_async(run_test())
        assert len(results) == 2


class TestScenarioAnalysis:
    """Tests for scenario analysis functionality."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_scenario_analysis_with_mock(self):
        """Test scenario analysis with mocked functions."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)

            mock_result = Mock(npv=100.0)
            scenarios = [
                {"name": "base", "spot_shock": 0},
                {"name": "up", "spot_shock": 0.1},
                {"name": "down", "spot_shock": -0.1},
            ]

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                with patch('quantpricer.core.async_._apply_scenario', return_value="shocked_data"):
                    results = await pricer.scenario_analysis(
                        instrument="instrument",
                        market_data="market_data",
                        scenarios=scenarios,
                    )

            pricer.shutdown()
            return results

        results = run_async(run_test())
        assert "base" in results
        assert "up" in results
        assert "down" in results


class TestApplyScenario:
    """Tests for _apply_scenario helper function."""

    def test_with_apply_scenario_method(self):
        """Test when market_data has apply_scenario method."""
        from quantpricer.core.async_ import _apply_scenario

        market_data = Mock()
        market_data.apply_scenario.return_value = "shocked_data"

        result = _apply_scenario(market_data, {"shock": 0.1})
        assert result == "shocked_data"
        market_data.apply_scenario.assert_called_once_with({"shock": 0.1})

    def test_with_copy_method(self):
        """Test when market_data has copy method but no apply_scenario."""
        from quantpricer.core.async_ import _apply_scenario

        market_data = Mock(spec=['copy'])
        market_data.copy.return_value = "copied_data"

        result = _apply_scenario(market_data, {"shock": 0.1})
        assert result == "copied_data"

    def test_fallback(self):
        """Test fallback when no methods available."""
        from quantpricer.core.async_ import _apply_scenario

        market_data = "simple_data"

        result = _apply_scenario(market_data, {"shock": 0.1})
        assert result == "simple_data"


class TestNestedAsyncContext:
    """Tests for async context handling."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_price_batch_sync_from_async_context(self):
        """Test price_batch_sync when called from within async context.

        This tests the fix for the nested event loop bug - calling
        price_batch_sync from within an async function should not raise
        RuntimeError about nested asyncio.run().
        """
        async def async_caller():
            pricer = AsyncPricer(max_workers=2)
            mock_result = Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
                # This should NOT raise "cannot be called from a running event loop"
                results = pricer.price_batch_sync(
                    instruments=["inst1", "inst2"],
                    market_data="market_data",
                )

            pricer.shutdown()
            return results

        # Run from within an async context
        results = run_async(async_caller())
        assert len(results) == 2

    def test_price_batch_sync_no_loop(self):
        """Test price_batch_sync when no event loop is running."""
        pricer = AsyncPricer(max_workers=2)
        mock_result = Mock(npv=100.0)

        with patch('quantpricer.core.async_._price_wrapper', return_value=mock_result):
            results = pricer.price_batch_sync(
                instruments=["inst1", "inst2"],
                market_data="market_data",
            )

        assert len(results) == 2
        pricer.shutdown()

    def test_sequential_fallback_handles_errors(self):
        """Test that sequential fallback properly handles errors."""
        async def async_caller():
            pricer = AsyncPricer(max_workers=2)

            def failing_wrapper(*args, **kwargs):
                raise ValueError("Sequential test error")

            with patch('quantpricer.core.async_._price_wrapper', side_effect=failing_wrapper):
                results = pricer.price_batch_sync(
                    instruments=["inst1"],
                    market_data="market_data",
                )

            pricer.shutdown()
            return results

        results = run_async(async_caller())
        assert len(results) == 1
        assert isinstance(results[0], PricingError)
        assert "Sequential test error" in results[0].message


class TestProcessPoolExecutor:
    """Tests for process pool executor functionality."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_get_executor_process_pool(self):
        """Test executor creation with process pool."""
        from concurrent.futures import ProcessPoolExecutor

        pricer = AsyncPricer(max_workers=2, use_processes=True)
        executor = pricer._get_executor()
        assert isinstance(executor, ProcessPoolExecutor)
        pricer.shutdown()

    def test_run_parallel_with_processes(self):
        """Test run_parallel with use_processes=True.

        Note: ProcessPoolExecutor requires picklable functions, so we use
        a built-in function (len) instead of a local lambda.
        """
        # Use a built-in function that is picklable
        results = run_parallel(len, ["a", "bb", "ccc", "dddd"], max_workers=2, use_processes=True)
        assert results == [1, 2, 3, 4]

    def test_run_parallel_uses_config_max_workers(self):
        """Test run_parallel uses max_workers from config when not specified."""
        from quantpricer.core.config import set_config

        # Set a specific max_workers in config
        set_config(max_workers=3)

        def identity(x):
            return x

        # Don't specify max_workers - should use config value
        results = run_parallel(identity, [1, 2, 3, 4, 5])
        assert results == [1, 2, 3, 4, 5]


class TestPricingQueueErrors:
    """Tests for error handling in PricingQueue."""

    def test_queue_handles_pricing_error(self):
        """Test that pricing errors are handled correctly."""
        async def run_test():
            queue = PricingQueue(max_workers=1)

            results = []

            def callback(result):
                results.append(result)

            # Mock the price function to raise an error
            with patch('quantpricer.applications.api.pricing.price') as mock_price:
                mock_price.side_effect = ValueError("Pricing failed")

                await queue.start()
                await queue.submit("instrument", "market_data", callback)

                # Wait for processing
                await asyncio.sleep(0.2)

                await queue.stop()

            return results

        results = run_async(run_test())
        # Should have received error result
        assert len(results) == 1
        assert isinstance(results[0], PricingError)
        assert "Pricing failed" in results[0].message


class TestPriceBatchProgressWithFailures:
    """Tests for progress tracking with failures in as_completed loop."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_progress_callback_with_failures(self):
        """Test progress tracks failures in as_completed loop (async_.py 215-216)."""
        async def run_test():
            pricer = AsyncPricer(max_workers=2)
            progress_calls = []

            def track_progress(progress: ProgressInfo):
                progress_calls.append(progress)

            call_count = 0

            def mixed_wrapper(*args):
                nonlocal call_count
                call_count += 1
                if call_count % 2 == 0:
                    raise ValueError("Simulated failure")
                return Mock(npv=100.0)

            with patch('quantpricer.core.async_._price_wrapper', side_effect=mixed_wrapper):
                results = await pricer.price_batch(
                    instruments=["inst1", "inst2", "inst3", "inst4"],
                    market_data="market_data",
                    progress_callback=track_progress,
                    progress_interval=0.0,
                )
            pricer.shutdown()
            return results, progress_calls

        results, progress_calls = run_async(run_test())
        assert len(results) == 4
        # At least one result should be a PricingError
        errors = [r for r in results if isinstance(r, PricingError)]
        assert len(errors) >= 1
        # Final progress call should exist
        assert len(progress_calls) >= 1
        final = progress_calls[-1]
        assert final.failed >= 1
        assert final.completed + final.failed == final.total


class TestPriceWrapper:
    """Tests for _price_wrapper function."""

    def test_price_wrapper_calls_price(self):
        """Test _price_wrapper delegates to price() via lazy import."""
        from quantpricer.core.async_ import _price_wrapper

        mock_result = Mock(npv=42.0)

        with patch('quantpricer.applications.api.pricing.price', return_value=mock_result) as mock_price:
            result = _price_wrapper("inst", "mkt", date(2024, 1, 1), None, {})

        assert result == mock_result
        mock_price.assert_called_once_with(
            "inst", "mkt", valuation_date=date(2024, 1, 1), methodology=None,
        )

    def test_price_wrapper_with_injected_func(self):
        """Test _price_wrapper uses injected price_func when provided."""
        from quantpricer.core.async_ import _price_wrapper

        mock_result = Mock(npv=99.0)
        mock_func = Mock(return_value=mock_result)

        result = _price_wrapper("inst", "mkt", date(2024, 1, 1), None, {"key": "val"}, price_func=mock_func)

        assert result == mock_result
        mock_func.assert_called_once_with(
            "inst", "mkt", valuation_date=date(2024, 1, 1), methodology=None, key="val",
        )


class TestPricingQueueWorkerTimeout:
    """Tests for PricingQueue worker timeout behavior."""

    def test_worker_timeout_continues(self):
        """Test that worker continues after queue.get() timeout (async_.py 570)."""
        async def run_test():
            queue = PricingQueue(max_workers=1)
            await queue.start()

            # Let worker hit timeout (1.0s) with no tasks submitted
            await asyncio.sleep(1.5)

            # Worker should still be alive — verify by submitting a task
            results = []

            def callback(result):
                results.append(result)

            with patch('quantpricer.applications.api.pricing.price') as mock_price:
                mock_price.return_value = Mock(npv=99.0)
                await queue.submit("instrument", "market_data", callback)
                await asyncio.sleep(0.3)

            await queue.stop()
            return results

        results = run_async(run_test())
        assert len(results) == 1
