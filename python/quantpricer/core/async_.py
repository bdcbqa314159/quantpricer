"""
QuantPricer Async/Parallel Processing Module.

Provides asynchronous and parallel execution for batch pricing,
scenario analysis, and portfolio calculations.

Usage:
    >>> from quantpricer.core.async_ import AsyncPricer, run_parallel
    >>> async def main():
    ...     pricer = AsyncPricer()
    ...     results = await pricer.price_batch(instruments, market_data)
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from datetime import date
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    Union,
    runtime_checkable,
)
import logging
import multiprocessing
import time

from quantpricer.core.config import get_config

logger = logging.getLogger(__name__)

T = TypeVar('T')


# =============================================================================
# Progress Tracking
# =============================================================================

@dataclass
class ProgressInfo:
    """Information about batch operation progress."""
    total: int
    completed: int
    failed: int
    elapsed_seconds: float
    current_item: str | None = None

    @property
    def remaining(self) -> int:
        """Number of items remaining."""
        return self.total - self.completed - self.failed

    @property
    def percent_complete(self) -> float:
        """Completion percentage."""
        return (self.completed + self.failed) / self.total * 100 if self.total > 0 else 0.0

    @property
    def items_per_second(self) -> float:
        """Processing rate."""
        if self.elapsed_seconds > 0:
            return (self.completed + self.failed) / self.elapsed_seconds
        return 0.0

    @property
    def estimated_remaining_seconds(self) -> float | None:
        """Estimated time remaining."""
        if self.items_per_second > 0:
            return self.remaining / self.items_per_second
        return None


@runtime_checkable
class ProgressCallback(Protocol):
    """Protocol for progress callback functions."""

    def __call__(self, progress: ProgressInfo) -> None:
        """Called with progress updates."""
        ...  # pragma: no cover


def default_progress_callback(progress: ProgressInfo) -> None:
    """Default progress callback that logs to debug."""
    logger.debug(
        f"Progress: {progress.completed}/{progress.total} "
        f"({progress.percent_complete:.1f}%) - "
        f"{progress.items_per_second:.1f} items/sec"
    )


# =============================================================================
# Async Pricing Engine
# =============================================================================

class AsyncPricer:
    """
    Asynchronous pricing engine for batch operations.

    Supports both thread-based and process-based parallelism.

    Examples:
        >>> pricer = AsyncPricer(max_workers=8)
        >>> results = await pricer.price_batch(instruments, market_data)

        >>> # Or use synchronous interface
        >>> results = pricer.price_batch_sync(instruments, market_data)
    """

    def __init__(
        self,
        max_workers: Optional[int] = None,
        use_processes: bool = False,
        price_func: Optional[Callable] = None,
    ):
        """
        Initialize async pricer.

        Args:
            max_workers: Maximum parallel workers. None = CPU count.
            use_processes: Use processes instead of threads (better for CPU-bound).
            price_func: Optional pricing function to inject (avoids layer violation).
                When None, falls back to lazy import from applications.api.pricing.
        """
        config = get_config()

        if max_workers is None:
            max_workers = config.performance.max_workers or multiprocessing.cpu_count()

        self.max_workers = max_workers
        self.use_processes = use_processes
        self._price_func = price_func
        self._executor: Optional[Union[ProcessPoolExecutor, ThreadPoolExecutor]] = None

    def _get_executor(self) -> Union[ProcessPoolExecutor, ThreadPoolExecutor]:
        """Get or create the executor."""
        if self._executor is None:
            if self.use_processes:
                self._executor = ProcessPoolExecutor(max_workers=self.max_workers)
            else:
                self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        return self._executor

    async def price_batch(
        self,
        instruments: Sequence[Any],
        market_data: Any,
        *,
        valuation_date: Optional[date] = None,
        methodology: Optional[Any] = None,
        progress_callback: Optional[ProgressCallback] = None,
        progress_interval: float = 1.0,
        **kwargs,
    ) -> List[Any]:
        """
        Price multiple instruments asynchronously.

        Args:
            instruments: Sequence of instruments to price.
            market_data: Market data context.
            valuation_date: Valuation date.
            methodology: Pricing methodology.
            progress_callback: Optional callback for progress updates.
            progress_interval: Minimum seconds between progress callbacks.
            **kwargs: Additional arguments.

        Returns:
            List of pricing results.

        Example:
            >>> def on_progress(info: ProgressInfo):
            ...     print(f"Progress: {info.percent_complete:.1f}%")
            >>> results = await pricer.price_batch(
            ...     instruments, market_data, progress_callback=on_progress
            ... )
        """
        loop = asyncio.get_event_loop()
        executor = self._get_executor()
        total = len(instruments)
        start_time = time.time()
        price_func = self._price_func

        # Submit all tasks
        tasks = [
            loop.run_in_executor(
                executor,
                _price_wrapper,
                inst,
                market_data,
                valuation_date,
                methodology,
                kwargs,
                price_func,
            )
            for inst in instruments
        ]

        # If no callback, just gather all results
        if progress_callback is None:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            # Track progress with callback
            completed = 0
            failed = 0
            last_callback_time = start_time

            for task in asyncio.as_completed(tasks):
                try:
                    await task
                    completed += 1
                except Exception:
                    failed += 1

                # Call progress callback at intervals
                current_time = time.time()
                if current_time - last_callback_time >= progress_interval:
                    progress = ProgressInfo(
                        total=total,
                        completed=completed,
                        failed=failed,
                        elapsed_seconds=current_time - start_time,
                        current_item=f"item {completed + failed}/{total}",
                    )
                    try:
                        progress_callback(progress)
                    except Exception as cb_error:
                        logger.warning(f"Progress callback error: {cb_error}")
                    last_callback_time = current_time

            # Final progress callback
            progress = ProgressInfo(
                total=total,
                completed=completed,
                failed=failed,
                elapsed_seconds=time.time() - start_time,
            )
            try:
                progress_callback(progress)
            except Exception as cb_error:
                logger.warning(f"Progress callback error: {cb_error}")

            # Gather results in original order
            results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error pricing instrument {i}: {result}")
                processed_results.append(PricingError(str(result)))
            else:
                processed_results.append(result)

        return processed_results

    def price_batch_sync(
        self,
        instruments: Sequence[Any],
        market_data: Any,
        *,
        valuation_date: Optional[date] = None,
        methodology: Optional[Any] = None,
        **kwargs,
    ) -> List[Any]:
        """
        Synchronous version of price_batch.

        Behavior depends on context:
        - If no event loop is running: creates one with asyncio.run()
        - If already in an async context: falls back to sequential execution
          (cannot nest asyncio.run() calls)
        """
        try:
            asyncio.get_running_loop()
            # Already in async context - cannot use asyncio.run()
            # Fall back to synchronous sequential execution
            logger.debug(
                "price_batch_sync called from async context, "
                "falling back to sequential execution"
            )
            return self._price_batch_sequential(
                instruments, market_data,
                valuation_date=valuation_date,
                methodology=methodology,
                **kwargs,
            )
        except RuntimeError:
            # No running loop - safe to use asyncio.run()
            return asyncio.run(
                self.price_batch(
                    instruments, market_data,
                    valuation_date=valuation_date,
                    methodology=methodology,
                    **kwargs,
                )
            )

    def _price_batch_sequential(
        self,
        instruments: Sequence[Any],
        market_data: Any,
        *,
        valuation_date: Optional[date] = None,
        methodology: Optional[Any] = None,
        **kwargs,
    ) -> List[Any]:
        """
        Sequential fallback for when async execution isn't possible.

        Used when called from within an existing async context.
        """
        results = []
        for i, inst in enumerate(instruments):
            try:
                result = _price_wrapper(
                    inst, market_data, valuation_date, methodology, kwargs,
                    price_func=self._price_func,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Error pricing instrument {i}: {e}")
                results.append(PricingError(str(e)))
        return results

    async def scenario_analysis(
        self,
        instrument: Any,
        market_data: Any,
        scenarios: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Run scenario analysis in parallel.

        Args:
            instrument: Instrument to analyze.
            market_data: Base market data.
            scenarios: List of scenario specifications.
            **kwargs: Additional arguments.

        Returns:
            Dictionary mapping scenario names to results.
        """
        loop = asyncio.get_event_loop()
        executor = self._get_executor()
        price_func = self._price_func

        async def run_scenario(scenario: Dict[str, Any]) -> tuple:
            name = scenario.get('name', 'unnamed')
            shocked_data = _apply_scenario(market_data, scenario)
            result = await loop.run_in_executor(
                executor,
                _price_wrapper,
                instrument,
                shocked_data,
                None,
                None,
                kwargs,
                price_func,
            )
            return (name, result)

        tasks = [run_scenario(s) for s in scenarios]
        results = await asyncio.gather(*tasks)

        return dict(results)

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown the executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False


# =============================================================================
# Helper Functions
# =============================================================================

@dataclass
class PricingError:
    """Placeholder for pricing errors in batch results."""
    message: str
    npv: float = float('nan')


def _price_wrapper(
    instrument: Any,
    market_data: Any,
    valuation_date: Optional[date],
    methodology: Optional[Any],
    kwargs: Dict[str, Any],
    price_func: Optional[Callable] = None,
) -> Any:
    """Wrapper function for executor."""
    if price_func is None:
        from quantpricer.applications.api.pricing import price as price_func  # pragma: no cover
    return price_func(
        instrument,
        market_data,
        valuation_date=valuation_date,
        methodology=methodology,
        **kwargs,
    )


def _apply_scenario(market_data: Any, scenario: Dict[str, Any]) -> Any:
    """Apply a scenario to market data."""
    if hasattr(market_data, 'apply_scenario'):
        return market_data.apply_scenario(scenario)
    elif hasattr(market_data, 'copy'):
        return market_data.copy()
    return market_data


# =============================================================================
# Convenience Functions
# =============================================================================

def run_parallel(
    func: Callable[..., T],
    items: Sequence[Any],
    *,
    max_workers: Optional[int] = None,
    use_processes: bool = False,
    **kwargs,
) -> List[T]:
    """
    Run a function on multiple items in parallel.

    Args:
        func: Function to apply to each item.
        items: Sequence of items to process.
        max_workers: Maximum parallel workers.
        use_processes: Use processes instead of threads.
        **kwargs: Additional arguments passed to func.

    Returns:
        List of results.

    Examples:
        >>> def process(x):
        ...     return x ** 2
        >>> results = run_parallel(process, [1, 2, 3, 4, 5])
        [1, 4, 9, 16, 25]
    """
    config = get_config()

    if max_workers is None:
        max_workers = config.performance.max_workers or multiprocessing.cpu_count()

    if use_processes:
        executor_class = ProcessPoolExecutor
    else:
        executor_class = ThreadPoolExecutor

    with executor_class(max_workers=max_workers) as executor:
        if kwargs:
            futures = [executor.submit(func, item, **kwargs) for item in items]
        else:
            futures = [executor.submit(func, item) for item in items]

        results = [f.result() for f in futures]

    return results


async def gather_with_concurrency(
    limit: int,
    *coros: Awaitable[T],
) -> List[T]:
    """
    Run coroutines with a concurrency limit.

    Args:
        limit: Maximum concurrent coroutines.
        *coros: Coroutines to run.

    Returns:
        List of results.

    Examples:
        >>> results = await gather_with_concurrency(10, *[fetch(url) for url in urls])
    """
    semaphore = asyncio.Semaphore(limit)

    async def with_semaphore(coro: Awaitable[T]) -> T:
        async with semaphore:
            return await coro

    return await asyncio.gather(*[with_semaphore(c) for c in coros])


# =============================================================================
# Task Queue
# =============================================================================

class PricingQueue:
    """
    Queue for managing pricing tasks.

    Useful for streaming/real-time pricing scenarios.
    """

    def __init__(self, max_workers: int = 4, price_func: Optional[Callable] = None):
        self.max_workers = max_workers
        self._price_func = price_func
        self._queue: asyncio.Queue = asyncio.Queue()
        self._workers: List[asyncio.Task] = []
        self._running = False

    async def start(self) -> None:
        """Start worker tasks."""
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker())
            for _ in range(self.max_workers)
        ]

    async def stop(self) -> None:
        """Stop worker tasks."""
        self._running = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)

    async def submit(
        self,
        instrument: Any,
        market_data: Any,
        callback: Callable[[Any], None],
    ) -> None:
        """
        Submit a pricing task.

        Args:
            instrument: Instrument to price.
            market_data: Market data context.
            callback: Function to call with result.
        """
        await self._queue.put((instrument, market_data, callback))

    async def _worker(self) -> None:
        """Worker coroutine."""
        if self._price_func is not None:
            price = self._price_func
        else:
            from quantpricer.applications.api.pricing import price  # pragma: no cover

        while self._running:
            try:
                instrument, market_data, callback = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0,
                )

                try:
                    result = price(instrument, market_data)
                    callback(result)
                except Exception as e:
                    logger.error(f"Pricing error: {e}")
                    callback(PricingError(str(e)))
                finally:
                    self._queue.task_done()

            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Main class
    "AsyncPricer",
    # Progress tracking
    "ProgressInfo",
    "ProgressCallback",
    "default_progress_callback",
    # Convenience functions
    "run_parallel",
    "gather_with_concurrency",
    # Task queue
    "PricingQueue",
    # Error type
    "PricingError",
]
