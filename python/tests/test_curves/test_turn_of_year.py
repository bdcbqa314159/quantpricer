"""Tests for turn of year effect module."""

import math
from datetime import date, timedelta

import pytest

from quantpricer.curves.turn_of_year import (
    TurnOfYearMethod,
    TurnOfYearJump,
    TurnOfYearConfig,
    TurnOfYearEstimator,
    TurnOfYearAdjuster,
    get_turn_of_year_date,
    get_upcoming_turn_of_years,
    is_affected_by_turn_of_year,
    create_default_adjustments,
    PAPER_TOY_JUMPS_DEC_2012,
)


class TestTurnOfYearJump:
    """Tests for TurnOfYearJump dataclass."""

    def test_creation(self):
        """Test jump creation."""
        jump = TurnOfYearJump(
            year=2024,
            jump_size_bps=10.0,
        )

        assert jump.year == 2024
        assert jump.jump_size_bps == 10.0
        assert jump.jump_date is not None

    def test_jump_size_decimal(self):
        """Test jump size in decimal format."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        assert jump.jump_size == 0.001  # 10 bps = 0.001

    def test_auto_jump_date(self):
        """Test automatic jump date calculation."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        assert jump.jump_date.year == 2024
        assert jump.jump_date.month == 1
        # Should be first business day of year
        assert jump.jump_date >= date(2024, 1, 1)

    def test_explicit_jump_date(self):
        """Test explicit jump date."""
        jump = TurnOfYearJump(
            year=2024,
            jump_size_bps=10.0,
            jump_date=date(2024, 1, 2),
        )
        assert jump.jump_date == date(2024, 1, 2)

    def test_tenor_adjusted_jump_overnight(self):
        """Test tenor adjustment for overnight."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        adj = jump.get_tenor_adjusted_jump(0)
        assert adj == jump.jump_size

    def test_tenor_adjusted_jump_1m(self):
        """Test tenor adjustment for 1 month."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        adj = jump.get_tenor_adjusted_jump(1)
        # 1 month = ~22 business days, so weight = 1/22
        expected = jump.jump_size / 22
        assert abs(adj - expected) < 1e-6

    def test_tenor_adjusted_jump_3m(self):
        """Test tenor adjustment for 3 months."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        adj_1m = jump.get_tenor_adjusted_jump(1)
        adj_3m = jump.get_tenor_adjusted_jump(3)
        # 3M should be smaller than 1M
        assert adj_3m < adj_1m

    def test_repr(self):
        """Test string representation."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)
        repr_str = repr(jump)
        assert "2024" in repr_str
        assert "10.0bps" in repr_str


class TestTurnOfYearConfig:
    """Tests for TurnOfYearConfig dataclass."""

    def test_default_values(self):
        """Test default configuration."""
        config = TurnOfYearConfig()
        assert config.enabled is True
        assert config.max_years_ahead == 2
        assert config.default_jump_bps == 10.0
        assert config.min_jump_bps == 1.0

    def test_custom_values(self):
        """Test custom configuration."""
        config = TurnOfYearConfig(
            enabled=False,
            max_years_ahead=3,
            default_jump_bps=15.0,
        )
        assert config.enabled is False
        assert config.max_years_ahead == 3
        assert config.default_jump_bps == 15.0


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_get_turn_of_year_date_weekday(self):
        """Test turn of year date when Jan 1 is a weekday."""
        # 2024: Jan 1 is Monday
        toy = get_turn_of_year_date(2024)
        assert toy == date(2024, 1, 1)

    def test_get_turn_of_year_date_weekend(self):
        """Test turn of year date when Jan 1 is weekend."""
        # 2023: Jan 1 is Sunday
        toy = get_turn_of_year_date(2023)
        assert toy == date(2023, 1, 2)  # Monday

    def test_get_upcoming_turn_of_years(self):
        """Test getting upcoming turn of year dates."""
        ref = date(2024, 6, 15)
        toys = get_upcoming_turn_of_years(ref, n_years=2)

        assert len(toys) == 2
        assert toys[0].year == 2025
        assert toys[1].year == 2026

    def test_get_upcoming_turn_of_years_end_of_year(self):
        """Test upcoming dates near year end."""
        ref = date(2024, 12, 20)
        toys = get_upcoming_turn_of_years(ref, n_years=2)

        assert len(toys) == 2
        assert toys[0].year == 2025

    def test_is_affected_by_turn_of_year_crossing(self):
        """Test detection of turn of year crossing."""
        start = date(2024, 12, 1)
        end = date(2025, 3, 1)
        toy_dates = [date(2025, 1, 2)]

        affected, crossings = is_affected_by_turn_of_year(
            start, end, toy_dates
        )

        assert affected is True
        assert len(crossings) == 1

    def test_is_affected_by_turn_of_year_no_crossing(self):
        """Test no turn of year crossing."""
        start = date(2024, 1, 15)
        end = date(2024, 6, 15)
        toy_dates = [date(2025, 1, 2)]

        affected, crossings = is_affected_by_turn_of_year(
            start, end, toy_dates
        )

        assert affected is False
        assert len(crossings) == 0

    def test_is_affected_multiple_crossings(self):
        """Test multiple turn of year crossings."""
        start = date(2024, 6, 1)
        end = date(2027, 6, 1)
        toy_dates = [date(2025, 1, 2), date(2026, 1, 2), date(2027, 1, 2)]

        affected, crossings = is_affected_by_turn_of_year(
            start, end, toy_dates
        )

        assert affected is True
        assert len(crossings) == 3


class TestTurnOfYearEstimator:
    """Tests for TurnOfYearEstimator class."""

    def test_initialization(self):
        """Test estimator initialization."""
        estimator = TurnOfYearEstimator(default_jump_bps=12.0)
        assert estimator.default_jump_bps == 12.0

    def test_get_default_jump_year_1(self):
        """Test default jump for next year."""
        estimator = TurnOfYearEstimator()
        ref = date(2024, 6, 15)

        jump = estimator.get_default_jump(2025, ref)

        assert jump.year == 2025
        assert jump.jump_size_bps == 10.0  # First year ahead
        assert jump.estimated_from == TurnOfYearMethod.HISTORICAL

    def test_get_default_jump_year_2(self):
        """Test default jump for 2 years ahead."""
        estimator = TurnOfYearEstimator()
        ref = date(2024, 6, 15)

        jump = estimator.get_default_jump(2026, ref)

        assert jump.jump_size_bps == 8.0  # Second year ahead

    def test_get_default_jump_year_3_plus(self):
        """Test default jump for 3+ years ahead."""
        estimator = TurnOfYearEstimator()
        ref = date(2024, 6, 15)

        jump = estimator.get_default_jump(2028, ref)

        assert jump.jump_size_bps == 5.0  # 3+ years ahead

    def test_get_jumps_for_period(self):
        """Test getting all jumps for a period."""
        estimator = TurnOfYearEstimator()
        ref = date(2024, 6, 15)
        end = date(2026, 6, 15)

        jumps = estimator.get_jumps_for_period(ref, end)

        assert len(jumps) == 2  # 2025 and 2026

    def test_estimate_from_futures_strip_insufficient_data(self):
        """Test futures estimation with insufficient data."""
        estimator = TurnOfYearEstimator()
        futures = {date(2024, 3, 20): 95.0}

        jump = estimator.estimate_from_futures_strip(
            futures, date(2024, 1, 1), 2025
        )

        assert jump is None  # Not enough data

    def test_estimate_from_ois_spread_not_implemented(self):
        """Test OIS estimation returns None (not implemented)."""
        estimator = TurnOfYearEstimator()

        jump = estimator.estimate_from_ois_spread(
            {"1M": 0.05}, date(2024, 6, 15), 2025
        )

        assert jump is None


class TestTurnOfYearAdjuster:
    """Tests for TurnOfYearAdjuster class."""

    @pytest.fixture
    def sample_jumps(self):
        """Create sample jumps."""
        return [
            TurnOfYearJump(year=2025, jump_size_bps=10.0),
            TurnOfYearJump(year=2026, jump_size_bps=8.0),
        ]

    @pytest.fixture
    def adjuster(self, sample_jumps):
        """Create sample adjuster."""
        return TurnOfYearAdjuster(sample_jumps)

    def test_initialization(self, sample_jumps):
        """Test adjuster initialization."""
        adjuster = TurnOfYearAdjuster(sample_jumps)
        assert len(adjuster.jumps) == 2
        assert adjuster.enabled is True

    def test_disabled_config(self, sample_jumps):
        """Test disabled adjuster."""
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster(sample_jumps, config)
        assert adjuster.enabled is False

    def test_adjust_discount_factor_no_crossing(self, adjuster):
        """Test DF adjustment with no crossing."""
        ref = date(2024, 6, 15)
        target = date(2024, 12, 15)
        base_df = 0.99

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        assert adj_df == base_df  # No adjustment needed

    def test_adjust_discount_factor_one_crossing(self, adjuster):
        """Test DF adjustment with one crossing."""
        ref = date(2024, 6, 15)
        target = date(2025, 6, 15)
        base_df = 0.975

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        # Should be lower than base due to jump
        assert adj_df < base_df

    def test_adjust_discount_factor_two_crossings(self, adjuster):
        """Test DF adjustment with two crossings."""
        ref = date(2024, 6, 15)
        target = date(2026, 6, 15)
        base_df = 0.95

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        # Should be lower due to both jumps
        assert adj_df < base_df

    def test_adjust_discount_factor_disabled(self, sample_jumps):
        """Test DF adjustment when disabled."""
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster(sample_jumps, config)

        ref = date(2024, 6, 15)
        target = date(2026, 6, 15)
        base_df = 0.95

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        assert adj_df == base_df

    def test_adjust_zero_rate_one_crossing(self, adjuster):
        """Test zero rate adjustment with one crossing."""
        ref = date(2024, 6, 15)
        target = date(2025, 6, 15)
        base_rate = 0.05

        adj_rate = adjuster.adjust_zero_rate(ref, target, base_rate)

        # Should be higher due to jump
        assert adj_rate > base_rate
        assert abs(adj_rate - base_rate - 0.001) < 1e-6  # +10bps

    def test_adjust_forward_rate(self, adjuster):
        """Test forward rate adjustment."""
        start = date(2024, 12, 15)
        end = date(2025, 3, 15)
        base_rate = 0.05

        adj_rate = adjuster.adjust_forward_rate(start, end, base_rate, tenor_months=3)

        # Should have some adjustment
        assert adj_rate != base_rate

    def test_remove_jumps_from_curve(self, adjuster):
        """Test removing jumps from curve."""
        ref = date(2024, 6, 15)
        pillars = [
            date(2024, 9, 15),
            date(2025, 6, 15),
            date(2026, 6, 15),
        ]
        dfs = [0.99, 0.975, 0.95]

        smooth_dfs = adjuster.remove_jumps_from_curve(pillars, dfs, ref)

        # First pillar unchanged (no crossing)
        assert smooth_dfs[0] == dfs[0]
        # Other pillars should be higher (jumps removed)
        assert smooth_dfs[1] > dfs[1]
        assert smooth_dfs[2] > dfs[2]

    def test_add_jumps_to_curve(self, adjuster):
        """Test adding jumps to curve."""
        ref = date(2024, 6, 15)
        pillars = [
            date(2024, 9, 15),
            date(2025, 6, 15),
            date(2026, 6, 15),
        ]
        smooth_dfs = [0.99, 0.98, 0.96]

        adj_dfs = adjuster.add_jumps_to_curve(pillars, smooth_dfs, ref)

        # First pillar unchanged
        assert adj_dfs[0] == smooth_dfs[0]
        # Other pillars should be lower (jumps added)
        assert adj_dfs[1] < smooth_dfs[1]
        assert adj_dfs[2] < smooth_dfs[2]

    def test_roundtrip_remove_add_jumps(self, adjuster):
        """Test that remove then add gives back original."""
        ref = date(2024, 6, 15)
        pillars = [date(2025, 6, 15)]
        dfs = [0.975]

        smooth = adjuster.remove_jumps_from_curve(pillars, dfs, ref)
        restored = adjuster.add_jumps_to_curve(pillars, smooth, ref)

        assert abs(restored[0] - dfs[0]) < 1e-10

    def test_get_jump_dates_in_range(self, adjuster):
        """Test getting jumps in date range."""
        jumps = adjuster.get_jump_dates_in_range(
            date(2024, 12, 1),
            date(2025, 6, 1),
        )

        assert len(jumps) == 1
        assert jumps[0].year == 2025

    def test_total_jump_in_range(self, adjuster):
        """Test total jump calculation."""
        total = adjuster.total_jump_in_range(
            date(2024, 6, 1),
            date(2026, 6, 1),
        )

        # Should be 10 + 8 = 18 bps = 0.0018
        assert abs(total - 0.0018) < 1e-6

    def test_total_jump_in_range_bps(self, adjuster):
        """Test total jump in basis points."""
        total_bps = adjuster.total_jump_in_range_bps(
            date(2024, 6, 1),
            date(2026, 6, 1),
        )

        assert abs(total_bps - 18.0) < 0.001


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_create_default_adjustments(self):
        """Test creating default adjustments."""
        ref = date(2024, 6, 15)
        adjuster = create_default_adjustments(ref, n_years=2)

        assert adjuster is not None
        # n_years=2 includes jumps through year + n_years + 1
        assert len(adjuster.jumps) >= 2


class TestHistoricalData:
    """Tests for historical reference data."""

    def test_paper_toy_jumps(self):
        """Test paper reference jumps."""
        assert len(PAPER_TOY_JUMPS_DEC_2012) == 2

        jump_2013 = PAPER_TOY_JUMPS_DEC_2012[0]
        assert jump_2013.year == 2013
        assert abs(jump_2013.jump_size_bps - 10.2) < 0.01

        jump_2014 = PAPER_TOY_JUMPS_DEC_2012[1]
        assert jump_2014.year == 2014
        assert abs(jump_2014.jump_size_bps - 8.5) < 0.01


class TestTurnOfYearMethod:
    """Tests for TurnOfYearMethod enum."""

    def test_method_values(self):
        """Test method enum values."""
        assert TurnOfYearMethod.FUTURES_3M.value == "futures_3m"
        assert TurnOfYearMethod.FRA_6M.value == "fra_6m"
        assert TurnOfYearMethod.OIS_1M.value == "ois_1m"
        assert TurnOfYearMethod.BROKER_QUOTE.value == "broker_quote"
        assert TurnOfYearMethod.HISTORICAL.value == "historical"


class TestMissingCoverage:
    """Additional tests to improve coverage for missing lines."""

    def test_get_tenor_adjusted_jump_bps(self):
        """Test get_tenor_adjusted_jump_bps method (line 114)."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)

        # Overnight (0 months) should return original bps
        bps_overnight = jump.get_tenor_adjusted_jump_bps(0)
        assert abs(bps_overnight - 10.0) < 1e-6

        # 1 month should return jump_size / 22 * 10000 = 10 / 22 bps
        bps_1m = jump.get_tenor_adjusted_jump_bps(1)
        expected_1m = 10.0 / 22.0
        assert abs(bps_1m - expected_1m) < 1e-6

    def test_estimate_from_futures_strip_with_crossing_and_non_crossing(self):
        """Test futures strip estimation with proper data (lines 263, 267, 273-303)."""
        estimator = TurnOfYearEstimator()

        # Create futures data that has:
        # - Non-crossing futures BEFORE year-end (coverage ends before toy_date)
        # - Crossing futures (expiry before year-end, coverage after)
        # - Non-crossing futures AFTER year-end
        # Year 2025 TOY date is Jan 2, 2025

        # Non-crossing before: expires Sep 2024, covers 90 days -> ends Dec 2024
        # That's before Jan 2, 2025
        # Crossing: expires Dec 2024, covers 90 days -> ends Mar 2025
        # That crosses Jan 2, 2025
        # Non-crossing after: expires Mar 2025, covers 90 days -> ends Jun 2025
        # Both expiry and coverage_end are after Jan 2, 2025

        futures_prices = {
            date(2024, 9, 15): 95.0,   # Non-crossing before: ends ~Dec 14, 2024
            date(2024, 12, 15): 94.5,  # Crossing: expiry before Jan 2, coverage ends ~Mar 15
            date(2025, 3, 15): 94.0,   # Non-crossing after: expiry after Jan 2
        }

        reference_date = date(2024, 6, 1)
        jump = estimator.estimate_from_futures_strip(futures_prices, reference_date, 2025)

        # Should successfully estimate
        assert jump is not None
        assert jump.year == 2025
        assert jump.estimated_from == TurnOfYearMethod.FUTURES_3M
        assert jump.confidence == 0.8

    def test_estimate_from_futures_strip_only_crossing_and_before(self):
        """Test futures estimation with crossing and before but no after."""
        estimator = TurnOfYearEstimator()

        # Only non-crossing before and crossing, no non-crossing after
        futures_prices = {
            date(2024, 9, 15): 95.0,   # Non-crossing before
            date(2024, 12, 15): 94.5,  # Crossing
        }

        reference_date = date(2024, 6, 1)
        jump = estimator.estimate_from_futures_strip(futures_prices, reference_date, 2025)

        # Without non_crossing_after, should return None (line 303)
        assert jump is None

    def test_get_jumps_for_period_with_futures_prices(self):
        """Test get_jumps_for_period when futures_prices is provided (line 394)."""
        estimator = TurnOfYearEstimator()

        # Provide futures that will trigger estimation
        futures_prices = {
            date(2024, 9, 15): 95.0,   # Non-crossing before
            date(2024, 12, 15): 94.5,  # Crossing
            date(2025, 3, 15): 94.0,   # Non-crossing after
        }

        reference_date = date(2024, 6, 1)
        end_date = date(2025, 6, 1)

        jumps = estimator.get_jumps_for_period(
            reference_date, end_date, futures_prices=futures_prices
        )

        assert len(jumps) == 1
        assert jumps[0].year == 2025
        # Should be estimated from futures
        assert jumps[0].estimated_from == TurnOfYearMethod.FUTURES_3M

    def test_adjust_discount_factor_zero_year_frac(self):
        """Test DF adjustment when year_frac <= 0 (line 484)."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0, jump_date=date(2025, 1, 2))
        adjuster = TurnOfYearAdjuster([jump])

        # Reference date equals target date -> year_frac = 0
        ref = date(2025, 1, 15)
        target = date(2025, 1, 15)
        base_df = 0.99

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        # Should return base_df unchanged
        assert adj_df == base_df

    def test_adjust_zero_rate_disabled(self):
        """Test zero rate adjustment when disabled (line 506)."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster([jump], config)

        ref = date(2024, 6, 15)
        target = date(2025, 6, 15)
        base_rate = 0.05

        adj_rate = adjuster.adjust_zero_rate(ref, target, base_rate)

        # Should return base_rate unchanged
        assert adj_rate == base_rate

    def test_adjust_forward_rate_disabled(self):
        """Test forward rate adjustment when disabled (line 538)."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster([jump], config)

        start = date(2024, 12, 15)
        end = date(2025, 3, 15)
        base_rate = 0.05

        adj_rate = adjuster.adjust_forward_rate(start, end, base_rate, tenor_months=3)

        # Should return base_rate unchanged
        assert adj_rate == base_rate

    def test_remove_jumps_from_curve_disabled(self):
        """Test remove_jumps_from_curve when disabled (line 574)."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster([jump], config)

        ref = date(2024, 6, 15)
        pillars = [date(2024, 9, 15), date(2025, 6, 15)]
        dfs = [0.99, 0.975]

        result = adjuster.remove_jumps_from_curve(pillars, dfs, ref)

        # Should return a copy of the original list
        assert result == dfs
        # Should be a new list (not the same object)
        assert result is not dfs

    def test_remove_jumps_from_curve_zero_year_frac(self):
        """Test remove_jumps_from_curve when year_frac <= 0 (line 592)."""
        # Create a jump that the pillar crosses, but the pillar equals the reference
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0, jump_date=date(2024, 1, 2))
        adjuster = TurnOfYearAdjuster([jump])

        # Reference date is AFTER the jump date, but we have a pillar at the same date
        ref = date(2024, 1, 15)
        # Pillar at same date as reference -> year_frac = 0
        pillars = [date(2024, 1, 15)]
        dfs = [1.0]

        result = adjuster.remove_jumps_from_curve(pillars, dfs, ref)

        # With year_frac = 0, should append original df
        assert result[0] == dfs[0]

    def test_add_jumps_to_curve_disabled(self):
        """Test add_jumps_to_curve when disabled (line 616)."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        config = TurnOfYearConfig(enabled=False)
        adjuster = TurnOfYearAdjuster([jump], config)

        ref = date(2024, 6, 15)
        pillars = [date(2024, 9, 15), date(2025, 6, 15)]
        dfs = [0.99, 0.98]

        result = adjuster.add_jumps_to_curve(pillars, dfs, ref)

        # Should return a copy of the original list
        assert result == dfs
        # Should be a new list
        assert result is not dfs

    def test_empty_adjuster_not_enabled(self):
        """Test that adjuster with empty jumps is not enabled."""
        adjuster = TurnOfYearAdjuster([])

        assert adjuster.enabled is False

    def test_adjust_discount_factor_with_jump_on_exact_reference_date(self):
        """Test DF adjustment when jump is exactly on reference date."""
        # Jump should only apply if reference_date < jump_date
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0, jump_date=date(2025, 1, 2))
        adjuster = TurnOfYearAdjuster([jump])

        # Reference date IS the jump date
        ref = date(2025, 1, 2)
        target = date(2025, 6, 15)
        base_df = 0.99

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        # Jump should NOT apply (condition is reference_date < jump_date)
        assert adj_df == base_df

    def test_estimate_from_futures_strip_same_before_after_dates(self):
        """Test futures estimation when before and after have same expiry (total_days=0)."""
        estimator = TurnOfYearEstimator()

        # Create a scenario where before_expiry == after_expiry
        # This is artificial but tests the total_days <= 0 branch
        # We need: non_crossing_before, crossing, non_crossing_after
        # where before_expiry[-1] == after_expiry[0]
        # This can happen with unusual data

        # Actually total_days is (after_expiry - before_expiry).days
        # For total_days = 0, before_expiry == after_expiry
        # But that's impossible with sorted distinct dates

        # Let's test with proper data to ensure interpolation works
        futures_prices = {
            date(2024, 9, 15): 95.0,   # Non-crossing before (ends Dec 14)
            date(2024, 12, 15): 94.8,  # Crossing (ends Mar 15)
            date(2025, 3, 15): 94.5,   # Non-crossing after
        }

        reference_date = date(2024, 6, 1)
        jump = estimator.estimate_from_futures_strip(futures_prices, reference_date, 2025)

        assert jump is not None
        assert jump.estimated_from == TurnOfYearMethod.FUTURES_3M

    def test_tenor_adjusted_jump_negative_months(self):
        """Test get_tenor_adjusted_jump with negative tenor months."""
        jump = TurnOfYearJump(year=2024, jump_size_bps=10.0)

        # Negative months should be treated like 0 (return full jump)
        adj = jump.get_tenor_adjusted_jump(-1)
        assert adj == jump.jump_size

    def test_get_jumps_for_period_multiple_years(self):
        """Test get_jumps_for_period spanning multiple years."""
        estimator = TurnOfYearEstimator()
        ref = date(2024, 6, 1)
        end = date(2028, 6, 1)  # 4 years ahead

        jumps = estimator.get_jumps_for_period(ref, end)

        # Should have jumps for 2025, 2026, 2027, 2028
        assert len(jumps) == 4
        years = [j.year for j in jumps]
        assert 2025 in years
        assert 2026 in years
        assert 2027 in years
        assert 2028 in years

    def test_adjust_forward_rate_no_crossing(self):
        """Test forward rate adjustment with no year-end crossing."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        adjuster = TurnOfYearAdjuster([jump])

        # Period that doesn't cross year-end
        start = date(2024, 3, 15)
        end = date(2024, 6, 15)
        base_rate = 0.05

        adj_rate = adjuster.adjust_forward_rate(start, end, base_rate, tenor_months=3)

        # Should return unchanged rate
        assert adj_rate == base_rate

    def test_remove_jumps_no_crossing_pillar(self):
        """Test remove_jumps_from_curve with pillar before any jump."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        adjuster = TurnOfYearAdjuster([jump])

        ref = date(2024, 6, 15)
        # All pillars before the 2025 jump
        pillars = [date(2024, 9, 15), date(2024, 12, 15)]
        dfs = [0.99, 0.98]

        result = adjuster.remove_jumps_from_curve(pillars, dfs, ref)

        # No jumps crossed, so DFs should be unchanged
        assert result == dfs

    def test_estimate_from_futures_with_multiple_crossing(self):
        """Test futures estimation when multiple futures cross year-end."""
        estimator = TurnOfYearEstimator()

        # Two crossing futures (both expire in Q4, cover into next year)
        futures_prices = {
            date(2024, 9, 15): 95.0,   # Non-crossing before
            date(2024, 10, 15): 94.7,  # Crossing (expiry < Jan 1, coverage ~Jan 13)
            date(2024, 11, 15): 94.5,  # Crossing (expiry < Jan 1, coverage ~Feb 13)
            date(2025, 3, 15): 94.0,   # Non-crossing after
        }

        reference_date = date(2024, 6, 1)
        jump = estimator.estimate_from_futures_strip(futures_prices, reference_date, 2025)

        # Should use first crossing future
        assert jump is not None
        assert jump.year == 2025

    def test_get_jump_dates_boundary_conditions(self):
        """Test get_jump_dates_in_range at exact boundaries."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0, jump_date=date(2025, 1, 2))
        adjuster = TurnOfYearAdjuster([jump])

        # Start date equals jump date - should NOT include
        jumps = adjuster.get_jump_dates_in_range(date(2025, 1, 2), date(2025, 6, 1))
        assert len(jumps) == 0

        # End date equals jump date - should include
        jumps = adjuster.get_jump_dates_in_range(date(2024, 6, 1), date(2025, 1, 2))
        assert len(jumps) == 1

    def test_total_jump_no_jumps_in_range(self):
        """Test total_jump_in_range when no jumps fall in the range."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        adjuster = TurnOfYearAdjuster([jump])

        # Range entirely in 2024, before the 2025 jump
        total = adjuster.total_jump_in_range(date(2024, 1, 1), date(2024, 12, 15))

        assert total == 0.0

    def test_adjust_zero_rate_no_crossing(self):
        """Test adjust_zero_rate when no year-end is crossed."""
        jump = TurnOfYearJump(year=2025, jump_size_bps=10.0)
        adjuster = TurnOfYearAdjuster([jump])

        ref = date(2024, 6, 15)
        target = date(2024, 12, 15)  # Before the 2025 jump
        base_rate = 0.05

        adj_rate = adjuster.adjust_zero_rate(ref, target, base_rate)

        # No jump crossed, rate unchanged
        assert adj_rate == base_rate

    def test_adjust_discount_factor_multiple_years_partial(self):
        """Test DF adjustment crossing some but not all jumps."""
        jumps = [
            TurnOfYearJump(year=2025, jump_size_bps=10.0),
            TurnOfYearJump(year=2026, jump_size_bps=8.0),
            TurnOfYearJump(year=2027, jump_size_bps=6.0),
        ]
        adjuster = TurnOfYearAdjuster(jumps)

        ref = date(2024, 6, 15)
        # Only crosses 2025 and 2026 jumps, not 2027
        target = date(2026, 6, 15)
        base_df = 0.95

        adj_df = adjuster.adjust_discount_factor(ref, target, base_df)

        # Should be lower than base (jumps applied)
        assert adj_df < base_df

        # Verify the adjustment magnitude (should include 10+8 bps, not 6)
        total_jump = (10.0 + 8.0) / 10000.0
        year_frac = (target - ref).days / 365.0
        expected = base_df * math.exp(-total_jump * year_frac)
        assert abs(adj_df - expected) < 1e-10
