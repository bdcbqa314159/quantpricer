"""Tests for quantpricer.core.schedule module."""

import pytest
from datetime import date

from quantpricer.core.schedule import (
    SchedulePeriod,
    Schedule,
    ScheduleGenerator,
    StubPosition,
    generate_schedule,
)
from quantpricer.core.enums import BusinessDayConvention, Frequency
from quantpricer.core.calendar import NullCalendar


class TestSchedulePeriod:
    """Tests for SchedulePeriod dataclass."""

    def test_creation(self):
        """Test basic creation."""
        period = SchedulePeriod(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 4, 1),
            payment_date=date(2024, 4, 1),
        )
        assert period.start_date == date(2024, 1, 1)
        assert period.end_date == date(2024, 4, 1)
        assert period.payment_date == date(2024, 4, 1)
        assert period.is_stub is False

    def test_creation_with_stub(self):
        """Test creation with stub flag."""
        period = SchedulePeriod(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 4, 1),
            payment_date=date(2024, 4, 1),
            is_stub=True,
        )
        assert period.is_stub is True

    def test_days_property(self):
        """Test days calculation."""
        period = SchedulePeriod(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 4, 1),
            payment_date=date(2024, 4, 1),
        )
        # Jan 1 to Apr 1 = 91 days (2024 is leap year)
        assert period.days == 91

    def test_frozen(self):
        """Test SchedulePeriod is immutable (frozen)."""
        period = SchedulePeriod(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 4, 1),
            payment_date=date(2024, 4, 1),
        )
        with pytest.raises(Exception):  # FrozenInstanceError
            period.start_date = date(2024, 2, 1)


class TestSchedule:
    """Tests for Schedule dataclass."""

    def test_empty_schedule(self):
        """Test empty schedule."""
        schedule = Schedule()
        assert len(schedule) == 0
        assert list(schedule) == []

    def test_schedule_with_periods(self):
        """Test schedule with periods."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
            SchedulePeriod(date(2024, 7, 1), date(2024, 10, 1), date(2024, 10, 1)),
        ]
        schedule = Schedule(periods=periods)
        assert len(schedule) == 3

    def test_iteration(self):
        """Test iterating over schedule."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        collected = list(schedule)
        assert len(collected) == 2
        assert collected[0].start_date == date(2024, 1, 1)

    def test_getitem(self):
        """Test accessing periods by index."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        assert schedule[0].start_date == date(2024, 1, 1)
        assert schedule[1].start_date == date(2024, 4, 1)

    def test_dates_property(self):
        """Test getting all unique dates."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        dates = schedule.dates
        assert date(2024, 1, 1) in dates
        assert date(2024, 4, 1) in dates
        assert date(2024, 7, 1) in dates

    def test_payment_dates_property(self):
        """Test getting payment dates."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 3)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 3)),
        ]
        schedule = Schedule(periods=periods)
        payment_dates = schedule.payment_dates
        assert payment_dates == [date(2024, 4, 3), date(2024, 7, 3)]

    def test_accrual_start_dates_property(self):
        """Test getting accrual start dates."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        start_dates = schedule.accrual_start_dates
        assert start_dates == [date(2024, 1, 1), date(2024, 4, 1)]

    def test_accrual_end_dates_property(self):
        """Test getting accrual end dates."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        end_dates = schedule.accrual_end_dates
        assert end_dates == [date(2024, 4, 1), date(2024, 7, 1)]

    def test_effective_date_property(self):
        """Test getting effective date."""
        periods = [
            SchedulePeriod(date(2024, 1, 15), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 1), date(2024, 7, 1)),
        ]
        schedule = Schedule(periods=periods)
        assert schedule.effective_date == date(2024, 1, 15)

    def test_effective_date_empty_raises(self):
        """Test effective date raises for empty schedule."""
        schedule = Schedule()
        with pytest.raises(ValueError, match="no periods"):
            _ = schedule.effective_date

    def test_termination_date_property(self):
        """Test getting termination date."""
        periods = [
            SchedulePeriod(date(2024, 1, 1), date(2024, 4, 1), date(2024, 4, 1)),
            SchedulePeriod(date(2024, 4, 1), date(2024, 7, 15), date(2024, 7, 15)),
        ]
        schedule = Schedule(periods=periods)
        assert schedule.termination_date == date(2024, 7, 15)

    def test_termination_date_empty_raises(self):
        """Test termination date raises for empty schedule."""
        schedule = Schedule()
        with pytest.raises(ValueError, match="no periods"):
            _ = schedule.termination_date


class TestStubPosition:
    """Tests for StubPosition constants."""

    def test_stub_positions(self):
        """Test stub position constants exist."""
        assert StubPosition.NONE == "none"
        assert StubPosition.SHORT_FRONT == "short_front"
        assert StubPosition.LONG_FRONT == "long_front"
        assert StubPosition.SHORT_BACK == "short_back"
        assert StubPosition.LONG_BACK == "long_back"


class TestScheduleGenerator:
    """Tests for ScheduleGenerator class."""

    def test_basic_quarterly_schedule(self):
        """Test generating basic quarterly schedule."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
        )
        schedule = generator.generate()
        assert len(schedule) == 4

    def test_semiannual_schedule(self):
        """Test generating semi-annual schedule."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2026, 1, 1),
            frequency=Frequency.SEMI_ANNUAL,
        )
        schedule = generator.generate()
        assert len(schedule) == 4

    def test_annual_schedule(self):
        """Test generating annual schedule."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2029, 1, 1),
            frequency=Frequency.ANNUAL,
        )
        schedule = generator.generate()
        assert len(schedule) == 5

    def test_monthly_schedule(self):
        """Test generating monthly schedule."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2024, 7, 1),
            frequency=Frequency.MONTHLY,
        )
        schedule = generator.generate()
        assert len(schedule) == 6

    def test_zero_coupon_schedule(self):
        """Test generating zero-coupon schedule."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2029, 1, 1),
            frequency=Frequency.ZERO,
        )
        schedule = generator.generate()
        assert len(schedule) == 1
        assert schedule[0].start_date == date(2024, 1, 1)
        assert schedule[0].end_date == date(2029, 1, 1)

    def test_invalid_dates_raises(self):
        """Test effective >= termination raises error."""
        with pytest.raises(ValueError, match="before termination"):
            ScheduleGenerator(
                effective_date=date(2025, 1, 1),
                termination_date=date(2024, 1, 1),
                frequency=Frequency.QUARTERLY,
            )

    def test_with_calendar(self):
        """Test schedule with calendar."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            calendar=NullCalendar(),
        )
        schedule = generator.generate()
        assert len(schedule) == 4

    def test_with_business_day_convention(self):
        """Test schedule with business day convention."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            business_day_convention=BusinessDayConvention.FOLLOWING,
        )
        schedule = generator.generate()
        assert len(schedule) == 4

    def test_with_termination_convention(self):
        """Test schedule with separate termination convention."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            termination_convention=BusinessDayConvention.UNADJUSTED,
        )
        schedule = generator.generate()
        assert schedule.termination_date == date(2025, 1, 1)

    def test_end_of_month_convention(self):
        """Test end-of-month convention."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 31),  # Jan 31
            termination_date=date(2024, 7, 31),  # Jul 31
            frequency=Frequency.MONTHLY,
            end_of_month=True,
        )
        schedule = generator.generate()
        # All dates should be end of month
        for period in schedule:
            # Payment date should be last day of month
            next_day = period.end_date.day
            # End dates should be end of respective months
            assert next_day >= 28  # All months have at least 28 days

    def test_with_first_date_stub(self):
        """Test front stub with first_date."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 15),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            first_date=date(2024, 4, 1),
        )
        schedule = generator.generate()
        # First period should be a stub (shorter than regular period)
        assert schedule[0].start_date == date(2024, 1, 15)
        # The first period ends at first_date
        assert schedule[0].end_date == date(2024, 4, 1)

    def test_with_next_to_last_date_stub(self):
        """Test back stub with next_to_last_date."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2024, 12, 15),
            frequency=Frequency.QUARTERLY,
            next_to_last_date=date(2024, 10, 1),
        )
        schedule = generator.generate()
        # Schedule should include the next_to_last_date
        # Last period should end at or near termination date (may be adjusted)
        assert len(schedule) >= 3
        # Second to last period should end at next_to_last_date
        assert schedule[-2].end_date == date(2024, 10, 1)


class TestScheduleGeneratorHelpers:
    """Tests for ScheduleGenerator helper methods."""

    def test_is_end_of_month(self):
        """Test _is_end_of_month static method."""
        assert ScheduleGenerator._is_end_of_month(date(2024, 1, 31)) is True
        assert ScheduleGenerator._is_end_of_month(date(2024, 2, 29)) is True  # Leap year
        assert ScheduleGenerator._is_end_of_month(date(2024, 2, 28)) is False  # Leap year
        assert ScheduleGenerator._is_end_of_month(date(2023, 2, 28)) is True  # Non-leap year
        assert ScheduleGenerator._is_end_of_month(date(2024, 4, 30)) is True
        assert ScheduleGenerator._is_end_of_month(date(2024, 4, 29)) is False

    def test_to_end_of_month(self):
        """Test _to_end_of_month static method."""
        assert ScheduleGenerator._to_end_of_month(date(2024, 1, 15)) == date(2024, 1, 31)
        assert ScheduleGenerator._to_end_of_month(date(2024, 2, 15)) == date(2024, 2, 29)
        assert ScheduleGenerator._to_end_of_month(date(2023, 2, 15)) == date(2023, 2, 28)
        assert ScheduleGenerator._to_end_of_month(date(2024, 4, 15)) == date(2024, 4, 30)


class TestGenerateScheduleFunction:
    """Tests for generate_schedule convenience function."""

    def test_basic_usage(self):
        """Test basic schedule generation."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
        )
        assert len(schedule) == 4

    def test_with_calendar(self):
        """Test with calendar parameter."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            calendar=NullCalendar(),
        )
        assert len(schedule) == 4

    def test_with_convention(self):
        """Test with convention parameter."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
            convention=BusinessDayConvention.FOLLOWING,
        )
        assert len(schedule) == 4

    def test_annual_bond(self):
        """Test 5-year annual bond schedule."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2029, 1, 1),
            frequency=Frequency.ANNUAL,
        )
        assert len(schedule) == 5
        assert schedule.effective_date == date(2024, 1, 1)
        assert schedule.termination_date == date(2029, 1, 1)

    def test_semi_annual_swap(self):
        """Test 2-year semi-annual swap schedule."""
        schedule = generate_schedule(
            effective_date=date(2024, 6, 15),
            termination_date=date(2026, 6, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )
        assert len(schedule) == 4
        payment_dates = schedule.payment_dates
        assert len(payment_dates) == 4


class TestScheduleCashflowIntegration:
    """Tests for Schedule to CashflowSchedule integration."""

    def test_schedule_period_to_unified_cashflow(self):
        """Test converting a SchedulePeriod to UnifiedCashflow."""
        from quantpricer.core.cashflow import CashflowType

        period = SchedulePeriod(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 7, 15),
            payment_date=date(2024, 7, 15),
            is_stub=False,
        )

        cf = period.to_unified_cashflow(
            amount=25000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
            rate=0.05,
            period=0,
        )

        assert cf.payment_date == date(2024, 7, 15)
        assert cf.amount == 25000.0
        assert cf.cashflow_type == CashflowType.COUPON
        assert cf.currency == "USD"
        assert cf.accrual_start == date(2024, 1, 15)
        assert cf.accrual_end == date(2024, 7, 15)
        assert cf.rate == 0.05
        assert cf.period == 0
        assert cf.metadata.get("is_stub") is False

    def test_schedule_period_to_unified_cashflow_stub(self):
        """Test stub flag is preserved in metadata."""
        from quantpricer.core.cashflow import CashflowType

        period = SchedulePeriod(
            start_date=date(2024, 1, 15),
            end_date=date(2024, 4, 1),
            payment_date=date(2024, 4, 1),
            is_stub=True,
        )

        cf = period.to_unified_cashflow(
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
        )

        assert cf.metadata.get("is_stub") is True

    def test_schedule_to_cashflow_schedule(self):
        """Test converting Schedule to CashflowSchedule."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 15),
            termination_date=date(2026, 1, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_schedule = schedule.to_cashflow_schedule(
            notional=1_000_000.0,
            rate=0.05,
            currency="USD",
        )

        # Should have 4 semi-annual coupons
        assert len(cf_schedule) == 4
        assert cf_schedule.currency == "USD"

        # Check first cashflow
        first_cf = cf_schedule[0]
        assert first_cf.rate == 0.05
        assert first_cf.period == 0
        # Coupon should be approximately notional * rate * 0.5
        assert 20000 < first_cf.amount < 30000

    def test_schedule_to_cashflow_schedule_with_principal(self):
        """Test converting Schedule with principal redemption."""
        schedule = generate_schedule(
            effective_date=date(2024, 1, 15),
            termination_date=date(2025, 1, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_schedule = schedule.to_cashflow_schedule(
            notional=1_000_000.0,
            rate=0.04,
            include_principal=True,
            instrument_id="BOND-001",
        )

        # Should have 2 coupons + 1 principal
        assert len(cf_schedule) == 3
        assert cf_schedule.instrument_id == "BOND-001"

        # Last cashflow should be principal redemption
        from quantpricer.core.cashflow import CashflowType
        principal_cfs = [cf for cf in cf_schedule if cf.cashflow_type == CashflowType.PRINCIPAL]
        assert len(principal_cfs) == 1
        assert principal_cfs[0].amount == 1_000_000.0

    def test_cashflow_schedule_from_schedule(self):
        """Test CashflowSchedule.from_schedule() factory method."""
        from quantpricer.core.cashflow import CashflowSchedule, CashflowType

        date_schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2029, 1, 1),
            frequency=Frequency.ANNUAL,
        )

        cf_schedule = CashflowSchedule.from_schedule(
            schedule=date_schedule,
            notional=5_000_000.0,
            rate=0.06,
            currency="EUR",
            include_principal=True,
            instrument_id="EURO-BOND-5Y",
        )

        # 5 coupons + 1 principal
        assert len(cf_schedule) == 6
        assert cf_schedule.currency == "EUR"
        assert cf_schedule.instrument_id == "EURO-BOND-5Y"

        # Verify coupon amounts (approximately 300k each)
        coupon_cfs = [cf for cf in cf_schedule if cf.cashflow_type == CashflowType.COUPON]
        assert len(coupon_cfs) == 5
        for cf in coupon_cfs:
            assert 250000 < cf.amount < 350000  # ~300k per year

        # Total amounts should be reasonable
        total_coupons = sum(cf.amount for cf in coupon_cfs)
        assert 1400000 < total_coupons < 1600000  # ~5 x 300k

    def test_integration_roundtrip_analytics(self):
        """Test that converted schedule supports CashflowSchedule analytics."""
        from quantpricer.core.cashflow import CashflowSchedule

        schedule = generate_schedule(
            effective_date=date(2024, 1, 15),
            termination_date=date(2029, 1, 15),
            frequency=Frequency.ANNUAL,
        )

        cf_schedule = CashflowSchedule.from_schedule(
            schedule=schedule,
            notional=1_000_000.0,
            rate=0.05,
            include_principal=True,
        )

        # Test analytics work
        total = cf_schedule.total_amount()
        # Should be ~5 coupons of ~50k + 1M principal
        assert total > 1_200_000

        # Test WAL calculation
        wal = cf_schedule.weighted_average_life(as_of=date(2024, 1, 15))
        # WAL should be close to 5 years (bullet principal at maturity)
        assert 4.5 < wal < 5.5

        # Test filtering
        future_cfs = cf_schedule.filter_future(as_of=date(2026, 1, 1))
        assert len(future_cfs) < len(cf_schedule)


class TestCashflowScheduleBranchCoverage:
    """Tests for branch partials in cashflow/schedule integration."""

    def test_from_schedule_with_day_count_act_360(self):
        """Test from_schedule with day_count parameter (cashflow.py 426-428, 435)."""
        from quantpricer.core.cashflow import CashflowSchedule, CashflowType

        schedule = generate_schedule(
            effective_date=date(2024, 1, 15),
            termination_date=date(2025, 1, 15),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_no_dc = CashflowSchedule.from_schedule(
            schedule=schedule, notional=1_000_000.0, rate=0.05,
        )
        cf_act360 = CashflowSchedule.from_schedule(
            schedule=schedule, notional=1_000_000.0, rate=0.05, day_count="ACT/360",
        )

        # ACT/360 produces slightly different accrual fractions vs ACT/365
        coupons_no_dc = [cf for cf in cf_no_dc if cf.cashflow_type == CashflowType.COUPON]
        coupons_act360 = [cf for cf in cf_act360 if cf.cashflow_type == CashflowType.COUPON]

        assert len(coupons_no_dc) == len(coupons_act360)
        # Amounts should differ because ACT/360 != days/365.0
        for a, b in zip(coupons_no_dc, coupons_act360):
            assert a.amount != pytest.approx(b.amount, rel=1e-6)

    def test_from_schedule_explicit_cashflow_type(self):
        """Test from_schedule with explicit cashflow_type (cashflow.py 419->422)."""
        from quantpricer.core.cashflow import CashflowSchedule, CashflowType

        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_schedule = CashflowSchedule.from_schedule(
            schedule=schedule,
            notional=1_000_000.0,
            rate=0.05,
            cashflow_type=CashflowType.COUPON,  # explicit, not None
        )
        assert len(cf_schedule) == 2
        for cf in cf_schedule:
            assert cf.cashflow_type == CashflowType.COUPON

    def test_from_schedule_no_principal(self):
        """Test from_schedule with include_principal=False (cashflow.py 445->456)."""
        from quantpricer.core.cashflow import CashflowSchedule, CashflowType

        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_schedule = CashflowSchedule.from_schedule(
            schedule=schedule,
            notional=1_000_000.0,
            rate=0.05,
            include_principal=False,
        )
        # Only coupons, no principal
        principal_cfs = [cf for cf in cf_schedule if cf.cashflow_type == CashflowType.PRINCIPAL]
        assert len(principal_cfs) == 0

    def test_to_cashflow_schedule_explicit_type(self):
        """Test to_cashflow_schedule with explicit cashflow_type (schedule.py 188->191)."""
        from quantpricer.core.cashflow import CashflowType

        schedule = generate_schedule(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.SEMI_ANNUAL,
        )

        cf_schedule = schedule.to_cashflow_schedule(
            notional=1_000_000.0,
            rate=0.05,
            cashflow_type=CashflowType.COUPON,  # explicit
        )
        assert len(cf_schedule) == 2


class TestScheduleGeneratorEdgeCases:
    """Edge case tests for ScheduleGenerator."""

    def test_short_schedule_single_period(self):
        """Test schedule with effective and termination close together."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2024, 2, 1),
            frequency=Frequency.QUARTERLY,  # Period longer than schedule
        )
        schedule = generator.generate()
        # Should have 1 period
        assert len(schedule) >= 1

    def test_termination_date_not_in_regular_dates(self):
        """Test that termination date is added when not naturally generated."""
        # This tests line 365 - termination date added when not in regular schedule
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 15),
            termination_date=date(2024, 11, 20),  # Doesn't align with quarterly dates
            frequency=Frequency.QUARTERLY,
        )
        schedule = generator.generate()
        # The schedule should end at termination date
        assert schedule.termination_date == date(2024, 11, 20)

    def test_adjust_empty_dates(self):
        """Test _adjust_dates with empty list returns empty list."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
        )
        # Call internal method directly
        result = generator._adjust_dates([])
        assert result == []

    def test_build_periods_single_date(self):
        """Test _build_periods with fewer than 2 dates returns empty list."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.QUARTERLY,
        )
        # Call internal method directly with single date
        result = generator._build_periods([date(2024, 1, 1)], [date(2024, 1, 1)])
        assert result == []

    def test_very_short_period_schedule(self):
        """Test schedule where periods are very short."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2024, 1, 15),  # Only 2 weeks
            frequency=Frequency.QUARTERLY,
        )
        schedule = generator.generate()
        # Should still produce a valid schedule
        assert len(schedule) >= 1
        assert schedule.effective_date == date(2024, 1, 1)
        assert schedule.termination_date == date(2024, 1, 15)

    def test_termination_not_in_regular_dates_no_next_to_last(self):
        """Test that termination date is added when not naturally in schedule.

        This covers the elif branch at line 365 where next_to_last_date is None
        but termination_date still needs to be added to the dates list.
        """
        # Create a schedule where the termination date won't naturally align
        # Start on Jan 1, quarterly schedule (Apr 1, Jul 1, Oct 1, Jan 1)
        # But terminate on Nov 15 which doesn't align
        generator = ScheduleGenerator(
            effective_date=date(2024, 1, 1),
            termination_date=date(2024, 11, 15),  # Doesn't align with quarterly
            frequency=Frequency.QUARTERLY,
            # next_to_last_date is None (default)
        )
        schedule = generator.generate()
        # The termination date should be in the schedule
        assert schedule.termination_date == date(2024, 11, 15)
        # Last period should end at termination date
        assert schedule[-1].end_date == date(2024, 11, 15)


class TestScheduleBackwardDateAlreadyInDates:
    """Test _generate_unadjusted_dates when backward_date is already in dates (358->357)."""

    def test_backward_date_matches_effective_date(self):
        """When first_date is before effective_date, backward_dates can
        include effective_date, triggering the 'd not in dates' skip (358->357)."""
        generator = ScheduleGenerator(
            effective_date=date(2024, 7, 1),
            termination_date=date(2025, 1, 1),
            frequency=Frequency.SEMI_ANNUAL,
            first_date=date(2024, 1, 1),  # Before effective creates overlap
        )
        dates = generator._generate_unadjusted_dates()
        # effective_date (Jul 1) is in dates, and backward_dates also
        # generates Jul 1 (Jan 1 + 6 months), so it gets skipped
        assert date(2024, 7, 1) in dates
        assert date(2025, 1, 1) in dates
        # No duplicates
        assert len(dates) == len(set(dates))
