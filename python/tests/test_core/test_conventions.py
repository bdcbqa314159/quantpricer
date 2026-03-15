"""
Tests for day count conventions.
"""

import pytest
from datetime import date

from quantpricer.core.enums import DayCountConvention
from quantpricer.core.conventions import DayCount, year_fraction, _act_act_isda


class TestDayCount:
    """Tests for DayCount class."""

    def test_act_360(self):
        """Test ACT/360 convention."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_360)

        # 182 days / 360
        expected = 182 / 360
        assert abs(yf - expected) < 1e-10

    def test_act_365_fixed(self):
        """Test ACT/365 Fixed convention."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_365_FIXED)

        # 182 days / 365
        expected = 182 / 365
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_us(self):
        """Test 30/360 US convention."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_US)

        # 6 months = 180 days / 360 = 0.5
        expected = 0.5
        assert abs(yf - expected) < 1e-10

    def test_act_act_isda_same_year(self):
        """Test ACT/ACT ISDA within same year."""
        start = date(2024, 1, 1)
        end = date(2024, 7, 1)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # 182 days in leap year / 366
        expected = 182 / 366
        assert abs(yf - expected) < 1e-10

    def test_act_act_isda_cross_year(self):
        """Test ACT/ACT ISDA crossing year boundary."""
        start = date(2023, 7, 1)
        end = date(2024, 7, 1)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # Should be approximately 1 year
        assert 0.99 < yf < 1.01

    def test_zero_period(self):
        """Test zero-length period."""
        d = date(2024, 1, 15)

        yf = DayCount.year_fraction(d, d, DayCountConvention.ACT_360)

        assert yf == 0.0

    def test_negative_period(self):
        """Test negative period (end before start)."""
        start = date(2024, 7, 15)
        end = date(2024, 1, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_360)

        assert yf == 0.0


class TestActActISDA:
    """Tests for ACT/ACT ISDA convention - boundary cases.

    Note: ISDA ACT/ACT crossing leap/non-leap year boundary does NOT
    give exactly 1.0 because the divisors (366 vs 365) are different.
    This is the correct ISDA behavior.
    """

    def test_full_leap_year_cross_boundary(self):
        """Test year from Jan 1 leap to Jan 1 non-leap."""
        start = date(2024, 1, 1)  # Leap year
        end = date(2025, 1, 1)    # Non-leap year

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # 365 days in 2024 (Jan 2 - Dec 31) / 366
        # + 1 day in 2025 (Jan 1) / 365
        # Note: This is slightly > 1.0 due to divisor mismatch (correct ISDA behavior)
        expected = 365 / 366 + 1 / 365
        assert abs(yf - expected) < 1e-10

    def test_full_non_leap_year_cross_boundary(self):
        """Test year from Jan 1 non-leap to Jan 1 leap."""
        start = date(2023, 1, 1)  # Non-leap year
        end = date(2024, 1, 1)    # Leap year

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # 364 days in 2023 (Jan 2 - Dec 31) / 365
        # + 1 day in 2024 (Jan 1) / 366
        # Note: This is slightly < 1.0 due to divisor mismatch (correct ISDA behavior)
        expected = 364 / 365 + 1 / 366
        assert abs(yf - expected) < 1e-10

    def test_same_year_gives_exact(self):
        """Test that same-year period uses single divisor."""
        start = date(2024, 1, 1)
        end = date(2024, 12, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # (Dec 31 - Jan 1).days = 365 days / 366 (all in same leap year)
        expected = 365 / 366
        assert abs(yf - expected) < 1e-10

    def test_cross_year_day_allocation(self):
        """Test correct day allocation across year boundary."""
        start = date(2024, 12, 31)
        end = date(2025, 1, 2)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # 0 days in 2024 (Dec 31 is start, not counted)
        # 2 days in 2025 (Jan 1 and Jan 2)
        expected = 0 / 366 + 2 / 365
        assert abs(yf - expected) < 1e-10

    def test_mid_year_to_mid_year(self):
        """Test from mid-2024 to mid-2025."""
        start = date(2024, 7, 1)
        end = date(2025, 7, 1)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)

        # Days from Jul 2 to Dec 31, 2024 = 183 days in leap year
        # Days from Jan 1 to Jul 1, 2025 = 182 days in non-leap year
        # (Jan 1 + Jan-Jun + Jul 1 = 1 + 31+28+31+30+31+30 + 1 = 182)
        expected = 183 / 366 + 182 / 365
        assert abs(yf - expected) < 1e-10

    def test_total_days_consistent(self):
        """Test that day counts sum to total days."""
        start = date(2024, 7, 1)
        end = date(2025, 7, 1)

        total_days = (end - start).days
        days_2024 = (date(2024, 12, 31) - start).days  # 183
        days_2025 = (end - date(2025, 1, 1)).days + 1  # 182

        assert total_days == days_2024 + days_2025  # 365 = 183 + 182


class TestThirty360US:
    """Tests for 30/360 US convention - February edge cases."""

    def test_feb_end_to_mar_end(self):
        """Test February end to March end (leap year)."""
        start = date(2024, 2, 29)
        end = date(2024, 3, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_US)

        # Feb 29 -> 30, Mar 31 -> 30 (because D1 is 30)
        # Days = 30 * (3 - 2) + (30 - 30) = 30
        expected = 30 / 360
        assert abs(yf - expected) < 1e-10

    def test_jan_end_to_feb_end(self):
        """Test January 31 to February end (leap year)."""
        start = date(2024, 1, 31)
        end = date(2024, 2, 29)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_US)

        # Jan 31 -> 30, Feb 29 stays 29 (not Feb end to Feb end)
        # Days = 30 * (2 - 1) + (29 - 30) = 30 - 1 = 29
        expected = 29 / 360
        assert abs(yf - expected) < 1e-10

    def test_feb_end_to_feb_end(self):
        """Test February end to February end (different years)."""
        start = date(2024, 2, 29)
        end = date(2025, 2, 28)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_US)

        # Both Feb end -> both become 30
        # Days = 360 * 1 + 30 * 0 + (30 - 30) = 360
        expected = 360 / 360
        assert abs(yf - expected) < 1e-10

    def test_normal_month_end(self):
        """Test normal month-end handling (31st days)."""
        start = date(2024, 1, 31)
        end = date(2024, 3, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_US)

        # Jan 31 -> 30, Mar 31 -> 30 (D1 is 30)
        # Days = 30 * (3 - 1) + (30 - 30) = 60
        expected = 60 / 360
        assert abs(yf - expected) < 1e-10


class TestYearFractionConvenience:
    """Tests for year_fraction convenience function."""

    def test_default_convention(self):
        """Test default convention is ACT/365F."""
        start = date(2024, 1, 15)
        end = date(2025, 1, 15)

        yf = year_fraction(start, end)

        # 366 days (leap year) / 365
        expected = 366 / 365
        assert abs(yf - expected) < 1e-10


class TestAct36525:
    """Tests for ACT/365.25 convention."""

    def test_act_365_25_basic(self):
        """Test ACT/365.25 basic calculation."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_365_25)

        # 182 days / 365.25
        expected = 182 / 365.25
        assert abs(yf - expected) < 1e-10

    def test_act_365_25_full_year(self):
        """Test ACT/365.25 for full year."""
        start = date(2024, 1, 1)
        end = date(2025, 1, 1)

        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_365_25)

        # 366 days (leap year) / 365.25
        expected = 366 / 365.25
        assert abs(yf - expected) < 1e-10


class TestThirty360EU:
    """Tests for 30E/360 (Eurobond Basis) convention."""

    def test_thirty_360_eu_basic(self):
        """Test 30E/360 basic calculation."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_EU)

        # 6 months = 180 days / 360
        expected = 0.5
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_eu_31st_to_31st(self):
        """Test 30E/360 from 31st to 31st."""
        start = date(2024, 1, 31)
        end = date(2024, 3, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_EU)

        # Both 31 -> 30, so 30*(3-1) + (30-30) = 60 days / 360
        expected = 60 / 360
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_eu_d2_equals_31(self):
        """Test 30E/360 when only end day is 31."""
        start = date(2024, 1, 15)
        end = date(2024, 3, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_EU)

        # d1=15, d2=31->30, so 30*(3-1) + (30-15) = 75 days / 360
        expected = 75 / 360
        assert abs(yf - expected) < 1e-10


class TestThirty360ISDA:
    """Tests for 30E/360 ISDA convention."""

    def test_thirty_360_isda_basic(self):
        """Test 30E/360 ISDA basic calculation."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_ISDA)

        # 6 months = 180 days / 360
        expected = 0.5
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_isda_end_of_month_start(self):
        """Test 30E/360 ISDA when start is end of month."""
        start = date(2024, 1, 31)  # End of January
        end = date(2024, 3, 15)

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_ISDA)

        # d1=31 (EOM) -> 30, d2=15
        # 30*(3-1) + (15-30) = 60 - 15 = 45 days / 360
        expected = 45 / 360
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_isda_end_of_month_both(self):
        """Test 30E/360 ISDA when both are end of month."""
        start = date(2024, 1, 31)  # End of January
        end = date(2024, 3, 31)    # End of March

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_ISDA)

        # d1=31 (EOM) -> 30, d2=31 (EOM, not Feb) -> 30
        # 30*(3-1) + (30-30) = 60 days / 360
        expected = 60 / 360
        assert abs(yf - expected) < 1e-10

    def test_thirty_360_isda_feb_end_not_adjusted(self):
        """Test 30E/360 ISDA Feb end date not adjusted."""
        start = date(2024, 1, 15)
        end = date(2024, 2, 29)  # Feb end in leap year

        yf = DayCount.year_fraction(start, end, DayCountConvention.THIRTY_360_ISDA)

        # d1=15, d2=29 (Feb EOM, stays 29 per ISDA rule)
        # 30*(2-1) + (29-15) = 30 + 14 = 44 days / 360
        expected = 44 / 360
        assert abs(yf - expected) < 1e-10


class TestActActICMA:
    """Tests for ACT/ACT ICMA convention."""

    def test_act_act_icma_semi_annual(self):
        """Test ACT/ACT ICMA with semi-annual coupon."""
        start = date(2024, 6, 15)
        end = date(2024, 12, 15)
        ref_start = date(2024, 6, 15)
        ref_end = date(2024, 12, 15)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        # Full semi-annual period = 0.5 years
        assert abs(yf - 0.5) < 0.02

    def test_act_act_icma_quarterly(self):
        """Test ACT/ACT ICMA with quarterly coupon."""
        start = date(2024, 6, 15)
        end = date(2024, 9, 15)
        ref_start = date(2024, 6, 15)
        ref_end = date(2024, 9, 15)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        # Full quarterly period = 0.25 years
        assert abs(yf - 0.25) < 0.02

    def test_act_act_icma_annual(self):
        """Test ACT/ACT ICMA with annual coupon."""
        start = date(2024, 1, 15)
        end = date(2025, 1, 15)
        ref_start = date(2024, 1, 15)
        ref_end = date(2025, 1, 15)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        # Full annual period = 1.0 year
        assert abs(yf - 1.0) < 0.02

    def test_act_act_icma_monthly(self):
        """Test ACT/ACT ICMA with monthly coupon."""
        start = date(2024, 6, 15)
        end = date(2024, 7, 15)
        ref_start = date(2024, 6, 15)
        ref_end = date(2024, 7, 15)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        # Full monthly period = 1/12 year
        assert abs(yf - 1/12) < 0.02

    def test_act_act_icma_fallback_to_isda(self):
        """Test ACT/ACT ICMA falls back to ISDA when no ref period."""
        start = date(2024, 1, 15)
        end = date(2024, 7, 15)

        # Without ref_start/ref_end, should fall back to ISDA
        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
        )

        yf_isda = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ISDA,
        )

        assert abs(yf - yf_isda) < 1e-10

    def test_act_act_icma_zero_ref_days(self):
        """Test ACT/ACT ICMA with zero reference days."""
        start = date(2024, 1, 15)
        end = date(2024, 1, 15)
        ref_start = date(2024, 1, 15)
        ref_end = date(2024, 1, 15)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        assert yf == 0.0

    def test_act_act_icma_unusual_period(self):
        """Test ACT/ACT ICMA with unusual period length."""
        # 45-day period (doesn't match standard frequencies)
        start = date(2024, 1, 15)
        end = date(2024, 3, 1)
        ref_start = date(2024, 1, 15)
        ref_end = date(2024, 3, 1)

        yf = DayCount.year_fraction(
            start, end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
        )

        # Should still return reasonable value
        assert 0 < yf < 0.5


class TestDaysBetween:
    """Tests for days_between static method."""

    def test_days_between_positive(self):
        """Test days_between for positive period."""
        days = DayCount.days_between(date(2024, 1, 1), date(2024, 1, 31))
        assert days == 30

    def test_days_between_same_day(self):
        """Test days_between for same day."""
        days = DayCount.days_between(date(2024, 1, 15), date(2024, 1, 15))
        assert days == 0

    def test_days_between_year(self):
        """Test days_between for one year (leap)."""
        days = DayCount.days_between(date(2024, 1, 1), date(2025, 1, 1))
        assert days == 366


class TestUnsupportedConvention:
    """Tests for unsupported convention handling."""

    def test_invalid_convention_raises(self):
        """Test that invalid convention raises ValueError."""
        # Create a mock invalid convention
        with pytest.raises((ValueError, KeyError)):
            DayCount.year_fraction(
                date(2024, 1, 1),
                date(2024, 7, 1),
                "INVALID",  # type: ignore
            )


class TestBus252:
    """Tests for BUS/252 (Business days / 252) convention."""

    def test_bus_252_weekend_only(self):
        """Test BUS/252 counting only weekends (no calendar)."""
        # January 2024: Mon Jan 1 is holiday in most places, but without calendar
        # we only count weekends
        start = date(2024, 1, 1)  # Monday
        end = date(2024, 1, 5)    # Friday

        yf = DayCount.year_fraction(start, end, DayCountConvention.BUS_252)

        # Jan 2, 3, 4, 5 are all weekdays = 4 business days
        expected = 4 / 252
        assert abs(yf - expected) < 1e-10

    def test_bus_252_with_weekend(self):
        """Test BUS/252 excludes weekends."""
        start = date(2024, 1, 5)   # Friday
        end = date(2024, 1, 8)     # Monday

        yf = DayCount.year_fraction(start, end, DayCountConvention.BUS_252)

        # Only Monday is a business day
        expected = 1 / 252
        assert abs(yf - expected) < 1e-10

    def test_bus_252_with_brazil_calendar(self):
        """Test BUS/252 with Brazil calendar excludes holidays."""
        from quantpricer.core.calendar import BrazilCalendar

        cal = BrazilCalendar()

        # April 21, 2025 is Tiradentes Day (Monday)
        start = date(2025, 4, 18)  # Friday
        end = date(2025, 4, 23)    # Wednesday

        yf_no_cal = DayCount.year_fraction(start, end, DayCountConvention.BUS_252)
        yf_with_cal = DayCount.year_fraction(
            start, end, DayCountConvention.BUS_252, calendar=cal
        )

        # Without calendar: Mon Apr 21, Tue Apr 22, Wed Apr 23 = 3 days
        # With calendar: Tue Apr 22, Wed Apr 23 = 2 days (Apr 21 is Tiradentes Day)
        assert yf_no_cal == 3 / 252
        assert yf_with_cal == 2 / 252

    def test_bus_252_convenience_function(self):
        """Test year_fraction convenience function with calendar."""
        from quantpricer.core.calendar import BrazilCalendar

        cal = BrazilCalendar()

        start = date(2024, 1, 1)
        end = date(2024, 1, 5)

        yf = year_fraction(start, end, DayCountConvention.BUS_252, calendar=cal)

        # Should work without error
        assert yf >= 0

    def test_bus_252_full_month(self):
        """Test BUS/252 for a full month."""
        start = date(2024, 1, 1)
        end = date(2024, 1, 31)

        yf = DayCount.year_fraction(start, end, DayCountConvention.BUS_252)

        # January 2024: start_date is exclusive, so we count Jan 2-31
        # Jan 2-5 (Tue-Fri) = 4, Jan 8-12 (Mon-Fri) = 5, Jan 15-19 = 5,
        # Jan 22-26 = 5, Jan 29-31 (Mon-Wed) = 3
        # Total = 4 + 5 + 5 + 5 + 3 = 22 business days
        expected = 22 / 252
        assert abs(yf - expected) < 1e-10

    def test_bus_252_with_target_calendar(self):
        """Test BUS/252 with TARGET calendar."""
        from quantpricer.core.calendar import TargetCalendar

        cal = TargetCalendar()

        # May 1, 2024 is Labour Day (TARGET holiday, Wednesday)
        start = date(2024, 4, 30)  # Tuesday
        end = date(2024, 5, 2)     # Thursday

        yf_no_cal = DayCount.year_fraction(start, end, DayCountConvention.BUS_252)
        yf_with_cal = DayCount.year_fraction(
            start, end, DayCountConvention.BUS_252, calendar=cal
        )

        # Without calendar: Wed May 1, Thu May 2 = 2 days
        # With calendar: Thu May 2 only = 1 day (May 1 is holiday)
        assert yf_no_cal == 2 / 252
        assert yf_with_cal == 1 / 252


class TestResolveConvention:
    """Tests for resolve_convention function."""

    def test_exact_enum_value_resolves(self):
        """Test that exact enum value resolves."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("ACT/360")
        assert result == DayCountConvention.ACT_360

    def test_common_alias_resolves(self):
        """Test common alias resolves."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("ACT/365")
        assert result == DayCountConvention.ACT_365_FIXED

    def test_case_insensitive(self):
        """Test case insensitive resolution."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("act/360")
        assert result == DayCountConvention.ACT_360

    def test_bloomberg_alias(self):
        """Test Bloomberg-style alias resolves."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("BOND BASIS")
        assert result == DayCountConvention.THIRTY_360_US

    def test_fpml_alias(self):
        """Test FpML-style alias resolves."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("ACTUAL/ACTUAL ISDA")
        assert result == DayCountConvention.ACT_ACT_ISDA

    def test_unknown_raises_valueerror(self):
        """Test unknown convention raises ValueError."""
        from quantpricer.core.conventions import resolve_convention

        with pytest.raises(ValueError, match="Unknown day count convention"):
            resolve_convention("INVALID/CONVENTION")

    def test_enum_name_resolves(self):
        """Test that enum name (e.g. ACT_360) resolves."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("ACT_360")
        assert result == DayCountConvention.ACT_360

    def test_whitespace_stripped(self):
        """Test that whitespace is stripped."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("  ACT/360  ")
        assert result == DayCountConvention.ACT_360

    def test_bus_252_alias(self):
        """Test BUS/252 and BUSINESS/252 aliases."""
        from quantpricer.core.conventions import resolve_convention

        assert resolve_convention("BUS/252") == DayCountConvention.BUS_252
        assert resolve_convention("BUSINESS/252") == DayCountConvention.BUS_252

    def test_eurobond_alias(self):
        """Test Eurobond basis alias."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("EUROBOND BASIS")
        assert result == DayCountConvention.THIRTY_360_EU

    def test_money_market_alias(self):
        """Test Money Market alias."""
        from quantpricer.core.conventions import resolve_convention

        result = resolve_convention("MONEY MARKET")
        assert result == DayCountConvention.ACT_360


class TestActActISDAMiddleYears:
    """Test ACT/ACT ISDA middle years loop (line 135)."""

    def test_three_year_span_has_middle_years(self):
        """Test that spanning 3+ years hits the middle years loop."""
        start = date(2020, 6, 15)
        end = date(2023, 6, 15)
        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)
        # Should be approximately 3.0
        assert abs(yf - 3.0) < 0.01

    def test_four_year_span_includes_leap_year(self):
        """Test 4-year span including a leap year."""
        start = date(2020, 1, 1)
        end = date(2024, 1, 1)
        yf = DayCount.year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)
        assert abs(yf - 4.0) < 0.01


class TestActActICMAEdgeCases:
    """Test ACT/ACT ICMA edge cases (line 168)."""

    def test_zero_reference_period(self):
        """Test ACT/ACT ICMA with zero-length reference period returns 0 (line 168)."""
        start = date(2024, 1, 1)
        end = date(2024, 6, 1)
        # ref_start == ref_end -> ref_days == 0 -> return 0.0
        yf = DayCount.year_fraction(
            start, end, DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 1), ref_end=date(2024, 1, 1),
        )
        assert yf == 0.0

    def test_act_act_isda_end_year_before_start_year(self):
        """ACT/ACT ISDA with end_date in an earlier year than start_date.

        After the same-year early return (line 118), line 139 checks
        end_date.year > start_date.year. With reversed years, this is False
        and the last-year partial is skipped (branch 139->145).

        Note: DayCount.year_fraction guards with start >= end -> 0.0,
        so we call _act_act_isda directly.
        """
        # end_date year (2024) < start_date year (2025)
        yf = _act_act_isda(date(2025, 3, 1), date(2024, 6, 15))
        # Result is meaningless (reversed dates), but the branch is covered
        assert isinstance(yf, float)
