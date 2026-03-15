"""Tests for calendar utility functions."""

import pytest
from datetime import date

from quantpricer.core.calendar.utils import spot_date, maturity_date, _add_months
from quantpricer.core.calendar import TargetCalendar, UKCalendar
from quantpricer.core.enums import BusinessDayConvention


class TestSpotDate:
    """Tests for spot_date function."""

    @pytest.fixture
    def target_cal(self):
        return TargetCalendar()

    def test_spot_date_standard(self, target_cal):
        """Test standard T+2 spot date."""
        # Tuesday -> Thursday
        trade = date(2024, 6, 11)  # Tuesday
        spot = spot_date(trade, target_cal)
        assert spot == date(2024, 6, 13)  # Thursday

    def test_spot_date_over_weekend(self, target_cal):
        """Test spot date crossing weekend."""
        # Thursday -> Monday (skip Sat/Sun)
        trade = date(2024, 6, 13)  # Thursday
        spot = spot_date(trade, target_cal)
        assert spot == date(2024, 6, 17)  # Monday

    def test_spot_date_custom_lag(self, target_cal):
        """Test spot date with custom lag."""
        trade = date(2024, 6, 11)  # Tuesday
        spot = spot_date(trade, target_cal, spot_lag=1)
        assert spot == date(2024, 6, 12)  # Wednesday

    def test_spot_date_with_holiday(self, target_cal):
        """Test spot date skips holidays."""
        # If a holiday falls in the spot period, it should be skipped
        # May 1, 2024 is Labour Day in TARGET
        trade = date(2024, 4, 29)  # Monday
        spot = spot_date(trade, target_cal)
        # Should skip May 1
        assert spot >= date(2024, 5, 2)


class TestMaturityDate:
    """Tests for maturity_date function."""

    @pytest.fixture
    def target_cal(self):
        return TargetCalendar()

    def test_overnight(self, target_cal):
        """Test overnight tenor."""
        spot = date(2024, 6, 13)  # Thursday
        mat = maturity_date(spot, "ON", target_cal)
        assert mat == date(2024, 6, 14)  # Friday

    def test_tom_next(self, target_cal):
        """Test tom/next tenor."""
        spot = date(2024, 6, 13)  # Thursday
        mat = maturity_date(spot, "TN", target_cal)
        assert mat == date(2024, 6, 17)  # Monday (skips weekend)

    def test_spot_next(self, target_cal):
        """Test spot/next tenor."""
        spot = date(2024, 6, 13)  # Thursday
        mat = maturity_date(spot, "SN", target_cal)
        assert mat == date(2024, 6, 17)  # Monday

    def test_days(self, target_cal):
        """Test day tenors."""
        spot = date(2024, 6, 13)
        mat = maturity_date(spot, "7D", target_cal)
        assert mat == date(2024, 6, 20)  # 7 calendar days

        mat30 = maturity_date(spot, "30D", target_cal)
        assert mat30 == date(2024, 7, 15)  # Adjusted to business day

    def test_weeks(self, target_cal):
        """Test week tenors."""
        spot = date(2024, 6, 13)  # Thursday
        mat = maturity_date(spot, "1W", target_cal)
        assert mat == date(2024, 6, 20)  # Following Thursday

        mat2w = maturity_date(spot, "2W", target_cal)
        assert mat2w == date(2024, 6, 27)

    def test_months(self, target_cal):
        """Test month tenors."""
        spot = date(2024, 6, 13)
        mat = maturity_date(spot, "1M", target_cal)
        assert mat == date(2024, 7, 15)  # July 13 is Saturday, adjusted

        mat3m = maturity_date(spot, "3M", target_cal)
        assert mat3m == date(2024, 9, 13)

    def test_years(self, target_cal):
        """Test year tenors."""
        spot = date(2024, 6, 13)
        mat = maturity_date(spot, "1Y", target_cal)
        assert mat == date(2025, 6, 13)

        mat5y = maturity_date(spot, "5Y", target_cal)
        assert mat5y == date(2029, 6, 13)

    def test_end_of_month_rule(self, target_cal):
        """Test end of month preservation."""
        # Start at end of month
        spot = date(2024, 1, 31)  # End of January
        mat = maturity_date(spot, "1M", target_cal, end_of_month=True)
        # Should go to end of February (29th in 2024 - leap year)
        assert mat.day in (28, 29)

    def test_modified_following(self, target_cal):
        """Test modified following convention."""
        # Date that would fall on a weekend gets adjusted
        spot = date(2024, 6, 13)  # Thursday
        mat = maturity_date(
            spot, "1M", target_cal,
            convention=BusinessDayConvention.MODIFIED_FOLLOWING
        )
        # July 13 is Saturday, should roll to Monday July 15
        assert mat == date(2024, 7, 15)

    def test_case_insensitive(self, target_cal):
        """Test tenor parsing is case insensitive."""
        spot = date(2024, 6, 13)
        mat_upper = maturity_date(spot, "3M", target_cal)
        mat_lower = maturity_date(spot, "3m", target_cal)
        assert mat_upper == mat_lower

    def test_invalid_tenor_raises(self, target_cal):
        """Test invalid tenor raises ValueError."""
        spot = date(2024, 6, 13)
        with pytest.raises(ValueError):
            maturity_date(spot, "XYZ", target_cal)  # Doesn't match any tenor pattern


class TestAddMonths:
    """Tests for _add_months helper function."""

    def test_add_months_simple(self):
        """Test simple month addition."""
        result = _add_months(date(2024, 3, 15), 3)
        assert result == date(2024, 6, 15)

    def test_add_months_year_rollover(self):
        """Test adding months across year boundary."""
        result = _add_months(date(2024, 11, 15), 3)
        assert result == date(2025, 2, 15)

    def test_add_months_end_of_month_clamp(self):
        """Test clamping to end of shorter month."""
        # Jan 31 + 1 month -> Feb doesn't have 31 days
        result = _add_months(date(2024, 1, 31), 1)
        assert result == date(2024, 2, 29)  # Leap year

        result = _add_months(date(2023, 1, 31), 1)
        assert result == date(2023, 2, 28)  # Non-leap year

    def test_add_months_preserve_eom(self):
        """Test preserving end of month."""
        # From end of January, preserve EOM
        result = _add_months(date(2024, 1, 31), 1, preserve_eom=True)
        assert result == date(2024, 2, 29)  # End of Feb in leap year

        # With preserve_eom=True, always goes to end of month
        result = _add_months(date(2024, 1, 15), 1, preserve_eom=True)
        assert result == date(2024, 2, 29)  # Goes to EOM when flag is True

        # Without preserve_eom, day is preserved (clamped if needed)
        result = _add_months(date(2024, 1, 15), 1, preserve_eom=False)
        assert result == date(2024, 2, 15)

    def test_add_months_multiple_years(self):
        """Test adding many months (multiple years)."""
        result = _add_months(date(2024, 1, 15), 24)
        assert result == date(2026, 1, 15)

        result = _add_months(date(2024, 1, 15), 36)
        assert result == date(2027, 1, 15)

    def test_add_months_december_to_january(self):
        """Test December to January transition."""
        result = _add_months(date(2024, 12, 15), 1)
        assert result == date(2025, 1, 15)

    def test_add_months_february_leap_year(self):
        """Test adding months from Feb 29."""
        # From leap year Feb 29
        result = _add_months(date(2024, 2, 29), 12)
        assert result == date(2025, 2, 28)  # Non-leap year

        result = _add_months(date(2024, 2, 29), 12, preserve_eom=True)
        assert result == date(2025, 2, 28)  # Still end of month
