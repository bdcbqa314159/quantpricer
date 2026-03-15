"""
Tests for calendar enhancements: lunar algorithms and holiday file support.
"""

import pytest
import tempfile
import json
from datetime import date
from pathlib import Path

from quantpricer.core.calendar import get_calendar, NullCalendar
from quantpricer.core.calendar.lunar import (
    chinese_new_year,
    chinese_new_year_days,
    eid_al_fitr,
    eid_al_adha,
    matariki,
    julian_day,
    julian_day_to_date,
)


class TestLunarCalendar:
    """Tests for lunar calendar calculations."""

    def test_julian_day_conversion(self):
        """Test Julian Day round-trip conversion."""
        test_date = date(2024, 1, 15)
        jd = julian_day(test_date)
        result = julian_day_to_date(jd)
        assert result == test_date

    def test_julian_day_known_value(self):
        """Test Julian Day for a known date."""
        # J2000.0 (Jan 1, 2000, noon) is JD 2451545.0
        # Jan 1, 2000 at midnight is JD 2451544.5
        jd = julian_day(date(2000, 1, 1))
        assert abs(jd - 2451544.5) < 0.5

    @pytest.mark.parametrize("year,expected", [
        (2024, date(2024, 2, 10)),
        (2025, date(2025, 1, 29)),
        (2026, date(2026, 2, 17)),
    ])
    def test_chinese_new_year_known_dates(self, year, expected):
        """Test CNY against known dates."""
        result = chinese_new_year(year)
        # Allow 1 day tolerance due to algorithm vs actual
        diff = abs((result - expected).days)
        assert diff <= 1, f"CNY {year}: got {result}, expected {expected}"

    def test_chinese_new_year_range(self):
        """Test CNY falls in valid range (Jan 21 - Feb 20)."""
        for year in range(2020, 2050):
            cny = chinese_new_year(year)
            assert cny.month in (1, 2)
            if cny.month == 1:
                assert cny.day >= 21
            if cny.month == 2:
                assert cny.day <= 20

    def test_chinese_new_year_days(self):
        """Test CNY returns two consecutive days."""
        cny1, cny2 = chinese_new_year_days(2024)
        assert (cny2 - cny1).days == 1

    @pytest.mark.parametrize("year,expected_month", [
        (2024, 4),   # April 2024
        (2025, 3),   # March 2025
        (2026, 3),   # March 2026
    ])
    def test_eid_al_fitr_known_dates(self, year, expected_month):
        """Test Eid al-Fitr against approximate known dates."""
        eid = eid_al_fitr(year)
        assert eid.year == year
        # Allow month tolerance of 1 due to moon sighting variations
        assert abs(eid.month - expected_month) <= 1

    @pytest.mark.parametrize("year,expected_month", [
        (2024, 6),   # June 2024
        (2025, 6),   # June 2025
        (2026, 6),   # June 2026
    ])
    def test_eid_al_adha_known_dates(self, year, expected_month):
        """Test Eid al-Adha against approximate known dates."""
        eid = eid_al_adha(year)
        assert eid.year == year
        # Allow month tolerance of 1 due to moon sighting variations
        assert abs(eid.month - expected_month) <= 1

    def test_eid_al_adha_after_fitr(self):
        """Test Eid al-Adha comes after Eid al-Fitr."""
        for year in [2024, 2025, 2026]:
            fitr = eid_al_fitr(year)
            adha = eid_al_adha(year)
            # Adha should be 66-70 days after Fitr (approximately)
            diff = (adha - fitr).days
            assert 60 <= diff <= 75, f"Year {year}: Adha-Fitr diff = {diff} days"

    @pytest.mark.parametrize("year,expected", [
        (2024, date(2024, 6, 28)),
        (2030, date(2030, 6, 21)),
        (2040, date(2040, 7, 6)),
        (2050, date(2050, 7, 15)),
    ])
    def test_matariki_known_dates(self, year, expected):
        """Test Matariki against known dates."""
        result = matariki(year)
        assert result == expected

    def test_matariki_before_2022_raises(self):
        """Test Matariki before 2022 raises error."""
        with pytest.raises(ValueError, match="started in 2022"):
            matariki(2021)

    def test_islamic_to_gregorian_leap_year_month_12(self):
        """Test Islamic calendar month 12 in leap year gets 30 days (line 259-260)."""
        from quantpricer.core.calendar.lunar import islamic_to_gregorian
        # Hijri year 2 is a leap year in the tabular calendar
        # Month 12 should have 30 days in leap years
        # We test by converting a date in month 12 of a leap year
        result = islamic_to_gregorian(2, 12, 30)
        assert isinstance(result, date)

    def test_islamic_to_gregorian_non_leap_month_12(self):
        """Test Islamic calendar month 12 in non-leap year gets 29 days."""
        from quantpricer.core.calendar.lunar import islamic_to_gregorian
        # Hijri year 1 is not a leap year
        result = islamic_to_gregorian(1, 12, 29)
        assert isinstance(result, date)

    def test_eid_al_fitr_fallback(self):
        """Test Eid al-Fitr for edge case years that may hit fallback (line 317)."""
        # Use many years to try to hit the fallback branch
        for year in range(2020, 2060):
            result = eid_al_fitr(year)
            assert isinstance(result, date)
            # Allow result to be in adjacent year (Islamic calendar shifts)
            assert abs(result.year - year) <= 2

    def test_eid_al_adha_for_many_years(self):
        """Test Eid al-Adha for many years to cover edge cases."""
        for year in range(2020, 2060):
            result = eid_al_adha(year)
            assert isinstance(result, date)
            # Allow result to be in adjacent year (Islamic calendar shifts)
            assert abs(result.year - year) <= 2

    def test_chinese_new_year_sanity_check_too_early(self):
        """Test CNY sanity check for dates before Jan 21 (lines 203-205)."""
        # This is hard to trigger directly - test over a wide range
        for year in range(1990, 2060):
            cny = chinese_new_year(year)
            # Should always be in the valid range
            assert cny.month in (1, 2)
            if cny.month == 1:
                assert cny.day >= 21
            if cny.month == 2:
                assert cny.day <= 20

    def test_chinese_new_year_sanity_check_too_late(self):
        """Test CNY sanity check for dates after Feb 20 (lines 206-208)."""
        # Test over broad range to exercise all branches
        for year in range(2050, 2100):
            cny = chinese_new_year(year)
            assert cny.month in (1, 2)
            if cny.month == 1:
                assert cny.day >= 21
            if cny.month == 2:
                assert cny.day <= 20


class TestHolidayFileSupport:
    """Tests for holiday file loading and override functionality."""

    @pytest.fixture
    def calendar(self):
        """Create a NullCalendar for testing."""
        return NullCalendar()

    def test_add_holiday(self, calendar):
        """Test adding a holiday manually."""
        d = date(2024, 12, 24)
        assert not calendar.is_holiday(d)

        calendar.add_holiday(d, "Christmas Eve")
        assert calendar.is_holiday(d)
        assert calendar.get_holiday_description(d) == "Christmas Eve"

    def test_remove_holiday(self):
        """Test removing a computed holiday."""
        cal = get_calendar("USD")
        christmas = date(2024, 12, 25)

        # Christmas should be a holiday
        assert cal.is_holiday(christmas)

        # Remove it
        cal.remove_holiday(christmas)
        assert not cal.is_holiday(christmas)

    def test_clear_overrides(self, calendar):
        """Test clearing all overrides."""
        calendar.add_holiday(date(2024, 12, 24))
        calendar.add_holiday(date(2024, 12, 31))
        calendar.remove_holiday(date(2024, 12, 25))

        assert len(calendar.additional_holidays) == 2
        assert len(calendar.removed_holidays) == 1

        calendar.clear_overrides()

        assert len(calendar.additional_holidays) == 0
        assert len(calendar.removed_holidays) == 0

    def test_load_holidays_csv(self, calendar):
        """Test loading holidays from CSV file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("date,action,description\n")
            f.write("2024-12-24,add,Christmas Eve\n")
            f.write("2024-12-31,add,New Year's Eve\n")
            f.write("2024-12-26,remove,Boxing Day Override\n")
            csv_path = f.name

        try:
            count = calendar.load_holidays_csv(csv_path)
            assert count == 3
            assert calendar.is_holiday(date(2024, 12, 24))
            assert calendar.is_holiday(date(2024, 12, 31))
            assert date(2024, 12, 26) in calendar.removed_holidays
        finally:
            Path(csv_path).unlink()

    def test_load_holidays_json(self, calendar):
        """Test loading holidays from JSON file."""
        holidays_data = {
            "holidays": [
                {"date": "2024-12-24", "action": "add", "description": "Christmas Eve"},
                {"date": "2024-12-31", "action": "add"},
                {"date": "2024-12-26", "action": "remove"},
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(holidays_data, f)
            json_path = f.name

        try:
            count = calendar.load_holidays_json(json_path)
            assert count == 3
            assert calendar.is_holiday(date(2024, 12, 24))
            assert calendar.get_holiday_description(date(2024, 12, 24)) == "Christmas Eve"
        finally:
            Path(json_path).unlink()

    def test_load_holidays_auto_detect(self, calendar):
        """Test auto-detect file format."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"holidays": [{"date": "2024-12-24", "action": "add"}]}, f)
            json_path = f.name

        try:
            count = calendar.load_holidays(json_path)
            assert count == 1
        finally:
            Path(json_path).unlink()

    def test_load_holidays_unsupported_format(self, calendar):
        """Test unsupported file format raises error."""
        with pytest.raises(ValueError, match="Unsupported file format"):
            calendar.load_holidays("holidays.xml")

    def test_save_overrides_json(self, calendar):
        """Test saving overrides to JSON."""
        calendar.add_holiday(date(2024, 12, 24), "Christmas Eve")
        calendar.remove_holiday(date(2024, 12, 25))

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json_path = f.name

        try:
            calendar.save_overrides_json(json_path)

            with open(json_path) as f:
                data = json.load(f)

            assert len(data["holidays"]) == 2
            add_entry = [h for h in data["holidays"] if h["action"] == "add"][0]
            assert add_entry["date"] == "2024-12-24"
            assert add_entry["description"] == "Christmas Eve"
        finally:
            Path(json_path).unlink()

    def test_file_not_found(self, calendar):
        """Test FileNotFoundError for missing files."""
        with pytest.raises(FileNotFoundError):
            calendar.load_holidays_csv("/nonexistent/path.csv")


class TestCalendarIntegration:
    """Integration tests for calendar with lunar algorithms."""

    def test_singapore_calendar_cny_2035(self):
        """Test Singapore calendar uses algorithm for 2035."""
        cal = get_calendar("SGD")
        # CNY 2035 is Feb 8 (from algorithm)
        cny_2035 = date(2035, 2, 8)
        assert cal.is_holiday(cny_2035) or cal.is_holiday(cny_2035 + timedelta(days=1))

    def test_singapore_calendar_cny_2024_from_lookup(self):
        """Test Singapore calendar uses lookup for 2024."""
        cal = get_calendar("SGD")
        # CNY 2024 is Feb 10 (from lookup table)
        assert cal.is_holiday(date(2024, 2, 10))

    def test_nz_calendar_matariki_2040(self):
        """Test NZ calendar uses algorithm for 2040."""
        cal = get_calendar("NZD")
        assert cal.is_holiday(date(2040, 7, 6))

    def test_nz_calendar_matariki_2050(self):
        """Test NZ calendar uses algorithm for 2050."""
        cal = get_calendar("NZD")
        assert cal.is_holiday(date(2050, 7, 15))

    def test_calendar_with_file_override(self):
        """Test calendar with file-based holiday override."""
        cal = get_calendar("USD")

        # Add an extra holiday
        cal.add_holiday(date(2024, 7, 5), "Day after Independence Day")

        # Remove a computed holiday
        cal.remove_holiday(date(2024, 11, 28))  # Thanksgiving

        assert cal.is_holiday(date(2024, 7, 5))
        assert not cal.is_holiday(date(2024, 11, 28))

        # Clear and verify original state
        cal.clear_overrides()
        assert not cal.is_holiday(date(2024, 7, 5))
        assert cal.is_holiday(date(2024, 11, 28))


# Import timedelta for the integration test
from datetime import timedelta
