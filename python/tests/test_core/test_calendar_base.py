"""Tests for quantpricer.core.calendar.base module."""

import json
import os
import tempfile
import pytest
from datetime import date, timedelta

from quantpricer.core.calendar.base import (
    Calendar,
    NullCalendar,
    WeekendOnlyCalendar,
)
from quantpricer.core.enums import BusinessDayConvention


class TestNullCalendar:
    """Tests for NullCalendar (no holidays)."""

    def test_no_holidays(self):
        """Test that NullCalendar has no computed holidays."""
        cal = NullCalendar()
        # Christmas is not a holiday in NullCalendar
        assert not cal.is_holiday(date(2024, 12, 25))
        assert not cal.is_holiday(date(2024, 1, 1))
        assert not cal.is_holiday(date(2024, 7, 4))

    def test_weekends(self):
        """Test weekend detection."""
        cal = NullCalendar()
        # Saturday
        assert cal.is_weekend(date(2024, 1, 6))
        # Sunday
        assert cal.is_weekend(date(2024, 1, 7))
        # Monday
        assert not cal.is_weekend(date(2024, 1, 8))

    def test_is_business_day(self):
        """Test business day detection."""
        cal = NullCalendar()
        # Monday
        assert cal.is_business_day(date(2024, 1, 8))
        # Saturday
        assert not cal.is_business_day(date(2024, 1, 6))

    def test_adjust_following(self):
        """Test following convention."""
        cal = NullCalendar()
        # Saturday -> Monday
        result = cal.adjust(date(2024, 1, 6), BusinessDayConvention.FOLLOWING)
        assert result == date(2024, 1, 8)

    def test_adjust_preceding(self):
        """Test preceding convention."""
        cal = NullCalendar()
        # Saturday -> Friday
        result = cal.adjust(date(2024, 1, 6), BusinessDayConvention.PRECEDING)
        assert result == date(2024, 1, 5)

    def test_adjust_modified_following(self):
        """Test modified following convention."""
        cal = NullCalendar()
        # Saturday Jan 6 -> Monday Jan 8
        result = cal.adjust(date(2024, 1, 6), BusinessDayConvention.MODIFIED_FOLLOWING)
        assert result == date(2024, 1, 8)

    def test_adjust_modified_following_month_end(self):
        """Test modified following at month end."""
        cal = NullCalendar()
        # Sunday March 31, 2024 - would go to April 1, so go back
        result = cal.adjust(date(2024, 3, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
        assert result == date(2024, 3, 29)  # Friday

    def test_adjust_modified_preceding(self):
        """Test modified preceding convention."""
        cal = NullCalendar()
        # If we have a date at month start weekend, should go forward
        # Saturday March 2, 2024 -> would be Friday Mar 1, stays in month
        result = cal.adjust(date(2024, 3, 2), BusinessDayConvention.MODIFIED_PRECEDING)
        assert result == date(2024, 3, 1)

    def test_adjust_unadjusted(self):
        """Test unadjusted convention returns same date."""
        cal = NullCalendar()
        result = cal.adjust(date(2024, 1, 6), BusinessDayConvention.UNADJUSTED)
        assert result == date(2024, 1, 6)

    def test_advance_business_days(self):
        """Test advancing by business days."""
        cal = NullCalendar()
        # Friday + 1 business day = Monday
        result = cal.advance(date(2024, 1, 5), days=1, business_days=True)
        assert result == date(2024, 1, 8)

    def test_advance_calendar_days(self):
        """Test advancing by calendar days."""
        cal = NullCalendar()
        # Friday + 1 calendar day = Saturday, then adjust to Monday
        result = cal.advance(date(2024, 1, 5), days=1, business_days=False)
        assert result == date(2024, 1, 8)

    def test_advance_negative_days(self):
        """Test advancing by negative days."""
        cal = NullCalendar()
        # Monday - 1 business day = Friday
        result = cal.advance(date(2024, 1, 8), days=-1, business_days=True)
        assert result == date(2024, 1, 5)

    def test_business_days_between(self):
        """Test counting business days."""
        cal = NullCalendar()
        # Mon Jan 8 to Fri Jan 12 = 4 business days
        count = cal.business_days_between(date(2024, 1, 8), date(2024, 1, 12))
        assert count == 4

    def test_business_days_between_same_date(self):
        """Test business days between same date."""
        cal = NullCalendar()
        count = cal.business_days_between(date(2024, 1, 8), date(2024, 1, 8))
        assert count == 0

    def test_end_of_month(self):
        """Test end of month calculation."""
        cal = NullCalendar()
        # January 2024 ends on Wednesday 31st
        result = cal.end_of_month(date(2024, 1, 15))
        assert result == date(2024, 1, 31)

    def test_end_of_month_weekend(self):
        """Test end of month when last day is weekend."""
        cal = NullCalendar()
        # March 2024 ends on Sunday 31st -> Friday 29th
        result = cal.end_of_month(date(2024, 3, 15))
        assert result == date(2024, 3, 29)

    def test_is_end_of_month(self):
        """Test end of month check."""
        cal = NullCalendar()
        assert cal.is_end_of_month(date(2024, 1, 31))
        assert not cal.is_end_of_month(date(2024, 1, 30))


class TestWeekendOnlyCalendar:
    """Tests for WeekendOnlyCalendar."""

    def test_same_as_null(self):
        """Test that WeekendOnlyCalendar behaves like NullCalendar."""
        cal = WeekendOnlyCalendar()
        assert not cal.is_holiday(date(2024, 12, 25))
        assert cal.is_weekend(date(2024, 1, 6))
        assert cal.is_business_day(date(2024, 1, 8))


class TestCalendarHolidayOverrides:
    """Tests for calendar holiday override functionality."""

    def test_add_holiday(self):
        """Test adding a holiday."""
        cal = NullCalendar()
        test_date = date(2024, 12, 24)

        assert not cal.is_holiday(test_date)
        cal.add_holiday(test_date, "Christmas Eve")
        assert cal.is_holiday(test_date)

    def test_add_holiday_with_description(self):
        """Test adding a holiday with description."""
        cal = NullCalendar()
        test_date = date(2024, 12, 24)

        cal.add_holiday(test_date, "Christmas Eve")
        assert cal.get_holiday_description(test_date) == "Christmas Eve"

    def test_remove_holiday(self):
        """Test removing a holiday."""
        cal = NullCalendar()
        test_date = date(2024, 12, 25)

        # Add then remove
        cal.add_holiday(test_date)
        cal.remove_holiday(test_date)
        assert not cal.is_holiday(test_date)

    def test_clear_overrides(self):
        """Test clearing all overrides."""
        cal = NullCalendar()
        cal.add_holiday(date(2024, 12, 24))
        cal.add_holiday(date(2024, 12, 25))

        cal.clear_overrides()
        assert not cal.is_holiday(date(2024, 12, 24))
        assert not cal.is_holiday(date(2024, 12, 25))

    def test_additional_holidays_property(self):
        """Test additional_holidays property returns copy."""
        cal = NullCalendar()
        d = date(2024, 12, 24)
        cal.add_holiday(d)

        holidays = cal.additional_holidays
        assert d in holidays
        # Modifying copy should not affect calendar
        holidays.add(date(2024, 12, 25))
        assert date(2024, 12, 25) not in cal.additional_holidays

    def test_removed_holidays_property(self):
        """Test removed_holidays property."""
        cal = NullCalendar()
        d = date(2024, 12, 25)
        cal.remove_holiday(d)

        removed = cal.removed_holidays
        assert d in removed


class TestCalendarFileOperations:
    """Tests for calendar file loading/saving."""

    def test_load_holidays_csv(self):
        """Test loading holidays from CSV."""
        cal = NullCalendar()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("date,action,description\n")
            f.write("2024-12-24,add,Christmas Eve\n")
            f.write("2024-12-25,add,Christmas Day\n")
            f.name

        try:
            count = cal.load_holidays_csv(f.name)
            assert count == 2
            assert cal.is_holiday(date(2024, 12, 24))
            assert cal.is_holiday(date(2024, 12, 25))
        finally:
            os.unlink(f.name)

    def test_load_holidays_csv_with_remove(self):
        """Test loading CSV with remove action."""
        cal = NullCalendar()
        cal.add_holiday(date(2024, 1, 2))

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("date,action,description\n")
            f.write("2024-01-02,remove,Working day\n")
            f.name

        try:
            cal.load_holidays_csv(f.name)
            assert not cal.is_holiday(date(2024, 1, 2))
        finally:
            os.unlink(f.name)

    def test_load_holidays_json(self):
        """Test loading holidays from JSON."""
        cal = NullCalendar()

        data = {
            "holidays": [
                {"date": "2024-12-24", "action": "add", "description": "Christmas Eve"},
                {"date": "2024-12-25", "action": "add"},
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            f.name

        try:
            count = cal.load_holidays_json(f.name)
            assert count == 2
            assert cal.is_holiday(date(2024, 12, 24))
        finally:
            os.unlink(f.name)

    def test_load_holidays_auto_detect(self):
        """Test auto-detect file format."""
        cal = NullCalendar()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("date,action\n")
            f.write("2024-12-24,add\n")
            f.name

        try:
            cal.load_holidays(f.name)
            assert cal.is_holiday(date(2024, 12, 24))
        finally:
            os.unlink(f.name)

    def test_load_holidays_unsupported_format(self):
        """Test error for unsupported format."""
        cal = NullCalendar()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("test")
            f.name

        try:
            with pytest.raises(ValueError, match="Unsupported file format"):
                cal.load_holidays(f.name)
        finally:
            os.unlink(f.name)

    def test_load_holidays_file_not_found(self):
        """Test error for missing file."""
        cal = NullCalendar()
        with pytest.raises(FileNotFoundError):
            cal.load_holidays_csv("/nonexistent/file.csv")

    def test_save_overrides_json(self):
        """Test saving overrides to JSON."""
        cal = NullCalendar()
        cal.add_holiday(date(2024, 12, 24), "Christmas Eve")
        cal.remove_holiday(date(2024, 1, 2))

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.name

        try:
            cal.save_overrides_json(f.name)

            with open(f.name) as fp:
                data = json.load(fp)

            assert "holidays" in data
            assert len(data["holidays"]) == 2
        finally:
            os.unlink(f.name)


class TestCalendarSchedule:
    """Tests for calendar schedule generation."""

    def test_schedule_monthly(self):
        """Test monthly schedule generation."""
        cal = NullCalendar()
        start = date(2024, 1, 15)
        end = date(2024, 6, 15)

        dates = list(cal.schedule(start, end, step_months=1))

        assert len(dates) == 6
        assert dates[0] == date(2024, 1, 15)
        # Check all are business days
        for d in dates:
            assert cal.is_business_day(d)

    def test_schedule_quarterly(self):
        """Test quarterly schedule generation."""
        cal = NullCalendar()
        start = date(2024, 1, 15)
        end = date(2024, 12, 15)

        dates = list(cal.schedule(start, end, step_months=3))

        assert len(dates) == 4  # Jan, Apr, Jul, Oct


class TestCalendarEdgeCases:
    """Tests for edge cases."""

    def test_end_of_month_december(self):
        """Test end of month for December."""
        cal = NullCalendar()
        result = cal.end_of_month(date(2024, 12, 15))
        assert result == date(2024, 12, 31)

    def test_adjust_business_day(self):
        """Test adjusting already business day."""
        cal = NullCalendar()
        result = cal.adjust(date(2024, 1, 8), BusinessDayConvention.FOLLOWING)
        assert result == date(2024, 1, 8)

    def test_business_days_between_reversed(self):
        """Test business days when start > end."""
        cal = NullCalendar()
        count = cal.business_days_between(date(2024, 1, 12), date(2024, 1, 8))
        assert count == 0

    def test_advance_zero_days(self):
        """Test advancing zero days."""
        cal = NullCalendar()
        result = cal.advance(date(2024, 1, 8), days=0)
        assert result == date(2024, 1, 8)

    def test_adjust_modified_preceding_crosses_month(self):
        """Test MODIFIED_PRECEDING when crossing into previous month.

        When the preceding adjustment crosses into the previous month,
        the convention should go forward instead.
        """
        cal = NullCalendar()
        # Sunday June 1, 2025 - preceding goes to May 30 (Fri), crossing month boundary
        # So should use following instead -> June 2 (Mon)
        result = cal.adjust(date(2025, 6, 1), BusinessDayConvention.MODIFIED_PRECEDING)
        assert result == date(2025, 6, 2)  # Monday June 2

    def test_adjust_end_of_month_convention(self):
        """Test END_OF_MONTH convention adjusts to last business day of month."""
        cal = NullCalendar()
        # Saturday Jan 6 adjusted with END_OF_MONTH goes to last business day of Jan
        result = cal.adjust(date(2024, 1, 6), BusinessDayConvention.END_OF_MONTH)
        assert result == date(2024, 1, 31)  # Wednesday

        # March 2024: Sunday Mar 31 adjusted to last business day -> Fri Mar 29
        result = cal.adjust(date(2024, 3, 31), BusinessDayConvention.END_OF_MONTH)
        assert result == date(2024, 3, 29)

    def test_adjust_unknown_convention_raises(self):
        """Test that unknown convention raises ValueError (line 110)."""
        cal = NullCalendar()
        with pytest.raises(ValueError, match="Unknown convention"):
            cal.adjust(date(2024, 1, 6), "INVALID")

    def test_load_holidays_csv(self):
        """Test loading holidays from CSV file (lines 265-280)."""
        import csv

        cal = NullCalendar()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['date', 'action', 'description'])
            writer.writeheader()
            writer.writerow({'date': '2024-12-24', 'action': 'add', 'description': 'Christmas Eve'})
            writer.writerow({'date': '2024-12-31', 'action': 'add', 'description': 'NYE'})
            f.flush()
            path = f.name

        try:
            count = cal.load_holidays_csv(path)
            assert count == 2
            assert cal.is_holiday(date(2024, 12, 24))
            assert cal.get_holiday_description(date(2024, 12, 24)) == "Christmas Eve"
        finally:
            os.unlink(path)

    def test_load_holidays_csv_remove_action(self):
        """Test CSV loading with remove action (line 276)."""
        import csv

        cal = NullCalendar()
        cal.add_holiday(date(2024, 7, 4), "Independence Day")

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['date', 'action'])
            writer.writeheader()
            writer.writerow({'date': '2024-07-04', 'action': 'remove'})
            f.flush()
            path = f.name

        try:
            count = cal.load_holidays_csv(path)
            assert count == 1
            assert not cal.is_holiday(date(2024, 7, 4))
        finally:
            os.unlink(path)

    def test_load_holidays_json(self):
        """Test loading holidays from JSON file (lines 300-323)."""
        cal = NullCalendar()
        data = {
            "holidays": [
                {"date": "2024-12-24", "action": "add", "description": "Christmas Eve"},
                {"date": "2024-12-31", "action": "add"},
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            count = cal.load_holidays_json(path)
            assert count == 2
            assert cal.is_holiday(date(2024, 12, 24))
        finally:
            os.unlink(path)

    def test_load_holidays_json_remove(self):
        """Test JSON loading with remove action (line 318-319)."""
        cal = NullCalendar()
        cal.add_holiday(date(2024, 7, 4))
        data = {"holidays": [{"date": "2024-07-04", "action": "remove"}]}

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            count = cal.load_holidays_json(path)
            assert count == 1
            assert not cal.is_holiday(date(2024, 7, 4))
        finally:
            os.unlink(path)

    def test_load_holidays_json_file_not_found(self):
        """Test JSON loading with non-existent file (line 302-303)."""
        cal = NullCalendar()
        with pytest.raises(FileNotFoundError):
            cal.load_holidays_json("/nonexistent/path.json")

    def test_load_holidays_auto_detect_csv(self):
        """Test load_holidays auto-detects CSV format (line 340)."""
        import csv

        cal = NullCalendar()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['date', 'action', 'description'])
            writer.writeheader()
            writer.writerow({'date': '2024-06-01', 'action': 'add', 'description': 'Test'})
            f.flush()
            path = f.name

        try:
            count = cal.load_holidays(path)
            assert count == 1
            assert cal.is_holiday(date(2024, 6, 1))
        finally:
            os.unlink(path)

    def test_load_holidays_auto_detect_json(self):
        """Test load_holidays auto-detects JSON format (line 341)."""
        cal = NullCalendar()
        data = {"holidays": [{"date": "2024-06-01", "action": "add"}]}
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            count = cal.load_holidays(path)
            assert count == 1
        finally:
            os.unlink(path)

    def test_load_holidays_unsupported_format(self):
        """Test load_holidays raises for unsupported format (line 343)."""
        cal = NullCalendar()
        with tempfile.NamedTemporaryFile(suffix='.xml', delete=False) as f:
            path = f.name

        try:
            with pytest.raises(ValueError, match="Unsupported file format"):
                cal.load_holidays(path)
        finally:
            os.unlink(path)

    def test_save_overrides_json(self):
        """Test saving holiday overrides to JSON (lines 345-364)."""
        cal = NullCalendar()
        cal.add_holiday(date(2024, 12, 24), "Christmas Eve")
        cal.add_holiday(date(2024, 12, 31))
        cal.remove_holiday(date(2024, 1, 1))

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            path = f.name

        try:
            cal.save_overrides_json(path)
            with open(path, 'r') as f:
                data = json.load(f)
            holidays = data['holidays']
            # Should have 2 adds and 1 remove
            adds = [h for h in holidays if h['action'] == 'add']
            removes = [h for h in holidays if h['action'] == 'remove']
            assert len(adds) == 2
            assert len(removes) == 1
            # Check description preservation
            eve = [h for h in adds if h['date'] == '2024-12-24'][0]
            assert eve['description'] == 'Christmas Eve'
        finally:
            os.unlink(path)


class TestHolidayFileUnknownAction:
    """Tests for CSV/JSON loading with unknown action (base.py 275->278, 318->321)."""

    def test_csv_unknown_action_skipped(self):
        """Test CSV with unknown action is counted but ignored (275->278)."""
        cal = NullCalendar()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("date,action,description\n")
            f.write("2024-12-24,add,Christmas Eve\n")
            f.write("2024-12-25,toggle,Toggle Day\n")  # Unknown action
            path = f.name

        try:
            count = cal.load_holidays_csv(path)
            assert count == 2  # Both lines counted
            assert cal.is_holiday(date(2024, 12, 24))  # add worked
            # toggle is neither add nor remove, so no effect
        finally:
            os.unlink(path)

    def test_json_unknown_action_skipped(self):
        """Test JSON with unknown action is counted but ignored (318->321)."""
        cal = NullCalendar()
        holidays_data = {
            "holidays": [
                {"date": "2024-12-24", "action": "add", "description": "Christmas Eve"},
                {"date": "2024-12-25", "action": "toggle"},  # Unknown action
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(holidays_data, f)
            path = f.name

        try:
            count = cal.load_holidays_json(path)
            assert count == 2  # Both entries counted
            assert cal.is_holiday(date(2024, 12, 24))  # add worked
        finally:
            os.unlink(path)
