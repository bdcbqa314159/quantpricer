"""
Base calendar classes and simple implementations.

Provides the abstract Calendar interface and basic calendar implementations.
Supports loading additional holidays from files (CSV/JSON) to override or
extend computed holidays.
"""

from abc import ABC, abstractmethod
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterator, Optional, Set, Any
import json

from quantpricer.core.enums import BusinessDayConvention


class Calendar(ABC):
    """
    Abstract base class for holiday calendars.

    Provides business day calculations and date adjustments.
    Supports loading additional holidays from files to override computed ones.

    Attributes:
        _additional_holidays: Set of dates added as holidays (from files or manually)
        _removed_holidays: Set of dates removed from holidays (overrides)
        _holiday_descriptions: Optional descriptions for holidays
    """

    def __init__(self):
        self._additional_holidays: Set[date] = set()
        self._removed_holidays: Set[date] = set()
        self._holiday_descriptions: Dict[date, str] = {}

    @abstractmethod
    def _is_computed_holiday(self, d: date) -> bool:
        """Check if a date is a computed holiday (excluding weekends)."""
        pass  # pragma: no cover

    def is_holiday(self, d: date) -> bool:
        """
        Check if a date is a holiday (excluding weekends).

        Considers both computed holidays and file-loaded overrides.
        """
        # Removed holidays take precedence
        if d in self._removed_holidays:
            return False

        # Additional holidays
        if d in self._additional_holidays:
            return True

        # Computed holidays
        return self._is_computed_holiday(d)

    def is_weekend(self, d: date) -> bool:
        """Check if a date falls on a weekend."""
        return d.weekday() >= 5  # Saturday = 5, Sunday = 6

    def is_business_day(self, d: date) -> bool:
        """Check if a date is a business day."""
        return not self.is_weekend(d) and not self.is_holiday(d)

    def adjust(
        self,
        d: date,
        convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> date:
        """
        Adjust a date according to a business day convention.

        Args:
            d: Date to adjust
            convention: Business day convention

        Returns:
            Adjusted date
        """
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            return self._following(d)

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            adjusted = self._following(d)
            # If crossed into next month, go backwards instead
            if adjusted.month != d.month:
                return self._preceding(d)
            return adjusted

        if convention == BusinessDayConvention.PRECEDING:
            return self._preceding(d)

        if convention == BusinessDayConvention.MODIFIED_PRECEDING:
            adjusted = self._preceding(d)
            # If crossed into previous month, go forwards instead
            if adjusted.month != d.month:
                return self._following(d)
            return adjusted

        if convention == BusinessDayConvention.END_OF_MONTH:
            return self.end_of_month(d)

        raise ValueError(f"Unknown convention: {convention}")

    def _following(self, d: date) -> date:
        """Find the next business day."""
        current = d
        while not self.is_business_day(current):
            current += timedelta(days=1)
        return current

    def _preceding(self, d: date) -> date:
        """Find the previous business day."""
        current = d
        while not self.is_business_day(current):
            current -= timedelta(days=1)
        return current

    def advance(
        self,
        d: date,
        days: int = 0,
        business_days: bool = True,
        convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING,
    ) -> date:
        """
        Advance a date by a number of days.

        Args:
            d: Starting date
            days: Number of days to advance (can be negative)
            business_days: If True, count only business days
            convention: Business day convention for final adjustment

        Returns:
            Advanced date
        """
        if not business_days:
            result = d + timedelta(days=days)
            return self.adjust(result, convention)

        # Count business days
        current = d
        remaining = abs(days)
        direction = 1 if days >= 0 else -1

        while remaining > 0:
            current += timedelta(days=direction)
            if self.is_business_day(current):
                remaining -= 1

        return current

    def business_days_between(self, start: date, end: date) -> int:
        """
        Count business days between two dates.

        Args:
            start: Start date (exclusive)
            end: End date (inclusive)

        Returns:
            Number of business days
        """
        if start >= end:
            return 0

        count = 0
        current = start + timedelta(days=1)
        while current <= end:
            if self.is_business_day(current):
                count += 1
            current += timedelta(days=1)
        return count

    def end_of_month(self, d: date) -> date:
        """
        Find the last business day of the month.

        Args:
            d: Any date in the month

        Returns:
            Last business day of that month
        """
        # Go to first day of next month
        if d.month == 12:
            first_next = date(d.year + 1, 1, 1)
        else:
            first_next = date(d.year, d.month + 1, 1)

        # Go back one day to get last calendar day of month
        last_day = first_next - timedelta(days=1)

        # Adjust backwards to business day
        return self._preceding(last_day)

    def is_end_of_month(self, d: date) -> bool:
        """Check if a date is the last business day of the month."""
        return d == self.end_of_month(d)

    # =========================================================================
    # Holiday Override Methods
    # =========================================================================

    def add_holiday(self, d: date, description: Optional[str] = None) -> None:
        """
        Add a holiday to the calendar.

        Args:
            d: Date to add as holiday
            description: Optional description
        """
        self._additional_holidays.add(d)
        if description:
            self._holiday_descriptions[d] = description

    def remove_holiday(self, d: date) -> None:
        """
        Remove a computed holiday from the calendar.

        This allows overriding a computed holiday to make it a business day.

        Args:
            d: Date to remove from holidays
        """
        self._removed_holidays.add(d)

    def clear_overrides(self) -> None:
        """Clear all holiday overrides (additional and removed)."""
        self._additional_holidays.clear()
        self._removed_holidays.clear()
        self._holiday_descriptions.clear()

    def load_holidays_csv(self, file_path: str) -> int:
        """
        Load holidays from a CSV file.

        Expected CSV format (with header):
            date,action,description
            2024-12-24,add,Christmas Eve
            2024-01-02,remove,Working day override

        Args:
            file_path: Path to CSV file

        Returns:
            Number of holidays loaded
        """
        import csv

        count = 0
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Holiday file not found: {file_path}")

        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f)

            for row in reader:
                d = date.fromisoformat(row['date'].strip())
                action = row.get('action', 'add').strip().lower()
                description = row.get('description', '').strip()

                if action == 'add':
                    self.add_holiday(d, description if description else None)
                elif action == 'remove':
                    self.remove_holiday(d)

                count += 1

        return count

    def load_holidays_json(self, file_path: str) -> int:
        """
        Load holidays from a JSON file.

        Expected JSON format:
            {
                "holidays": [
                    {"date": "2024-12-24", "action": "add", "description": "Christmas Eve"},
                    {"date": "2024-01-02", "action": "remove"}
                ]
            }

        Args:
            file_path: Path to JSON file

        Returns:
            Number of holidays loaded
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"Holiday file not found: {file_path}")

        with open(path, 'r') as f:
            data = json.load(f)

        count = 0
        holidays = data.get('holidays', [])

        for entry in holidays:
            d = date.fromisoformat(entry['date'])
            action = entry.get('action', 'add').lower()
            description = entry.get('description')

            if action == 'add':
                self.add_holiday(d, description)
            elif action == 'remove':
                self.remove_holiday(d)

            count += 1

        return count

    def load_holidays(self, file_path: str) -> int:
        """
        Load holidays from a file (auto-detect format by extension).

        Args:
            file_path: Path to holiday file (.csv or .json)

        Returns:
            Number of holidays loaded
        """
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == '.csv':
            return self.load_holidays_csv(file_path)
        elif suffix == '.json':
            return self.load_holidays_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .csv or .json")

    def save_overrides_json(self, file_path: str) -> None:
        """
        Save current holiday overrides to a JSON file.

        Args:
            file_path: Path to output file
        """
        holidays = []

        for d in sorted(self._additional_holidays):
            entry = {"date": d.isoformat(), "action": "add"}
            if d in self._holiday_descriptions:
                entry["description"] = self._holiday_descriptions[d]
            holidays.append(entry)

        for d in sorted(self._removed_holidays):
            holidays.append({"date": d.isoformat(), "action": "remove"})

        with open(file_path, 'w') as f:
            json.dump({"holidays": holidays}, f, indent=2)

    def get_holiday_description(self, d: date) -> Optional[str]:
        """Get description for a holiday, if available."""
        return self._holiday_descriptions.get(d)

    @property
    def additional_holidays(self) -> Set[date]:
        """Get set of additional holidays (loaded from files)."""
        return self._additional_holidays.copy()

    @property
    def removed_holidays(self) -> Set[date]:
        """Get set of removed holidays (overrides)."""
        return self._removed_holidays.copy()

    def schedule(
        self,
        start: date,
        end: date,
        step_months: int = 1,
        convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> Iterator[date]:
        """
        Generate a schedule of adjusted dates.

        Args:
            start: Schedule start date
            end: Schedule end date
            step_months: Months between dates
            convention: Business day convention

        Yields:
            Adjusted schedule dates
        """
        current = start
        while current <= end:
            yield self.adjust(current, convention)

            # Advance by months
            month = current.month + step_months
            year = current.year + (month - 1) // 12
            month = (month - 1) % 12 + 1
            day = min(current.day, 28)  # Safe day for all months

            current = date(year, month, day)


class NullCalendar(Calendar):
    """
    Calendar with no holidays (weekends still apply).

    Useful for testing or theoretical calculations.
    """

    def __init__(self):
        super().__init__()

    def _is_computed_holiday(self, d: date) -> bool:
        """No computed holidays."""
        return False


class WeekendOnlyCalendar(Calendar):
    """
    Calendar with only weekends as non-business days.
    """

    def __init__(self):
        super().__init__()

    def _is_computed_holiday(self, d: date) -> bool:
        """No computed holidays (only weekends)."""
        return False


class JointCalendar(Calendar):
    """
    Calendar combining multiple calendars.

    A date is a holiday if it's a holiday in ANY of the constituent calendars.
    This is useful for cross-border trades where settlement requires business
    days in multiple jurisdictions.

    Examples:
        >>> # EUR/USD trades need both TARGET and US holidays
        >>> from quantpricer.core.calendar import TargetCalendar, USCalendar
        >>> joint = JointCalendar(TargetCalendar(), USCalendar())
        >>> joint.is_business_day(date(2024, 7, 4))  # US Independence Day
        False
        >>> joint.is_business_day(date(2024, 5, 1))  # Labour Day (TARGET only)
        False

        >>> # Three-way for USD/EUR/GBP
        >>> joint = JointCalendar(TargetCalendar(), USCalendar(), UKCalendar())

    Attributes:
        calendars: Tuple of constituent calendars
        name: Combined name for display
    """

    def __init__(self, *calendars: Calendar, name: str | None = None):
        """
        Create a joint calendar from multiple calendars.

        Args:
            *calendars: Two or more Calendar instances
            name: Optional custom name (default: "Calendar1 + Calendar2 + ...")

        Raises:
            ValueError: If fewer than 2 calendars provided
        """
        super().__init__()

        if len(calendars) < 2:
            raise ValueError("JointCalendar requires at least 2 calendars")

        self.calendars: tuple[Calendar, ...] = calendars
        self._name = name

    @property
    def name(self) -> str:
        """Combined calendar name."""
        if self._name:
            return self._name
        return " + ".join(
            getattr(cal, 'name', cal.__class__.__name__)
            for cal in self.calendars
        )

    def _is_computed_holiday(self, d: date) -> bool:
        """
        Check if date is a holiday in ANY constituent calendar.
        """
        return any(cal.is_holiday(d) for cal in self.calendars)

    def is_weekend(self, d: date) -> bool:
        """
        Check if date is a weekend in ANY constituent calendar.

        This handles calendars with different weekend conventions
        (e.g., Middle Eastern calendars with Fri-Sat weekends).
        """
        return any(cal.is_weekend(d) for cal in self.calendars)

    def is_business_day(self, d: date) -> bool:
        """
        Check if date is a business day in ALL constituent calendars.

        A date must be a business day in every calendar to be considered
        a business day in the joint calendar.
        """
        return all(cal.is_business_day(d) for cal in self.calendars)

    def get_holiday_description(self, d: date) -> str | None:
        """
        Get combined holiday descriptions from all calendars.

        Returns descriptions from all calendars where this date is a holiday.
        """
        descriptions = []
        for cal in self.calendars:
            desc = cal.get_holiday_description(d)
            if desc:
                cal_name = getattr(cal, 'name', cal.__class__.__name__)
                descriptions.append(f"{cal_name}: {desc}")
        return "; ".join(descriptions) if descriptions else None

    def __repr__(self) -> str:
        cal_names = [getattr(cal, 'name', cal.__class__.__name__)
                     for cal in self.calendars]
        return f"JointCalendar({', '.join(cal_names)})"


def joint_calendar(*calendars: Calendar, name: str | None = None) -> JointCalendar:
    """
    Factory function to create a joint calendar.

    Args:
        *calendars: Two or more Calendar instances
        name: Optional custom name

    Returns:
        JointCalendar combining all input calendars

    Example:
        >>> cal = joint_calendar(TargetCalendar(), USCalendar())
    """
    return JointCalendar(*calendars, name=name)
