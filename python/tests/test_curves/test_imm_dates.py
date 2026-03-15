"""Tests for IMM date utilities."""

from datetime import date, timedelta

import pytest

from quantpricer.curves.imm_dates import (
    IMM_MONTHS,
    is_imm_date,
    third_wednesday,
    next_imm_date,
    prev_imm_date,
    imm_dates,
    imm_date_iterator,
    imm_code,
    imm_date_from_code,
    imm_month_offset,
    years_to_imm_dates,
    strip_schedule,
)


class TestIMMMonths:
    """Tests for IMM months constant."""

    def test_imm_months(self):
        """Test IMM months are correct."""
        assert IMM_MONTHS == (3, 6, 9, 12)

    def test_imm_months_quarterly(self):
        """Test IMM months are quarterly."""
        assert len(IMM_MONTHS) == 4
        for i in range(len(IMM_MONTHS) - 1):
            assert IMM_MONTHS[i + 1] - IMM_MONTHS[i] == 3


class TestIsIMMDate:
    """Tests for is_imm_date function."""

    def test_valid_imm_date_march(self):
        """Test valid March IMM date."""
        # March 20, 2024 is 3rd Wednesday
        assert is_imm_date(date(2024, 3, 20)) is True

    def test_valid_imm_date_june(self):
        """Test valid June IMM date."""
        # June 19, 2024 is 3rd Wednesday
        assert is_imm_date(date(2024, 6, 19)) is True

    def test_valid_imm_date_september(self):
        """Test valid September IMM date."""
        # September 18, 2024 is 3rd Wednesday
        assert is_imm_date(date(2024, 9, 18)) is True

    def test_valid_imm_date_december(self):
        """Test valid December IMM date."""
        # December 18, 2024 is 3rd Wednesday
        assert is_imm_date(date(2024, 12, 18)) is True

    def test_non_imm_month(self):
        """Test non-IMM month returns False."""
        assert is_imm_date(date(2024, 1, 17)) is False  # January
        assert is_imm_date(date(2024, 2, 21)) is False  # February

    def test_wrong_day_of_week(self):
        """Test wrong day of week returns False."""
        assert is_imm_date(date(2024, 3, 21)) is False  # Thursday

    def test_wrong_week(self):
        """Test wrong week returns False."""
        assert is_imm_date(date(2024, 3, 13)) is False  # 2nd Wednesday
        assert is_imm_date(date(2024, 3, 27)) is False  # 4th Wednesday


class TestThirdWednesday:
    """Tests for third_wednesday function."""

    def test_march_2024(self):
        """Test 3rd Wednesday of March 2024."""
        result = third_wednesday(2024, 3)
        assert result == date(2024, 3, 20)
        assert result.weekday() == 2  # Wednesday

    def test_june_2024(self):
        """Test 3rd Wednesday of June 2024."""
        result = third_wednesday(2024, 6)
        assert result == date(2024, 6, 19)
        assert result.weekday() == 2

    def test_september_2024(self):
        """Test 3rd Wednesday of September 2024."""
        result = third_wednesday(2024, 9)
        assert result == date(2024, 9, 18)

    def test_december_2024(self):
        """Test 3rd Wednesday of December 2024."""
        result = third_wednesday(2024, 12)
        assert result == date(2024, 12, 18)

    def test_non_imm_month(self):
        """Test non-IMM month still works."""
        result = third_wednesday(2024, 1)
        assert result.weekday() == 2
        assert 15 <= result.day <= 21

    def test_various_years(self):
        """Test various years."""
        for year in [2023, 2024, 2025, 2026]:
            for month in IMM_MONTHS:
                result = third_wednesday(year, month)
                assert result.weekday() == 2
                assert 15 <= result.day <= 21


class TestNextIMMDate:
    """Tests for next_imm_date function."""

    def test_from_january(self):
        """Test next IMM from January."""
        result = next_imm_date(date(2024, 1, 15))
        assert result == date(2024, 3, 20)

    def test_from_april(self):
        """Test next IMM from April."""
        result = next_imm_date(date(2024, 4, 1))
        assert result == date(2024, 6, 19)

    def test_from_december(self):
        """Test next IMM from late December."""
        result = next_imm_date(date(2024, 12, 20))
        assert result == date(2025, 3, 19)  # March 2025

    def test_include_from_on_imm_date(self):
        """Test include_from when on IMM date."""
        imm = date(2024, 3, 20)
        result = next_imm_date(imm, include_from=True)
        assert result == imm

    def test_not_include_from_on_imm_date(self):
        """Test not include_from when on IMM date."""
        imm = date(2024, 3, 20)
        result = next_imm_date(imm, include_from=False)
        assert result == date(2024, 6, 19)


class TestPrevIMMDate:
    """Tests for prev_imm_date function."""

    def test_from_january(self):
        """Test previous IMM from January."""
        result = prev_imm_date(date(2024, 1, 15))
        assert result == date(2023, 12, 20)

    def test_from_april(self):
        """Test previous IMM from April."""
        result = prev_imm_date(date(2024, 4, 1))
        assert result == date(2024, 3, 20)

    def test_include_from_on_imm_date(self):
        """Test include_from when on IMM date."""
        imm = date(2024, 3, 20)
        result = prev_imm_date(imm, include_from=True)
        assert result == imm

    def test_not_include_from_on_imm_date(self):
        """Test not include_from when on IMM date."""
        imm = date(2024, 3, 20)
        result = prev_imm_date(imm, include_from=False)
        assert result == date(2023, 12, 20)


class TestIMMDates:
    """Tests for imm_dates function."""

    def test_full_year(self):
        """Test getting IMM dates for full year."""
        result = imm_dates(date(2024, 1, 1), date(2024, 12, 31))
        assert len(result) == 4
        assert result[0] == date(2024, 3, 20)
        assert result[1] == date(2024, 6, 19)
        assert result[2] == date(2024, 9, 18)
        assert result[3] == date(2024, 12, 18)

    def test_partial_year(self):
        """Test getting IMM dates for partial year."""
        result = imm_dates(date(2024, 4, 1), date(2024, 10, 1))
        assert len(result) == 2
        assert result[0] == date(2024, 6, 19)
        assert result[1] == date(2024, 9, 18)

    def test_spanning_years(self):
        """Test IMM dates spanning multiple years."""
        result = imm_dates(date(2024, 6, 1), date(2025, 6, 30))
        assert len(result) == 5  # 3 in 2024 + 2 in 2025

    def test_include_start(self):
        """Test include_start parameter."""
        imm = date(2024, 3, 20)
        result = imm_dates(imm, date(2024, 6, 30), include_start=True)
        assert imm in result

    def test_include_end(self):
        """Test include_end parameter."""
        imm = date(2024, 6, 19)
        result = imm_dates(date(2024, 3, 1), imm, include_end=True)
        assert imm in result


class TestIMMDateIterator:
    """Tests for imm_date_iterator function."""

    def test_iterator_count(self):
        """Test iterator returns correct count."""
        result = list(imm_date_iterator(date(2024, 1, 1), 4))
        assert len(result) == 4

    def test_iterator_order(self):
        """Test iterator returns chronological order."""
        result = list(imm_date_iterator(date(2024, 1, 1), 8))
        for i in range(len(result) - 1):
            assert result[i] < result[i + 1]

    def test_iterator_first_date(self):
        """Test iterator first date."""
        result = list(imm_date_iterator(date(2024, 1, 1), 1))
        assert result[0] == date(2024, 3, 20)


class TestIMMCode:
    """Tests for imm_code function."""

    def test_march(self):
        """Test March code."""
        assert imm_code(date(2024, 3, 20)) == "H4"

    def test_june(self):
        """Test June code."""
        assert imm_code(date(2024, 6, 19)) == "M4"

    def test_september(self):
        """Test September code."""
        assert imm_code(date(2024, 9, 18)) == "U4"

    def test_december(self):
        """Test December code."""
        assert imm_code(date(2024, 12, 18)) == "Z4"

    def test_next_year(self):
        """Test code for next year."""
        assert imm_code(date(2025, 3, 19)) == "H5"

    def test_non_imm_month_raises(self):
        """Test non-IMM month raises error."""
        with pytest.raises(ValueError, match="not in an IMM month"):
            imm_code(date(2024, 1, 15))


class TestIMMDateFromCode:
    """Tests for imm_date_from_code function."""

    def test_single_digit_year(self):
        """Test parsing single digit year code."""
        result = imm_date_from_code("H4", reference_year=2024)
        assert result == date(2024, 3, 20)

    def test_two_digit_year(self):
        """Test parsing two digit year code."""
        result = imm_date_from_code("H24")
        assert result == date(2024, 3, 20)

    def test_four_digit_year(self):
        """Test parsing four digit year code."""
        result = imm_date_from_code("H2024")
        assert result == date(2024, 3, 20)

    def test_lowercase(self):
        """Test lowercase code."""
        result = imm_date_from_code("h4", reference_year=2024)
        assert result == date(2024, 3, 20)

    def test_all_months(self):
        """Test all month codes."""
        codes = {"H": 3, "M": 6, "U": 9, "Z": 12}
        for code, month in codes.items():
            result = imm_date_from_code(f"{code}24")
            assert result.month == month

    def test_decade_rollover(self):
        """Test decade rollover for single digit year."""
        # If reference is 2029 and code is H0, should be 2030
        result = imm_date_from_code("H0", reference_year=2029)
        assert result.year == 2030

    def test_invalid_month_code(self):
        """Test invalid month code raises error."""
        with pytest.raises(ValueError, match="Invalid month code"):
            imm_date_from_code("X4", reference_year=2024)

    def test_short_code_raises(self):
        """Test too short code raises error."""
        with pytest.raises(ValueError, match="Invalid IMM code"):
            imm_date_from_code("H")


class TestIMMMonthOffset:
    """Tests for imm_month_offset function."""

    def test_offset_zero(self):
        """Test zero offset returns current/next IMM."""
        result = imm_month_offset(date(2024, 1, 1), 0)
        assert result == date(2024, 3, 20)

    def test_offset_positive(self):
        """Test positive offset."""
        result = imm_month_offset(date(2024, 1, 1), 2)
        assert result == date(2024, 9, 18)  # 2 IMM months ahead

    def test_offset_negative(self):
        """Test negative offset."""
        # From June 1, prev_imm is March 20, then -1 goes back to Dec 2023
        result = imm_month_offset(date(2024, 6, 1), -1)
        assert result == date(2023, 12, 20)  # 1 IMM month back from March

    def test_offset_crosses_year(self):
        """Test offset crossing year boundary."""
        result = imm_month_offset(date(2024, 9, 20), 2)
        assert result.year == 2025


class TestYearsToIMMDates:
    """Tests for years_to_imm_dates function."""

    def test_two_years(self):
        """Test getting 2 years of IMM dates."""
        result = years_to_imm_dates(2, start=date(2024, 1, 1))
        assert len(result) == 8  # 4 per year

    def test_one_year(self):
        """Test getting 1 year of IMM dates."""
        result = years_to_imm_dates(1, start=date(2024, 1, 1))
        assert len(result) == 4


class TestStripSchedule:
    """Tests for strip_schedule function."""

    def test_basic_strip(self):
        """Test basic strip schedule."""
        schedule = strip_schedule(date(2024, 1, 15), num_contracts=4)

        assert len(schedule) == 4
        # First contract: from start to first IMM
        assert schedule[0][0] == date(2024, 1, 15)
        assert schedule[0][1] == date(2024, 3, 20)

    def test_strip_continuity(self):
        """Test strip contracts are continuous."""
        schedule = strip_schedule(date(2024, 1, 15), num_contracts=4)

        for i in range(len(schedule) - 1):
            # End of contract i should be start of contract i+1
            assert schedule[i][1] == schedule[i + 1][0]

    def test_skip_first(self):
        """Test skipping first contract."""
        schedule = strip_schedule(
            date(2024, 1, 15),
            num_contracts=4,
            skip_first=True,
        )

        # When skipping first, we only get num_contracts contracts from IMM to IMM
        assert len(schedule) >= 3
        # First contract should start at second IMM (skipping front contract)
        # From Jan 15, first IMM is Mar 20, so with skip_first the first entry
        # is from second IMM (June 19) onwards
        assert is_imm_date(schedule[0][0])

    def test_strip_dates_are_imm(self):
        """Test that contract boundaries are IMM dates."""
        schedule = strip_schedule(date(2024, 1, 15), num_contracts=4)

        # All end dates should be IMM dates (except possibly the first start)
        for start, end in schedule:
            assert is_imm_date(end)


class TestIntegration:
    """Integration tests for IMM utilities."""

    def test_futures_curve_construction(self):
        """Test typical futures curve construction scenario."""
        ref_date = date(2024, 1, 15)

        # Get next 8 IMM dates (2 years)
        imm_list = list(imm_date_iterator(ref_date, 8))

        assert len(imm_list) == 8

        # Generate codes for each
        codes = [imm_code(d) for d in imm_list]

        assert codes[0] == "H4"  # March 2024
        assert codes[3] == "Z4"  # December 2024
        assert codes[4] == "H5"  # March 2025

        # Parse codes back
        for code, expected in zip(codes, imm_list):
            parsed = imm_date_from_code(code, reference_year=2024)
            assert parsed == expected

    def test_strip_building(self):
        """Test building a futures strip for bootstrapping."""
        ref_date = date(2024, 1, 15)
        schedule = strip_schedule(ref_date, num_contracts=8)

        # Should cover 2 years
        assert schedule[-1][1].year >= 2025

        # Each contract should be ~3 months (first might be shorter)
        for i, (start, end) in enumerate(schedule):
            days = (end - start).days
            if i == 0:
                # First contract can be shorter (partial quarter)
                assert 30 < days < 100
            else:
                assert 80 < days < 100  # Roughly 3 months
