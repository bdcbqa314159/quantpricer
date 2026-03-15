"""Tests for central bank meeting dates module."""

from datetime import date

import pytest

from quantpricer.curves.central_bank_dates import (
    CentralBank,
    MeetingDate,
    get_meeting_dates,
    get_meeting_dates_for_currency,
    next_meeting_date,
    is_meeting_date,
    meeting_date_jumps,
    get_next_n_meetings,
    CURRENCY_CENTRAL_BANK,
    FOMC_DATES,
    ECB_DATES,
    BOE_DATES,
    BOJ_DATES,
    SNB_DATES,
    RBA_DATES,
    BOC_DATES,
    RBNZ_DATES,
    RIKSBANK_DATES,
    NORGES_DATES,
)


class TestCentralBankEnum:
    """Tests for CentralBank enum."""

    def test_all_central_banks(self):
        """Test all central bank values."""
        assert CentralBank.FOMC.value == "FOMC"
        assert CentralBank.ECB.value == "ECB"
        assert CentralBank.BOE.value == "BoE"
        assert CentralBank.BOJ.value == "BoJ"
        assert CentralBank.SNB.value == "SNB"
        assert CentralBank.RBA.value == "RBA"
        assert CentralBank.BOC.value == "BoC"
        assert CentralBank.RBNZ.value == "RBNZ"
        assert CentralBank.RIKSBANK.value == "Riksbank"
        assert CentralBank.NORGES.value == "Norges"

    def test_central_bank_count(self):
        """Test number of central banks."""
        assert len(CentralBank) == 10


class TestMeetingDate:
    """Tests for MeetingDate dataclass."""

    def test_creation(self):
        """Test meeting date creation."""
        meeting = MeetingDate(
            date=date(2024, 3, 20),
            central_bank=CentralBank.FOMC,
            is_scheduled=True,
            description="with projections",
        )

        assert meeting.date == date(2024, 3, 20)
        assert meeting.central_bank == CentralBank.FOMC
        assert meeting.is_scheduled is True
        assert meeting.description == "with projections"

    def test_default_values(self):
        """Test default values."""
        meeting = MeetingDate(
            date=date(2024, 3, 20),
            central_bank=CentralBank.FOMC,
        )

        assert meeting.is_scheduled is True
        assert meeting.description == ""


class TestCurrencyMapping:
    """Tests for currency to central bank mapping."""

    def test_usd_fomc(self):
        """Test USD maps to FOMC."""
        assert CURRENCY_CENTRAL_BANK["USD"] == CentralBank.FOMC

    def test_eur_ecb(self):
        """Test EUR maps to ECB."""
        assert CURRENCY_CENTRAL_BANK["EUR"] == CentralBank.ECB

    def test_gbp_boe(self):
        """Test GBP maps to BoE."""
        assert CURRENCY_CENTRAL_BANK["GBP"] == CentralBank.BOE

    def test_jpy_boj(self):
        """Test JPY maps to BoJ."""
        assert CURRENCY_CENTRAL_BANK["JPY"] == CentralBank.BOJ

    def test_all_currencies(self):
        """Test all currency mappings exist."""
        currencies = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK"]
        for ccy in currencies:
            assert ccy in CURRENCY_CENTRAL_BANK


class TestMeetingDateLists:
    """Tests for pre-computed meeting date lists."""

    def test_fomc_dates_structure(self):
        """Test FOMC dates structure."""
        assert 2024 in FOMC_DATES
        assert 2025 in FOMC_DATES
        assert 2026 in FOMC_DATES

    def test_fomc_eight_meetings_per_year(self):
        """Test FOMC has 8 meetings per year."""
        assert len(FOMC_DATES[2024]) == 8
        assert len(FOMC_DATES[2025]) == 8

    def test_ecb_dates_structure(self):
        """Test ECB dates structure."""
        assert len(ECB_DATES[2024]) == 8
        assert len(ECB_DATES[2025]) == 8

    def test_snb_quarterly(self):
        """Test SNB meets quarterly."""
        assert len(SNB_DATES[2024]) == 4
        assert len(SNB_DATES[2025]) == 4

    def test_rbnz_seven_meetings(self):
        """Test RBNZ has 7 meetings."""
        assert len(RBNZ_DATES[2024]) == 7

    def test_dates_are_sorted(self):
        """Test dates are sorted chronologically."""
        for year_dates in FOMC_DATES.values():
            assert year_dates == sorted(year_dates)


class TestGetMeetingDates:
    """Tests for get_meeting_dates function."""

    def test_get_fomc_dates_2024(self):
        """Test getting FOMC dates for 2024."""
        meetings = get_meeting_dates(
            CentralBank.FOMC,
            date(2024, 1, 1),
            date(2024, 12, 31),
        )

        assert len(meetings) == 8
        assert all(m.central_bank == CentralBank.FOMC for m in meetings)

    def test_get_partial_year(self):
        """Test getting partial year dates."""
        meetings = get_meeting_dates(
            CentralBank.FOMC,
            date(2024, 6, 1),
            date(2024, 12, 31),
        )

        # Should get meetings from June onwards
        assert len(meetings) < 8
        assert all(m.date >= date(2024, 6, 1) for m in meetings)

    def test_get_spanning_years(self):
        """Test getting dates spanning multiple years."""
        meetings = get_meeting_dates(
            CentralBank.ECB,
            date(2024, 6, 1),
            date(2025, 6, 1),
        )

        # Should include meetings from both years
        years = {m.date.year for m in meetings}
        assert 2024 in years
        assert 2025 in years

    def test_get_ecb_dates(self):
        """Test getting ECB dates."""
        meetings = get_meeting_dates(
            CentralBank.ECB,
            date(2024, 1, 1),
            date(2024, 12, 31),
        )

        assert len(meetings) == 8

    def test_get_snb_dates(self):
        """Test getting SNB dates."""
        meetings = get_meeting_dates(
            CentralBank.SNB,
            date(2024, 1, 1),
            date(2024, 12, 31),
        )

        assert len(meetings) == 4


class TestGetMeetingDatesForCurrency:
    """Tests for get_meeting_dates_for_currency function."""

    def test_usd_meetings(self):
        """Test getting USD (FOMC) meetings."""
        meetings = get_meeting_dates_for_currency(
            "USD",
            date(2024, 1, 1),
            date(2024, 12, 31),
        )

        assert len(meetings) == 8
        assert all(m.central_bank == CentralBank.FOMC for m in meetings)

    def test_lowercase_currency(self):
        """Test lowercase currency code."""
        meetings = get_meeting_dates_for_currency(
            "usd",
            date(2024, 1, 1),
            date(2024, 6, 30),
        )

        assert len(meetings) > 0

    def test_invalid_currency(self):
        """Test invalid currency raises error."""
        with pytest.raises(ValueError, match="Unknown currency"):
            get_meeting_dates_for_currency(
                "XYZ",
                date(2024, 1, 1),
                date(2024, 12, 31),
            )


class TestNextMeetingDate:
    """Tests for next_meeting_date function."""

    def test_next_fomc_meeting(self):
        """Test getting next FOMC meeting."""
        next_mtg = next_meeting_date(CentralBank.FOMC, date(2024, 1, 1))
        assert next_mtg is not None
        assert next_mtg > date(2024, 1, 1)
        assert next_mtg.year == 2024

    def test_next_meeting_mid_year(self):
        """Test next meeting from mid-year."""
        next_mtg = next_meeting_date(CentralBank.FOMC, date(2024, 6, 15))
        assert next_mtg is not None
        assert next_mtg > date(2024, 6, 15)

    def test_include_from_on_meeting_date(self):
        """Test include_from when on a meeting date."""
        meeting_date = FOMC_DATES[2024][0]
        next_mtg = next_meeting_date(
            CentralBank.FOMC, meeting_date, include_from=True
        )
        assert next_mtg == meeting_date

    def test_not_include_from_on_meeting_date(self):
        """Test not include_from when on meeting date."""
        meeting_date = FOMC_DATES[2024][0]
        next_mtg = next_meeting_date(
            CentralBank.FOMC, meeting_date, include_from=False
        )
        assert next_mtg > meeting_date

    def test_next_meeting_near_year_end(self):
        """Test next meeting near year end crosses to next year."""
        next_mtg = next_meeting_date(CentralBank.FOMC, date(2024, 12, 20))
        assert next_mtg is not None
        assert next_mtg.year == 2025


class TestIsMeetingDate:
    """Tests for is_meeting_date function."""

    def test_is_fomc_meeting_date(self):
        """Test detecting FOMC meeting date."""
        meeting = FOMC_DATES[2024][0]
        assert is_meeting_date(meeting, CentralBank.FOMC) is True

    def test_is_not_meeting_date(self):
        """Test non-meeting date."""
        non_meeting = date(2024, 2, 15)  # Random date
        assert is_meeting_date(non_meeting, CentralBank.FOMC) is False

    def test_is_any_meeting_date(self):
        """Test checking any central bank."""
        fomc_meeting = FOMC_DATES[2024][0]
        assert is_meeting_date(fomc_meeting) is True  # Check all

    def test_is_not_any_meeting_date(self):
        """Test date that's not any meeting."""
        # Pick a date unlikely to be any meeting
        assert is_meeting_date(date(2024, 2, 15)) is False


class TestMeetingDateJumps:
    """Tests for meeting_date_jumps function."""

    def test_jumps_default_probability(self):
        """Test jumps with default probability."""
        jumps = meeting_date_jumps(
            "USD",
            date(2024, 1, 1),
            date(2024, 6, 30),
            expected_move_bps=25.0,
        )

        assert len(jumps) > 0
        for jump_date, jump_size in jumps.items():
            assert jump_size == 0.0025  # 25 bps at 100% probability

    def test_jumps_with_probabilities(self):
        """Test jumps with custom probabilities."""
        first_meeting = FOMC_DATES[2024][0]
        probabilities = {first_meeting: 0.5}

        jumps = meeting_date_jumps(
            "USD",
            date(2024, 1, 1),
            date(2024, 3, 1),
            expected_move_bps=25.0,
            probabilities=probabilities,
        )

        # First meeting should have 50% probability
        assert jumps.get(first_meeting) == 0.5 * 0.0025


class TestGetNextNMeetings:
    """Tests for get_next_n_meetings function."""

    def test_next_8_fomc_meetings(self):
        """Test getting next 8 FOMC meetings."""
        meetings = get_next_n_meetings(CentralBank.FOMC, date(2024, 1, 1), n=8)

        assert len(meetings) == 8
        # Check chronological order
        for i in range(len(meetings) - 1):
            assert meetings[i] < meetings[i + 1]

    def test_next_4_snb_meetings(self):
        """Test getting next 4 SNB meetings."""
        meetings = get_next_n_meetings(CentralBank.SNB, date(2024, 1, 1), n=4)

        assert len(meetings) == 4

    def test_default_n(self):
        """Test default n=8."""
        meetings = get_next_n_meetings(CentralBank.ECB, date(2024, 1, 1))
        assert len(meetings) == 8


class TestIntegration:
    """Integration tests for central bank dates."""

    def test_ois_curve_construction_scenario(self):
        """Test typical OIS curve construction scenario."""
        # Get FOMC meetings for next year
        ref_date = date(2024, 1, 15)
        meetings = get_meeting_dates_for_currency(
            "USD",
            ref_date,
            date(2025, 1, 15),
        )

        # Calculate expected jumps
        jumps = meeting_date_jumps(
            "USD",
            ref_date,
            date(2025, 1, 15),
            expected_move_bps=25.0,
        )

        # Should have meetings and corresponding jumps
        assert len(meetings) > 0
        assert len(jumps) == len(meetings)

    def test_multi_currency_curve_scenario(self):
        """Test getting meetings for multiple currencies."""
        ref_date = date(2024, 1, 1)
        end_date = date(2024, 12, 31)

        # Get meetings for G4 currencies
        usd_meetings = get_meeting_dates_for_currency("USD", ref_date, end_date)
        eur_meetings = get_meeting_dates_for_currency("EUR", ref_date, end_date)
        gbp_meetings = get_meeting_dates_for_currency("GBP", ref_date, end_date)
        jpy_meetings = get_meeting_dates_for_currency("JPY", ref_date, end_date)

        # All should have multiple meetings
        assert len(usd_meetings) == 8
        assert len(eur_meetings) == 8
        assert len(gbp_meetings) == 8
        assert len(jpy_meetings) == 8
