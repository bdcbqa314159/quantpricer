"""Tests for quantpricer.core.constants module."""

import pytest

from quantpricer.core.constants import (
    RecoveryRates,
    RECOVERY_RATES,
    RECOVERY_RATE_DEFAULTS,
    CreditSpreadDefaults,
    CREDIT_SPREAD_DEFAULTS,
    CREDIT_SPREADS_BY_RATING,
    get_recovery_rate,
    get_credit_spread,
    EPSILON,
    BP_TO_DECIMAL,
    DECIMAL_TO_BP,
    DAYS_PER_YEAR,
    MONTHS_PER_YEAR,
    MAX_INTEREST_RATE,
    MIN_INTEREST_RATE,
    MAX_VOLATILITY,
    MIN_VOLATILITY,
    MAX_TIME_YEARS,
    MIN_TIME_YEARS,
    DEFAULT_BOND_TERM_YEARS,
    DEFAULT_BOND_TERM_MONTHS,
)


class TestRecoveryRates:
    """Tests for RecoveryRates dataclass."""

    def test_default_recovery(self):
        """Test default recovery rate."""
        assert RECOVERY_RATES.DEFAULT == 0.40

    def test_senior_secured_recovery(self):
        """Test senior secured recovery rate is higher."""
        assert RECOVERY_RATES.SENIOR_SECURED > RECOVERY_RATES.DEFAULT

    def test_subordinated_recovery(self):
        """Test subordinated recovery rate is lower."""
        assert RECOVERY_RATES.SUBORDINATED < RECOVERY_RATES.DEFAULT

    def test_all_rates_in_valid_range(self):
        """Test all recovery rates are between 0 and 1."""
        assert 0 < RECOVERY_RATES.DEFAULT < 1
        assert 0 < RECOVERY_RATES.SENIOR_SECURED < 1
        assert 0 < RECOVERY_RATES.SENIOR_UNSECURED < 1
        assert 0 < RECOVERY_RATES.SUBORDINATED < 1
        assert 0 < RECOVERY_RATES.SOVEREIGN < 1
        assert 0 < RECOVERY_RATES.BANK_LOAN < 1
        assert 0 < RECOVERY_RATES.HIGH_YIELD < 1
        assert 0 < RECOVERY_RATES.INVESTMENT_GRADE < 1
        assert 0 < RECOVERY_RATES.GUARANTOR < 1

    def test_frozen_dataclass(self):
        """Test RecoveryRates is immutable."""
        with pytest.raises(Exception):  # FrozenInstanceError
            RECOVERY_RATES.DEFAULT = 0.50


class TestRecoveryRateDefaults:
    """Tests for RECOVERY_RATE_DEFAULTS dict."""

    def test_dict_has_all_keys(self):
        """Test dict contains all expected keys."""
        expected_keys = [
            "DEFAULT", "SENIOR_SECURED", "SENIOR_UNSECURED",
            "SUBORDINATED", "SOVEREIGN", "BANK_LOAN",
            "HIGH_YIELD", "INVESTMENT_GRADE", "GUARANTOR"
        ]
        for key in expected_keys:
            assert key in RECOVERY_RATE_DEFAULTS

    def test_dict_matches_dataclass(self):
        """Test dict values match dataclass values."""
        assert RECOVERY_RATE_DEFAULTS["DEFAULT"] == RECOVERY_RATES.DEFAULT
        assert RECOVERY_RATE_DEFAULTS["SENIOR_SECURED"] == RECOVERY_RATES.SENIOR_SECURED


class TestCreditSpreadDefaults:
    """Tests for CreditSpreadDefaults dataclass."""

    def test_aaa_spreads(self):
        """Test AAA spreads are lowest."""
        assert CREDIT_SPREAD_DEFAULTS.AAA_5Y < CREDIT_SPREAD_DEFAULTS.AA_5Y
        assert CREDIT_SPREAD_DEFAULTS.AAA_5Y < CREDIT_SPREAD_DEFAULTS.BBB_5Y

    def test_spread_increases_with_tenor(self):
        """Test spreads generally increase with tenor."""
        assert CREDIT_SPREAD_DEFAULTS.AAA_1Y <= CREDIT_SPREAD_DEFAULTS.AAA_5Y
        assert CREDIT_SPREAD_DEFAULTS.AAA_5Y <= CREDIT_SPREAD_DEFAULTS.AAA_10Y

    def test_high_yield_higher_than_ig(self):
        """Test high yield spreads are higher than investment grade."""
        assert CREDIT_SPREAD_DEFAULTS.BB_5Y > CREDIT_SPREAD_DEFAULTS.BBB_5Y
        assert CREDIT_SPREAD_DEFAULTS.CCC_5Y > CREDIT_SPREAD_DEFAULTS.BB_5Y


class TestCreditSpreadsByRating:
    """Tests for CREDIT_SPREADS_BY_RATING dict."""

    def test_all_ratings_present(self):
        """Test all ratings are in dict."""
        expected_ratings = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
        for rating in expected_ratings:
            assert rating in CREDIT_SPREADS_BY_RATING

    def test_all_tenors_present(self):
        """Test all tenors are in each rating."""
        for rating, spreads in CREDIT_SPREADS_BY_RATING.items():
            assert "1Y" in spreads
            assert "5Y" in spreads
            assert "10Y" in spreads


class TestGetRecoveryRate:
    """Tests for get_recovery_rate function."""

    def test_default_seniority(self):
        """Test default seniority returns DEFAULT rate."""
        assert get_recovery_rate() == RECOVERY_RATES.DEFAULT

    def test_specific_seniority(self):
        """Test specific seniority returns correct rate."""
        assert get_recovery_rate("SENIOR_SECURED") == RECOVERY_RATES.SENIOR_SECURED
        assert get_recovery_rate("SUBORDINATED") == RECOVERY_RATES.SUBORDINATED

    def test_case_insensitive(self):
        """Test seniority lookup is case insensitive."""
        assert get_recovery_rate("senior_secured") == RECOVERY_RATES.SENIOR_SECURED
        assert get_recovery_rate("Senior_Unsecured") == RECOVERY_RATES.SENIOR_UNSECURED

    def test_unknown_seniority_returns_default(self):
        """Test unknown seniority returns DEFAULT rate."""
        assert get_recovery_rate("UNKNOWN") == RECOVERY_RATES.DEFAULT


class TestGetCreditSpread:
    """Tests for get_credit_spread function."""

    def test_default_tenor(self):
        """Test default tenor is 5Y."""
        assert get_credit_spread("AAA") == CREDIT_SPREADS_BY_RATING["AAA"]["5Y"]

    def test_specific_tenor(self):
        """Test specific tenor lookup."""
        assert get_credit_spread("BBB", "10Y") == CREDIT_SPREADS_BY_RATING["BBB"]["10Y"]

    def test_case_insensitive(self):
        """Test rating and tenor lookup is case insensitive."""
        assert get_credit_spread("aaa", "5y") == CREDIT_SPREADS_BY_RATING["AAA"]["5Y"]

    def test_unknown_rating_returns_default(self):
        """Test unknown rating returns default 100bp."""
        assert get_credit_spread("XYZ") == 0.01


class TestNumericalConstants:
    """Tests for numerical constants."""

    def test_epsilon_is_small(self):
        """Test EPSILON is small positive number."""
        assert EPSILON > 0
        assert EPSILON < 1e-10

    def test_bp_conversion(self):
        """Test basis point conversion constants."""
        assert BP_TO_DECIMAL == 0.0001
        assert DECIMAL_TO_BP == 10000.0
        assert BP_TO_DECIMAL * DECIMAL_TO_BP == 1.0

    def test_year_fractions(self):
        """Test year fraction constants."""
        assert DAYS_PER_YEAR == 365.0
        assert MONTHS_PER_YEAR == 12.0


class TestRateBounds:
    """Tests for rate bound constants."""

    def test_interest_rate_bounds(self):
        """Test interest rate bounds."""
        assert MAX_INTEREST_RATE == 1.0
        assert MIN_INTEREST_RATE == -0.10
        assert MAX_INTEREST_RATE > MIN_INTEREST_RATE

    def test_volatility_bounds(self):
        """Test volatility bounds."""
        assert MAX_VOLATILITY == 5.0
        assert MIN_VOLATILITY == 0.0001
        assert MAX_VOLATILITY > MIN_VOLATILITY

    def test_time_bounds(self):
        """Test time horizon bounds."""
        assert MAX_TIME_YEARS == 100.0
        assert abs(MIN_TIME_YEARS - 1/365.0) < 1e-10
        assert MAX_TIME_YEARS > MIN_TIME_YEARS

    def test_bond_term_defaults(self):
        """Test default bond term constants."""
        assert DEFAULT_BOND_TERM_YEARS == 5
        assert DEFAULT_BOND_TERM_MONTHS == 60
        assert DEFAULT_BOND_TERM_MONTHS == DEFAULT_BOND_TERM_YEARS * 12
