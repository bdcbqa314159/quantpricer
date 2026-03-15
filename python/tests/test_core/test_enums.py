"""Tests for quantpricer.core.enums module."""

import pytest
from datetime import date

from quantpricer.core.enums import (
    DayCountConvention,
    BusinessDayConvention,
    Compounding,
    Frequency,
    Currency,
    CurveType,
    InterpolationMethod,
    ExtrapolationMethod,
    InstrumentType,
    LoanType,
    AmortizationType,
    RateType,
    Rating,
    Seniority,
    BaselApproach,
    ExposureClass,
    IFRS9Stage,
    SICRIndicator,
    ECLScenarioType,
    RateModelType,
    CyclePhase,
    PDType,
    GuaranteeType,
    GuaranteeCoverage,
    GuaranteeStatus,
    CollateralType,
    SecuritiesCollateralType,
    LienPosition,
    CollateralStatus,
    ValuationType,
    CDSContractType,
    SettlementType,
    CDSTenor,
    ProtectionLeg,
    TradeState,
)


class TestDayCountConvention:
    """Tests for DayCountConvention enum."""

    def test_all_values_exist(self):
        """Test all day count conventions exist."""
        assert DayCountConvention.ACT_360 is not None
        assert DayCountConvention.ACT_365_FIXED is not None
        assert DayCountConvention.ACT_365_25 is not None
        assert DayCountConvention.ACT_ACT_ISDA is not None
        assert DayCountConvention.ACT_ACT_ICMA is not None
        assert DayCountConvention.THIRTY_360_US is not None
        assert DayCountConvention.THIRTY_360_EU is not None
        assert DayCountConvention.THIRTY_360_ISDA is not None
        assert DayCountConvention.BUS_252 is not None

    def test_string_values(self):
        """Test string values are correct."""
        assert DayCountConvention.ACT_360.value == "ACT/360"
        assert DayCountConvention.ACT_365_FIXED.value == "ACT/365F"
        assert DayCountConvention.THIRTY_360_US.value == "30/360"


class TestBusinessDayConvention:
    """Tests for BusinessDayConvention enum."""

    def test_all_values_exist(self):
        """Test all conventions exist."""
        assert BusinessDayConvention.UNADJUSTED is not None
        assert BusinessDayConvention.FOLLOWING is not None
        assert BusinessDayConvention.MODIFIED_FOLLOWING is not None
        assert BusinessDayConvention.PRECEDING is not None
        assert BusinessDayConvention.MODIFIED_PRECEDING is not None
        assert BusinessDayConvention.END_OF_MONTH is not None


class TestCompounding:
    """Tests for Compounding enum."""

    def test_all_values_exist(self):
        """Test all compounding types exist."""
        assert Compounding.CONTINUOUS is not None
        assert Compounding.SIMPLE is not None
        assert Compounding.ANNUAL is not None
        assert Compounding.SEMI_ANNUAL is not None
        assert Compounding.QUARTERLY is not None
        assert Compounding.MONTHLY is not None
        assert Compounding.DAILY is not None


class TestFrequency:
    """Tests for Frequency enum."""

    def test_all_values_exist(self):
        """Test all frequencies exist."""
        assert Frequency.ZERO is not None
        assert Frequency.ANNUAL is not None
        assert Frequency.SEMI_ANNUAL is not None
        assert Frequency.QUARTERLY is not None
        assert Frequency.MONTHLY is not None
        assert Frequency.WEEKLY is not None
        assert Frequency.DAILY is not None

    def test_numeric_values(self):
        """Test numeric values are correct."""
        assert Frequency.ZERO.value == 0
        assert Frequency.ANNUAL.value == 1
        assert Frequency.SEMI_ANNUAL.value == 2
        assert Frequency.QUARTERLY.value == 4
        assert Frequency.MONTHLY.value == 12

    def test_periods_per_year(self):
        """Test periods_per_year property."""
        assert Frequency.ANNUAL.periods_per_year == 1
        assert Frequency.SEMI_ANNUAL.periods_per_year == 2
        assert Frequency.QUARTERLY.periods_per_year == 4
        assert Frequency.MONTHLY.periods_per_year == 12


class TestCurrency:
    """Tests for Currency enum."""

    def test_g10_currencies(self):
        """Test G10 currencies exist."""
        assert Currency.USD is not None
        assert Currency.EUR is not None
        assert Currency.GBP is not None
        assert Currency.JPY is not None
        assert Currency.CHF is not None
        assert Currency.AUD is not None
        assert Currency.CAD is not None
        assert Currency.NZD is not None
        assert Currency.SEK is not None
        assert Currency.NOK is not None
        assert Currency.DKK is not None

    def test_em_currencies(self):
        """Test emerging market currencies exist."""
        assert Currency.SGD is not None
        assert Currency.HKD is not None
        assert Currency.MXN is not None
        assert Currency.BRL is not None
        assert Currency.CNY is not None
        assert Currency.KRW is not None
        assert Currency.INR is not None
        assert Currency.ZAR is not None

    def test_standard_day_count(self):
        """Test standard day count conventions."""
        assert Currency.USD.standard_day_count == DayCountConvention.ACT_360
        assert Currency.EUR.standard_day_count == DayCountConvention.ACT_360
        assert Currency.GBP.standard_day_count == DayCountConvention.ACT_365_FIXED
        assert Currency.BRL.standard_day_count == DayCountConvention.BUS_252

    def test_standard_spot_days(self):
        """Test standard FX spot settlement days.

        Note: Post-2017 market standard is T+2 for most currencies.
        T+1 exceptions: BRL (Brazilian Real), CNY (Chinese Yuan).
        """
        # T+1 currencies
        assert Currency.BRL.standard_spot_days == 1
        assert Currency.CNY.standard_spot_days == 1
        # T+2 currencies (standard)
        assert Currency.USD.standard_spot_days == 2
        assert Currency.EUR.standard_spot_days == 2
        assert Currency.GBP.standard_spot_days == 2
        assert Currency.CAD.standard_spot_days == 2
        assert Currency.JPY.standard_spot_days == 2
        assert Currency.CHF.standard_spot_days == 2


class TestCurveType:
    """Tests for CurveType enum."""

    def test_all_types_exist(self):
        """Test all curve types exist."""
        assert CurveType.DISCOUNT is not None
        assert CurveType.PROJECTION is not None
        assert CurveType.CREDIT is not None
        assert CurveType.VOLATILITY is not None


class TestInterpolationMethod:
    """Tests for InterpolationMethod enum."""

    def test_all_methods_exist(self):
        """Test all interpolation methods exist."""
        assert InterpolationMethod.LINEAR is not None
        assert InterpolationMethod.LOG_LINEAR is not None
        assert InterpolationMethod.LINEAR_ZERO is not None
        assert InterpolationMethod.CUBIC_SPLINE is not None
        assert InterpolationMethod.MONOTONE_CUBIC is not None
        assert InterpolationMethod.FLAT_FORWARD is not None


class TestExtrapolationMethod:
    """Tests for ExtrapolationMethod enum."""

    def test_all_methods_exist(self):
        """Test all extrapolation methods exist."""
        assert ExtrapolationMethod.NONE is not None
        assert ExtrapolationMethod.FLAT is not None
        assert ExtrapolationMethod.FLAT_FORWARD is not None
        assert ExtrapolationMethod.LINEAR is not None


class TestRating:
    """Tests for Rating enum."""

    def test_all_ratings_exist(self):
        """Test all ratings exist."""
        assert Rating.AAA is not None
        assert Rating.AA is not None
        assert Rating.A is not None
        assert Rating.BBB is not None
        assert Rating.BB is not None
        assert Rating.B is not None
        assert Rating.CCC is not None
        assert Rating.CC is not None
        assert Rating.C is not None
        assert Rating.D is not None

    def test_numeric_ordering(self):
        """Test ratings are numerically ordered."""
        assert Rating.AAA.value < Rating.AA.value
        assert Rating.AA.value < Rating.BBB.value
        assert Rating.BBB.value < Rating.BB.value
        assert Rating.BB.value < Rating.D.value

    def test_from_string(self):
        """Test parsing rating from string."""
        assert Rating.from_string("AAA") == Rating.AAA
        assert Rating.from_string("BBB") == Rating.BBB
        assert Rating.from_string("aaa") == Rating.AAA
        assert Rating.from_string("AA+") == Rating.AA
        assert Rating.from_string("A-") == Rating.A

    def test_from_string_invalid(self):
        """Test invalid rating raises error."""
        with pytest.raises(ValueError, match="Unknown rating"):
            Rating.from_string("XYZ")

    def test_is_investment_grade(self):
        """Test investment grade classification."""
        assert Rating.AAA.is_investment_grade() is True
        assert Rating.AA.is_investment_grade() is True
        assert Rating.A.is_investment_grade() is True
        assert Rating.BBB.is_investment_grade() is True
        assert Rating.BB.is_investment_grade() is False
        assert Rating.B.is_investment_grade() is False

    def test_is_speculative(self):
        """Test speculative grade classification."""
        assert Rating.AAA.is_speculative() is False
        assert Rating.BBB.is_speculative() is False
        assert Rating.BB.is_speculative() is True
        assert Rating.B.is_speculative() is True
        assert Rating.CCC.is_speculative() is True
        assert Rating.D.is_speculative() is False  # D is defaulted

    def test_is_defaulted(self):
        """Test default classification."""
        assert Rating.AAA.is_defaulted() is False
        assert Rating.CCC.is_defaulted() is False
        assert Rating.D.is_defaulted() is True


class TestSeniority:
    """Tests for Seniority enum."""

    def test_all_seniorities_exist(self):
        """Test all seniorities exist."""
        assert Seniority.SENIOR_SECURED is not None
        assert Seniority.SENIOR_UNSECURED is not None
        assert Seniority.SUBORDINATED is not None
        assert Seniority.JUNIOR is not None
        assert Seniority.EQUITY is not None

    def test_typical_lgd(self):
        """Test typical LGD values."""
        assert Seniority.SENIOR_SECURED.typical_lgd == 0.35
        assert Seniority.SENIOR_UNSECURED.typical_lgd == 0.45
        assert Seniority.SUBORDINATED.typical_lgd == 0.65
        assert Seniority.JUNIOR.typical_lgd == 0.75
        assert Seniority.EQUITY.typical_lgd == 0.95

    def test_lgd_ordering(self):
        """Test LGD increases with seniority decrease."""
        assert Seniority.SENIOR_SECURED.typical_lgd < Seniority.SENIOR_UNSECURED.typical_lgd
        assert Seniority.SENIOR_UNSECURED.typical_lgd < Seniority.SUBORDINATED.typical_lgd
        assert Seniority.SUBORDINATED.typical_lgd < Seniority.EQUITY.typical_lgd


class TestIFRS9Stage:
    """Tests for IFRS9Stage enum."""

    def test_all_stages_exist(self):
        """Test all stages exist."""
        assert IFRS9Stage.STAGE_1 is not None
        assert IFRS9Stage.STAGE_2 is not None
        assert IFRS9Stage.STAGE_3 is not None
        assert IFRS9Stage.POCI is not None

    def test_numeric_values(self):
        """Test numeric stage values."""
        assert IFRS9Stage.STAGE_1.value == 1
        assert IFRS9Stage.STAGE_2.value == 2
        assert IFRS9Stage.STAGE_3.value == 3
        assert IFRS9Stage.POCI.value == 4


class TestSettlementType:
    """Tests for SettlementType enum."""

    def test_all_types_exist(self):
        """Test all settlement types exist."""
        assert SettlementType.PHYSICAL is not None
        assert SettlementType.CASH is not None
        assert SettlementType.AUCTION is not None
        assert SettlementType.IN_ARREARS is not None
        assert SettlementType.IN_ADVANCE is not None
        assert SettlementType.PAY_AS_YOU_GO is not None

    def test_is_physical(self):
        """Test is_physical property."""
        assert SettlementType.PHYSICAL.is_physical is True
        assert SettlementType.CASH.is_physical is False
        assert SettlementType.AUCTION.is_physical is False

    def test_is_cash_equivalent(self):
        """Test is_cash_equivalent property."""
        assert SettlementType.CASH.is_cash_equivalent is True
        assert SettlementType.AUCTION.is_cash_equivalent is True
        assert SettlementType.PHYSICAL.is_cash_equivalent is False

    def test_default_for_cds(self):
        """Test default settlement for CDS."""
        assert SettlementType.default_for_cds() == SettlementType.AUCTION

    def test_default_for_option(self):
        """Test default settlement for options."""
        assert SettlementType.default_for_option(is_index=False) == SettlementType.PHYSICAL
        assert SettlementType.default_for_option(is_index=True) == SettlementType.CASH


class TestCDSTenor:
    """Tests for CDSTenor enum."""

    def test_all_tenors_exist(self):
        """Test all tenors exist."""
        assert CDSTenor.CDS_1Y is not None
        assert CDSTenor.CDS_2Y is not None
        assert CDSTenor.CDS_3Y is not None
        assert CDSTenor.CDS_5Y is not None
        assert CDSTenor.CDS_7Y is not None
        assert CDSTenor.CDS_10Y is not None

    def test_years_property(self):
        """Test years property."""
        assert CDSTenor.CDS_1Y.years == 1
        assert CDSTenor.CDS_5Y.years == 5
        assert CDSTenor.CDS_10Y.years == 10


class TestTradeState:
    """Tests for TradeState enum."""

    def test_all_states_exist(self):
        """Test all states exist."""
        assert TradeState.FORWARD is not None
        assert TradeState.PENDING is not None
        assert TradeState.LIVE is not None
        assert TradeState.EXPIRED is not None

    def test_from_dates_forward(self):
        """Test from_dates returns FORWARD when obs before trade."""
        state = TradeState.from_dates(
            obs_date=date(2024, 1, 1),
            trade_date=date(2024, 2, 1),
            start_date=date(2024, 2, 3),
            end_date=date(2025, 2, 3),
        )
        assert state == TradeState.FORWARD

    def test_from_dates_pending(self):
        """Test from_dates returns PENDING when between trade and start."""
        state = TradeState.from_dates(
            obs_date=date(2024, 2, 2),
            trade_date=date(2024, 2, 1),
            start_date=date(2024, 2, 3),
            end_date=date(2025, 2, 3),
        )
        assert state == TradeState.PENDING

    def test_from_dates_live(self):
        """Test from_dates returns LIVE when between start and end."""
        state = TradeState.from_dates(
            obs_date=date(2024, 6, 1),
            trade_date=date(2024, 2, 1),
            start_date=date(2024, 2, 3),
            end_date=date(2025, 2, 3),
        )
        assert state == TradeState.LIVE

    def test_from_dates_expired(self):
        """Test from_dates returns EXPIRED when after end."""
        state = TradeState.from_dates(
            obs_date=date(2025, 6, 1),
            trade_date=date(2024, 2, 1),
            start_date=date(2024, 2, 3),
            end_date=date(2025, 2, 3),
        )
        assert state == TradeState.EXPIRED


class TestCDSContractType:
    """Tests for CDSContractType enum."""

    def test_cds_types_exist(self):
        """Test CDS types exist."""
        assert CDSContractType.SINGLE_NAME is not None
        assert CDSContractType.INDEX is not None
        assert CDSContractType.TRANCHED is not None


class TestLoanEnums:
    """Tests for loan-related enums."""

    def test_loan_types(self):
        """Test all loan types exist."""
        assert LoanType.TERM_LOAN is not None
        assert LoanType.REVOLVER is not None
        assert LoanType.MORTGAGE is not None
        assert LoanType.BRIDGE is not None
        assert LoanType.CONSTRUCTION is not None
        assert LoanType.DELAYED_DRAW is not None

    def test_amortization_types(self):
        """Test all amortization types exist."""
        assert AmortizationType.BULLET is not None
        assert AmortizationType.LEVEL_PAYMENT is not None
        assert AmortizationType.LINEAR is not None
        assert AmortizationType.INTEREST_ONLY is not None
        assert AmortizationType.BALLOON is not None
        assert AmortizationType.CUSTOM is not None

    def test_rate_types(self):
        """Test all rate types exist."""
        assert RateType.FIXED is not None
        assert RateType.FLOATING is not None
        assert RateType.HYBRID is not None


class TestCollateralEnums:
    """Tests for collateral-related enums."""

    def test_collateral_types(self):
        """Test collateral types exist."""
        assert CollateralType.CASH is not None
        assert CollateralType.REAL_ESTATE is not None
        assert CollateralType.RECEIVABLES is not None
        assert CollateralType.INVENTORY is not None
        assert CollateralType.EQUIPMENT is not None
        assert CollateralType.SECURITIES is not None
        assert CollateralType.INTELLECTUAL_PROPERTY is not None

    def test_securities_collateral_types(self):
        """Test securities collateral types exist."""
        assert SecuritiesCollateralType.CASH is not None
        assert SecuritiesCollateralType.GOVERNMENT_BONDS is not None
        assert SecuritiesCollateralType.AGENCY_BONDS is not None
        assert SecuritiesCollateralType.CORPORATE_BONDS is not None
        assert SecuritiesCollateralType.EQUITIES is not None

    def test_lien_positions(self):
        """Test lien positions exist."""
        assert LienPosition.FIRST.value == 1
        assert LienPosition.SECOND.value == 2
        assert LienPosition.THIRD.value == 3
        assert LienPosition.PARI_PASSU.value == 0

    def test_collateral_status(self):
        """Test collateral status exist."""
        assert CollateralStatus.PLEDGED is not None
        assert CollateralStatus.RELEASED is not None
        assert CollateralStatus.SUBSTITUTED is not None
        assert CollateralStatus.LIQUIDATED is not None

    def test_valuation_type(self):
        """Test valuation types exist."""
        assert ValuationType.MARKET is not None
        assert ValuationType.BOOK is not None
        assert ValuationType.APPRAISAL is not None
        assert ValuationType.DISCOUNTED_CASH_FLOW is not None


class TestGuaranteeEnums:
    """Tests for guarantee-related enums."""

    def test_guarantee_types(self):
        """Test guarantee types exist."""
        assert GuaranteeType.PARENT_COMPANY is not None
        assert GuaranteeType.SOVEREIGN is not None
        assert GuaranteeType.BANK_LC is not None
        assert GuaranteeType.INSURANCE is not None
        assert GuaranteeType.EXPORT_CREDIT is not None
        assert GuaranteeType.PARTIAL is not None

    def test_guarantee_coverage(self):
        """Test guarantee coverage types exist."""
        assert GuaranteeCoverage.FULL is not None
        assert GuaranteeCoverage.PARTIAL is not None
        assert GuaranteeCoverage.FIRST_LOSS is not None
        assert GuaranteeCoverage.PRO_RATA is not None

    def test_guarantee_status(self):
        """Test guarantee status types exist."""
        assert GuaranteeStatus.ACTIVE is not None
        assert GuaranteeStatus.EXPIRED is not None
        assert GuaranteeStatus.CALLED is not None
        assert GuaranteeStatus.PENDING is not None


class TestRegulatoryEnums:
    """Tests for regulatory enums."""

    def test_basel_approach(self):
        """Test Basel approach types exist."""
        assert BaselApproach.STANDARDIZED is not None
        assert BaselApproach.FIRB is not None
        assert BaselApproach.AIRB is not None

    def test_exposure_class(self):
        """Test exposure classes exist."""
        assert ExposureClass.CORPORATE is not None
        assert ExposureClass.SME is not None
        assert ExposureClass.RETAIL_MORTGAGE is not None
        assert ExposureClass.RETAIL_REVOLVING is not None
        assert ExposureClass.RETAIL_OTHER is not None
        assert ExposureClass.SOVEREIGN is not None
        assert ExposureClass.BANK is not None
        assert ExposureClass.SPECIALIZED_LENDING is not None

    def test_sicr_indicators(self):
        """Test SICR indicator types exist."""
        assert SICRIndicator.RATING_DOWNGRADE is not None
        assert SICRIndicator.PD_INCREASE is not None
        assert SICRIndicator.DAYS_PAST_DUE is not None
        assert SICRIndicator.WATCHLIST is not None
        assert SICRIndicator.FORBEARANCE is not None
        assert SICRIndicator.QUALITATIVE is not None

    def test_ecl_scenario_types(self):
        """Test ECL scenario types exist."""
        assert ECLScenarioType.BASELINE is not None
        assert ECLScenarioType.UPSIDE is not None
        assert ECLScenarioType.DOWNSIDE is not None
        assert ECLScenarioType.SEVERE_DOWNSIDE is not None


class TestModelEnums:
    """Tests for model-related enums."""

    def test_rate_model_types(self):
        """Test rate model types exist."""
        assert RateModelType.VASICEK is not None
        assert RateModelType.CIR is not None
        assert RateModelType.HULL_WHITE is not None
        assert RateModelType.BLACK_KARASINSKI is not None
        assert RateModelType.HO_LEE is not None

    def test_cycle_phases(self):
        """Test cycle phases exist."""
        assert CyclePhase.EXPANSION is not None
        assert CyclePhase.PEAK is not None
        assert CyclePhase.CONTRACTION is not None
        assert CyclePhase.TROUGH is not None

    def test_pd_types(self):
        """Test PD types exist."""
        assert PDType.THROUGH_THE_CYCLE is not None
        assert PDType.POINT_IN_TIME is not None
        assert PDType.HYBRID is not None
