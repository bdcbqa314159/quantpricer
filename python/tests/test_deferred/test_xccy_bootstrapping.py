"""
Tests for Cross-Currency Basis Bootstrapping.
"""

import pytest

pytestmark = pytest.mark.rates
from datetime import date
from dateutil.relativedelta import relativedelta

from quantpricer.engine.calibration.curves import (
    XCCYBasisQuote,
    bootstrap_xccy_basis_curve,
    build_xccy_curves,
    implied_fx_basis_from_curves,
    build_multi_curve,
)
from quantpricer.curves.fx_basis import FXBasisCurve
from quantpricer.curves.discount import DiscountCurve
from quantpricer.core.enums import Currency, Compounding


class TestXCCYBasisQuote:
    """Tests for XCCYBasisQuote dataclass."""

    def test_quote_creation(self):
        """Test basic quote creation."""
        quote = XCCYBasisQuote(
            tenor="5Y",
            basis_bps=-15.0,
            base_currency="USD",
            quote_currency="EUR",
        )
        assert quote.tenor == "5Y"
        assert quote.basis_bps == -15.0
        assert quote.base_currency == "USD"
        assert quote.quote_currency == "EUR"

    def test_basis_property(self):
        """Test basis in decimal."""
        quote = XCCYBasisQuote(tenor="5Y", basis_bps=-15.0)
        assert quote.basis == pytest.approx(-0.0015, rel=1e-6)

    def test_time_property(self):
        """Test time parsing."""
        quote_5y = XCCYBasisQuote(tenor="5Y", basis_bps=-15.0)
        assert quote_5y.time == pytest.approx(5.0, rel=1e-6)

        quote_6m = XCCYBasisQuote(tenor="6M", basis_bps=-10.0)
        assert quote_6m.time == pytest.approx(0.5, rel=1e-6)

    def test_default_currencies(self):
        """Test default currencies are USD/EUR."""
        quote = XCCYBasisQuote(tenor="3Y", basis_bps=-12.0)
        assert quote.base_currency == "USD"
        assert quote.quote_currency == "EUR"


class TestBootstrapXCCYBasisCurve:
    """Tests for XCCY basis curve bootstrapping."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def usd_curves(self, reference_date):
        """Create USD discount and projection curves."""
        times = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        rates = [0.050, 0.051, 0.052, 0.050, 0.048, 0.046, 0.045, 0.044]

        discount = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

        proj_rates = [r + 0.001 for r in rates]
        projection = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=proj_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

        return discount, projection

    @pytest.fixture
    def eur_curves(self, reference_date):
        """Create EUR discount and projection curves."""
        times = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        rates = [0.035, 0.036, 0.038, 0.039, 0.040, 0.041, 0.042, 0.042]

        discount = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.EUR,
        )

        proj_rates = [r + 0.001 for r in rates]
        projection = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=proj_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.EUR,
        )

        return discount, projection

    def test_bootstrap_from_quotes(self, reference_date, usd_curves, eur_curves):
        """Test bootstrapping FX basis curve from quotes."""
        usd_disc, usd_proj = usd_curves
        eur_disc, eur_proj = eur_curves

        quotes = [
            XCCYBasisQuote(tenor="1Y", basis_bps=-10.0),
            XCCYBasisQuote(tenor="2Y", basis_bps=-12.0),
            XCCYBasisQuote(tenor="5Y", basis_bps=-15.0),
            XCCYBasisQuote(tenor="10Y", basis_bps=-18.0),
        ]

        curve = bootstrap_xccy_basis_curve(
            reference_date=reference_date,
            base_discount_curve=usd_disc,
            base_projection_curve=usd_proj,
            quote_discount_curve=eur_disc,
            quote_projection_curve=eur_proj,
            xccy_quotes=quotes,
            spot_fx=0.92,
        )

        assert isinstance(curve, FXBasisCurve)
        assert curve.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert curve.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)

    def test_curve_interpolation(self, reference_date, usd_curves, eur_curves):
        """Test interpolation between points."""
        usd_disc, usd_proj = usd_curves
        eur_disc, eur_proj = eur_curves

        quotes = [
            XCCYBasisQuote(tenor="1Y", basis_bps=-10.0),
            XCCYBasisQuote(tenor="5Y", basis_bps=-15.0),
        ]

        curve = bootstrap_xccy_basis_curve(
            reference_date=reference_date,
            base_discount_curve=usd_disc,
            base_projection_curve=usd_proj,
            quote_discount_curve=eur_disc,
            quote_projection_curve=eur_proj,
            xccy_quotes=quotes,
            spot_fx=0.92,
        )

        # Interpolated value should be between endpoints
        basis_3y = curve.basis_bps(3.0)
        assert -15.0 < basis_3y < -10.0


class TestBuildXCCYCurves:
    """Tests for build_xccy_curves convenience function."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_build_complete_curve_set(self, reference_date):
        """Test building complete curve set for XCCY pricing."""
        result = build_xccy_curves(
            reference_date=reference_date,
            base_ois_rates={"1M": 0.05, "3M": 0.051, "6M": 0.052, "1Y": 0.048, "2Y": 0.045, "5Y": 0.04},
            base_swap_rates={"1Y": 0.052, "2Y": 0.05, "5Y": 0.045},
            quote_ois_rates={"1M": 0.035, "3M": 0.036, "6M": 0.037, "1Y": 0.038, "2Y": 0.039, "5Y": 0.041},
            quote_swap_rates={"1Y": 0.04, "2Y": 0.039, "5Y": 0.042},
            xccy_basis_quotes={"1Y": -10, "2Y": -12, "5Y": -15},
            spot_fx=0.92,
            base_currency="USD",
            quote_currency="EUR",
        )

        base_disc, base_proj, quote_disc, quote_proj, fx_basis = result

        assert isinstance(base_disc, DiscountCurve)
        assert isinstance(base_proj, DiscountCurve)
        assert isinstance(quote_disc, DiscountCurve)
        assert isinstance(quote_proj, DiscountCurve)
        assert isinstance(fx_basis, FXBasisCurve)

    def test_fx_basis_curve_values(self, reference_date):
        """Test FX basis curve has expected values."""
        result = build_xccy_curves(
            reference_date=reference_date,
            base_ois_rates={"1M": 0.05, "1Y": 0.048, "5Y": 0.04},
            base_swap_rates={"1Y": 0.052, "5Y": 0.045},
            quote_ois_rates={"1M": 0.035, "1Y": 0.038, "5Y": 0.041},
            quote_swap_rates={"1Y": 0.04, "5Y": 0.042},
            xccy_basis_quotes={"1Y": -10, "5Y": -15},
            spot_fx=0.92,
        )

        fx_basis = result[4]

        assert fx_basis.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert fx_basis.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)


class TestImpliedFXBasisFromCurves:
    """Tests for implied_fx_basis_from_curves function."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curves(self, reference_date):
        """Create curves for both currencies."""
        times = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        usd_rates = [0.050, 0.051, 0.052, 0.050, 0.048, 0.046, 0.045, 0.044]
        eur_rates = [0.035, 0.036, 0.038, 0.039, 0.040, 0.041, 0.042, 0.042]

        usd_disc = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=usd_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )
        usd_proj = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=[r + 0.001 for r in usd_rates],
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )
        eur_disc = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=eur_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.EUR,
        )
        eur_proj = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=[r + 0.001 for r in eur_rates],
            compounding=Compounding.CONTINUOUS,
            currency=Currency.EUR,
        )

        return usd_disc, usd_proj, eur_disc, eur_proj

    def test_implied_basis_calculation(self, curves):
        """Test implied FX basis calculation."""
        usd_disc, usd_proj, eur_disc, eur_proj = curves

        basis = implied_fx_basis_from_curves(
            base_discount=usd_disc,
            base_projection=usd_proj,
            quote_discount=eur_disc,
            quote_projection=eur_proj,
            maturity_years=5.0,
            spot_fx=0.92,
        )

        # Should return basis in bps
        assert isinstance(basis, float)
        # Should be in reasonable range
        assert -100 < basis < 100

    def test_different_maturities(self, curves):
        """Test implied basis at different maturities."""
        usd_disc, usd_proj, eur_disc, eur_proj = curves

        basis_1y = implied_fx_basis_from_curves(
            base_discount=usd_disc,
            base_projection=usd_proj,
            quote_discount=eur_disc,
            quote_projection=eur_proj,
            maturity_years=1.0,
            spot_fx=0.92,
        )

        basis_5y = implied_fx_basis_from_curves(
            base_discount=usd_disc,
            base_projection=usd_proj,
            quote_discount=eur_disc,
            quote_projection=eur_proj,
            maturity_years=5.0,
            spot_fx=0.92,
        )

        # Both should be valid numbers
        assert isinstance(basis_1y, float)
        assert isinstance(basis_5y, float)


class TestXCCYCurrencyPairs:
    """Tests for different currency pairs."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_usd_jpy_curves(self, reference_date):
        """Test USD/JPY curve building."""
        result = build_xccy_curves(
            reference_date=reference_date,
            base_ois_rates={"1M": 0.05, "1Y": 0.048, "5Y": 0.04},
            base_swap_rates={"1Y": 0.052, "5Y": 0.045},
            quote_ois_rates={"1M": 0.001, "1Y": 0.003, "5Y": 0.006},
            quote_swap_rates={"1Y": 0.005, "5Y": 0.008},
            xccy_basis_quotes={"1Y": -40, "5Y": -50},
            spot_fx=145.0,
            base_currency="USD",
            quote_currency="JPY",
        )

        fx_basis = result[4]

        assert fx_basis.basis_bps(1.0) == pytest.approx(-40.0, rel=1e-6)
        assert fx_basis.basis_bps(5.0) == pytest.approx(-50.0, rel=1e-6)

    def test_usd_gbp_curves(self, reference_date):
        """Test USD/GBP curve building."""
        result = build_xccy_curves(
            reference_date=reference_date,
            base_ois_rates={"1M": 0.05, "1Y": 0.048, "5Y": 0.04},
            base_swap_rates={"1Y": 0.052, "5Y": 0.045},
            quote_ois_rates={"1M": 0.045, "1Y": 0.048, "5Y": 0.042},
            quote_swap_rates={"1Y": 0.05, "5Y": 0.045},
            xccy_basis_quotes={"1Y": -5, "5Y": -8},
            spot_fx=0.80,
            base_currency="USD",
            quote_currency="GBP",
        )

        fx_basis = result[4]
        assert fx_basis.basis_bps(1.0) == pytest.approx(-5.0, rel=1e-6)
