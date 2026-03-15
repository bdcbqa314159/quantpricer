"""
Tests for tenor basis curve bootstrapping.
"""

import pytest

pytestmark = pytest.mark.rates
from datetime import date
from dateutil.relativedelta import relativedelta

from quantpricer.engine.calibration.curves import (
    TenorBasisQuote,
    bootstrap_tenor_basis_curve,
    build_multi_tenor_curves,
    build_multi_curve,
    MarketQuote,
    MultiCurveBootstrapper,
)
from quantpricer.curves.discount import DiscountCurve
from quantpricer.core.enums import (
    Currency,
    DayCountConvention,
    Compounding,
    InstrumentType,
)


class TestTenorBasisQuote:
    """Tests for TenorBasisQuote class."""

    def test_basic_creation(self):
        """Test basic quote creation."""
        quote = TenorBasisQuote(
            tenor="5Y",
            spread_bps=5.0,
            short_tenor_months=3,
            long_tenor_months=6,
        )
        assert quote.tenor == "5Y"
        assert quote.spread_bps == 5.0
        assert quote.short_tenor_months == 3
        assert quote.long_tenor_months == 6

    def test_spread_property(self):
        """Test spread conversion to decimal."""
        quote = TenorBasisQuote(tenor="5Y", spread_bps=5.0)
        assert quote.spread == 0.0005  # 5bp

    def test_time_property(self):
        """Test time conversion from tenor."""
        quote_5y = TenorBasisQuote(tenor="5Y", spread_bps=5.0)
        assert quote_5y.time == 5.0

        quote_18m = TenorBasisQuote(tenor="18M", spread_bps=3.0)
        assert quote_18m.time == 1.5

    def test_default_tenors(self):
        """Test default short/long tenors."""
        quote = TenorBasisQuote(tenor="2Y", spread_bps=4.0)
        assert quote.short_tenor_months == 3
        assert quote.long_tenor_months == 6


class TestBootstrapTenorBasisCurve:
    """Tests for bootstrap_tenor_basis_curve function."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def discount_curve(self, reference_date):
        """Create OIS discount curve."""
        times = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        zero_rates = [0.045, 0.046, 0.047, 0.048, 0.0485, 0.049, 0.0495, 0.050]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    @pytest.fixture
    def base_projection_curve(self, reference_date):
        """Create 3M projection curve."""
        times = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        zero_rates = [0.0455, 0.0465, 0.0475, 0.0485, 0.049, 0.0495, 0.050, 0.0505]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    @pytest.fixture
    def basis_quotes(self):
        """Create sample basis quotes."""
        return [
            TenorBasisQuote(tenor="1Y", spread_bps=5.0),
            TenorBasisQuote(tenor="2Y", spread_bps=4.5),
            TenorBasisQuote(tenor="3Y", spread_bps=4.0),
            TenorBasisQuote(tenor="5Y", spread_bps=3.5),
        ]

    def test_bootstrap_returns_curve(
        self, reference_date, discount_curve, base_projection_curve, basis_quotes
    ):
        """Test that bootstrap returns a DiscountCurve."""
        curve = bootstrap_tenor_basis_curve(
            reference_date=reference_date,
            discount_curve=discount_curve,
            base_projection_curve=base_projection_curve,
            basis_quotes=basis_quotes,
        )
        assert isinstance(curve, DiscountCurve)

    def test_curve_has_correct_pillars(
        self, reference_date, discount_curve, base_projection_curve, basis_quotes
    ):
        """Test that curve has pillars at quote maturities."""
        curve = bootstrap_tenor_basis_curve(
            reference_date=reference_date,
            discount_curve=discount_curve,
            base_projection_curve=base_projection_curve,
            basis_quotes=basis_quotes,
        )
        # Should have at least as many pillars as quotes
        assert len(curve.times()) >= len(basis_quotes)

    def test_discount_factors_decreasing(
        self, reference_date, discount_curve, base_projection_curve, basis_quotes
    ):
        """Test that discount factors are monotonically decreasing."""
        curve = bootstrap_tenor_basis_curve(
            reference_date=reference_date,
            discount_curve=discount_curve,
            base_projection_curve=base_projection_curve,
            basis_quotes=basis_quotes,
        )
        dfs = curve.discount_factors()
        for i in range(1, len(dfs)):
            assert dfs[i] < dfs[i - 1]

    def test_curve_name(
        self, reference_date, discount_curve, base_projection_curve, basis_quotes
    ):
        """Test that curve has descriptive name."""
        curve = bootstrap_tenor_basis_curve(
            reference_date=reference_date,
            discount_curve=discount_curve,
            base_projection_curve=base_projection_curve,
            basis_quotes=basis_quotes,
        )
        assert "6M" in curve.name  # Default long tenor


class TestBuildMultiTenorCurves:
    """Tests for build_multi_tenor_curves convenience function."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def ois_rates(self):
        return {
            "1W": 0.045,
            "1M": 0.046,
            "3M": 0.047,
            "6M": 0.048,
            "1Y": 0.049,
            "2Y": 0.050,
            "5Y": 0.051,
        }

    @pytest.fixture
    def swap_rates(self):
        return {
            "1Y": 0.052,
            "2Y": 0.053,
            "3Y": 0.054,
            "5Y": 0.055,
        }

    @pytest.fixture
    def basis_spreads(self):
        return {
            "1Y": 5.0,
            "2Y": 4.5,
            "3Y": 4.0,
            "5Y": 3.5,
        }

    def test_returns_three_curves(
        self, reference_date, ois_rates, swap_rates, basis_spreads
    ):
        """Test that function returns three curves."""
        disc, proj_3m, proj_6m = build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
        )
        assert isinstance(disc, DiscountCurve)
        assert isinstance(proj_3m, DiscountCurve)
        assert isinstance(proj_6m, DiscountCurve)

    def test_discount_curve_from_ois(
        self, reference_date, ois_rates, swap_rates, basis_spreads
    ):
        """Test that discount curve is built from OIS rates."""
        disc, proj_3m, proj_6m = build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
        )
        # Discount curve should have pillars from OIS quotes
        assert len(disc.times()) >= 5

    def test_projection_curves_different(
        self, reference_date, ois_rates, swap_rates, basis_spreads
    ):
        """Test that 3M and 6M projection curves are different."""
        disc, proj_3m, proj_6m = build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
        )
        # Forward rates should differ by approximately the basis
        # at least at some maturities
        df_3m_5y = proj_3m.discount_factor_t(5.0)
        df_6m_5y = proj_6m.discount_factor_t(5.0)
        assert df_3m_5y != df_6m_5y

    def test_custom_tenors(
        self, reference_date, ois_rates, swap_rates, basis_spreads
    ):
        """Test building with custom tenor months."""
        disc, proj_1m, proj_3m = build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
            short_tenor_months=1,
            long_tenor_months=3,
        )
        assert "3M" in proj_3m.name


class TestBasisSwapForwardRates:
    """Tests for forward rate relationships in basis curves."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curves(self, reference_date):
        """Build multi-tenor curves for testing."""
        ois_rates = {"1M": 0.045, "6M": 0.046, "1Y": 0.047, "5Y": 0.048}
        swap_rates = {"1Y": 0.049, "2Y": 0.050, "5Y": 0.051}
        basis_spreads = {"1Y": 5.0, "2Y": 4.5, "5Y": 4.0}

        return build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
        )

    def test_forward_rates_reasonable(self, curves):
        """Test that forward rates are in reasonable range."""
        disc, proj_3m, proj_6m = curves

        # Get 3M forward rate for 1Y starting point
        df_1y = proj_3m.discount_factor_t(1.0)
        df_1y_3m = proj_3m.discount_factor_t(1.25)
        fwd_3m = (df_1y / df_1y_3m - 1.0) / 0.25

        # Should be reasonable (between 0 and 20%)
        assert 0.0 < fwd_3m < 0.20

        # Get 6M forward rate for 1Y starting point
        df_1y_6m = proj_6m.discount_factor_t(1.0)
        df_1y_12m = proj_6m.discount_factor_t(1.5)
        fwd_6m = (df_1y_6m / df_1y_12m - 1.0) / 0.5

        assert 0.0 < fwd_6m < 0.20

    def test_basis_relationship(self, curves):
        """Test that forward rates have expected basis relationship."""
        disc, proj_3m, proj_6m = curves

        # At longer maturities, 6M rate should be slightly higher
        # (or the 3M + spread equals 6M flat)
        # This is just a sanity check
        df_3m_5y = proj_3m.discount_factor_t(5.0)
        df_6m_5y = proj_6m.discount_factor_t(5.0)

        # Both should be positive
        assert df_3m_5y > 0
        assert df_6m_5y > 0


class TestIntegrationWithBasisSwapPricer:
    """Integration tests with BasisSwapPricer."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curves(self, reference_date):
        """Build complete curve set."""
        ois_rates = {"1M": 0.045, "6M": 0.046, "1Y": 0.047, "5Y": 0.048}
        swap_rates = {"1Y": 0.049, "2Y": 0.050, "5Y": 0.051}
        basis_spreads = {"1Y": 5.0, "2Y": 4.5, "5Y": 4.0}

        return build_multi_tenor_curves(
            reference_date=reference_date,
            ois_rates=ois_rates,
            short_tenor_swap_rates=swap_rates,
            basis_spreads=basis_spreads,
        )

    def test_price_basis_swap_with_bootstrapped_curves(self, reference_date, curves):
        """Test pricing a basis swap with bootstrapped curves."""
        from quantpricer.products.rates.basis_swap import BasisSwap
        from quantpricer.engine.pricing.rates.vanilla.basis_swap_pricer import BasisSwapPricer

        disc, proj_3m, proj_6m = curves

        # Create a 5Y basis swap at 4bp (close to market)
        swap = BasisSwap.tenor_basis(
            effective_date=reference_date,
            termination_date=reference_date + relativedelta(years=5),
            notional=10_000_000,
            currency=Currency.USD,
            spread_bps=4.0,
        )

        pricer = BasisSwapPricer(swap)
        result = pricer.price(
            discount_curve=disc,
            leg1_projection_curve=proj_3m,
            leg2_projection_curve=proj_6m,
            valuation_date=reference_date,
        )

        # Should get reasonable NPV
        assert isinstance(result.npv, float)
        # Par spread should be close to input basis
        assert abs(result.par_spread_bp - 4.0) < 2.0  # Within 2bp
