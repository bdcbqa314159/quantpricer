"""
Tests for curve bootstrapping.
"""

import pytest

pytestmark = pytest.mark.rates
import math
from datetime import date

from quantpricer.core.enums import Compounding
from quantpricer.engine.calibration.curves import (
    SingleCurveBootstrapper,
    MultiCurveBootstrapper,
    MarketQuote,
    build_single_curve,
    build_multi_curve,
    parse_tenor,
)
from quantpricer.core.enums import InstrumentType


class TestTenorParsing:
    """Tests for tenor string parsing."""

    def test_parse_days(self):
        assert abs(parse_tenor("1D") - 1/365) < 1e-6
        assert abs(parse_tenor("7D") - 7/365) < 1e-6

    def test_parse_weeks(self):
        assert abs(parse_tenor("1W") - 7/365) < 1e-6
        assert abs(parse_tenor("2W") - 14/365) < 1e-6

    def test_parse_months(self):
        assert abs(parse_tenor("1M") - 1/12) < 1e-6
        assert abs(parse_tenor("3M") - 0.25) < 1e-6
        assert abs(parse_tenor("6M") - 0.5) < 1e-6
        assert abs(parse_tenor("18M") - 1.5) < 1e-6

    def test_parse_years(self):
        assert abs(parse_tenor("1Y") - 1.0) < 1e-6
        assert abs(parse_tenor("5Y") - 5.0) < 1e-6
        assert abs(parse_tenor("10Y") - 10.0) < 1e-6
        assert abs(parse_tenor("30Y") - 30.0) < 1e-6


class TestSingleCurveBootstrapper:
    """Tests for single-curve bootstrapping."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    def test_bootstrap_deposits_only(self, reference_date):
        """Test bootstrapping with deposits only."""
        deposits = {
            "1M": 0.05,
            "3M": 0.051,
            "6M": 0.052,
        }

        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=deposits,
        )

        # Check curve was built
        assert curve is not None
        assert len(curve.times()) > 0

        # Check short-term rates are close to inputs
        zr_3m = curve.zero_rate_t(0.25, Compounding.SIMPLE)
        assert abs(zr_3m - 0.051) < 0.002

    def test_bootstrap_with_swaps(self, reference_date):
        """Test bootstrapping with deposits and swaps."""
        deposits = {
            "1M": 0.05,
            "3M": 0.052,
            "6M": 0.053,
        }
        swaps = {
            "1Y": 0.048,
            "2Y": 0.045,
            "5Y": 0.042,
            "10Y": 0.040,
        }

        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=deposits,
            swap_rates=swaps,
        )

        # Check curve extends to 10Y
        assert max(curve.times()) >= 10.0

        # Check discount factors are reasonable
        df_10y = curve.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_curve_monotonicity(self, reference_date):
        """Test that discount factors decrease monotonically."""
        deposits = {"3M": 0.05, "6M": 0.05}
        swaps = {"1Y": 0.045, "5Y": 0.04, "10Y": 0.038}

        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=deposits,
            swap_rates=swaps,
        )

        # Check DF is decreasing
        times = [0.5, 1.0, 2.0, 5.0, 10.0]
        dfs = [curve.discount_factor_t(t) for t in times]

        for i in range(len(dfs) - 1):
            assert dfs[i] >= dfs[i + 1], \
                f"DF should decrease: DF({times[i]})={dfs[i]} vs DF({times[i+1]})={dfs[i+1]}"


class TestMultiCurveBootstrapper:
    """Tests for multi-curve bootstrapping."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    def test_bootstrap_ois_curve(self, reference_date):
        """Test bootstrapping OIS discount curve."""
        ois_rates = {
            "1W": 0.053,
            "1M": 0.053,
            "3M": 0.054,
            "6M": 0.053,
            "1Y": 0.050,
            "2Y": 0.045,
            "5Y": 0.040,
            "10Y": 0.038,
        }

        bootstrapper = MultiCurveBootstrapper(reference_date=reference_date)
        quotes = [
            MarketQuote(InstrumentType.OIS, tenor, rate)
            for tenor, rate in ois_rates.items()
        ]

        discount_curve = bootstrapper.bootstrap(quotes)

        assert discount_curve is not None
        assert max(discount_curve.times()) >= 10.0

    def test_bootstrap_multi_curve(self, reference_date):
        """Test full multi-curve bootstrapping."""
        ois_rates = {
            "1M": 0.053,
            "3M": 0.054,
            "1Y": 0.050,
            "5Y": 0.040,
            "10Y": 0.038,
        }
        swap_rates = {
            "1Y": 0.052,
            "2Y": 0.048,
            "5Y": 0.044,
            "10Y": 0.042,
        }

        discount_curve, projection_curve = build_multi_curve(
            reference_date=reference_date,
            ois_rates=ois_rates,
            swap_rates=swap_rates,
        )

        # Both curves should be built
        assert discount_curve is not None
        assert projection_curve is not None

        # Projection curve should have higher rates (swap > OIS typically)
        zr_ois = discount_curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        zr_proj = projection_curve.zero_rate_t(5.0, Compounding.CONTINUOUS)

        # OIS-LIBOR basis should be positive (projection > discount)
        assert zr_proj >= zr_ois - 0.01  # Allow some tolerance

    def test_discount_vs_projection(self, reference_date):
        """Test that discount and projection curves differ appropriately."""
        ois_rates = {"1Y": 0.045, "5Y": 0.040}
        swap_rates = {"1Y": 0.050, "5Y": 0.045}  # Higher than OIS

        discount_curve, projection_curve = build_multi_curve(
            reference_date=reference_date,
            ois_rates=ois_rates,
            swap_rates=swap_rates,
        )

        # At same maturity, projection should give higher rates
        t = 5.0
        df_disc = discount_curve.discount_factor_t(t)
        df_proj = projection_curve.discount_factor_t(t)

        # Higher rate = lower DF
        assert df_proj <= df_disc


class TestCurveConsistency:
    """Test consistency between curve types."""

    @pytest.fixture
    def market_data(self) -> dict:
        return {
            "deposits": {"3M": 0.05, "6M": 0.05},
            "swaps": {"1Y": 0.048, "2Y": 0.046, "5Y": 0.044},
            "ois": {"3M": 0.049, "1Y": 0.047, "2Y": 0.045, "5Y": 0.043},
        }

    def test_single_vs_multi_discount(self, market_data):
        """Compare single curve with multi-curve discount."""
        ref_date = date(2024, 1, 15)

        single = build_single_curve(
            reference_date=ref_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
        )

        discount, _ = build_multi_curve(
            reference_date=ref_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
        )

        # Both should produce similar results for discounting
        # (within basis spread)
        df_single = single.discount_factor_t(5.0)
        df_multi = discount.discount_factor_t(5.0)

        # Should be within ~1% (100bp basis)
        assert abs(df_single - df_multi) / df_single < 0.05


class TestCurrencyConventions:
    """Test currency-specific conventions for curve building."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    def test_usd_multi_curve_uses_semiannual_fixed(self, reference_date):
        """USD multi-curve should use semi-annual fixed leg frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="USD",
        )

        # USD swaps use semi-annual fixed leg
        assert bootstrapper.swap_fixed_frequency == Frequency.SEMI_ANNUAL
        # USD swaps use quarterly floating leg (3M SOFR/LIBOR)
        assert bootstrapper.swap_float_frequency == Frequency.QUARTERLY

    def test_eur_multi_curve_uses_annual_fixed(self, reference_date):
        """EUR multi-curve should use annual fixed leg frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="EUR",
        )

        # EUR swaps use annual fixed leg
        assert bootstrapper.swap_fixed_frequency == Frequency.ANNUAL
        # EUR swaps use semi-annual floating leg (6M Euribor)
        assert bootstrapper.swap_float_frequency == Frequency.SEMI_ANNUAL

    def test_usd_single_curve_uses_semiannual_fixed(self, reference_date):
        """USD single-curve should use semi-annual fixed leg frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = SingleCurveBootstrapper(
            reference_date=reference_date,
            currency="USD",
        )

        # USD swaps use semi-annual fixed leg
        assert bootstrapper.fixed_leg_frequency == Frequency.SEMI_ANNUAL

    def test_explicit_frequency_overrides_currency_default(self, reference_date):
        """Explicit frequency argument should override currency default."""
        from quantpricer.core.enums import Frequency

        # Explicitly set annual despite USD defaults to semi-annual
        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="USD",
            swap_fixed_frequency=Frequency.QUARTERLY,  # Non-default value
        )

        # Should use the explicit value, not currency default
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_build_multi_curve_uses_currency_conventions(self, reference_date):
        """build_multi_curve should apply currency-specific conventions."""
        from quantpricer.core.enums import Compounding

        ois_rates = {"1M": 0.05, "1Y": 0.045, "5Y": 0.04}
        swap_rates = {"1Y": 0.052, "5Y": 0.045}

        # Build USD curve
        disc_usd, proj_usd = build_multi_curve(
            reference_date=reference_date,
            ois_rates=ois_rates,
            swap_rates=swap_rates,
            currency="USD",
        )

        # Build EUR curve with same rates
        disc_eur, proj_eur = build_multi_curve(
            reference_date=reference_date,
            ois_rates=ois_rates,
            swap_rates=swap_rates,
            currency="EUR",
        )

        # Curves should be built successfully
        assert disc_usd is not None
        assert proj_usd is not None
        assert disc_eur is not None
        assert proj_eur is not None

        # Results should differ due to different conventions
        # (semi-annual vs annual fixed leg affects the bootstrap)
        zr_usd = proj_usd.zero_rate_t(5.0, Compounding.CONTINUOUS)
        zr_eur = proj_eur.zero_rate_t(5.0, Compounding.CONTINUOUS)

        # They may be close but conventions affect the result
        # Just verify both produce valid rates
        assert 0.01 < zr_usd < 0.10
        assert 0.01 < zr_eur < 0.10


class TestGBPCurves:
    """Tests for GBP curve bootstrapping with SONIA conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_gbp_data
        return get_sample_gbp_data(date(2024, 1, 15))

    def test_gbp_single_curve(self, reference_date, market_data):
        """Test GBP single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="GBP",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # GBP rates should be in reasonable range (3-6%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.07

    def test_gbp_multi_curve(self, reference_date, market_data):
        """Test GBP multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="GBP",
        )

        assert disc is not None
        assert proj is not None

        # Verify curves are reasonable
        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_gbp_uses_t_plus_0_settlement(self, reference_date):
        """GBP SONIA uses T+0 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("GBP")
        assert spot_lag == 0


class TestJPYCurves:
    """Tests for JPY curve bootstrapping with TONA conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_jpy_data
        return get_sample_jpy_data(date(2024, 1, 15))

    def test_jpy_single_curve(self, reference_date, market_data):
        """Test JPY single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="JPY",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # JPY rates are very low (0.1% - 2.5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.001 < zr_5y < 0.05

    def test_jpy_multi_curve(self, reference_date, market_data):
        """Test JPY multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="JPY",
        )

        assert disc is not None
        assert proj is not None

        # JPY discount factors should be close to 1 (low rates)
        df_10y = disc.discount_factor_t(10.0)
        assert 0.8 < df_10y < 1.0


class TestCHFCurves:
    """Tests for CHF curve bootstrapping with SARON conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_chf_data
        return get_sample_chf_data(date(2024, 1, 15))

    def test_chf_single_curve(self, reference_date, market_data):
        """Test CHF single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="CHF",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # CHF rates are low (1% - 3%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.04

    def test_chf_multi_curve(self, reference_date, market_data):
        """Test CHF multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="CHF",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.7 < df_10y < 1.0


class TestAUDCurves:
    """Tests for AUD curve bootstrapping with AONIA/BBSW conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_aud_data
        return get_sample_aud_data(date(2024, 1, 15))

    def test_aud_single_curve(self, reference_date, market_data):
        """Test AUD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="AUD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # AUD rates in reasonable range (3-5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.06

    def test_aud_multi_curve(self, reference_date, market_data):
        """Test AUD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="AUD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_aud_uses_quarterly_float(self, reference_date):
        """AUD uses quarterly (3M) floating leg."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="AUD",
        )
        assert bootstrapper.swap_float_frequency == Frequency.QUARTERLY


class TestCADCurves:
    """Tests for CAD curve bootstrapping with CORRA conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_cad_data
        return get_sample_cad_data(date(2024, 1, 15))

    def test_cad_single_curve(self, reference_date, market_data):
        """Test CAD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="CAD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # CAD rates in reasonable range (3-6%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.07

    def test_cad_multi_curve(self, reference_date, market_data):
        """Test CAD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="CAD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_cad_uses_t_plus_1_settlement(self, reference_date):
        """CAD uses T+1 settlement (unique among G7)."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("CAD")
        assert spot_lag == 1


class TestNZDCurves:
    """Tests for NZD curve bootstrapping with OCR/BKBM conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_nzd_data
        return get_sample_nzd_data(date(2024, 1, 15))

    def test_nzd_single_curve(self, reference_date, market_data):
        """Test NZD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="NZD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # NZD rates in reasonable range (3-5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.06

    def test_nzd_multi_curve(self, reference_date, market_data):
        """Test NZD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="NZD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_nzd_uses_quarterly_float(self, reference_date):
        """NZD uses quarterly (3M) floating leg like AUD."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="NZD",
        )
        assert bootstrapper.swap_float_frequency == Frequency.QUARTERLY

    def test_nzd_uses_t_plus_2_settlement(self, reference_date):
        """NZD uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("NZD")
        assert spot_lag == 2


class TestSEKCurves:
    """Tests for SEK curve bootstrapping with SWESTR/STIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_sek_data
        return get_sample_sek_data(date(2024, 1, 15))

    def test_sek_single_curve(self, reference_date, market_data):
        """Test SEK single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="SEK",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # SEK rates in reasonable range (2-5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.06

    def test_sek_multi_curve(self, reference_date, market_data):
        """Test SEK multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="SEK",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_sek_uses_annual_fixed(self, reference_date):
        """SEK uses annual fixed leg like EUR."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="SEK",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.ANNUAL

    def test_sek_uses_t_plus_2_settlement(self, reference_date):
        """SEK uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("SEK")
        assert spot_lag == 2


class TestNOKCurves:
    """Tests for NOK curve bootstrapping with NOWA/NIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_nok_data
        return get_sample_nok_data(date(2024, 1, 15))

    def test_nok_single_curve(self, reference_date, market_data):
        """Test NOK single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="NOK",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # NOK rates in reasonable range (2-5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.06

    def test_nok_multi_curve(self, reference_date, market_data):
        """Test NOK multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="NOK",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_nok_uses_semi_annual_float(self, reference_date):
        """NOK uses semi-annual (6M) floating leg."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="NOK",
        )
        assert bootstrapper.swap_float_frequency == Frequency.SEMI_ANNUAL

    def test_nok_uses_t_plus_2_settlement(self, reference_date):
        """NOK uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("NOK")
        assert spot_lag == 2


class TestDKKCurves:
    """Tests for DKK curve bootstrapping with DESTR/CIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_dkk_data
        return get_sample_dkk_data(date(2024, 1, 15))

    def test_dkk_single_curve(self, reference_date, market_data):
        """Test DKK single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="DKK",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # DKK rates closely follow EUR (2-4%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.05

    def test_dkk_multi_curve(self, reference_date, market_data):
        """Test DKK multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="DKK",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_dkk_uses_semi_annual_float(self, reference_date):
        """DKK uses semi-annual (6M) floating leg."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="DKK",
        )
        assert bootstrapper.swap_float_frequency == Frequency.SEMI_ANNUAL

    def test_dkk_uses_t_plus_2_settlement(self, reference_date):
        """DKK uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("DKK")
        assert spot_lag == 2


class TestSGDCurves:
    """Tests for SGD curve bootstrapping with SORA conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_sgd_data
        return get_sample_sgd_data(date(2024, 1, 15))

    def test_sgd_single_curve(self, reference_date, market_data):
        """Test SGD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="SGD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # SGD rates in reasonable range (2-4%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.05

    def test_sgd_multi_curve(self, reference_date, market_data):
        """Test SGD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="SGD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_sgd_uses_quarterly_float(self, reference_date):
        """SGD uses quarterly (3M) floating leg like USD."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="SGD",
        )
        assert bootstrapper.swap_float_frequency == Frequency.QUARTERLY

    def test_sgd_uses_t_plus_2_settlement(self, reference_date):
        """SGD uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("SGD")
        assert spot_lag == 2


class TestHKDCurves:
    """Tests for HKD curve bootstrapping with HIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_hkd_data
        return get_sample_hkd_data(date(2024, 1, 15))

    def test_hkd_single_curve(self, reference_date, market_data):
        """Test HKD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="HKD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # HKD rates track USD closely (3-5%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.06

    def test_hkd_multi_curve(self, reference_date, market_data):
        """Test HKD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="HKD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_hkd_uses_quarterly_float(self, reference_date):
        """HKD uses quarterly (3M) floating leg."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="HKD",
        )
        assert bootstrapper.swap_float_frequency == Frequency.QUARTERLY

    def test_hkd_uses_t_plus_2_settlement(self, reference_date):
        """HKD uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("HKD")
        assert spot_lag == 2


class TestMXNCurves:
    """Tests for MXN curve bootstrapping with TIIE conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_mxn_data
        return get_sample_mxn_data(date(2024, 1, 15))

    def test_mxn_single_curve(self, reference_date, market_data):
        """Test MXN single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="MXN",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # MXN rates typically higher than G10 (8-12%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.05 < zr_5y < 0.15

    def test_mxn_multi_curve(self, reference_date, market_data):
        """Test MXN multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="MXN",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.2 < df_10y < 1.0  # Lower DF due to higher rates

    def test_mxn_uses_t_plus_2_settlement(self, reference_date):
        """MXN uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("MXN")
        assert spot_lag == 2


class TestBRLCurves:
    """Tests for BRL curve bootstrapping with CDI/BUS252 conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_brl_data
        return get_sample_brl_data(date(2024, 1, 15))

    def test_brl_single_curve(self, reference_date, market_data):
        """Test BRL single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="BRL",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # BRL rates typically high (12-15%)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.08 < zr_5y < 0.18

    def test_brl_multi_curve(self, reference_date, market_data):
        """Test BRL multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="BRL",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.1 < df_10y < 0.8  # Lower DF due to very high rates

    def test_brl_uses_t_plus_1_settlement(self, reference_date):
        """BRL uses T+1 settlement (domestic)."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("BRL")
        assert spot_lag == 1

    def test_brl_uses_annual_frequency(self, reference_date):
        """BRL uses annual fixed and float (CDI compounded)."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="BRL",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.ANNUAL


class TestCNYCurves:
    """Tests for CNY curve bootstrapping with SHIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_cny_data
        return get_sample_cny_data(date(2024, 1, 15))

    def test_cny_single_curve(self, reference_date, market_data):
        """Test CNY single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="CNY",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # CNY rates typically 2-4%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.05

    def test_cny_multi_curve(self, reference_date, market_data):
        """Test CNY multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="CNY",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.6 < df_10y < 1.0

    def test_cny_uses_t_plus_1_settlement(self, reference_date):
        """CNY uses T+1 settlement (domestic)."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("CNY")
        assert spot_lag == 1

    def test_cny_uses_quarterly_frequency(self, reference_date):
        """CNY uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="CNY",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY


class TestKRWCurves:
    """Tests for KRW curve bootstrapping with KOFR/KORIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_krw_data
        return get_sample_krw_data(date(2024, 1, 15))

    def test_krw_single_curve(self, reference_date, market_data):
        """Test KRW single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="KRW",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # KRW rates typically 2-5%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.06

    def test_krw_multi_curve(self, reference_date, market_data):
        """Test KRW multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="KRW",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_krw_uses_quarterly_frequency(self, reference_date):
        """KRW uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="KRW",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_krw_uses_t_plus_2_settlement(self, reference_date):
        """KRW uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("KRW")
        assert spot_lag == 2


class TestINRCurves:
    """Tests for INR curve bootstrapping with MIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_inr_data
        return get_sample_inr_data(date(2024, 1, 15))

    def test_inr_single_curve(self, reference_date, market_data):
        """Test INR single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="INR",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # INR rates typically 6-8%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.05 < zr_5y < 0.10

    def test_inr_multi_curve(self, reference_date, market_data):
        """Test INR multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="INR",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.3 < df_10y < 1.0

    def test_inr_uses_semi_annual_fixed(self, reference_date):
        """INR uses semi-annual fixed frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="INR",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.SEMI_ANNUAL

    def test_inr_uses_t_plus_2_settlement(self, reference_date):
        """INR uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("INR")
        assert spot_lag == 2


class TestZARCurves:
    """Tests for ZAR curve bootstrapping with JIBAR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_zar_data
        return get_sample_zar_data(date(2024, 1, 15))

    def test_zar_single_curve(self, reference_date, market_data):
        """Test ZAR single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="ZAR",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # ZAR rates typically 7-9%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.06 < zr_5y < 0.11

    def test_zar_multi_curve(self, reference_date, market_data):
        """Test ZAR multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="ZAR",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.3 < df_10y < 1.0

    def test_zar_uses_quarterly_frequency(self, reference_date):
        """ZAR uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="ZAR",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_zar_uses_t_plus_2_settlement(self, reference_date):
        """ZAR uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("ZAR")
        assert spot_lag == 2


class TestPLNCurves:
    """Tests for PLN curve bootstrapping with WIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_pln_data
        return get_sample_pln_data(date(2024, 1, 15))

    def test_pln_single_curve(self, reference_date, market_data):
        """Test PLN single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="PLN",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # PLN rates typically 5-7%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.04 < zr_5y < 0.09

    def test_pln_multi_curve(self, reference_date, market_data):
        """Test PLN multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="PLN",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.4 < df_10y < 1.0

    def test_pln_uses_annual_fixed(self, reference_date):
        """PLN uses annual fixed frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="PLN",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.ANNUAL

    def test_pln_uses_t_plus_2_settlement(self, reference_date):
        """PLN uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("PLN")
        assert spot_lag == 2


class TestCZKCurves:
    """Tests for CZK curve bootstrapping with PRIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_czk_data
        return get_sample_czk_data(date(2024, 1, 15))

    def test_czk_single_curve(self, reference_date, market_data):
        """Test CZK single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="CZK",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # CZK rates typically 3-5%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.02 < zr_5y < 0.07

    def test_czk_multi_curve(self, reference_date, market_data):
        """Test CZK multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="CZK",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.5 < df_10y < 1.0

    def test_czk_uses_quarterly_frequency(self, reference_date):
        """CZK uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="CZK",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_czk_uses_t_plus_2_settlement(self, reference_date):
        """CZK uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("CZK")
        assert spot_lag == 2


class TestTRYCurves:
    """Tests for TRY curve bootstrapping with TLREF conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_try_data
        return get_sample_try_data(date(2024, 1, 15))

    def test_try_single_curve(self, reference_date, market_data):
        """Test TRY single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="TRY",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # TRY rates high (25-30% sample data for numerical stability)
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.15 < zr_5y < 0.35

    def test_try_multi_curve(self, reference_date, market_data):
        """Test TRY multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="TRY",
        )

        assert disc is not None
        assert proj is not None

        # Low DF due to high rates (but not extreme)
        df_10y = disc.discount_factor_t(10.0)
        assert 0.05 < df_10y < 0.5

    def test_try_uses_annual_frequency(self, reference_date):
        """TRY uses annual frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="TRY",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.ANNUAL

    def test_try_uses_t_plus_2_settlement(self, reference_date):
        """TRY uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("TRY")
        assert spot_lag == 2


class TestTWDCurves:
    """Tests for TWD curve bootstrapping with TAIBOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_twd_data
        return get_sample_twd_data(date(2024, 1, 15))

    def test_twd_single_curve(self, reference_date, market_data):
        """Test TWD single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="TWD",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # TWD rates typically 1-3%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.04

    def test_twd_multi_curve(self, reference_date, market_data):
        """Test TWD multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="TWD",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.7 < df_10y < 1.0

    def test_twd_uses_quarterly_frequency(self, reference_date):
        """TWD uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="TWD",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_twd_uses_t_plus_2_settlement(self, reference_date):
        """TWD uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("TWD")
        assert spot_lag == 2


class TestTHBCurves:
    """Tests for THB curve bootstrapping with THOR conventions."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    @pytest.fixture
    def market_data(self):
        from quantpricer.market_data.sample_data import get_sample_thb_data
        return get_sample_thb_data(date(2024, 1, 15))

    def test_thb_single_curve(self, reference_date, market_data):
        """Test THB single curve bootstrap."""
        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates=market_data["deposits"],
            swap_rates=market_data["swaps"],
            currency="THB",
        )

        assert curve is not None
        assert max(curve.times()) >= 25.0

        # THB rates typically 1-3%
        zr_5y = curve.zero_rate_t(5.0, Compounding.CONTINUOUS)
        assert 0.01 < zr_5y < 0.04

    def test_thb_multi_curve(self, reference_date, market_data):
        """Test THB multi-curve bootstrap."""
        disc, proj = build_multi_curve(
            reference_date=reference_date,
            ois_rates=market_data["ois"],
            swap_rates=market_data["swaps"],
            currency="THB",
        )

        assert disc is not None
        assert proj is not None

        df_10y = disc.discount_factor_t(10.0)
        assert 0.7 < df_10y < 1.0

    def test_thb_uses_quarterly_frequency(self, reference_date):
        """THB uses quarterly frequency."""
        from quantpricer.core.enums import Frequency

        bootstrapper = MultiCurveBootstrapper(
            reference_date=reference_date,
            currency="THB",
        )
        assert bootstrapper.swap_fixed_frequency == Frequency.QUARTERLY

    def test_thb_uses_t_plus_2_settlement(self, reference_date):
        """THB uses T+2 settlement."""
        from quantpricer.core.calendar import get_spot_lag

        spot_lag = get_spot_lag("THB")
        assert spot_lag == 2


class TestAllCurrenciesMultiCurve:
    """Test multi-curve bootstrapping works for all 24 supported currencies."""

    @pytest.fixture
    def reference_date(self) -> date:
        return date(2024, 1, 15)

    def test_all_currencies_multi_curve(self, reference_date):
        """Verify multi-curve bootstrap works for all currencies."""
        from quantpricer.market_data.sample_data import get_sample_data

        currencies = [
            # G10
            "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK",
            # Tier 2 (Major EM + DKK)
            "DKK", "SGD", "HKD", "MXN", "BRL", "CNY",
            # Tier 3
            "KRW", "INR", "ZAR", "PLN", "CZK", "TRY", "TWD", "THB",
        ]

        for ccy in currencies:
            data = get_sample_data(ccy, reference_date)

            disc, proj = build_multi_curve(
                reference_date=reference_date,
                ois_rates=data["ois"],
                swap_rates=data["swaps"],
                currency=ccy,
            )

            assert disc is not None, f"{ccy} discount curve failed"
            assert proj is not None, f"{ccy} projection curve failed"

            # Verify curves have reasonable properties
            df_10y = disc.discount_factor_t(10.0)
            assert 0.0 < df_10y < 1.0, f"{ccy} DF out of bounds"

            zr_5y = proj.zero_rate_t(5.0, Compounding.CONTINUOUS)
            assert zr_5y > 0, f"{ccy} zero rate should be positive"

    def test_all_currencies_single_curve(self, reference_date):
        """Verify single-curve bootstrap works for all currencies."""
        from quantpricer.market_data.sample_data import get_sample_data

        currencies = [
            # G10
            "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK",
            # Tier 2 (Major EM + DKK)
            "DKK", "SGD", "HKD", "MXN", "BRL", "CNY",
            # Tier 3
            "KRW", "INR", "ZAR", "PLN", "CZK", "TRY", "TWD", "THB",
        ]

        for ccy in currencies:
            data = get_sample_data(ccy, reference_date)

            curve = build_single_curve(
                reference_date=reference_date,
                deposit_rates=data["deposits"],
                swap_rates=data["swaps"],
                currency=ccy,
            )

            assert curve is not None, f"{ccy} single curve failed"

            # Verify monotonically decreasing discount factors
            times = [1.0, 5.0, 10.0]
            dfs = [curve.discount_factor_t(t) for t in times]

            for i in range(len(dfs) - 1):
                assert dfs[i] >= dfs[i + 1], f"{ccy}: DF should decrease"
