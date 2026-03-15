"""
Tests for synthetic instrument construction.

Validates the implementation of Ametrano-Bianchetti Section 5:
Synthetic deposits and FRAs from OIS + basis spreads.
"""

import pytest
import numpy as np

pytestmark = pytest.mark.rates
from datetime import date

from quantpricer.engine.calibration.curves import (
    BasisSpreadModel,
    SyntheticQuote,
    SyntheticInstrumentFactory,
    synthetic_deposit_rate,
    synthetic_fra_rate,
    calibrate_basis_spread_polynomial,
    MarketQuote,
    build_single_curve,
)
from quantpricer.curves.discount import DiscountCurve
from quantpricer.core.enums import (
    Currency,
    Compounding,
    InstrumentType,
)


class TestBasisSpreadModel:
    """Tests for BasisSpreadModel polynomial basis spread."""

    def test_flat_spread(self):
        """Test constant (flat) spread model."""
        model = BasisSpreadModel(alpha=0.0015)  # 15 bps

        # Spread should be constant
        assert model.spread(1.0) == 0.0015
        assert model.spread(5.0) == 0.0015
        assert model.spread(10.0) == 0.0015

    def test_linear_spread(self):
        """Test linear spread model: Δ(T) = α + β·T."""
        model = BasisSpreadModel(alpha=0.001, beta=0.0001)

        # At T=0: spread = 0.001
        assert model.spread(0.0) == 0.001

        # At T=1: spread = 0.001 + 0.0001 = 0.0011
        assert model.spread(1.0) == pytest.approx(0.0011)

        # At T=5: spread = 0.001 + 0.0005 = 0.0015
        assert model.spread(5.0) == pytest.approx(0.0015)

    def test_quadratic_spread(self):
        """Test quadratic spread model: Δ(T) = α + β·T + γ·T²/2."""
        model = BasisSpreadModel(alpha=0.001, beta=0.0001, gamma=0.00001)

        # At T=2: spread = 0.001 + 0.0002 + 0.00001*4/2 = 0.00122
        expected = 0.001 + 0.0001 * 2 + 0.5 * 0.00001 * 4
        assert model.spread(2.0) == pytest.approx(expected)

    def test_custom_function(self):
        """Test custom spread function."""
        custom_fn = lambda t: 0.001 * np.exp(-0.1 * t)
        model = BasisSpreadModel(custom_func=custom_fn)

        assert model.spread(0.0) == pytest.approx(0.001)
        assert model.spread(10.0) == pytest.approx(0.001 * np.exp(-1.0))

    def test_forward_spread_flat(self):
        """Test forward spread for flat model."""
        model = BasisSpreadModel(alpha=0.0015)

        # Flat spread: forward spread equals spot spread
        fwd = model.forward_spread(1.0, 2.0)
        assert fwd == pytest.approx(0.0015)

    def test_forward_spread_linear(self):
        """Test forward spread for linear model."""
        model = BasisSpreadModel(alpha=0.001, beta=0.0002)

        # Forward spread = integral average over [t1, t2]
        # ∫(α + βu)du from 1 to 2 / (2-1) = α + β*(1+2)/2 = α + 1.5β
        expected = 0.001 + 0.0002 * 1.5
        fwd = model.forward_spread(1.0, 2.0)
        assert fwd == pytest.approx(expected)

    def test_forward_spread_zero_period(self):
        """Test forward spread for zero-length period returns spot spread."""
        model = BasisSpreadModel(alpha=0.001, beta=0.0002)

        fwd = model.forward_spread(1.0, 1.0)
        assert fwd == pytest.approx(model.spread(1.0))

    def test_from_market_quotes_single(self):
        """Test calibration from single market quote."""
        quotes = {"5Y": 0.0015}
        model = BasisSpreadModel.from_market_quotes(quotes)

        assert model.alpha == pytest.approx(0.0015)
        assert model.beta == 0.0
        assert model.gamma == 0.0

    def test_from_market_quotes_two(self):
        """Test calibration from two market quotes (linear fit)."""
        quotes = {"2Y": 0.0010, "5Y": 0.0016}
        model = BasisSpreadModel.from_market_quotes(quotes)

        # Should fit linearly
        assert model.spread(2.0) == pytest.approx(0.0010, rel=0.01)
        assert model.spread(5.0) == pytest.approx(0.0016, rel=0.01)

    def test_from_market_quotes_three(self):
        """Test calibration from three market quotes (quadratic fit)."""
        quotes = {"1Y": 0.0020, "3Y": 0.0015, "5Y": 0.0012}
        model = BasisSpreadModel.from_market_quotes(quotes)

        # Should fit quadratically
        assert model.spread(1.0) == pytest.approx(0.0020, rel=0.05)
        assert model.spread(3.0) == pytest.approx(0.0015, rel=0.05)
        assert model.spread(5.0) == pytest.approx(0.0012, rel=0.05)

    def test_from_market_quotes_empty(self):
        """Test calibration from empty quotes returns zero spread."""
        model = BasisSpreadModel.from_market_quotes({})
        assert model.spread(5.0) == 0.0


class TestSyntheticQuote:
    """Tests for SyntheticQuote dataclass."""

    def test_creation(self):
        """Test basic quote creation."""
        quote = SyntheticQuote(
            tenor="3M",
            rate=0.052,
            ois_rate=0.050,
            basis_spread=0.002,
            instrument_type=InstrumentType.DEPOSIT,
            underlying_tenor="3M",
        )

        assert quote.tenor == "3M"
        assert quote.rate == 0.052
        assert quote.ois_rate == 0.050
        assert quote.basis_spread == 0.002

    def test_to_market_quote(self):
        """Test conversion to MarketQuote."""
        synth = SyntheticQuote(
            tenor="6M",
            rate=0.055,
            ois_rate=0.053,
            basis_spread=0.002,
            instrument_type=InstrumentType.DEPOSIT,
            underlying_tenor="6M",
        )

        mq = synth.to_market_quote()

        assert isinstance(mq, MarketQuote)
        assert mq.tenor == "6M"
        assert mq.rate == 0.055
        assert mq.instrument_type == InstrumentType.DEPOSIT


class TestSyntheticInstrumentFactory:
    """Tests for SyntheticInstrumentFactory."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def ois_curve(self, reference_date):
        """Build OIS discount curve."""
        times = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        zero_rates = [0.045, 0.046, 0.047, 0.048, 0.049, 0.050]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    @pytest.fixture
    def factory_flat(self, ois_curve):
        """Factory with flat basis spreads."""
        return SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_spreads={"3M": 0.0015, "6M": 0.0020},
        )

    @pytest.fixture
    def factory_models(self, ois_curve):
        """Factory with polynomial basis models."""
        models = {
            "3M": BasisSpreadModel(alpha=0.0015, beta=0.0001),
            "6M": BasisSpreadModel(alpha=0.0020, beta=0.0001),
        }
        return SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_models=models,
        )

    def test_synthetic_deposit_flat(self, factory_flat, ois_curve):
        """Test synthetic deposit with flat spread."""
        synth = factory_flat.synthetic_deposit("3M")

        # OIS rate at 3M
        ois_rate = ois_curve.zero_rate_t(0.25)

        assert synth.instrument_type == InstrumentType.DEPOSIT
        assert synth.tenor == "3M"
        assert synth.ois_rate == pytest.approx(ois_rate)
        assert synth.basis_spread == pytest.approx(0.0015)
        assert synth.rate == pytest.approx(ois_rate + 0.0015)

    def test_synthetic_deposit_with_model(self, factory_models, ois_curve):
        """Test synthetic deposit with polynomial basis model."""
        synth = factory_models.synthetic_deposit("6M", underlying_tenor="3M")

        # Spread at 0.5Y from 3M model: α + β*0.5 = 0.0015 + 0.00005
        expected_spread = 0.0015 + 0.0001 * 0.5

        assert synth.basis_spread == pytest.approx(expected_spread)

    def test_synthetic_fra(self, factory_flat, ois_curve):
        """Test synthetic FRA construction."""
        synth = factory_flat.synthetic_fra("3M", "6M")

        # OIS forward rate from 3M to 6M
        ois_fwd = ois_curve.forward_rate_t(0.25, 0.5)

        assert synth.instrument_type == InstrumentType.FRA
        assert synth.tenor == "3x6"  # 3M x 6M notation
        assert synth.ois_rate == pytest.approx(ois_fwd)
        assert synth.underlying_tenor == "3M"  # Inferred from period

    def test_synthetic_fra_invalid_tenors(self, factory_flat):
        """Test FRA creation with invalid tenors raises error."""
        with pytest.raises(ValueError, match="End tenor must be after start"):
            factory_flat.synthetic_fra("6M", "3M")  # End before start

    def test_synthetic_fra_strip(self, factory_flat):
        """Test creation of FRA strip."""
        strip = factory_flat.create_synthetic_fra_strip("3M", max_maturity="1Y")

        # Should have: 3x6, 6x9, 9x12
        assert len(strip) == 3
        assert strip[0].tenor == "3x6"
        assert strip[1].tenor == "6x9"
        assert strip[2].tenor == "9x12"

    def test_fill_curve_gaps(self, factory_flat):
        """Test filling gaps in quote list with synthetics."""
        existing = [
            MarketQuote(tenor="1M", rate=0.045, instrument_type=InstrumentType.DEPOSIT),
            MarketQuote(tenor="1Y", rate=0.050, instrument_type=InstrumentType.SWAP),
        ]

        target_tenors = ["1M", "3M", "6M", "1Y"]
        result = factory_flat.fill_curve_gaps(
            existing_quotes=existing,
            target_tenors=target_tenors,
            underlying_tenor="3M",
        )

        # Should have 4 quotes total
        assert len(result) == 4

        # 3M and 6M should be synthetic
        tenors = [q.tenor for q in result]
        assert "3M" in tenors
        assert "6M" in tenors

    def test_get_basis_spread_fallback(self, factory_flat):
        """Test basis spread fallback to nearest tenor."""
        # 1M not directly available, should use nearest (3M)
        spread = factory_flat.get_basis_spread("1M", 0.5)
        assert spread == pytest.approx(0.0015)  # 3M spread

    def test_add_basis_model(self, factory_flat):
        """Test adding a basis model after construction."""
        model_1m = BasisSpreadModel(alpha=0.0010)
        factory_flat.add_basis_model("1M", model_1m)

        spread = factory_flat.get_basis_spread("1M", 0.5)
        assert spread == pytest.approx(0.0010)


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_synthetic_deposit_rate(self):
        """Test synthetic_deposit_rate function."""
        ois_rate = 0.045
        basis = 0.0015

        synth_rate = synthetic_deposit_rate(ois_rate, basis)
        assert synth_rate == pytest.approx(0.0465)

    def test_synthetic_fra_rate(self):
        """Test synthetic_fra_rate function."""
        ois_forward = 0.048
        basis = 0.0020

        synth_rate = synthetic_fra_rate(ois_forward, basis)
        assert synth_rate == pytest.approx(0.050)

    def test_calibrate_basis_spread_polynomial(self):
        """Test calibrate_basis_spread_polynomial function."""
        quotes = {"2Y": 0.0015, "5Y": 0.0012, "10Y": 0.0010}

        model = calibrate_basis_spread_polynomial(quotes, degree=2)

        # Should fit the quotes
        assert model.spread(2.0) == pytest.approx(0.0015, rel=0.05)
        assert model.spread(5.0) == pytest.approx(0.0012, rel=0.05)
        assert model.spread(10.0) == pytest.approx(0.0010, rel=0.05)


class TestAmetranoBianchettiFormulas:
    """Tests validating Ametrano-Bianchetti paper formulas."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def ois_curve(self, reference_date):
        """Build OIS curve."""
        times = [0.25, 0.5, 0.75, 1.0, 2.0, 5.0]
        zero_rates = [0.045, 0.046, 0.0465, 0.047, 0.048, 0.049]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    def test_ab_equation_73_synthetic_deposit(self, ois_curve):
        """Validate A-B Equation 73: R^{Depo,synth}_x = R^{OIS} + Δ_{on,x}."""
        basis_spread = 0.0015  # 15 bps

        factory = SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_spreads={"3M": basis_spread},
        )

        synth = factory.synthetic_deposit("3M")

        # Equation 73: R^{Depo,synth} = R^{OIS}(T) + Δ_{on,x}(T)
        expected = ois_curve.zero_rate_t(0.25) + basis_spread
        assert synth.rate == pytest.approx(expected)

    def test_ab_equation_74_synthetic_fra(self, ois_curve):
        """Validate A-B Equation 74: R^{FRA,synth}_x = F^{OIS} + Δ_{on,x}."""
        basis_spread = 0.0015  # 15 bps

        factory = SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_spreads={"3M": basis_spread},
        )

        synth = factory.synthetic_fra("3M", "6M")

        # Equation 74: R^{FRA,synth} = F^{OIS}(T1,T2) + Δ_{on,x}(T1,T2)
        ois_forward = ois_curve.forward_rate_t(0.25, 0.5)
        expected = ois_forward + basis_spread
        assert synth.rate == pytest.approx(expected)

    def test_basis_spread_term_structure(self, ois_curve):
        """Test polynomial basis spread term structure (A-B Section 5.1)."""
        # Calibrate from market quotes
        market_basis = {"1Y": 0.0020, "3Y": 0.0015, "5Y": 0.0012}
        model = BasisSpreadModel.from_market_quotes(market_basis)

        factory = SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_models={"3M": model},
        )

        # Generate synthetic deposits at different maturities
        synth_1y = factory.synthetic_deposit("1Y", underlying_tenor="3M")
        synth_3y = factory.synthetic_deposit("3Y", underlying_tenor="3M")
        synth_5y = factory.synthetic_deposit("5Y", underlying_tenor="3M")

        # Basis spreads should follow term structure
        assert synth_1y.basis_spread > synth_3y.basis_spread  # Inverted basis
        assert synth_3y.basis_spread > synth_5y.basis_spread


class TestSyntheticCurveGapFilling:
    """Tests for using synthetics to fill curve construction gaps."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def ois_curve(self, reference_date):
        """Dense OIS curve."""
        times = [0.083, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        zero_rates = [0.044, 0.045, 0.046, 0.047, 0.048, 0.0485, 0.049, 0.0495, 0.050]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    def test_fill_short_end_gaps(self, ois_curve):
        """Test filling short-end gaps with synthetic deposits."""
        factory = SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_spreads={"3M": 0.0015},
        )

        existing = [
            MarketQuote(tenor="1Y", rate=0.050, instrument_type=InstrumentType.SWAP),
            MarketQuote(tenor="2Y", rate=0.051, instrument_type=InstrumentType.SWAP),
        ]

        target = ["1M", "3M", "6M", "1Y", "2Y"]
        filled = factory.fill_curve_gaps(existing, target, "3M")

        # Should have 5 quotes
        assert len(filled) == 5

        # Short-end should be synthetic
        short_end = [q for q in filled if hasattr(q, 'basis_spread')]
        assert len(short_end) == 3  # 1M, 3M, 6M

    def test_synthetic_rates_consistency(self, ois_curve):
        """Test that synthetic rates are consistent across maturities."""
        factory = SyntheticInstrumentFactory(
            ois_curve=ois_curve,
            basis_spreads={"3M": 0.0015},
        )

        # Generate synthetic FRA strip
        strip = factory.create_synthetic_fra_strip("3M", "2Y")

        # All rates should be positive and reasonable
        for fra in strip:
            assert fra.rate > 0
            assert fra.rate < 0.20  # Less than 20%
            assert fra.basis_spread == pytest.approx(0.0015)
