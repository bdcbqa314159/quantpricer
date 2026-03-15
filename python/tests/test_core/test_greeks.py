"""Tests for quantpricer.core.greeks module."""

import pytest
import math

from quantpricer.core.greeks import (
    Greeks,
    FXGreeks,
    RatesGreeks,
    CrossGamma,
    CrossGammaMatrix,
    aggregate_greeks,
    delta_hedge_ratio,
    gamma_hedged_position,
    cross_gamma_pnl,
    compute_correlation_greeks,
    _add_optional,
)


class TestGreeks:
    """Tests for Greeks dataclass."""

    def test_default_values(self):
        """Test default values are zero."""
        greeks = Greeks()
        assert greeks.delta == 0.0
        assert greeks.gamma == 0.0
        assert greeks.vega == 0.0
        assert greeks.theta == 0.0
        assert greeks.rho == 0.0
        assert greeks.vanna is None
        assert greeks.volga is None

    def test_creation_with_values(self):
        """Test creation with specific values."""
        greeks = Greeks(delta=0.55, gamma=0.02, vega=15.0, theta=-0.05, rho=0.12)
        assert greeks.delta == 0.55
        assert greeks.gamma == 0.02
        assert greeks.vega == 15.0
        assert greeks.theta == -0.05
        assert greeks.rho == 0.12

    def test_has_second_order_false(self):
        """Test has_second_order is False when no second-order Greeks."""
        greeks = Greeks(delta=0.5)
        assert greeks.has_second_order is False

    def test_has_second_order_true(self):
        """Test has_second_order is True when second-order Greeks present."""
        greeks = Greeks(delta=0.5, vanna=0.01)
        assert greeks.has_second_order is True

        greeks2 = Greeks(delta=0.5, volga=0.02)
        assert greeks2.has_second_order is True

    def test_as_dict(self):
        """Test conversion to dictionary."""
        greeks = Greeks(delta=0.5, gamma=0.02, vega=10.0, theta=-0.01, rho=0.1)
        d = greeks.as_dict()

        assert d["delta"] == 0.5
        assert d["gamma"] == 0.02
        assert d["vega"] == 10.0
        assert "vanna" not in d  # None values excluded
        assert "volga" not in d

    def test_as_dict_with_second_order(self):
        """Test as_dict includes second-order Greeks when present."""
        greeks = Greeks(delta=0.5, vanna=0.01, volga=0.02)
        d = greeks.as_dict()

        assert d["vanna"] == 0.01
        assert d["volga"] == 0.02

    def test_addition(self):
        """Test adding two Greeks objects."""
        g1 = Greeks(delta=0.5, gamma=0.02, vega=10.0, theta=-0.01, rho=0.1)
        g2 = Greeks(delta=0.3, gamma=0.01, vega=5.0, theta=-0.005, rho=0.05)

        result = g1 + g2

        assert abs(result.delta - 0.8) < 1e-10
        assert abs(result.gamma - 0.03) < 1e-10
        assert abs(result.vega - 15.0) < 1e-10
        assert abs(result.theta - (-0.015)) < 1e-10
        assert abs(result.rho - 0.15) < 1e-10

    def test_addition_with_second_order(self):
        """Test adding Greeks with second-order terms."""
        g1 = Greeks(delta=0.5, vanna=0.01)
        g2 = Greeks(delta=0.3, vanna=0.02)

        result = g1 + g2

        assert result.vanna == 0.03

    def test_scalar_multiplication(self):
        """Test multiplying Greeks by scalar."""
        greeks = Greeks(delta=0.5, gamma=0.02, vega=10.0, theta=-0.01, rho=0.1)

        result = greeks * 2.0

        assert result.delta == 1.0
        assert result.gamma == 0.04
        assert result.vega == 20.0
        assert result.theta == -0.02
        assert result.rho == 0.2

    def test_right_multiplication(self):
        """Test right multiplication by scalar."""
        greeks = Greeks(delta=0.5)

        result = 2.0 * greeks

        assert result.delta == 1.0

    def test_scale_by_notional(self):
        """Test scaling by notional amount."""
        greeks = Greeks(delta=0.5, vega=10.0)

        result = greeks.scale_by_notional(1_000_000)

        assert result.delta == 500_000
        assert result.vega == 10_000_000

    def test_zero_greeks(self):
        """Test zero() class method."""
        zero = Greeks.zero()

        assert zero.delta == 0.0
        assert zero.gamma == 0.0
        assert zero.vega == 0.0


class TestFXGreeks:
    """Tests for FXGreeks dataclass."""

    def test_inherits_from_greeks(self):
        """Test FXGreeks inherits from Greeks."""
        fx_greeks = FXGreeks(delta=0.5)
        assert isinstance(fx_greeks, Greeks)

    def test_fx_specific_fields(self):
        """Test FX-specific fields."""
        fx_greeks = FXGreeks(
            delta=0.5,
            delta_forward=0.48,
            delta_premium_adjusted=0.52,
            rho_foreign=0.08,
        )

        assert fx_greeks.delta_forward == 0.48
        assert fx_greeks.delta_premium_adjusted == 0.52
        assert fx_greeks.rho_foreign == 0.08

    def test_delta_spot_alias(self):
        """Test delta_spot is alias for delta."""
        fx_greeks = FXGreeks(delta=0.55)
        assert fx_greeks.delta_spot == 0.55

    def test_rho_domestic_alias(self):
        """Test rho_domestic is alias for rho."""
        fx_greeks = FXGreeks(rho=0.12)
        assert fx_greeks.rho_domestic == 0.12


class TestRatesGreeks:
    """Tests for RatesGreeks dataclass."""

    def test_default_values(self):
        """Test default values."""
        rates_greeks = RatesGreeks()
        assert rates_greeks.dv01 == 0.0
        assert rates_greeks.pv01 == 0.0
        assert rates_greeks.duration == 0.0
        assert rates_greeks.convexity == 0.0
        assert rates_greeks.key_rate_dv01s == {}

    def test_delta_maps_to_dv01(self):
        """Test delta property maps to dv01."""
        rates_greeks = RatesGreeks(dv01=150.0)
        assert rates_greeks.delta == 150.0

    def test_gamma_maps_to_gamma_rate(self):
        """Test gamma property maps to gamma_rate."""
        rates_greeks = RatesGreeks(gamma_rate=10.0)
        assert rates_greeks.gamma == 10.0


class TestAddOptional:
    """Tests for _add_optional helper function."""

    def test_both_none(self):
        """Test adding two None values."""
        assert _add_optional(None, None) is None

    def test_one_none(self):
        """Test adding when one value is None."""
        assert _add_optional(1.0, None) == 1.0
        assert _add_optional(None, 2.0) == 2.0

    def test_both_values(self):
        """Test adding two values."""
        assert _add_optional(1.0, 2.0) == 3.0


class TestAggregateGreeks:
    """Tests for aggregate_greeks function."""

    def test_empty_list(self):
        """Test aggregating empty list returns zero."""
        result = aggregate_greeks([])
        assert result.delta == 0.0
        assert result.gamma == 0.0

    def test_single_item(self):
        """Test aggregating single item."""
        greeks = Greeks(delta=0.5, gamma=0.02)
        result = aggregate_greeks([greeks])

        assert result.delta == 0.5
        assert result.gamma == 0.02

    def test_multiple_items_no_weights(self):
        """Test aggregating multiple items without weights."""
        g1 = Greeks(delta=0.5, gamma=0.02)
        g2 = Greeks(delta=0.3, gamma=0.01)

        result = aggregate_greeks([g1, g2])

        assert result.delta == 0.8
        assert result.gamma == 0.03

    def test_with_weights(self):
        """Test aggregating with weights."""
        g1 = Greeks(delta=0.5, gamma=0.02)
        g2 = Greeks(delta=0.3, gamma=0.01)

        result = aggregate_greeks([g1, g2], weights=[2.0, 3.0])

        # 0.5*2 + 0.3*3 = 1.0 + 0.9 = 1.9
        assert abs(result.delta - 1.9) < 1e-10
        # 0.02*2 + 0.01*3 = 0.04 + 0.03 = 0.07
        assert abs(result.gamma - 0.07) < 1e-10


class TestDeltaHedgeRatio:
    """Tests for delta_hedge_ratio function."""

    def test_delta_neutral(self):
        """Test hedge ratio for delta neutral position."""
        ratio = delta_hedge_ratio(delta=0.5, gamma=0.02, spot=100.0)
        assert ratio == -0.5  # Sell 0.5 units to neutralize

    def test_target_delta(self):
        """Test hedge ratio for target delta."""
        ratio = delta_hedge_ratio(delta=0.5, gamma=0.02, spot=100.0, target_delta=0.3)
        assert ratio == -0.2  # 0.3 - 0.5 = -0.2


class TestGammaHedgedPosition:
    """Tests for gamma_hedged_position function."""

    def test_gamma_hedge(self):
        """Test gamma hedging calculation."""
        # Portfolio: delta=0.5, gamma=0.02
        # Hedge instrument: delta=0.6, gamma=0.04 per unit
        hedge_units, underlying_units = gamma_hedged_position(
            delta=0.5, gamma=0.02, hedge_delta=0.6, hedge_gamma=0.04
        )

        # Need -0.02/0.04 = -0.5 units of hedge
        assert hedge_units == -0.5

        # Residual delta: 0.5 + (-0.5)*0.6 = 0.5 - 0.3 = 0.2
        # Need -0.2 units of underlying
        assert underlying_units == -0.2

    def test_zero_hedge_gamma_raises(self):
        """Test that zero hedge gamma raises error."""
        with pytest.raises(ValueError, match="zero gamma"):
            gamma_hedged_position(
                delta=0.5, gamma=0.02, hedge_delta=0.6, hedge_gamma=0.0
            )


class TestCrossGamma:
    """Tests for CrossGamma dataclass."""

    def test_creation(self):
        """Test basic creation."""
        cg = CrossGamma("EUR/USD", "GBP/USD", 0.0015)
        assert cg.asset1 == "EUR/USD"
        assert cg.asset2 == "GBP/USD"
        assert cg.value == 0.0015

    def test_canonical_ordering(self):
        """Test that assets are canonically ordered."""
        cg = CrossGamma("GBP/USD", "EUR/USD", 0.0015)
        # EUR < GBP alphabetically, so should be reordered
        assert cg.asset1 == "EUR/USD"
        assert cg.asset2 == "GBP/USD"

    def test_key_property(self):
        """Test the key property."""
        cg = CrossGamma("EUR/USD", "GBP/USD", 0.0015)
        assert cg.key == ("EUR/USD", "GBP/USD")

    def test_repr(self):
        """Test string representation."""
        cg = CrossGamma("EUR/USD", "GBP/USD", 0.0015)
        repr_str = repr(cg)
        assert "EUR/USD" in repr_str
        assert "GBP/USD" in repr_str
        assert "0.001500" in repr_str


class TestCrossGammaMatrix:
    """Tests for CrossGammaMatrix class."""

    def test_empty_matrix(self):
        """Test empty matrix."""
        matrix = CrossGammaMatrix()
        assert matrix.get("A", "B") == 0.0
        assert matrix.assets() == []

    def test_set_and_get(self):
        """Test setting and getting values."""
        matrix = CrossGammaMatrix()
        matrix.set("EUR/USD", "GBP/USD", 0.0015)

        assert matrix.get("EUR/USD", "GBP/USD") == 0.0015
        # Should work regardless of order
        assert matrix.get("GBP/USD", "EUR/USD") == 0.0015

    def test_assets(self):
        """Test getting list of assets."""
        matrix = CrossGammaMatrix()
        matrix.set("EUR/USD", "GBP/USD", 0.0015)
        matrix.set("EUR/USD", "USD/JPY", -0.0008)

        assets = matrix.assets()
        assert "EUR/USD" in assets
        assert "GBP/USD" in assets
        assert "USD/JPY" in assets
        assert len(assets) == 3

    def test_items(self):
        """Test getting all cross-gammas."""
        matrix = CrossGammaMatrix()
        matrix.set("EUR/USD", "GBP/USD", 0.0015)
        matrix.set("EUR/USD", "USD/JPY", -0.0008)

        items = matrix.items()
        assert len(items) == 2
        assert all(isinstance(cg, CrossGamma) for cg in items)

    def test_addition(self):
        """Test adding two matrices."""
        m1 = CrossGammaMatrix()
        m1.set("A", "B", 0.01)
        m1.set("A", "C", 0.02)

        m2 = CrossGammaMatrix()
        m2.set("A", "B", 0.005)  # Overlapping
        m2.set("B", "C", 0.03)   # New pair

        result = m1 + m2

        assert result.get("A", "B") == 0.015  # 0.01 + 0.005
        assert result.get("A", "C") == 0.02   # Only in m1
        assert result.get("B", "C") == 0.03   # Only in m2

    def test_scalar_multiplication(self):
        """Test scalar multiplication."""
        matrix = CrossGammaMatrix()
        matrix.set("A", "B", 0.01)
        matrix.set("A", "C", 0.02)

        result = matrix * 2.0

        assert result.get("A", "B") == 0.02
        assert result.get("A", "C") == 0.04

    def test_right_multiplication(self):
        """Test right multiplication."""
        matrix = CrossGammaMatrix()
        matrix.set("A", "B", 0.01)

        result = 3.0 * matrix

        assert result.get("A", "B") == 0.03


class TestGreeksWithCrossGamma:
    """Tests for Greeks class with cross-gamma support."""

    def test_greeks_without_cross_gammas(self):
        """Test Greeks without cross-gammas."""
        greeks = Greeks(delta=0.5, gamma=0.02)
        assert greeks.cross_gammas is None
        assert greeks.has_cross_gammas is False

    def test_greeks_with_cross_gammas(self):
        """Test Greeks with cross-gammas."""
        cg_matrix = CrossGammaMatrix()
        cg_matrix.set("EUR/USD", "GBP/USD", 0.0015)

        greeks = Greeks(delta=0.5, gamma=0.02, cross_gammas=cg_matrix)

        assert greeks.has_cross_gammas is True
        assert greeks.cross_gammas.get("EUR/USD", "GBP/USD") == 0.0015

    def test_greeks_addition_with_cross_gammas(self):
        """Test adding Greeks with cross-gammas."""
        cg1 = CrossGammaMatrix()
        cg1.set("A", "B", 0.01)

        cg2 = CrossGammaMatrix()
        cg2.set("A", "B", 0.005)
        cg2.set("B", "C", 0.02)

        g1 = Greeks(delta=0.5, cross_gammas=cg1)
        g2 = Greeks(delta=0.3, cross_gammas=cg2)

        result = g1 + g2

        assert result.delta == 0.8
        assert result.cross_gammas.get("A", "B") == 0.015
        assert result.cross_gammas.get("B", "C") == 0.02

    def test_greeks_addition_one_with_cross_gammas(self):
        """Test adding Greeks where only one has cross-gammas."""
        cg = CrossGammaMatrix()
        cg.set("A", "B", 0.01)

        g1 = Greeks(delta=0.5, cross_gammas=cg)
        g2 = Greeks(delta=0.3)  # No cross-gammas

        result = g1 + g2
        assert result.cross_gammas is not None
        assert result.cross_gammas.get("A", "B") == 0.01

        # Also test the reverse order
        result2 = g2 + g1
        assert result2.cross_gammas is not None

    def test_greeks_multiplication_with_cross_gammas(self):
        """Test multiplying Greeks with cross-gammas."""
        cg = CrossGammaMatrix()
        cg.set("A", "B", 0.01)

        greeks = Greeks(delta=0.5, cross_gammas=cg)
        result = greeks * 2.0

        assert result.delta == 1.0
        assert result.cross_gammas.get("A", "B") == 0.02

    def test_as_dict_with_cross_gammas(self):
        """Test as_dict includes cross-gammas."""
        cg = CrossGammaMatrix()
        cg.set("EUR/USD", "GBP/USD", 0.0015)

        greeks = Greeks(delta=0.5, cross_gammas=cg)
        d = greeks.as_dict()

        assert "cross_gammas" in d
        assert "EUR/USD/GBP/USD" in d["cross_gammas"]


class TestCrossGammaPnl:
    """Tests for cross_gamma_pnl function."""

    def test_basic_pnl(self):
        """Test basic P&L calculation."""
        cg = CrossGammaMatrix()
        cg.set("A", "B", 0.01)

        changes = {"A": 0.10, "B": 0.05}
        pnl = cross_gamma_pnl(cg, changes)

        # cross_gamma * dS1 * dS2 = 0.01 * 0.10 * 0.05 = 0.00005
        assert abs(pnl - 0.00005) < 1e-10

    def test_pnl_missing_asset(self):
        """Test P&L when asset not in changes dict."""
        cg = CrossGammaMatrix()
        cg.set("A", "B", 0.01)

        changes = {"A": 0.10}  # Missing B
        pnl = cross_gamma_pnl(cg, changes)

        # Should be 0 because B change is 0
        assert pnl == 0.0

    def test_pnl_multiple_pairs(self):
        """Test P&L with multiple asset pairs."""
        cg = CrossGammaMatrix()
        cg.set("A", "B", 0.01)
        cg.set("A", "C", 0.02)

        changes = {"A": 0.10, "B": 0.05, "C": -0.02}
        pnl = cross_gamma_pnl(cg, changes)

        # A-B: 0.01 * 0.10 * 0.05 = 0.00005
        # A-C: 0.02 * 0.10 * -0.02 = -0.00004
        expected = 0.00005 + (-0.00004)
        assert abs(pnl - expected) < 1e-10


class TestComputeCorrelationGreeks:
    """Tests for compute_correlation_greeks function."""

    def test_basic_computation(self):
        """Test basic cross-gamma computation from correlations."""
        deltas = {"EUR/USD": 1000, "GBP/USD": 500}
        correlations = {("EUR/USD", "GBP/USD"): 0.8}
        volatilities = {"EUR/USD": 0.10, "GBP/USD": 0.12}

        result = compute_correlation_greeks(
            deltas, correlations, volatilities
        )

        # Should have one cross-gamma entry
        assert len(result.items()) == 1
        # Value should be non-zero
        assert result.get("EUR/USD", "GBP/USD") != 0.0

    def test_zero_correlation(self):
        """Test with zero correlation."""
        deltas = {"A": 100, "B": 50}
        correlations = {("A", "B"): 0.0}
        volatilities = {"A": 0.10, "B": 0.15}

        result = compute_correlation_greeks(
            deltas, correlations, volatilities
        )

        # Cross-gamma should be zero or near-zero
        assert abs(result.get("A", "B")) < 1e-10

    def test_reverse_correlation_key(self):
        """Test that reverse correlation key order works."""
        deltas = {"A": 100, "B": 50}
        correlations = {("B", "A"): 0.5}  # Reversed order
        volatilities = {"A": 0.10, "B": 0.15}

        result = compute_correlation_greeks(
            deltas, correlations, volatilities
        )

        # Should still find the correlation
        assert result.get("A", "B") != 0.0


class TestCrossGammaMatrixCanonicalOrdering:
    """Tests for CrossGammaMatrix canonical ordering."""

    def test_set_with_reversed_order(self):
        """Test that set() uses canonical ordering (asset1 < asset2)."""
        cg = CrossGammaMatrix()

        # Set with "Z" before "A" - should be stored as (A, Z)
        cg.set("Z", "A", 0.05)

        # Should be retrievable with either order
        assert cg.get("A", "Z") == 0.05
        assert cg.get("Z", "A") == 0.05

        # Internal storage should use canonical order
        assert ("A", "Z") in cg._gammas
        assert ("Z", "A") not in cg._gammas


class TestBucketedGreeks:
    """Tests for BucketedGreeks dataclass."""

    def test_creation_valid(self):
        """Test creation with valid data."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0, 5.0, 10.0],
            values={"key_rate_dv01": [0.5, 1.0, 2.0, 3.0]},
            risk_type="key_rate_dv01",
        )
        assert len(bg.buckets) == 4
        assert bg.risk_type == "key_rate_dv01"

    def test_mismatched_lengths_raises(self):
        """Test that mismatched lengths raise ValueError."""
        from quantpricer.core.greeks import BucketedGreeks

        with pytest.raises(ValueError, match="expected 3"):
            BucketedGreeks(
                buckets=[1.0, 2.0, 5.0],
                values={"dv01": [0.5, 1.0]},  # Only 2 values for 3 buckets
            )

    def test_aggregate_single_risk(self):
        """Test aggregate for a single risk name."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0, 5.0],
            values={"dv01": [1.0, 2.0, 3.0]},
        )
        assert bg.aggregate("dv01") == 6.0

    def test_aggregate_all_risks(self):
        """Test aggregate across all risks."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0],
            values={"dv01": [1.0, 2.0], "vega": [0.5, 0.5]},
        )
        result = bg.aggregate()
        assert isinstance(result, dict)
        assert result["dv01"] == 3.0
        assert result["vega"] == 1.0

    def test_get_value(self):
        """Test get returns correct value at exact tenor."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0, 5.0],
            values={"dv01": [1.0, 2.0, 3.0]},
        )
        assert bg.get("dv01", 2.0) == 2.0

    def test_get_missing_tenor_raises(self):
        """Test get raises KeyError for missing tenor."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0, 5.0],
            values={"dv01": [1.0, 2.0, 3.0]},
        )
        with pytest.raises(KeyError):
            bg.get("dv01", 3.0)

    def test_addition(self):
        """Test adding two BucketedGreeks with matching buckets."""
        from quantpricer.core.greeks import BucketedGreeks

        bg1 = BucketedGreeks(
            buckets=[1.0, 2.0],
            values={"dv01": [1.0, 2.0]},
        )
        bg2 = BucketedGreeks(
            buckets=[1.0, 2.0],
            values={"dv01": [0.5, 0.5]},
        )
        result = bg1 + bg2
        assert result.values["dv01"] == [1.5, 2.5]

    def test_addition_mismatched_buckets_raises(self):
        """Test adding with mismatched buckets raises ValueError."""
        from quantpricer.core.greeks import BucketedGreeks

        bg1 = BucketedGreeks(buckets=[1.0, 2.0], values={"dv01": [1.0, 2.0]})
        bg2 = BucketedGreeks(buckets=[1.0, 5.0], values={"dv01": [0.5, 0.5]})
        with pytest.raises(ValueError, match="[Bb]ucket"):
            bg1 + bg2

    def test_scalar_multiplication(self):
        """Test scalar multiplication."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0],
            values={"dv01": [1.0, 2.0]},
        )
        result = bg * 3.0
        assert result.values["dv01"] == [3.0, 6.0]

    def test_right_multiplication(self):
        """Test right scalar multiplication."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(
            buckets=[1.0, 2.0],
            values={"dv01": [1.0, 2.0]},
        )
        result = 2.0 * bg
        assert result.values["dv01"] == [2.0, 4.0]

    def test_empty_values_dict(self):
        """Test creation with empty values dict."""
        from quantpricer.core.greeks import BucketedGreeks

        bg = BucketedGreeks(buckets=[1.0, 2.0], values={})
        assert bg.aggregate() == {}


class TestGreeksToDictHigherOrder:
    """Tests for Greeks.as_dict with higher-order Greeks."""

    def test_as_dict_with_charm(self):
        """Test as_dict includes charm when set."""
        greeks = Greeks(delta=0.5, charm=-0.001)
        d = greeks.as_dict()

        assert "charm" in d
        assert d["charm"] == -0.001

    def test_as_dict_with_speed(self):
        """Test as_dict includes speed when set."""
        greeks = Greeks(delta=0.5, speed=0.0001)
        d = greeks.as_dict()

        assert "speed" in d
        assert d["speed"] == 0.0001

    def test_compute_correlation_greeks_zero_vol(self):
        """Test compute_correlation_greeks with zero vol skips pair (517->504)."""
        result = compute_correlation_greeks(
            deltas={"A": 0.5, "B": 0.3},
            correlation_matrix={("A", "B"): 0.8},
            volatilities={"A": 0.2, "B": 0.0},  # B has zero vol
        )
        # Should produce no cross-gamma because B vol is 0
        assert result.get("A", "B") == 0.0

    def test_as_dict_with_all_higher_order(self):
        """Test as_dict with all higher-order Greeks."""
        greeks = Greeks(
            delta=0.5,
            gamma=0.02,
            theta=-0.01,
            vega=0.15,
            rho=0.05,
            vanna=0.001,
            volga=0.002,
            charm=-0.0005,
            speed=0.00001,
        )
        d = greeks.as_dict()

        assert "vanna" in d
        assert "volga" in d
        assert "charm" in d
        assert "speed" in d
