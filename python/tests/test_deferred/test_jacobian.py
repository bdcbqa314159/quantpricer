"""
Tests for multi-curve Jacobian computation.

Validates the implementation of Ametrano-Bianchetti Section 6:
Cross-curve sensitivity framework for exogenous bootstrapping.
"""

import pytest
import numpy as np

pytestmark = pytest.mark.rates
from datetime import date

from quantpricer.engine.calibration.curves import (
    MultiCurveJacobian,
    JacobianResult,
    compute_hedge_ratios,
    MarketQuote,
    build_single_curve,
    build_multi_curve,
)
from quantpricer.curves.discount import DiscountCurve
from quantpricer.core.enums import (
    Currency,
    Compounding,
    InstrumentType,
)


class TestJacobianResult:
    """Tests for JacobianResult dataclass."""

    def test_sensitivity_lookup(self):
        """Test sensitivity lookup by curve and tenor."""
        # Create simple result
        result = JacobianResult(
            curve_names=["OIS", "3M"],
            pillar_tenors={"OIS": ["1Y", "2Y"], "3M": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"], "3M": ["1Y", "2Y"]},
            jacobian_matrices={
                "OIS": np.array([[1.0, 0.2], [0.1, 1.0]]),
                "3M": np.array([[1.0, 0.3], [0.15, 1.0]]),
            },
            cross_jacobian={"3M": np.array([[0.1, 0.05], [0.02, 0.08]])},
        )

        # Same-curve sensitivity
        sens = result.sensitivity("OIS", "1Y", "OIS", "1Y")
        assert sens == 1.0

        sens = result.sensitivity("OIS", "2Y", "OIS", "1Y")
        assert sens == 0.1

        # Cross-curve sensitivity
        sens = result.sensitivity("3M", "1Y", "OIS", "1Y")
        assert sens == 0.1

    def test_sensitivity_unknown_curve(self):
        """Test error handling for unknown curve."""
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y"]},
            quote_tenors={"OIS": ["1Y"]},
            jacobian_matrices={"OIS": np.array([[1.0]])},
        )

        with pytest.raises(ValueError, match="Unknown curve"):
            result.sensitivity("UNKNOWN", "1Y", "OIS", "1Y")

    def test_sensitivity_unknown_tenor(self):
        """Test error handling for unknown tenor."""
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y"]},
            quote_tenors={"OIS": ["1Y"]},
            jacobian_matrices={"OIS": np.array([[1.0]])},
        )

        with pytest.raises(ValueError, match="Unknown pillar"):
            result.sensitivity("OIS", "5Y", "OIS", "1Y")

    def test_get_jacobian_returns_copy(self):
        """Test that get_jacobian returns a copy."""
        original = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"]},
            jacobian_matrices={"OIS": original},
        )

        copy = result.get_jacobian("OIS")
        copy[0, 0] = 999.0

        # Original should be unchanged
        assert result.jacobian_matrices["OIS"][0, 0] == 1.0

    def test_delta_vector_computation(self):
        """Test portfolio delta vector computation."""
        J = np.array([[1.0, 0.2], [0.1, 1.0]])
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"]},
            jacobian_matrices={"OIS": J},
        )

        # Portfolio sensitivities to zero rates
        dPi_dz = np.array([100.0, 200.0])

        # Compute quote sensitivities
        dPi_dR = result.delta_vector("OIS", dPi_dz)

        # Should be J^T @ dPi_dz
        expected = J.T @ dPi_dz
        np.testing.assert_array_almost_equal(dPi_dR, expected)


class TestMultiCurveJacobian:
    """Tests for MultiCurveJacobian computation engine."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def ois_quotes(self):
        """OIS/deposit quotes for discount curve."""
        return [
            MarketQuote(tenor="1M", rate=0.045, instrument_type=InstrumentType.DEPOSIT),
            MarketQuote(tenor="3M", rate=0.046, instrument_type=InstrumentType.DEPOSIT),
            MarketQuote(tenor="6M", rate=0.047, instrument_type=InstrumentType.DEPOSIT),
            MarketQuote(tenor="1Y", rate=0.048, instrument_type=InstrumentType.SWAP),
            MarketQuote(tenor="2Y", rate=0.049, instrument_type=InstrumentType.SWAP),
        ]

    @pytest.fixture
    def projection_quotes(self):
        """Swap quotes for projection curve."""
        return [
            MarketQuote(tenor="1Y", rate=0.050, instrument_type=InstrumentType.SWAP),
            MarketQuote(tenor="2Y", rate=0.051, instrument_type=InstrumentType.SWAP),
            MarketQuote(tenor="5Y", rate=0.052, instrument_type=InstrumentType.SWAP),
        ]

    @pytest.fixture
    def discount_curve(self, reference_date, ois_quotes):
        """Build discount curve from OIS quotes."""
        deposit_rates = {q.tenor: q.rate for q in ois_quotes if q.instrument_type == InstrumentType.DEPOSIT}
        swap_rates = {q.tenor: q.rate for q in ois_quotes if q.instrument_type == InstrumentType.SWAP}
        return build_single_curve(
            reference_date=reference_date,
            deposit_rates=deposit_rates,
            swap_rates=swap_rates,
            currency="USD",
        )

    @pytest.fixture
    def projection_curve(self, reference_date):
        """Build projection curve."""
        times = [0.25, 0.5, 1.0, 2.0, 5.0]
        zero_rates = [0.050, 0.051, 0.052, 0.053, 0.054]
        return DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=zero_rates,
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

    def test_basic_jacobian_computation(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test basic Jacobian computation returns valid result."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        result = jacobian.compute(include_cross_jacobian=False)

        assert isinstance(result, JacobianResult)
        assert "OIS" in result.curve_names
        assert "3M" in result.curve_names
        assert "OIS" in result.jacobian_matrices
        assert "3M" in result.jacobian_matrices

    def test_jacobian_shape(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test Jacobian matrices have correct shape."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        result = jacobian.compute(include_cross_jacobian=False)

        # OIS Jacobian: n_ois_quotes x n_ois_quotes
        n_ois = len(ois_quotes)
        assert result.jacobian_matrices["OIS"].shape == (n_ois, n_ois)

        # Projection Jacobian: n_proj_quotes x n_proj_quotes
        n_proj = len(projection_quotes)
        assert result.jacobian_matrices["3M"].shape == (n_proj, n_proj)

    def test_diagonal_dominant(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test that Jacobian is approximately diagonal (pillar i most sensitive to quote i)."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        result = jacobian.compute(include_cross_jacobian=False)
        J = result.jacobian_matrices["OIS"]

        # Diagonal elements should be largest in each row
        for i in range(J.shape[0]):
            row = np.abs(J[i, :])
            assert np.argmax(row) == i or np.isclose(row[i], np.max(row), rtol=0.1)

    def test_cross_jacobian_computation(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test cross-curve Jacobian computation."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        result = jacobian.compute(include_cross_jacobian=True)

        # Should have cross-Jacobian for 3M curve
        assert result.cross_jacobian is not None
        assert "3M" in result.cross_jacobian

        # Shape: n_proj_pillars x n_ois_quotes
        n_proj = len(projection_quotes)
        n_ois = len(ois_quotes)
        assert result.cross_jacobian["3M"].shape == (n_proj, n_ois)

    def test_caching(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test Jacobian caching behavior."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        # First computation
        result1 = jacobian.compute(include_cross_jacobian=False)

        # Second computation should return cached result
        result2 = jacobian.compute(include_cross_jacobian=False)
        assert result1 is result2

        # Invalidate cache
        jacobian.invalidate_cache()

        # Third computation should recompute
        result3 = jacobian.compute(include_cross_jacobian=False)
        assert result3 is not result1

    def test_computation_time_recorded(
        self, reference_date, discount_curve, projection_curve, ois_quotes, projection_quotes
    ):
        """Test that computation time is recorded."""
        jacobian = MultiCurveJacobian(
            discount_curve=discount_curve,
            projection_curves={"3M": projection_curve},
            discount_quotes=ois_quotes,
            projection_quotes={"3M": projection_quotes},
            reference_date=reference_date,
        )

        jacobian.invalidate_cache()
        result = jacobian.compute(include_cross_jacobian=False, use_cache=False)

        assert result.computation_time > 0


class TestComputeHedgeRatios:
    """Tests for hedge ratio computation."""

    def test_basic_hedge_ratios(self):
        """Test basic hedge ratio computation."""
        # Simple Jacobian
        J = np.array([[1.0, 0.0], [0.5, 1.0]])
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"]},
            jacobian_matrices={"OIS": J},
        )

        # Portfolio deltas (sensitivity to zero rates)
        portfolio_deltas = {"OIS": np.array([100.0, 200.0])}

        # Hedging instruments
        hedging_instruments = {"OIS": ["1Y", "2Y"]}

        hedge_ratios = compute_hedge_ratios(
            jacobian_result=result,
            portfolio_deltas=portfolio_deltas,
            hedging_instruments=hedging_instruments,
        )

        assert "OIS" in hedge_ratios
        assert "1Y" in hedge_ratios["OIS"]
        assert "2Y" in hedge_ratios["OIS"]

    def test_hedge_ratio_sign(self):
        """Test that hedge ratios have opposite sign to deltas."""
        J = np.eye(2)  # Identity Jacobian
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"]},
            jacobian_matrices={"OIS": J},
        )

        # Positive portfolio deltas
        portfolio_deltas = {"OIS": np.array([100.0, 200.0])}
        hedging_instruments = {"OIS": ["1Y", "2Y"]}

        hedge_ratios = compute_hedge_ratios(
            jacobian_result=result,
            portfolio_deltas=portfolio_deltas,
            hedging_instruments=hedging_instruments,
        )

        # Hedge ratios should be negative (to offset positive deltas)
        assert hedge_ratios["OIS"]["1Y"] < 0
        assert hedge_ratios["OIS"]["2Y"] < 0

    def test_hedge_ratios_missing_curve(self):
        """Test hedge ratio computation ignores unknown curves."""
        J = np.eye(2)
        result = JacobianResult(
            curve_names=["OIS"],
            pillar_tenors={"OIS": ["1Y", "2Y"]},
            quote_tenors={"OIS": ["1Y", "2Y"]},
            jacobian_matrices={"OIS": J},
        )

        # Include unknown curve in deltas
        portfolio_deltas = {
            "OIS": np.array([100.0, 200.0]),
            "UNKNOWN": np.array([50.0]),
        }
        hedging_instruments = {"OIS": ["1Y"], "UNKNOWN": ["1Y"]}

        # Should not raise, just skip unknown curve
        hedge_ratios = compute_hedge_ratios(
            jacobian_result=result,
            portfolio_deltas=portfolio_deltas,
            hedging_instruments=hedging_instruments,
        )

        assert "OIS" in hedge_ratios
        assert "UNKNOWN" not in hedge_ratios


class TestJacobianNumericalAccuracy:
    """Tests for numerical accuracy of Jacobian computation."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_bump_size_sensitivity(self, reference_date):
        """Test Jacobian stability across different bump sizes."""
        quotes = [
            MarketQuote(tenor="1Y", rate=0.05, instrument_type=InstrumentType.DEPOSIT),
            MarketQuote(tenor="2Y", rate=0.055, instrument_type=InstrumentType.SWAP),
        ]

        curve = build_single_curve(
            reference_date=reference_date,
            deposit_rates={"1Y": 0.05},
            swap_rates={"2Y": 0.055},
            currency="USD",
        )

        # Compute with different bump sizes
        bump_sizes = [1e-5, 1e-4, 1e-3]
        jacobians = []

        for bump in bump_sizes:
            jacobian = MultiCurveJacobian(
                discount_curve=curve,
                projection_curves={},
                discount_quotes=quotes,
                projection_quotes={},
                reference_date=reference_date,
                bump_size=bump,
            )
            result = jacobian.compute(include_cross_jacobian=False, use_cache=False)
            jacobians.append(result.jacobian_matrices["OIS"])

        # Jacobians should be similar (within 10%)
        for i in range(1, len(jacobians)):
            np.testing.assert_allclose(
                jacobians[0], jacobians[i], rtol=0.1,
                err_msg=f"Jacobians differ significantly between bump sizes"
            )
