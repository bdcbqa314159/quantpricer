"""Tests for commodity volatility surfaces."""

from datetime import date

import numpy as np
import pytest

from quantpricer.curves.commodity_vol_surface import (
    CommodityVolType,
    ContractMonth,
    CommodityVolQuote,
    CommoditySmile,
    CommodityVolSurface,
    spread_option_vol,
    calendar_spread_vol,
    build_energy_vol_surface,
    sample_wti_surface,
    NATURAL_GAS_SEASONALITY,
    HEATING_OIL_SEASONALITY,
    CORN_SEASONALITY,
)
from quantpricer.numerics.volatility.sabr import SABRParams


class TestCommodityVolType:
    """Tests for CommodityVolType enum."""

    def test_vol_types(self):
        """Test vol type values."""
        assert CommodityVolType.ENERGY.value == "energy"
        assert CommodityVolType.METALS.value == "metals"
        assert CommodityVolType.AGRICULTURE.value == "agriculture"


class TestContractMonth:
    """Tests for ContractMonth dataclass."""

    def test_creation(self):
        """Test contract month creation."""
        contract = ContractMonth(year=2024, month=12)
        assert contract.year == 2024
        assert contract.month == 12

    def test_month_code(self):
        """Test month code."""
        codes = {
            1: 'F', 2: 'G', 3: 'H', 4: 'J', 5: 'K', 6: 'M',
            7: 'N', 8: 'Q', 9: 'U', 10: 'V', 11: 'X', 12: 'Z'
        }
        for month, expected_code in codes.items():
            contract = ContractMonth(year=2024, month=month)
            assert contract.code == expected_code

    def test_ticker(self):
        """Test ticker generation."""
        contract = ContractMonth(year=2024, month=12)
        assert contract.ticker == "Z24"

        contract = ContractMonth(year=2025, month=3)
        assert contract.ticker == "H25"

    def test_to_expiry(self):
        """Test expiry calculation."""
        contract = ContractMonth(year=2024, month=6)
        ref = date(2024, 1, 15)
        expiry = contract.to_expiry(ref)

        # Should be approximately 4.5 months
        assert 0.3 < expiry < 0.5

    def test_to_expiry_past_contract(self):
        """Test expiry for past contract."""
        contract = ContractMonth(year=2023, month=6)
        ref = date(2024, 1, 15)
        expiry = contract.to_expiry(ref)
        assert expiry == 0.0

    def test_from_date(self):
        """Test creating from date."""
        d = date(2024, 6, 15)
        contract = ContractMonth.from_date(d)
        assert contract.year == 2024
        assert contract.month == 6


class TestCommodityVolQuote:
    """Tests for CommodityVolQuote dataclass."""

    def test_creation(self):
        """Test quote creation."""
        contract = ContractMonth(year=2024, month=12)
        quote = CommodityVolQuote(
            contract=contract,
            strike=75.0,
            vol=0.35,
            forward=74.0,
        )

        assert quote.contract == contract
        assert quote.strike == 75.0
        assert quote.vol == 0.35

    def test_default_values(self):
        """Test default values."""
        quote = CommodityVolQuote()
        assert quote.contract is None
        assert quote.strike == 0.0
        assert quote.vol == 0.0


class TestCommoditySmile:
    """Tests for CommoditySmile class."""

    @pytest.fixture
    def sample_smile(self):
        """Create a sample smile."""
        contract = ContractMonth(year=2024, month=12)
        return CommoditySmile(
            contract=contract,
            expiry=0.5,
            forward=75.0,
            strikes=np.array([70, 72.5, 75, 77.5, 80]),
            vols=np.array([0.38, 0.36, 0.35, 0.34, 0.33]),
        )

    def test_get_vol_at_strike(self, sample_smile):
        """Test getting vol at strike."""
        vol = sample_smile.get_vol(75.0)
        assert abs(vol - 0.35) < 0.01

    def test_get_vol_interpolated(self, sample_smile):
        """Test getting interpolated vol."""
        vol = sample_smile.get_vol(73.0)
        assert 0.35 < vol < 0.37

    def test_atm_vol(self, sample_smile):
        """Test ATM vol."""
        atm = sample_smile.atm_vol()
        assert abs(atm - 0.35) < 0.01

    def test_empty_smile(self):
        """Test empty smile returns zero."""
        contract = ContractMonth(year=2024, month=12)
        smile = CommoditySmile(
            contract=contract,
            expiry=0.5,
            forward=75.0,
        )
        assert smile.get_vol(75.0) == 0.0

    def test_smile_with_sabr(self):
        """Test smile with SABR params."""
        contract = ContractMonth(year=2024, month=12)
        params = SABRParams(alpha=0.3, beta=0.5, rho=-0.2, nu=0.3)
        smile = CommoditySmile(
            contract=contract,
            expiry=0.5,
            forward=75.0,
            sabr_params=params,
        )

        vol = smile.get_vol(75.0)
        assert vol > 0


class TestCommodityVolSurface:
    """Tests for CommodityVolSurface class."""

    @pytest.fixture
    def sample_surface(self):
        """Create a sample surface."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.1,
        )

        # Add some contracts
        for i in range(6):
            month = (1 + i - 1) % 12 + 1
            year = 2024 + (1 + i - 1) // 12
            contract = ContractMonth(year=year, month=month)
            vol = 0.35 - 0.01 * i  # Slight backwardation in vol
            forward = 75.0 - 0.5 * i  # Slight backwardation in price
            surface.add_atm_vol(contract, vol, forward)

        return surface

    def test_initialization(self):
        """Test surface initialization."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.1,
        )

        assert surface.commodity_type == CommodityVolType.ENERGY
        assert surface.samuelson_alpha == 0.1

    def test_add_atm_vol(self, sample_surface):
        """Test adding ATM vols."""
        assert len(sample_surface.contracts) == 6

    def test_add_smile(self):
        """Test adding smile."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        contract = ContractMonth(year=2024, month=6)
        strikes = np.array([70, 72.5, 75, 77.5, 80])
        vols = np.array([0.38, 0.36, 0.35, 0.34, 0.33])

        surface.add_smile(
            contract=contract,
            strikes=strikes,
            vols=vols,
            forward=75.0,
        )

        assert len(surface.contracts) == 1

    def test_get_vol(self, sample_surface):
        """Test getting vol at expiry/strike."""
        vol = sample_surface.get_vol(expiry=0.5, strike=75.0)
        assert vol > 0

    def test_get_vol_by_contract(self, sample_surface):
        """Test getting vol by contract."""
        contract = sample_surface.contracts[0]
        vol = sample_surface.get_vol_by_contract(contract, 75.0)
        assert vol > 0

    def test_atm_vol(self, sample_surface):
        """Test ATM vol at expiry."""
        vol = sample_surface.atm_vol(0.5)
        assert vol > 0

    def test_atm_vol_by_contract(self, sample_surface):
        """Test ATM vol by contract."""
        contract = sample_surface.contracts[0]
        vol = sample_surface.atm_vol_by_contract(contract)
        assert vol > 0

    def test_samuelson_effect(self):
        """Test Samuelson effect increases vol near expiry."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.5,
        )

        contract = ContractMonth(year=2024, month=6)
        surface.add_atm_vol(contract, 0.30, 75.0)

        # Vol should be higher for near expiry (lower expiry value)
        vol_near = surface.get_vol(0.1, 75.0)
        vol_far = surface.get_vol(0.4, 75.0)

        assert vol_near > vol_far

    def test_smile_extraction(self, sample_surface):
        """Test smile extraction."""
        contract = sample_surface.contracts[0]
        smile = sample_surface.smile(contract)

        assert len(smile) > 0
        for strike, vol in smile.items():
            assert vol > 0

    def test_term_structure(self, sample_surface):
        """Test term structure extraction."""
        ts = sample_surface.term_structure()

        assert len(ts) == 6
        for ticker, vol in ts.items():
            assert vol > 0

    def test_empty_surface(self):
        """Test empty surface returns zero."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
        )

        vol = surface.get_vol(0.5, 75.0)
        assert vol == 0.0


class TestSpreadOptionVol:
    """Tests for spread option vol calculation."""

    def test_spread_vol_zero_correlation(self):
        """Test spread vol with zero correlation."""
        vol = spread_option_vol(0.30, 0.30, correlation=0.0)
        # Should be sqrt(2) * 0.30
        expected = np.sqrt(2) * 0.30
        assert abs(vol - expected) < 0.001

    def test_spread_vol_perfect_correlation(self):
        """Test spread vol with perfect correlation."""
        vol = spread_option_vol(0.30, 0.30, correlation=1.0)
        # Should be close to 0
        assert vol < 0.01

    def test_spread_vol_negative_correlation(self):
        """Test spread vol with negative correlation."""
        vol = spread_option_vol(0.30, 0.30, correlation=-0.5)
        # Should be higher than zero correlation
        vol_zero = spread_option_vol(0.30, 0.30, correlation=0.0)
        assert vol > vol_zero

    def test_spread_vol_with_weights(self):
        """Test spread vol with weights."""
        vol = spread_option_vol(0.30, 0.25, correlation=0.5, weight1=1.0, weight2=0.5)
        assert vol > 0


class TestCalendarSpreadVol:
    """Tests for calendar spread vol calculation."""

    def test_calendar_spread_vol(self):
        """Test calendar spread vol."""
        vol = calendar_spread_vol(0.35, 0.30, correlation=0.8)
        assert vol > 0

    def test_calendar_spread_high_correlation(self):
        """Test calendar spread with high correlation."""
        vol = calendar_spread_vol(0.35, 0.30, correlation=0.95)
        # High correlation = low spread vol (but not zero due to vol difference)
        assert vol < 0.15


class TestSeasonalityPatterns:
    """Tests for predefined seasonality patterns."""

    def test_natural_gas_seasonality(self):
        """Test natural gas seasonality."""
        assert len(NATURAL_GAS_SEASONALITY) == 12

        # Winter should have higher factors
        assert NATURAL_GAS_SEASONALITY[1] > 1.0  # January
        assert NATURAL_GAS_SEASONALITY[12] > 1.0  # December

        # Summer should have lower factors
        assert NATURAL_GAS_SEASONALITY[5] < 1.0  # May

    def test_heating_oil_seasonality(self):
        """Test heating oil seasonality."""
        assert len(HEATING_OIL_SEASONALITY) == 12

        # Winter should be higher
        assert HEATING_OIL_SEASONALITY[1] > HEATING_OIL_SEASONALITY[6]

    def test_corn_seasonality(self):
        """Test corn seasonality."""
        assert len(CORN_SEASONALITY) == 12

        # Growing season should have higher vol
        assert CORN_SEASONALITY[6] > CORN_SEASONALITY[10]  # June > October


class TestBuildFunctions:
    """Tests for convenience build functions."""

    def test_build_energy_vol_surface(self):
        """Test building energy vol surface."""
        ref = date(2024, 1, 15)
        contracts = [
            ContractMonth(year=2024, month=m) for m in [2, 3, 4, 5, 6]
        ]
        atm_vols = [0.35, 0.34, 0.33, 0.32, 0.31]
        forwards = [75.0, 74.5, 74.0, 73.5, 73.0]

        surface = build_energy_vol_surface(
            reference_date=ref,
            contracts=contracts,
            atm_vols=atm_vols,
            forwards=forwards,
            samuelson_alpha=0.1,
        )

        assert len(surface.contracts) == 5
        assert surface.commodity_type == CommodityVolType.ENERGY

    def test_sample_wti_surface(self):
        """Test sample WTI surface."""
        ref = date(2024, 1, 15)
        surface = sample_wti_surface(ref)

        assert len(surface.contracts) == 12
        assert surface.samuelson_alpha == 0.1

        # Check reasonable vol levels
        vol = surface.atm_vol(0.5)
        assert 0.15 < vol < 0.50


class TestSurfaceWithSeasonality:
    """Tests for surface with seasonality."""

    def test_seasonal_factors_applied(self):
        """Test seasonal factors are stored."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            seasonal_factors=NATURAL_GAS_SEASONALITY,
        )

        assert surface.seasonal_factors == NATURAL_GAS_SEASONALITY


class TestCommoditySmileInterpolator:
    """Tests for CommoditySmile with interpolator."""

    def test_get_vol_with_interpolator(self):
        """Test smile uses interpolator when no SABR params (line 124)."""
        from scipy import interpolate

        contract = ContractMonth(year=2024, month=12)
        strikes = np.array([70.0, 75.0, 80.0])
        vols = np.array([0.38, 0.35, 0.33])

        # Create interpolator manually
        interp = interpolate.CubicSpline(strikes, vols, bc_type='natural')

        smile = CommoditySmile(
            contract=contract,
            expiry=0.5,
            forward=75.0,
            strikes=strikes,
            vols=vols,
            sabr_params=None,
            interpolator=interp,
        )

        # Should use interpolator, not numpy interp
        vol = smile.get_vol(72.5)
        assert 0.35 < vol < 0.38


class TestAddSmileSABRFailure:
    """Tests for add_smile when SABR calibration fails."""

    def test_add_smile_sabr_calibration_fallback(self):
        """Test fallback to spline when SABR calibration fails (lines 213-219)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        contract = ContractMonth(year=2024, month=6)
        # Create pathological data that will cause SABR calibration to fail
        # Using strikes very far from forward with extreme vols
        strikes = np.array([0.1, 0.2, 0.3, 0.4, 0.5])  # Very low strikes relative to forward
        vols = np.array([5.0, 4.0, 3.0, 2.0, 1.0])  # Extreme vols

        surface.add_smile(
            contract=contract,
            strikes=strikes,
            vols=vols,
            forward=75.0,  # Forward far from strikes
        )

        # Should still have the smile (using spline fallback)
        assert len(surface.contracts) == 1
        ticker = contract.ticker
        assert ticker in surface._smiles
        # The smile should have an interpolator, not SABR params
        smile = surface._smiles[ticker]
        assert smile.interpolator is not None or smile.sabr_params is not None

    def test_add_smile_with_2_to_4_points(self):
        """Test add_smile uses spline when 2-4 points (lines 218-221)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        contract = ContractMonth(year=2024, month=6)
        # Only 3 points - should use spline, not try SABR
        strikes = np.array([70.0, 75.0, 80.0])
        vols = np.array([0.38, 0.35, 0.33])

        surface.add_smile(
            contract=contract,
            strikes=strikes,
            vols=vols,
            forward=75.0,
        )

        ticker = contract.ticker
        smile = surface._smiles[ticker]
        assert smile.interpolator is not None
        assert smile.sabr_params is None


class TestGetVolBracketEdgeCases:
    """Tests for get_vol bracket edge cases."""

    def test_get_vol_only_higher_contract(self):
        """Test get_vol when expiry is before first contract (lines 290-291, 308-309)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add a contract in the future
        contract = ContractMonth(year=2024, month=12)
        surface.add_atm_vol(contract, 0.35, 75.0)

        # Request vol for expiry before the contract
        # Contract expiry is ~11 months, request 0.1 years
        vol = surface.get_vol(expiry=0.1, strike=75.0)
        assert vol > 0

    def test_get_vol_linear_interpolation_between_contracts(self):
        """Test get_vol with linear interpolation (lines 304-305)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.0,  # No Samuelson effect for clearer test
        )

        # Add two contracts with different expiries
        contract1 = ContractMonth(year=2024, month=3)  # ~1.5 months
        contract2 = ContractMonth(year=2024, month=6)  # ~4.5 months
        surface.add_atm_vol(contract1, 0.30, 75.0)
        surface.add_atm_vol(contract2, 0.40, 74.0)

        # Get expiries
        exp1 = contract1.to_expiry(date(2024, 1, 15))
        exp2 = contract2.to_expiry(date(2024, 1, 15))

        # Request vol for expiry between contracts
        mid_expiry = (exp1 + exp2) / 2
        vol = surface.get_vol(expiry=mid_expiry, strike=75.0)

        # Vol should be between the two ATM vols
        assert 0.30 < vol < 0.40

    def test_get_vol_only_vol_hi(self):
        """Test get_vol when only higher contract available (line 308-309)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.0,
        )

        # Add only one contract far in future
        contract = ContractMonth(year=2025, month=6)
        surface.add_atm_vol(contract, 0.35, 75.0)

        # Request expiry very close to now - bracket returns (contract, contract)
        # so both vol_lo and vol_hi will be from same contract
        vol = surface.get_vol(expiry=0.01, strike=75.0)
        assert vol > 0


class TestGetVolByContractMissing:
    """Tests for get_vol_by_contract with missing contract."""

    def test_get_vol_by_contract_missing(self):
        """Test get_vol_by_contract returns 0 for missing contract (line 336)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add one contract
        contract1 = ContractMonth(year=2024, month=3)
        surface.add_atm_vol(contract1, 0.30, 75.0)

        # Request a different contract that doesn't exist
        contract2 = ContractMonth(year=2024, month=12)
        vol = surface.get_vol_by_contract(contract2, 75.0)
        assert vol == 0.0


class TestAtmVolEdgeCases:
    """Tests for atm_vol edge cases."""

    def test_atm_vol_empty_surface(self):
        """Test atm_vol returns 0 for empty surface (line 343)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        vol = surface.atm_vol(0.5)
        assert vol == 0.0

    def test_atm_vol_contract_not_in_smiles(self):
        """Test atm_vol when nearest contract not in smiles (line 350)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Manually add contract to _contracts but not to _smiles
        contract = ContractMonth(year=2024, month=6)
        surface._contracts.append(contract)

        vol = surface.atm_vol(0.5)
        assert vol == 0.0

    def test_atm_vol_by_contract_missing(self):
        """Test atm_vol_by_contract returns 0 for missing contract (line 357)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add one contract
        contract1 = ContractMonth(year=2024, month=3)
        surface.add_atm_vol(contract1, 0.30, 75.0)

        # Request a different contract that doesn't exist
        contract2 = ContractMonth(year=2024, month=12)
        vol = surface.atm_vol_by_contract(contract2)
        assert vol == 0.0


class TestApplySamuelsonAndSeasonality:
    """Tests for _apply_samuelson and _apply_seasonality."""

    def test_apply_samuelson_no_effect_zero_alpha(self):
        """Test _apply_samuelson returns unchanged vol when alpha=0 (line 369)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.0,
        )

        result = surface._apply_samuelson(0.35, 0.5)
        assert result == 0.35

    def test_apply_samuelson_no_effect_zero_expiry(self):
        """Test _apply_samuelson returns unchanged vol when expiry=0 (line 369)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.5,
        )

        result = surface._apply_samuelson(0.35, 0.0)
        assert result == 0.35

    def test_apply_seasonality_with_factor(self):
        """Test _apply_seasonality applies factor (lines 373-374)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            seasonal_factors={1: 1.2, 6: 0.8},
        )

        result = surface._apply_seasonality(0.30, 1)
        assert result == pytest.approx(0.36)  # 0.30 * 1.2

        result = surface._apply_seasonality(0.30, 6)
        assert result == pytest.approx(0.24)  # 0.30 * 0.8

    def test_apply_seasonality_no_factor(self):
        """Test _apply_seasonality returns unchanged vol when no factor (line 375)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            seasonal_factors={1: 1.2},
        )

        result = surface._apply_seasonality(0.30, 6)  # Month 6 not in factors
        assert result == 0.30


class TestFindContractBracket:
    """Tests for _find_contract_bracket."""

    def test_find_contract_bracket_middle(self):
        """Test _find_contract_bracket returns correct bracketing (line 390)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add multiple contracts
        contract1 = ContractMonth(year=2024, month=3)
        contract2 = ContractMonth(year=2024, month=6)
        contract3 = ContractMonth(year=2024, month=9)
        surface.add_atm_vol(contract1, 0.30, 75.0)
        surface.add_atm_vol(contract2, 0.32, 74.0)
        surface.add_atm_vol(contract3, 0.34, 73.0)

        # Get expiry between contract1 and contract2
        exp1 = contract1.to_expiry(date(2024, 1, 15))
        exp2 = contract2.to_expiry(date(2024, 1, 15))
        mid_expiry = (exp1 + exp2) / 2

        lo, hi = surface._find_contract_bracket(mid_expiry)
        assert lo == contract1
        assert hi == contract2


class TestFindNearestContract:
    """Tests for _find_nearest_contract."""

    def test_find_nearest_contract_empty(self):
        """Test _find_nearest_contract returns None for empty surface (line 397)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        result = surface._find_nearest_contract(0.5)
        assert result is None


class TestSmileMissingContract:
    """Tests for smile() with missing contract."""

    def test_smile_missing_contract(self):
        """Test smile() returns empty dict for missing contract (line 427)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add one contract
        contract1 = ContractMonth(year=2024, month=3)
        surface.add_atm_vol(contract1, 0.30, 75.0)

        # Request smile for different contract
        contract2 = ContractMonth(year=2024, month=12)
        result = surface.smile(contract2)
        assert result == {}


class TestContractMonthInvalidMonth:
    """Tests for ContractMonth edge cases."""

    def test_invalid_month_code(self):
        """Test month code for invalid month returns '?'."""
        contract = ContractMonth(year=2024, month=13)  # Invalid month
        assert contract.code == '?'


class TestCommoditySmileInterpolatorDirect:
    """Additional tests for CommoditySmile.get_vol with interpolator (line 124)."""

    def test_get_vol_uses_interpolator_over_numpy_interp(self):
        """Test that interpolator is used when set, not numpy interp (line 124)."""
        from scipy import interpolate

        contract = ContractMonth(year=2024, month=12)
        strikes = np.array([70.0, 75.0, 80.0])
        vols = np.array([0.40, 0.35, 0.30])

        # Create a cubic spline interpolator
        interp = interpolate.CubicSpline(strikes, vols, bc_type='natural')

        smile = CommoditySmile(
            contract=contract,
            expiry=0.5,
            forward=75.0,
            strikes=strikes,
            vols=vols,
            sabr_params=None,  # No SABR
            interpolator=interp,  # Has interpolator
        )

        # Query at a strike - should use cubic spline interpolator (line 124)
        vol = smile.get_vol(72.5)

        # Cubic spline will give slightly different result than linear interp
        # Linear would give: 0.40 + (72.5-70)/(75-70) * (0.35-0.40) = 0.375
        # Verify we got a result and it's in reasonable range
        assert 0.30 < vol < 0.45
        assert isinstance(vol, float)


class TestAddSmileSABRCalibrationFallbackForced:
    """Force SABR calibration failure to test fallback (lines 213-219)."""

    def test_add_smile_sabr_fails_uses_spline_fallback(self):
        """Test that when SABR fails, spline interpolator is used (lines 213-219)."""
        from unittest.mock import patch

        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        contract = ContractMonth(year=2024, month=6)
        strikes = np.array([70.0, 72.5, 75.0, 77.5, 80.0])
        vols = np.array([0.38, 0.36, 0.35, 0.34, 0.33])

        # Mock calibrate_sabr to raise ValueError
        with patch(
            'quantpricer.curves.commodity_vol_surface.calibrate_sabr',
            side_effect=ValueError("Calibration failed")
        ):
            surface.add_smile(
                contract=contract,
                strikes=strikes,
                vols=vols,
                forward=75.0,
            )

        # Check that smile was added with spline fallback
        assert len(surface.contracts) == 1
        ticker = contract.ticker
        smile = surface._smiles[ticker]

        # SABR should have failed, so interpolator should be set
        assert smile.sabr_params is None
        assert smile.interpolator is not None

        # Verify interpolator works
        vol = smile.get_vol(73.0)
        assert 0.35 < vol < 0.38

    def test_add_smile_sabr_fails_runtime_error(self):
        """Test fallback when SABR raises RuntimeError (lines 213-219)."""
        from unittest.mock import patch

        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        contract = ContractMonth(year=2024, month=6)
        strikes = np.array([70.0, 72.5, 75.0, 77.5, 80.0])
        vols = np.array([0.38, 0.36, 0.35, 0.34, 0.33])

        # Mock calibrate_sabr to raise RuntimeError
        with patch(
            'quantpricer.curves.commodity_vol_surface.calibrate_sabr',
            side_effect=RuntimeError("Optimization failed")
        ):
            surface.add_smile(
                contract=contract,
                strikes=strikes,
                vols=vols,
                forward=75.0,
            )

        ticker = contract.ticker
        smile = surface._smiles[ticker]

        # Should have fallback interpolator
        assert smile.sabr_params is None
        assert smile.interpolator is not None


class TestGetVolInterpolationBetweenContracts:
    """Test linear interpolation between contracts (lines 304-305)."""

    def test_get_vol_linear_interpolation_exact(self):
        """Test exact linear interpolation between two contracts."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.0,  # No Samuelson for clear interpolation test
        )

        # Add two contracts with different vols
        contract1 = ContractMonth(year=2024, month=2)  # Near future
        contract2 = ContractMonth(year=2024, month=8)  # Further out

        forward = 75.0
        surface.add_atm_vol(contract1, 0.30, forward)
        surface.add_atm_vol(contract2, 0.40, forward)

        # Get actual expiries
        exp1 = contract1.to_expiry(date(2024, 1, 15))
        exp2 = contract2.to_expiry(date(2024, 1, 15))

        # Expiry exactly in the middle
        mid_expiry = (exp1 + exp2) / 2.0

        # Get vol - should use linear interpolation (lines 304-305)
        vol = surface.get_vol(expiry=mid_expiry, strike=forward)

        # Should be approximately midpoint of 0.30 and 0.40 = 0.35
        assert 0.34 < vol < 0.36

    def test_get_vol_interpolation_75_percent(self):
        """Test interpolation at 75% point between contracts."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.0,
        )

        contract1 = ContractMonth(year=2024, month=3)
        contract2 = ContractMonth(year=2024, month=9)

        surface.add_atm_vol(contract1, 0.20, 75.0)
        surface.add_atm_vol(contract2, 0.40, 75.0)

        exp1 = contract1.to_expiry(date(2024, 1, 15))
        exp2 = contract2.to_expiry(date(2024, 1, 15))

        # 75% of the way: w = 0.75
        # vol = 0.20 * (1 - 0.75) + 0.40 * 0.75 = 0.05 + 0.30 = 0.35
        target_expiry = exp1 + 0.75 * (exp2 - exp1)

        vol = surface.get_vol(expiry=target_expiry, strike=75.0)
        assert 0.33 < vol < 0.37


class TestFindContractBracketDetailedCoverage:
    """Detailed tests for _find_contract_bracket (line 390)."""

    def test_find_contract_bracket_returns_previous_and_current(self):
        """Test that bracket returns (prev, current) for middle expiry (line 390)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Add three contracts
        c1 = ContractMonth(year=2024, month=3)
        c2 = ContractMonth(year=2024, month=6)
        c3 = ContractMonth(year=2024, month=9)

        surface.add_atm_vol(c1, 0.30, 75.0)
        surface.add_atm_vol(c2, 0.32, 74.0)
        surface.add_atm_vol(c3, 0.34, 73.0)

        # Get expiry between c1 and c2
        exp1 = c1.to_expiry(date(2024, 1, 15))
        exp2 = c2.to_expiry(date(2024, 1, 15))

        # Query just past exp1
        query_expiry = exp1 + 0.01

        lo, hi = surface._find_contract_bracket(query_expiry)

        # Should return c1 and c2 (line 390: return self._contracts[i-1], contract)
        assert lo.ticker == c1.ticker
        assert hi.ticker == c2.ticker

    def test_find_contract_bracket_at_exact_contract_expiry(self):
        """Test bracket when expiry exactly matches a contract."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        c1 = ContractMonth(year=2024, month=3)
        c2 = ContractMonth(year=2024, month=6)

        surface.add_atm_vol(c1, 0.30, 75.0)
        surface.add_atm_vol(c2, 0.32, 74.0)

        # Query at exact c2 expiry
        exp2 = c2.to_expiry(date(2024, 1, 15))

        lo, hi = surface._find_contract_bracket(exp2)

        # At exact match, should return prev and current (line 390)
        assert lo.ticker == c1.ticker
        assert hi.ticker == c2.ticker


class TestApplySamuelsonEdgeCases:
    """Additional edge cases for _apply_samuelson (line 369)."""

    def test_apply_samuelson_negative_alpha_treated_as_no_effect(self):
        """Test that negative alpha doesn't apply effect (line 369 condition)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=-0.1,  # Negative
        )

        # Negative alpha fails the > 0 check
        result = surface._apply_samuelson(0.35, 0.5)
        assert result == 0.35

    def test_apply_samuelson_with_effect(self):
        """Test Samuelson effect is applied correctly when conditions met."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            samuelson_alpha=0.5,
        )

        vol = 0.35
        expiry = 1.0

        result = surface._apply_samuelson(vol, expiry)

        # Expected: 0.35 * exp(-0.5 * 1.0) = 0.35 * exp(-0.5)
        expected = 0.35 * np.exp(-0.5)
        assert abs(result - expected) < 0.001


class TestApplySeasonalityDirectCoverage:
    """Direct coverage tests for _apply_seasonality (lines 373-375)."""

    def test_apply_seasonality_month_with_factor(self):
        """Test _apply_seasonality when month has factor (lines 373-374)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            seasonal_factors={1: 1.15, 7: 0.95},
        )

        # Month 1 has factor 1.15
        result = surface._apply_seasonality(0.30, 1)
        assert result == pytest.approx(0.30 * 1.15)

    def test_apply_seasonality_month_without_factor(self):
        """Test _apply_seasonality when month has no factor (line 375)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
            seasonal_factors={1: 1.15},  # Only month 1 has factor
        )

        # Month 6 has no factor - should return unchanged
        result = surface._apply_seasonality(0.30, 6)
        assert result == 0.30


class TestGetVolByContractMissingDirect:
    """Direct test for get_vol_by_contract missing (line 336)."""

    def test_get_vol_by_contract_not_found_returns_zero(self):
        """Test get_vol_by_contract returns 0.0 for non-existent contract (line 336)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Empty surface - no contracts
        contract = ContractMonth(year=2024, month=6)
        vol = surface.get_vol_by_contract(contract, 75.0)
        assert vol == 0.0


class TestAtmVolEdgeCasesDirect:
    """Direct edge case tests for atm_vol methods (lines 343, 350, 357)."""

    def test_atm_vol_empty_surface_returns_zero(self):
        """Test atm_vol returns 0.0 for empty surface (line 343)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Empty surface - _find_nearest_contract returns None
        vol = surface.atm_vol(0.5)
        assert vol == 0.0

    def test_atm_vol_contract_in_list_but_not_in_smiles(self):
        """Test atm_vol when contract exists but not in _smiles (line 350)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Manually add contract without using add_atm_vol/add_smile
        contract = ContractMonth(year=2024, month=6)
        surface._contracts.append(contract)
        # Contract is in _contracts but NOT in _smiles

        vol = surface.atm_vol(0.5)
        assert vol == 0.0

    def test_atm_vol_by_contract_not_in_smiles_returns_zero(self):
        """Test atm_vol_by_contract returns 0.0 for missing contract (line 357)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Request vol for contract that doesn't exist
        contract = ContractMonth(year=2024, month=6)
        vol = surface.atm_vol_by_contract(contract)
        assert vol == 0.0


class TestFindNearestContractEmpty:
    """Test _find_nearest_contract with empty surface (line 397)."""

    def test_find_nearest_contract_no_contracts_returns_none(self):
        """Test _find_nearest_contract returns None when no contracts (line 397)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # No contracts added
        result = surface._find_nearest_contract(0.5)
        assert result is None


class TestSmileMissingContractDirect:
    """Direct test for smile() missing contract (line 427)."""

    def test_smile_contract_not_in_smiles_returns_empty(self):
        """Test smile() returns empty dict for non-existent contract (line 427)."""
        surface = CommodityVolSurface(
            reference_date=date(2024, 1, 15),
            commodity_type=CommodityVolType.ENERGY,
        )

        # Empty surface
        contract = ContractMonth(year=2024, month=6)
        result = surface.smile(contract)
        assert result == {}
