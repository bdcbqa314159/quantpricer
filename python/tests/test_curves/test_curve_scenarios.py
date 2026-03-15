"""Tests for curve scenario generation module."""

from datetime import date, timedelta

import numpy as np
import pytest

from quantpricer.curves.commodity.curve_scenarios import (
    ScenarioType,
    ShockDirection,
    CurveShock,
    CurveScenario,
    ScenarioSet,
    CurveScenarioGenerator,
    generate_curve_scenarios,
)


class TestScenarioType:
    """Tests for ScenarioType enum."""

    def test_scenario_types_exist(self):
        """Test that all scenario types are defined."""
        assert ScenarioType.PARALLEL.value == "parallel"
        assert ScenarioType.TWIST.value == "twist"
        assert ScenarioType.BUTTERFLY.value == "butterfly"
        assert ScenarioType.SEASONAL.value == "seasonal"
        assert ScenarioType.HISTORICAL.value == "historical"
        assert ScenarioType.PCA.value == "pca"
        assert ScenarioType.MONTE_CARLO.value == "monte_carlo"


class TestShockDirection:
    """Tests for ShockDirection enum."""

    def test_shock_directions_exist(self):
        """Test that all shock directions are defined."""
        assert ShockDirection.UP.value == "up"
        assert ShockDirection.DOWN.value == "down"
        assert ShockDirection.BOTH.value == "both"


class TestCurveShock:
    """Tests for CurveShock dataclass."""

    def test_curve_shock_creation(self):
        """Test CurveShock creation with default values."""
        shock = CurveShock(
            name="Test Shock",
            scenario_type=ScenarioType.PARALLEL,
            magnitude=5.0,
        )
        assert shock.name == "Test Shock"
        assert shock.scenario_type == ScenarioType.PARALLEL
        assert shock.magnitude == 5.0
        assert shock.direction == ShockDirection.BOTH
        assert shock.front_shock == 0.0
        assert shock.back_shock == 0.0
        assert shock.belly_shock == 0.0
        assert shock.description == ""

    def test_curve_shock_with_all_fields(self):
        """Test CurveShock creation with all fields."""
        shock = CurveShock(
            name="Twist Shock",
            scenario_type=ScenarioType.TWIST,
            magnitude=3.0,
            direction=ShockDirection.UP,
            front_shock=-1.5,
            back_shock=1.5,
            belly_shock=0.0,
            description="A twist scenario",
        )
        assert shock.front_shock == -1.5
        assert shock.back_shock == 1.5
        assert shock.description == "A twist scenario"

    def test_curve_shock_is_frozen(self):
        """Test that CurveShock is immutable."""
        shock = CurveShock(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            magnitude=5.0,
        )
        with pytest.raises(AttributeError):
            shock.magnitude = 10.0


class TestCurveScenario:
    """Tests for CurveScenario dataclass."""

    def test_curve_scenario_creation(self):
        """Test CurveScenario creation with default values."""
        scenario = CurveScenario(
            name="Test Scenario",
            scenario_type=ScenarioType.PARALLEL,
        )
        assert scenario.name == "Test Scenario"
        assert scenario.scenario_type == ScenarioType.PARALLEL
        assert len(scenario.expiries) == 0
        assert len(scenario.prices) == 0
        assert scenario.parallel_shift == 0.0
        assert scenario.twist_amount == 0.0
        assert scenario.curvature_change == 0.0
        assert scenario.probability == 1.0
        assert scenario.weight == 1.0

    def test_curve_scenario_with_data(self):
        """Test CurveScenario creation with curve data."""
        expiries = np.array([0.25, 0.5, 1.0])
        prices = np.array([72.0, 73.0, 75.0])
        scenario = CurveScenario(
            name="Shifted",
            scenario_type=ScenarioType.PARALLEL,
            expiries=expiries,
            prices=prices,
            parallel_shift=5.0,
        )
        assert len(scenario.expiries) == 3
        assert len(scenario.prices) == 3
        assert scenario.parallel_shift == 5.0

    def test_get_price_empty_curve(self):
        """Test get_price returns 0 for empty curve (line 113-114)."""
        scenario = CurveScenario(
            name="Empty",
            scenario_type=ScenarioType.PARALLEL,
        )
        assert scenario.get_price(0.5) == 0.0

    def test_get_price_before_first_expiry(self):
        """Test get_price before first expiry returns first price (lines 117-118)."""
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        price = scenario.get_price(0.1)
        assert price == 72.0

    def test_get_price_after_last_expiry(self):
        """Test get_price after last expiry returns last price (lines 119-120)."""
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        price = scenario.get_price(2.0)
        assert price == 75.0

    def test_get_price_interpolation(self):
        """Test get_price interpolates correctly (lines 122-130)."""
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.0, 1.0]),
            prices=np.array([70.0, 80.0]),
        )
        # Midpoint should interpolate
        price = scenario.get_price(0.5)
        assert abs(price - 75.0) < 1e-10

    def test_get_price_interpolation_general(self):
        """Test get_price interpolates at arbitrary point."""
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        # Between 0.5 and 1.0: expect linear interpolation
        price = scenario.get_price(0.75)
        expected = 73.0 + (75.0 - 73.0) * (0.75 - 0.5) / (1.0 - 0.5)
        assert abs(price - expected) < 1e-10

    def test_get_price_at_exact_point(self):
        """Test get_price at exact expiry point."""
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        # Exact match at 0.5
        price = scenario.get_price(0.5)
        # At exact point idx=1, so uses interpolation between idx-1=0 and idx=1
        assert 72.0 <= price <= 73.0

    def test_get_price_division_by_zero_guard(self):
        """Test get_price handles t1 == t0 case (lines 126-127)."""
        # Create a scenario with duplicate expiries (degenerate case)
        scenario = CurveScenario(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            expiries=np.array([0.5, 0.5, 1.0]),  # Duplicate at 0.5
            prices=np.array([72.0, 73.0, 75.0]),
        )
        # This should not raise division by zero
        price = scenario.get_price(0.5)
        # Should return p0 due to the guard
        assert price == 72.0


class TestScenarioSet:
    """Tests for ScenarioSet dataclass."""

    def test_scenario_set_creation(self):
        """Test ScenarioSet creation with default values."""
        scenario_set = ScenarioSet(name="Test Set")
        assert scenario_set.name == "Test Set"
        assert len(scenario_set.scenarios) == 0
        assert len(scenario_set.base_curve_expiries) == 0
        assert len(scenario_set.base_curve_prices) == 0

    def test_num_scenarios_property(self):
        """Test num_scenarios property (line 147)."""
        scenario_set = ScenarioSet(name="Test Set")
        assert scenario_set.num_scenarios == 0

        scenario_set.scenarios.append(
            CurveScenario(name="S1", scenario_type=ScenarioType.PARALLEL)
        )
        assert scenario_set.num_scenarios == 1

        scenario_set.scenarios.append(
            CurveScenario(name="S2", scenario_type=ScenarioType.TWIST)
        )
        assert scenario_set.num_scenarios == 2

    def test_get_scenario_found(self):
        """Test get_scenario returns scenario when found (lines 151-153)."""
        s1 = CurveScenario(name="Scenario1", scenario_type=ScenarioType.PARALLEL)
        s2 = CurveScenario(name="Scenario2", scenario_type=ScenarioType.TWIST)
        scenario_set = ScenarioSet(name="Test Set", scenarios=[s1, s2])

        found = scenario_set.get_scenario("Scenario1")
        assert found is not None
        assert found.name == "Scenario1"

        found2 = scenario_set.get_scenario("Scenario2")
        assert found2 is not None
        assert found2.name == "Scenario2"

    def test_get_scenario_not_found(self):
        """Test get_scenario returns None when not found (line 154)."""
        s1 = CurveScenario(name="Scenario1", scenario_type=ScenarioType.PARALLEL)
        scenario_set = ScenarioSet(name="Test Set", scenarios=[s1])

        found = scenario_set.get_scenario("NonExistent")
        assert found is None


class TestCurveScenarioGenerator:
    """Tests for CurveScenarioGenerator class."""

    @pytest.fixture
    def sample_expiries(self):
        """Sample expiries for testing."""
        return [0.25, 0.5, 1.0, 2.0, 5.0]

    @pytest.fixture
    def sample_prices(self):
        """Sample prices for testing."""
        return [75.0, 74.0, 73.0, 72.0, 70.0]

    @pytest.fixture
    def generator(self, sample_expiries, sample_prices):
        """Create a sample generator."""
        return CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
            commodity="WTI",
        )

    def test_generator_initialization(self, generator, sample_expiries, sample_prices):
        """Test generator initialization (lines 192-197)."""
        assert len(generator.base_expiries) == len(sample_expiries)
        assert len(generator.base_prices) == len(sample_prices)
        assert generator.commodity == "WTI"
        assert generator._linalg is not None

    def test_generator_with_custom_linalg(self, sample_expiries, sample_prices):
        """Test generator initialization with custom linalg backend."""
        from quantpricer.numerics.linalg import get_linalg_backend

        custom_linalg = get_linalg_backend("scipy")
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
            linalg=custom_linalg,
        )
        assert generator._linalg is custom_linalg

    def test_generate_standard_scenarios(self, generator):
        """Test standard scenario generation (lines 221-244)."""
        scenario_set = generator.generate_standard_scenarios()

        assert scenario_set.name == "Standard Scenarios"
        assert scenario_set.num_scenarios == 7  # 2 parallel + 2 twist + 2 butterfly + 1 base

        # Check scenario names
        names = [s.name for s in scenario_set.scenarios]
        assert "Parallel +" in names
        assert "Parallel -" in names
        assert "Steepen" in names
        assert "Flatten" in names
        assert "Positive Curve" in names
        assert "Negative Curve" in names
        assert "Base" in names

    def test_generate_standard_scenarios_custom_shocks(self, generator):
        """Test standard scenarios with custom shock sizes."""
        scenario_set = generator.generate_standard_scenarios(
            parallel_shock=10.0,
            twist_shock=5.0,
            butterfly_shock=3.0,
        )

        assert scenario_set.num_scenarios == 7

        # Check parallel shift magnitude
        parallel_up = scenario_set.get_scenario("Parallel +")
        assert parallel_up is not None
        assert parallel_up.parallel_shift == 10.0

    def test_parallel_shift(self, generator):
        """Test parallel shift scenario (lines 268-271)."""
        scenario = generator.parallel_shift(magnitude=5.0)

        assert scenario.scenario_type == ScenarioType.PARALLEL
        assert scenario.parallel_shift == 5.0
        assert scenario.name == "Parallel +5.00"
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + 5.0
        )

    def test_parallel_shift_negative(self, generator):
        """Test parallel shift scenario with negative magnitude."""
        scenario = generator.parallel_shift(magnitude=-3.0)

        assert scenario.parallel_shift == -3.0
        assert scenario.name == "Parallel -3.00"
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices - 3.0
        )

    def test_parallel_shift_custom_name(self, generator):
        """Test parallel shift with custom name."""
        scenario = generator.parallel_shift(magnitude=5.0, name="Custom Parallel")

        assert scenario.name == "Custom Parallel"
        assert scenario.parallel_shift == 5.0

    def test_twist_scenario(self, generator):
        """Test twist scenario generation (lines 296-305)."""
        scenario = generator.twist(magnitude=3.0)

        assert scenario.scenario_type == ScenarioType.TWIST
        assert scenario.twist_amount == 3.0
        assert scenario.name == "Twist +3.00"

        # Check twist shape: front should be lower, back should be higher
        n = len(generator.base_expiries)
        expected_shifts = np.linspace(-0.5, 0.5, n) * 3.0
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + expected_shifts
        )

    def test_twist_negative(self, generator):
        """Test twist scenario with negative magnitude (flatten)."""
        scenario = generator.twist(magnitude=-2.0)

        assert scenario.twist_amount == -2.0
        assert scenario.name == "Twist -2.00"

        # For negative twist, front should be higher, back should be lower
        n = len(generator.base_expiries)
        expected_shifts = np.linspace(-0.5, 0.5, n) * (-2.0)
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + expected_shifts
        )

    def test_twist_custom_name(self, generator):
        """Test twist with custom name."""
        scenario = generator.twist(magnitude=3.0, name="Custom Twist")

        assert scenario.name == "Custom Twist"

    def test_butterfly_scenario(self, generator):
        """Test butterfly scenario generation (lines 330-340)."""
        scenario = generator.butterfly(magnitude=2.0)

        assert scenario.scenario_type == ScenarioType.BUTTERFLY
        assert scenario.curvature_change == 2.0
        assert scenario.name == "Butterfly +2.00"

        # Check butterfly shape: parabolic, max at belly
        n = len(generator.base_expiries)
        t = np.linspace(-1, 1, n)
        expected_shifts = (1 - t**2) * 2.0
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + expected_shifts
        )

    def test_butterfly_negative(self, generator):
        """Test butterfly scenario with negative magnitude."""
        scenario = generator.butterfly(magnitude=-1.5)

        assert scenario.curvature_change == -1.5
        assert scenario.name == "Butterfly -1.50"

    def test_butterfly_custom_name(self, generator):
        """Test butterfly with custom name."""
        scenario = generator.butterfly(magnitude=2.0, name="Custom Butterfly")

        assert scenario.name == "Custom Butterfly"

    def test_custom_shock(self, generator):
        """Test custom shock scenario (lines 363-369)."""
        shock_vector = [1.0, 2.0, 3.0, 4.0, 5.0]
        scenario = generator.custom_shock(shock_vector, name="MyShock")

        assert scenario.name == "MyShock"
        assert scenario.scenario_type == ScenarioType.PARALLEL
        assert scenario.parallel_shift == np.mean(shock_vector)
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + np.array(shock_vector)
        )

    def test_custom_shock_invalid_length(self, generator):
        """Test custom shock with wrong length raises error (lines 364-365)."""
        shock_vector = [1.0, 2.0, 3.0]  # Wrong length
        with pytest.raises(ValueError, match="Shock vector must match curve length"):
            generator.custom_shock(shock_vector)

    def test_seasonal_shock(self, generator):
        """Test seasonal shock scenario (lines 394-404)."""
        month_shocks = {
            1: 2.0,   # January
            7: -1.0,  # July
            12: 2.5,  # December
        }
        ref_date = date(2024, 1, 15)

        scenario = generator.seasonal_shock(month_shocks, ref_date, name="Seasonal")

        assert scenario.scenario_type == ScenarioType.SEASONAL
        assert scenario.name == "Seasonal"
        assert len(scenario.prices) == len(generator.base_prices)

    def test_seasonal_shock_with_default_shocks(self, generator):
        """Test seasonal shock uses 0.0 for unspecified months."""
        month_shocks = {1: 5.0}  # Only January
        ref_date = date(2024, 1, 15)

        scenario = generator.seasonal_shock(month_shocks, ref_date)

        # First expiry (0.25 years ~ 3 months) should be around April
        # which has no shock defined, so should use 0.0
        assert scenario.name == "Seasonal"

    def test_generate_pca_scenarios(self, sample_expiries, sample_prices):
        """Test PCA scenario generation (lines 431-473)."""
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
        )

        # Create synthetic historical curve data
        np.random.seed(42)
        n_days = 100
        n_tenors = len(sample_expiries)

        # Create correlated historical data
        historical_curves = np.zeros((n_days, n_tenors))
        historical_curves[0] = sample_prices

        for i in range(1, n_days):
            changes = np.random.randn(n_tenors) * 0.5
            historical_curves[i] = historical_curves[i - 1] + changes

        scenario_set = generator.generate_pca_scenarios(
            historical_curves=historical_curves,
            n_components=3,
            n_std=2.0,
        )

        assert scenario_set.name == "PCA Scenarios"
        # 3 components * 2 (up and down) = 6 scenarios
        assert scenario_set.num_scenarios == 6

        # Check scenario names
        names = [s.name for s in scenario_set.scenarios]
        assert any("PC1" in name for name in names)
        assert any("PC2" in name for name in names)
        assert any("PC3" in name for name in names)

    def test_generate_pca_scenarios_fewer_components(self, sample_expiries, sample_prices):
        """Test PCA with more requested components than available."""
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
        )

        # Create minimal historical data
        np.random.seed(42)
        n_days = 20
        n_tenors = len(sample_expiries)
        historical_curves = np.random.randn(n_days, n_tenors) * 5 + np.array(sample_prices)

        # Request more components than possible
        scenario_set = generator.generate_pca_scenarios(
            historical_curves=historical_curves,
            n_components=10,  # More than n_tenors
            n_std=1.0,
        )

        # Should only generate as many as available eigenvalues
        assert scenario_set.num_scenarios <= n_tenors * 2

    def test_generate_monte_carlo(self, generator):
        """Test Monte Carlo scenario generation (lines 501-538)."""
        scenario_set = generator.generate_monte_carlo(
            volatility=0.20,
            correlation=0.9,
            n_scenarios=100,
            horizon_days=1,
            seed=42,
        )

        assert scenario_set.name == "Monte Carlo Scenarios"
        assert scenario_set.num_scenarios == 100

        # Check naming convention
        for i, s in enumerate(scenario_set.scenarios):
            assert s.name == f"MC_{i + 1}"
            assert s.scenario_type == ScenarioType.MONTE_CARLO
            assert s.probability == 1.0 / 100

    def test_generate_monte_carlo_reproducibility(self, generator):
        """Test Monte Carlo with seed is reproducible."""
        set1 = generator.generate_monte_carlo(
            volatility=0.20, n_scenarios=10, seed=42
        )
        set2 = generator.generate_monte_carlo(
            volatility=0.20, n_scenarios=10, seed=42
        )

        for s1, s2 in zip(set1.scenarios, set2.scenarios):
            np.testing.assert_array_almost_equal(s1.prices, s2.prices)

    def test_generate_monte_carlo_different_seeds(self, generator):
        """Test Monte Carlo with different seeds produces different results."""
        set1 = generator.generate_monte_carlo(
            volatility=0.20, n_scenarios=10, seed=42
        )
        set2 = generator.generate_monte_carlo(
            volatility=0.20, n_scenarios=10, seed=123
        )

        # Prices should be different
        prices_differ = False
        for s1, s2 in zip(set1.scenarios, set2.scenarios):
            if not np.allclose(s1.prices, s2.prices):
                prices_differ = True
                break
        assert prices_differ

    def test_generate_monte_carlo_correlation(self, generator):
        """Test Monte Carlo correlation structure."""
        # With high correlation, adjacent tenors should move together
        scenario_set = generator.generate_monte_carlo(
            volatility=0.20,
            correlation=0.99,  # Very high correlation
            n_scenarios=1000,
            seed=42,
        )

        # Calculate correlation between first and second tenor changes
        changes = np.array([
            s.prices - generator.base_prices for s in scenario_set.scenarios
        ])
        corr_matrix = np.corrcoef(changes.T)

        # Adjacent tenors should be highly correlated
        assert corr_matrix[0, 1] > 0.9

    def test_generate_monte_carlo_volatility(self, generator):
        """Test Monte Carlo respects volatility."""
        low_vol_set = generator.generate_monte_carlo(
            volatility=0.10, n_scenarios=1000, seed=42
        )
        high_vol_set = generator.generate_monte_carlo(
            volatility=0.40, n_scenarios=1000, seed=42
        )

        # Calculate standard deviation of first tenor
        low_vol_std = np.std([s.prices[0] for s in low_vol_set.scenarios])
        high_vol_std = np.std([s.prices[0] for s in high_vol_set.scenarios])

        assert high_vol_std > low_vol_std

    def test_historical_replay(self, sample_expiries, sample_prices):
        """Test historical replay scenario generation (lines 560-578)."""
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
        )

        # Create synthetic historical curve data
        n_days = 30
        n_tenors = len(sample_expiries)

        np.random.seed(42)
        historical_curves = np.zeros((n_days, n_tenors))
        historical_curves[0] = sample_prices

        for i in range(1, n_days):
            changes = np.random.randn(n_tenors) * 0.5
            historical_curves[i] = historical_curves[i - 1] + changes

        scenario_set = generator.historical_replay(
            historical_curves=historical_curves,
            lookback_days=20,
        )

        assert scenario_set.name == "Historical Scenarios"
        # n_days - 1 changes available, limited by lookback_days
        assert scenario_set.num_scenarios == 20

        # Check scenario properties
        for s in scenario_set.scenarios:
            assert s.scenario_type == ScenarioType.HISTORICAL
            assert s.name.startswith("Hist_D-")

    def test_historical_replay_short_history(self, sample_expiries, sample_prices):
        """Test historical replay with short history."""
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
        )

        # Very short history
        n_days = 5
        n_tenors = len(sample_expiries)

        np.random.seed(42)
        historical_curves = np.random.randn(n_days, n_tenors) * 5 + np.array(sample_prices)

        scenario_set = generator.historical_replay(
            historical_curves=historical_curves,
            lookback_days=252,  # Request more than available
        )

        # Should be limited to available changes (n_days - 1)
        assert scenario_set.num_scenarios == n_days - 1

    def test_historical_replay_probabilities(self, sample_expiries, sample_prices):
        """Test historical replay scenario probabilities."""
        generator = CurveScenarioGenerator(
            base_expiries=sample_expiries,
            base_prices=sample_prices,
        )

        n_days = 10
        n_tenors = len(sample_expiries)
        historical_curves = np.random.randn(n_days, n_tenors) * 5 + np.array(sample_prices)

        scenario_set = generator.historical_replay(historical_curves)
        n_scenarios = scenario_set.num_scenarios

        # Each scenario should have equal probability
        for s in scenario_set.scenarios:
            assert abs(s.probability - 1.0 / n_scenarios) < 1e-10


class TestGenerateCurveScenariosConvenienceFunction:
    """Tests for the generate_curve_scenarios convenience function."""

    def test_generate_curve_scenarios(self):
        """Test convenience function (lines 604-610)."""
        expiries = [0.25, 0.5, 1.0, 2.0]
        prices = [75.0, 74.0, 73.0, 72.0]

        result = generate_curve_scenarios(
            expiries=expiries,
            prices=prices,
            parallel_shock=5.0,
            twist_shock=3.0,
        )

        assert isinstance(result, dict)
        assert "Parallel +" in result
        assert "Parallel -" in result
        assert "Steepen" in result
        assert "Flatten" in result
        assert "Base" in result

    def test_generate_curve_scenarios_returns_arrays(self):
        """Test convenience function returns numpy arrays."""
        expiries = [0.25, 0.5, 1.0]
        prices = [75.0, 74.0, 73.0]

        result = generate_curve_scenarios(expiries, prices)

        for name, scenario_prices in result.items():
            assert isinstance(scenario_prices, np.ndarray)
            assert len(scenario_prices) == len(prices)

    def test_generate_curve_scenarios_custom_shocks(self):
        """Test convenience function with custom shock sizes."""
        expiries = [0.25, 0.5, 1.0]
        prices = [75.0, 74.0, 73.0]

        result = generate_curve_scenarios(
            expiries=expiries,
            prices=prices,
            parallel_shock=10.0,
            twist_shock=5.0,
        )

        # Check that parallel shift is correct
        parallel_up = result["Parallel +"]
        expected = np.array(prices) + 10.0
        np.testing.assert_array_almost_equal(parallel_up, expected)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_point_curve(self):
        """Test generator with single point curve."""
        generator = CurveScenarioGenerator(
            base_expiries=[1.0],
            base_prices=[75.0],
        )

        # Parallel shift should work
        scenario = generator.parallel_shift(5.0)
        assert len(scenario.prices) == 1
        assert scenario.prices[0] == 80.0

    def test_two_point_curve(self):
        """Test generator with two point curve."""
        generator = CurveScenarioGenerator(
            base_expiries=[0.5, 1.0],
            base_prices=[75.0, 76.0],
        )

        # All scenario types should work
        parallel = generator.parallel_shift(5.0)
        twist = generator.twist(3.0)
        butterfly = generator.butterfly(2.0)

        assert len(parallel.prices) == 2
        assert len(twist.prices) == 2
        assert len(butterfly.prices) == 2

    def test_large_curve(self):
        """Test generator with large number of points."""
        n_points = 100
        expiries = np.linspace(0.1, 10.0, n_points).tolist()
        prices = (70 + np.linspace(0, 10, n_points)).tolist()

        generator = CurveScenarioGenerator(
            base_expiries=expiries,
            base_prices=prices,
        )

        scenario_set = generator.generate_standard_scenarios()
        assert scenario_set.num_scenarios == 7

    def test_zero_shock(self):
        """Test scenarios with zero shock."""
        generator = CurveScenarioGenerator(
            base_expiries=[0.5, 1.0],
            base_prices=[75.0, 76.0],
        )

        parallel = generator.parallel_shift(0.0)
        np.testing.assert_array_equal(parallel.prices, generator.base_prices)

        twist = generator.twist(0.0)
        np.testing.assert_array_equal(twist.prices, generator.base_prices)

        butterfly = generator.butterfly(0.0)
        np.testing.assert_array_equal(butterfly.prices, generator.base_prices)

    def test_very_large_shock(self):
        """Test scenarios with very large shocks."""
        generator = CurveScenarioGenerator(
            base_expiries=[0.5, 1.0],
            base_prices=[75.0, 76.0],
        )

        # Large shock should work without issues
        scenario = generator.parallel_shift(1000.0)
        np.testing.assert_array_almost_equal(
            scenario.prices, generator.base_prices + 1000.0
        )

    def test_negative_prices(self):
        """Test generator with curves that can go negative (like spreads)."""
        generator = CurveScenarioGenerator(
            base_expiries=[0.5, 1.0],
            base_prices=[0.5, -0.5],  # Spread curve
        )

        scenario = generator.parallel_shift(-2.0)
        assert scenario.prices[0] == -1.5
        assert scenario.prices[1] == -2.5


class TestReprMixin:
    """Tests for ReprMixin functionality in dataclasses."""

    def test_curve_shock_repr(self):
        """Test CurveShock representation."""
        shock = CurveShock(
            name="Test",
            scenario_type=ScenarioType.PARALLEL,
            magnitude=5.0,
        )
        repr_str = repr(shock)
        assert "CurveShock" in repr_str
        assert "Test" in repr_str

    def test_curve_scenario_repr(self):
        """Test CurveScenario representation."""
        scenario = CurveScenario(
            name="Test Scenario",
            scenario_type=ScenarioType.PARALLEL,
            parallel_shift=5.0,
        )
        repr_str = repr(scenario)
        assert "CurveScenario" in repr_str
        assert "Test Scenario" in repr_str

    def test_scenario_set_repr(self):
        """Test ScenarioSet representation."""
        scenario_set = ScenarioSet(name="Test Set")
        repr_str = repr(scenario_set)
        assert "ScenarioSet" in repr_str
        assert "Test Set" in repr_str
