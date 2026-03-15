"""
Tests for CashFlowEngine and related classes.
"""

import pytest
from datetime import date
from dateutil.relativedelta import relativedelta

from quantpricer.products.fixed_income.loan import (
    LoanSpecification,
    create_term_loan,
    create_revolver,
    create_mortgage,
)
from quantpricer.engine.cashflows import (
    CashFlow,
    CashFlowSchedule,
    CashFlowEngine,
    PrepaymentModel,
    generate_loan_cashflows,
)
from quantpricer.core.enums import AmortizationType, Frequency


class TestCashFlow:
    """Tests for CashFlow data class."""

    def test_total_payment(self):
        """Test total payment calculation."""
        cf = CashFlow(
            date=date(2024, 4, 15),
            principal=100_000,
            interest=50_000,
            fee=5_000,
            prepayment=10_000,
        )
        assert cf.total_payment == 165_000

    def test_total_principal(self):
        """Test total principal calculation."""
        cf = CashFlow(
            date=date(2024, 4, 15),
            principal=100_000,
            prepayment=10_000,
        )
        assert cf.total_principal == 110_000


class TestCashFlowSchedule:
    """Tests for CashFlowSchedule class."""

    @pytest.fixture
    def sample_schedule(self):
        """Create sample schedule for testing."""
        flows = [
            CashFlow(
                date=date(2024, 4, 15),
                period=1,
                principal=0,
                interest=50_000,
                balance_before=1_000_000,
                balance_after=1_000_000,
                rate=0.05,
            ),
            CashFlow(
                date=date(2024, 7, 15),
                period=2,
                principal=500_000,
                interest=50_000,
                balance_before=1_000_000,
                balance_after=500_000,
                rate=0.05,
            ),
            CashFlow(
                date=date(2024, 10, 15),
                period=3,
                principal=500_000,
                interest=25_000,
                balance_before=500_000,
                balance_after=0,
                rate=0.05,
            ),
        ]
        return CashFlowSchedule(flows=flows, loan_id="TEST", principal=1_000_000)

    def test_len(self, sample_schedule):
        """Test schedule length."""
        assert len(sample_schedule) == 3

    def test_iteration(self, sample_schedule):
        """Test schedule iteration."""
        periods = [cf.period for cf in sample_schedule]
        assert periods == [1, 2, 3]

    def test_indexing(self, sample_schedule):
        """Test schedule indexing."""
        assert sample_schedule[0].period == 1
        assert sample_schedule[-1].period == 3

    def test_total_interest(self, sample_schedule):
        """Test total interest calculation."""
        assert sample_schedule.total_interest == 125_000

    def test_total_principal(self, sample_schedule):
        """Test total principal calculation."""
        assert sample_schedule.total_principal == 1_000_000

    def test_total_payments(self, sample_schedule):
        """Test total payments calculation."""
        assert sample_schedule.total_payments == 1_125_000

    def test_weighted_average_life(self, sample_schedule):
        """Test WAL calculation."""
        wal = sample_schedule.weighted_average_life
        # WAL should be between 0 and term
        assert 0 < wal < 1.0

    def test_filter_future(self, sample_schedule):
        """Test filtering future flows."""
        future = sample_schedule.filter_future(date(2024, 5, 1))
        assert len(future) == 2
        assert future[0].period == 2


class TestCashFlowEngineBullet:
    """Tests for bullet loan cash flows."""

    @pytest.fixture
    def bullet_loan(self):
        return create_term_loan(
            "BULLET001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
            amortization=AmortizationType.BULLET,
        )

    def test_bullet_no_principal_until_maturity(self, bullet_loan):
        """Test bullet loan has no principal until maturity."""
        engine = CashFlowEngine(bullet_loan, base_rate=0.05)
        schedule = engine.generate()

        # All flows except last should have 0 principal
        for cf in schedule.flows[:-1]:
            assert cf.principal == 0

        # Last flow should have full principal
        assert schedule.flows[-1].principal == bullet_loan.principal

    def test_bullet_wal_near_maturity(self, bullet_loan):
        """Test bullet loan WAL is near maturity."""
        engine = CashFlowEngine(bullet_loan, base_rate=0.05)
        schedule = engine.generate()

        # WAL should be close to 5 years for bullet
        assert schedule.weighted_average_life == pytest.approx(5.0, rel=0.05)


class TestCashFlowEngineLevelPayment:
    """Tests for level payment (mortgage-style) amortization."""

    @pytest.fixture
    def amortizing_loan(self):
        return create_term_loan(
            "AMORT001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
            amortization=AmortizationType.LEVEL_PAYMENT,
            payment_frequency=Frequency.QUARTERLY,
        )

    def test_level_payment_total_principal(self, amortizing_loan):
        """Test total principal repaid equals original."""
        engine = CashFlowEngine(amortizing_loan, base_rate=0.05)
        schedule = engine.generate()

        assert schedule.total_principal == pytest.approx(
            amortizing_loan.principal, rel=0.01
        )

    def test_level_payment_wal_less_than_bullet(self, amortizing_loan):
        """Test WAL is less than bullet."""
        engine = CashFlowEngine(amortizing_loan, base_rate=0.05)
        schedule = engine.generate()

        # WAL should be significantly less than 5 years
        assert schedule.weighted_average_life < 3.5

    def test_level_payment_balance_decreases(self, amortizing_loan):
        """Test balance decreases each period."""
        engine = CashFlowEngine(amortizing_loan, base_rate=0.05)
        schedule = engine.generate()

        prev_balance = amortizing_loan.principal
        for cf in schedule.flows:
            assert cf.balance_after <= prev_balance
            prev_balance = cf.balance_after


class TestCashFlowEngineLinear:
    """Tests for linear amortization."""

    @pytest.fixture
    def linear_loan(self):
        return create_term_loan(
            "LINEAR001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
            amortization=AmortizationType.LINEAR,
            payment_frequency=Frequency.QUARTERLY,
        )

    def test_linear_equal_principal(self, linear_loan):
        """Test equal principal payments."""
        engine = CashFlowEngine(linear_loan, base_rate=0.05)
        schedule = engine.generate()

        expected_principal = linear_loan.principal / len(schedule.flows)
        for cf in schedule.flows:
            assert cf.principal == pytest.approx(expected_principal, rel=0.01)


class TestCashFlowEnginePrepayment:
    """Tests for prepayment modeling."""

    @pytest.fixture
    def loan_with_prepay(self):
        return create_term_loan(
            "PREPAY001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
            prepayment_rate=0.10,  # 10% CPR
        )

    def test_prepayment_reduces_wal(self, loan_with_prepay):
        """Test prepayment reduces WAL."""
        # Without prepayment
        loan_no_prepay = loan_with_prepay.copy(prepayment_rate=0.0)
        schedule_no_prepay = CashFlowEngine(
            loan_no_prepay, base_rate=0.05
        ).generate()

        # With prepayment
        schedule_prepay = CashFlowEngine(loan_with_prepay, base_rate=0.05).generate()

        assert schedule_prepay.weighted_average_life < schedule_no_prepay.weighted_average_life

    def test_prepayment_total_principal(self, loan_with_prepay):
        """Test total principal with prepayment."""
        engine = CashFlowEngine(loan_with_prepay, base_rate=0.05)
        schedule = engine.generate()

        # Total principal should still equal original
        # (scheduled + prepayments)
        assert schedule.total_principal == pytest.approx(
            loan_with_prepay.principal, rel=0.05
        )


class TestCashFlowEngineRevolver:
    """Tests for revolver cash flows."""

    @pytest.fixture
    def revolver(self):
        return create_revolver(
            "RCF001",
            "Test Corp",
            50_000_000,
            date(2024, 1, 15),
            5.0,
            0.020,
            commitment_fee=0.0025,
        )

    def test_revolver_no_principal_payments(self, revolver):
        """Test revolver has no principal payments."""
        engine = CashFlowEngine(revolver, base_rate=0.05)
        schedule = engine.generate()

        for cf in schedule.flows:
            assert cf.principal == 0

    def test_revolver_has_fees(self, revolver):
        """Test revolver has commitment fees."""
        engine = CashFlowEngine(revolver, base_rate=0.05)
        schedule = engine.generate()

        assert schedule.total_fees > 0


class TestCashFlowEngineMortgage:
    """Tests for mortgage cash flows."""

    @pytest.fixture
    def mortgage(self):
        return create_mortgage(
            "MTG001",
            "John Doe",
            500_000,
            date(2024, 1, 15),
            30,
            0.065,
            prepayment_rate=0.06,
        )

    def test_mortgage_monthly_payments(self, mortgage):
        """Test mortgage has monthly payments."""
        engine = CashFlowEngine(mortgage)
        schedule = engine.generate()

        # Should have ~360 payments (some may be shortened by prepayment)
        assert len(schedule.flows) <= 360

    def test_mortgage_fixed_rate(self, mortgage):
        """Test mortgage uses fixed rate."""
        engine = CashFlowEngine(mortgage)
        schedule = engine.generate()

        # All periods should have same rate
        rates = {cf.rate for cf in schedule.flows}
        assert len(rates) == 1
        assert list(rates)[0] == pytest.approx(0.065, rel=0.01)


class TestGenerateLoanCashflows:
    """Tests for convenience function."""

    def test_generate_loan_cashflows(self):
        """Test convenience function."""
        loan = create_term_loan(
            "TEST001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
        )
        schedule = generate_loan_cashflows(loan, base_rate=0.05)

        assert isinstance(schedule, CashFlowSchedule)
        assert schedule.loan_id == "TEST001"

    def test_generate_with_prepayment_override(self):
        """Test convenience function with prepayment override."""
        loan = create_term_loan(
            "TEST001",
            "Test Corp",
            10_000_000,
            date(2024, 1, 15),
            5.0,
            0.025,
        )
        schedule = generate_loan_cashflows(loan, base_rate=0.05, prepayment_cpr=0.10)

        assert schedule.total_prepayments > 0


# =============================================================================
# Tests for core.cashflow.CashflowSchedule multi-currency support
# =============================================================================

from quantpricer.core.cashflow import (
    CashflowSchedule as CoreCashflowSchedule,
    UnifiedCashflow,
    CashflowType,
    from_legacy_cashflow,
    from_loan_cashflow,
    from_cds_cashflow,
)


# =============================================================================
# Tests for UnifiedCashflow class
# =============================================================================


class TestUnifiedCashflowProperties:
    """Tests for UnifiedCashflow property methods."""

    def test_is_coupon_true(self):
        """Test is_coupon returns True for coupon types."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.is_coupon is True

        cf_int = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.INTEREST,
        )
        assert cf_int.is_coupon is True

        cf_tranche = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.TRANCHE_INTEREST,
        )
        assert cf_tranche.is_coupon is True

    def test_is_coupon_false(self):
        """Test is_coupon returns False for non-coupon types."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=100000.0,
            cashflow_type=CashflowType.PRINCIPAL,
        )
        assert cf.is_coupon is False

    def test_is_principal_true(self):
        """Test is_principal returns True for principal types."""
        for cf_type in [CashflowType.PRINCIPAL, CashflowType.REDEMPTION,
                        CashflowType.PREPAYMENT, CashflowType.TRANCHE_PRINCIPAL]:
            cf = UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=100000.0,
                cashflow_type=cf_type,
            )
            assert cf.is_principal is True, f"Failed for {cf_type}"

    def test_is_principal_false(self):
        """Test is_principal returns False for non-principal types."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.is_principal is False

    def test_is_fee_true(self):
        """Test is_fee returns True for fee type."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=500.0,
            cashflow_type=CashflowType.FEE,
        )
        assert cf.is_fee is True

    def test_is_fee_false(self):
        """Test is_fee returns False for non-fee types."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.is_fee is False

    def test_is_credit_true(self):
        """Test is_credit returns True for credit types."""
        for cf_type in [CashflowType.PREMIUM, CashflowType.PROTECTION,
                        CashflowType.RECOVERY, CashflowType.ACCRUED_PREMIUM]:
            cf = UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=10000.0,
                cashflow_type=cf_type,
            )
            assert cf.is_credit is True, f"Failed for {cf_type}"

    def test_is_credit_false(self):
        """Test is_credit returns False for non-credit types."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.is_credit is False

    def test_total_decomposed_with_components(self):
        """Test total_decomposed sums components."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=15000.0,
            cashflow_type=CashflowType.SCHEDULED,
            principal_component=10000.0,
            interest_component=5000.0,
        )
        assert cf.total_decomposed == 15000.0

    def test_total_decomposed_with_all_components(self):
        """Test total_decomposed with all components."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=16000.0,
            cashflow_type=CashflowType.SCHEDULED,
            principal_component=10000.0,
            interest_component=5000.0,
            fee_component=1000.0,
        )
        assert cf.total_decomposed == 16000.0

    def test_total_decomposed_fallback_to_amount(self):
        """Test total_decomposed returns amount when no components."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.total_decomposed == 5000.0

    def test_accrual_fraction_with_dates(self):
        """Test accrual_fraction calculation."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
            accrual_start=date(2024, 1, 15),
            accrual_end=date(2024, 6, 15),
        )
        # 152 days / 365 (Jan 15 to Jun 15 in leap year 2024)
        days = (date(2024, 6, 15) - date(2024, 1, 15)).days  # 152
        assert cf.accrual_fraction == pytest.approx(days / 365.0)

    def test_accrual_fraction_none_without_dates(self):
        """Test accrual_fraction returns None without dates."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
        )
        assert cf.accrual_fraction is None


class TestUnifiedCashflowMethods:
    """Tests for UnifiedCashflow methods."""

    def test_pv_with_provided_df(self):
        """Test PV calculation with provided discount factor."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
        )
        pv = cf.pv(discount_factor=0.95)
        assert pv == 9500.0

    def test_pv_with_stored_df(self):
        """Test PV calculation with stored discount factor."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            discount_factor=0.90,
        )
        pv = cf.pv()
        assert pv == 9000.0

    def test_pv_defaults_to_one(self):
        """Test PV defaults to 1.0 discount factor."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
        )
        pv = cf.pv()
        assert pv == 10000.0

    def test_with_discount_factor(self):
        """Test with_discount_factor returns new cashflow."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="EUR",
            rate=0.05,
        )
        cf_new = cf.with_discount_factor(0.95)

        # Original unchanged
        assert cf.discount_factor is None

        # New has discount factor
        assert cf_new.discount_factor == 0.95
        assert cf_new.amount == 10000.0
        assert cf_new.currency == "EUR"
        assert cf_new.rate == 0.05

    def test_to_dict_basic(self):
        """Test to_dict basic output."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
        )
        d = cf.to_dict()

        assert d["payment_date"] == "2024-06-15"
        assert d["amount"] == 5000.0
        assert d["cashflow_type"] == "coupon"
        assert d["currency"] == "USD"

    def test_to_dict_with_optionals(self):
        """Test to_dict includes optional fields."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=15000.0,
            cashflow_type=CashflowType.SCHEDULED,
            currency="USD",
            accrual_start=date(2024, 1, 15),
            accrual_end=date(2024, 6, 15),
            principal_component=10000.0,
            interest_component=5000.0,
            rate=0.05,
            period=3,
            leg_id="fixed",
        )
        d = cf.to_dict()

        assert d["accrual_start"] == "2024-01-15"
        assert d["accrual_end"] == "2024-06-15"
        assert d["principal_component"] == 10000.0
        assert d["interest_component"] == 5000.0
        assert d["rate"] == 0.05
        assert d["period"] == 3
        assert d["leg_id"] == "fixed"

    def test_to_dict_with_metadata(self):
        """Test to_dict includes metadata."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=5000.0,
            cashflow_type=CashflowType.COUPON,
            metadata={"custom_key": "custom_value"},
        )
        d = cf.to_dict()

        assert "metadata" in d
        assert d["metadata"]["custom_key"] == "custom_value"


class TestCashflowScheduleBasic:
    """Tests for CashflowSchedule basic operations."""

    @pytest.fixture
    def simple_schedule(self):
        """Create simple cashflow schedule."""
        cashflows = [
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
                period=0,
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
                period=1,
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=100000.0,
                cashflow_type=CashflowType.PRINCIPAL,
                period=1,
            ),
        ]
        return CoreCashflowSchedule(cashflows=cashflows, instrument_id="BOND001")

    def test_len(self, simple_schedule):
        """Test __len__."""
        assert len(simple_schedule) == 3

    def test_iter(self, simple_schedule):
        """Test __iter__."""
        types = [cf.cashflow_type for cf in simple_schedule]
        assert types == [CashflowType.COUPON, CashflowType.COUPON, CashflowType.PRINCIPAL]

    def test_getitem(self, simple_schedule):
        """Test __getitem__."""
        assert simple_schedule[0].amount == 5000.0
        assert simple_schedule[-1].amount == 100000.0


class TestCashflowScheduleFiltering:
    """Tests for CashflowSchedule filtering methods."""

    @pytest.fixture
    def mixed_schedule(self):
        """Create schedule with mixed types and legs."""
        cashflows = [
            UnifiedCashflow(
                payment_date=date(2024, 3, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
                leg_id="fixed",
                scenario="base",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=4500.0,
                cashflow_type=CashflowType.COUPON,
                leg_id="float",
                scenario="base",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 9, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
                leg_id="fixed",
                scenario="stress",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=100000.0,
                cashflow_type=CashflowType.PRINCIPAL,
                leg_id="fixed",
                scenario="base",
            ),
        ]
        return CoreCashflowSchedule(cashflows=cashflows)

    def test_filter_by_type(self, mixed_schedule):
        """Test filter_by_type."""
        coupons = mixed_schedule.filter_by_type(CashflowType.COUPON)
        assert len(coupons) == 3

        principal = mixed_schedule.filter_by_type(CashflowType.PRINCIPAL)
        assert len(principal) == 1

    def test_filter_by_date_range(self, mixed_schedule):
        """Test filter_by_date_range."""
        filtered = mixed_schedule.filter_by_date_range(
            start=date(2024, 4, 1),
            end=date(2024, 10, 1),
        )
        assert len(filtered) == 2

    def test_filter_by_date_range_start_only(self, mixed_schedule):
        """Test filter_by_date_range with start only."""
        filtered = mixed_schedule.filter_by_date_range(start=date(2024, 7, 1))
        assert len(filtered) == 2

    def test_filter_by_date_range_end_only(self, mixed_schedule):
        """Test filter_by_date_range with end only."""
        filtered = mixed_schedule.filter_by_date_range(end=date(2024, 7, 1))
        assert len(filtered) == 2

    def test_filter_future(self, mixed_schedule):
        """Test filter_future."""
        future = mixed_schedule.filter_future(as_of=date(2024, 5, 1))
        assert len(future) == 3

    def test_filter_by_leg(self, mixed_schedule):
        """Test filter_by_leg."""
        fixed = mixed_schedule.filter_by_leg("fixed")
        assert len(fixed) == 3
        assert all(cf.leg_id == "fixed" for cf in fixed)

        float_leg = mixed_schedule.filter_by_leg("float")
        assert len(float_leg) == 1

    def test_filter_by_scenario(self, mixed_schedule):
        """Test filter_by_scenario."""
        base = mixed_schedule.filter_by_scenario("base")
        assert len(base) == 3

        stress = mixed_schedule.filter_by_scenario("stress")
        assert len(stress) == 1


class TestCashflowScheduleAggregation:
    """Tests for CashflowSchedule aggregation methods."""

    @pytest.fixture
    def loan_schedule(self):
        """Create loan-style schedule with components."""
        cashflows = [
            UnifiedCashflow(
                payment_date=date(2024, 3, 15),
                amount=15000.0,
                cashflow_type=CashflowType.SCHEDULED,
                principal_component=10000.0,
                interest_component=5000.0,
                period=0,
            ),
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=14500.0,
                cashflow_type=CashflowType.SCHEDULED,
                principal_component=10000.0,
                interest_component=4500.0,
                period=1,
            ),
            UnifiedCashflow(
                payment_date=date(2025, 3, 15),
                amount=14000.0,
                cashflow_type=CashflowType.SCHEDULED,
                principal_component=10000.0,
                interest_component=4000.0,
                period=4,
            ),
        ]
        return CoreCashflowSchedule(cashflows=cashflows)

    def test_total_amount(self, loan_schedule):
        """Test total_amount."""
        assert loan_schedule.total_amount() == 43500.0

    def test_total_principal(self, loan_schedule):
        """Test total_principal."""
        assert loan_schedule.total_principal() == 30000.0

    def test_total_interest(self, loan_schedule):
        """Test total_interest."""
        assert loan_schedule.total_interest() == 13500.0

    def test_group_by_period(self, loan_schedule):
        """Test group_by_period."""
        grouped = loan_schedule.group_by_period()
        assert 0 in grouped
        assert 1 in grouped
        assert 4 in grouped
        assert len(grouped[0]) == 1

    def test_group_by_type(self, loan_schedule):
        """Test group_by_type."""
        grouped = loan_schedule.group_by_type()
        assert CashflowType.SCHEDULED in grouped
        assert len(grouped[CashflowType.SCHEDULED]) == 3

    def test_group_by_year(self, loan_schedule):
        """Test group_by_year."""
        grouped = loan_schedule.group_by_year()
        assert 2024 in grouped
        assert 2025 in grouped
        assert len(grouped[2024]) == 2
        assert len(grouped[2025]) == 1


class TestCashflowScheduleAnalytics:
    """Tests for CashflowSchedule analytics methods."""

    @pytest.fixture
    def bond_schedule(self):
        """Create bond-style schedule."""
        cashflows = [
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
            ),
            UnifiedCashflow(
                payment_date=date(2025, 6, 15),
                amount=5000.0,
                cashflow_type=CashflowType.COUPON,
            ),
            UnifiedCashflow(
                payment_date=date(2025, 12, 15),
                amount=105000.0,  # Coupon + principal
                cashflow_type=CashflowType.PRINCIPAL,
                principal_component=100000.0,
            ),
        ]
        return CoreCashflowSchedule(cashflows=cashflows)

    def test_present_value_with_curve(self, bond_schedule):
        """Test present_value with discount curve."""
        def discount_curve(d):
            t = (d - date(2024, 1, 1)).days / 365.0
            return 1.0 / (1.05 ** t)

        pv = bond_schedule.present_value(discount_curve, as_of=date(2024, 1, 1))

        # PV should be less than total (discounting)
        total = bond_schedule.total_amount()
        assert pv < total

    def test_present_value_excludes_past(self, bond_schedule):
        """Test present_value excludes past cashflows."""
        def discount_curve(d):
            return 1.0

        pv_full = bond_schedule.present_value(discount_curve, as_of=date(2024, 1, 1))
        pv_future = bond_schedule.present_value(discount_curve, as_of=date(2024, 7, 1))

        # Future-only PV should be less
        assert pv_future < pv_full

    def test_weighted_average_life(self, bond_schedule):
        """Test weighted_average_life."""
        wal = bond_schedule.weighted_average_life(as_of=date(2024, 1, 1))

        # WAL should be close to 2 years (principal at end)
        assert 1.5 < wal < 2.5

    def test_weighted_average_life_no_principal(self):
        """Test WAL returns 0 when no principal."""
        schedule = CoreCashflowSchedule(
            cashflows=[
                UnifiedCashflow(
                    payment_date=date(2024, 6, 15),
                    amount=5000.0,
                    cashflow_type=CashflowType.COUPON,
                )
            ]
        )
        wal = schedule.weighted_average_life(as_of=date(2024, 1, 1))
        assert wal == 0.0

    def test_macaulay_duration(self, bond_schedule):
        """Test macaulay_duration."""
        def discount_curve(d):
            t = (d - date(2024, 1, 1)).days / 365.0
            return 1.0 / (1.05 ** t)

        duration = bond_schedule.macaulay_duration(
            as_of=date(2024, 1, 1),
            discount_curve=discount_curve,
        )

        # Duration should be reasonable
        assert 1.0 < duration < 3.0

    def test_macaulay_duration_zero_pv(self):
        """Test macaulay_duration returns 0 for zero PV."""
        # All cashflows in the past
        schedule = CoreCashflowSchedule(
            cashflows=[
                UnifiedCashflow(
                    payment_date=date(2023, 6, 15),
                    amount=5000.0,
                    cashflow_type=CashflowType.COUPON,
                )
            ]
        )
        duration = schedule.macaulay_duration(
            as_of=date(2024, 1, 1),
            discount_curve=lambda d: 1.0,
        )
        assert duration == 0.0

    def test_sorted(self, bond_schedule):
        """Test sorted method."""
        # Add unsorted cashflow
        unsorted = CoreCashflowSchedule(
            cashflows=[
                UnifiedCashflow(payment_date=date(2024, 12, 15), amount=5000.0, cashflow_type=CashflowType.COUPON),
                UnifiedCashflow(payment_date=date(2024, 6, 15), amount=5000.0, cashflow_type=CashflowType.COUPON),
            ]
        )
        sorted_schedule = unsorted.sorted()

        assert sorted_schedule[0].payment_date == date(2024, 6, 15)
        assert sorted_schedule[1].payment_date == date(2024, 12, 15)

    def test_sorted_reverse(self, bond_schedule):
        """Test sorted method with reverse."""
        sorted_schedule = bond_schedule.sorted(reverse=True)
        dates = [cf.payment_date for cf in sorted_schedule]
        assert dates == sorted(dates, reverse=True)


class TestConversionFunctions:
    """Tests for conversion functions."""

    def test_from_legacy_cashflow_coupon(self):
        """Test from_legacy_cashflow for coupon."""
        class LegacyCashflow:
            payment_date = date(2024, 6, 15)
            amount = 5000.0
            accrual_start = date(2024, 1, 15)
            accrual_end = date(2024, 6, 15)
            currency = "EUR"
            description = "Semi-annual coupon"

        cf = from_legacy_cashflow(LegacyCashflow())

        assert cf.payment_date == date(2024, 6, 15)
        assert cf.amount == 5000.0
        assert cf.cashflow_type == CashflowType.COUPON
        assert cf.currency == "EUR"
        assert cf.accrual_start == date(2024, 1, 15)

    def test_from_legacy_cashflow_principal(self):
        """Test from_legacy_cashflow for principal."""
        class LegacyCashflow:
            payment_date = date(2024, 12, 15)
            amount = 100000.0
            is_principal = True
            currency = None

        cf = from_legacy_cashflow(LegacyCashflow())

        assert cf.cashflow_type == CashflowType.PRINCIPAL
        assert cf.currency == "USD"

    def test_from_legacy_cashflow_with_override(self):
        """Test from_legacy_cashflow with type override."""
        class LegacyCashflow:
            payment_date = date(2024, 6, 15)
            amount = 5000.0

        cf = from_legacy_cashflow(LegacyCashflow(), cashflow_type=CashflowType.FEE)
        assert cf.cashflow_type == CashflowType.FEE

    def test_from_loan_cashflow_scheduled(self):
        """Test from_loan_cashflow for scheduled payment."""
        class LoanCashflow:
            date = date(2024, 4, 15)
            principal = 10000.0
            interest = 5000.0
            fee = 100.0
            prepayment = 0.0
            balance_before = 100000.0
            balance_after = 90000.0
            rate = 0.05
            days = 30
            period = 3

        cf = from_loan_cashflow(LoanCashflow())

        assert cf.payment_date == date(2024, 4, 15)
        assert cf.amount == 15100.0
        assert cf.cashflow_type == CashflowType.SCHEDULED
        assert cf.principal_component == 10000.0
        assert cf.interest_component == 5000.0
        assert cf.fee_component == 100.0
        assert cf.balance_before == 100000.0
        assert cf.balance_after == 90000.0

    def test_from_loan_cashflow_prepayment(self):
        """Test from_loan_cashflow for prepayment."""
        class LoanCashflow:
            date = date(2024, 4, 15)
            principal = 0.0
            interest = 1000.0
            fee = 0.0
            prepayment = 50000.0

        cf = from_loan_cashflow(LoanCashflow())
        assert cf.cashflow_type == CashflowType.PREPAYMENT

    def test_from_loan_cashflow_fee_only(self):
        """Test from_loan_cashflow for fee-only."""
        class LoanCashflow:
            date = date(2024, 4, 15)
            principal = 0.0
            interest = 0.0
            fee = 500.0
            prepayment = 0.0

        cf = from_loan_cashflow(LoanCashflow())
        assert cf.cashflow_type == CashflowType.FEE

    def test_from_cds_cashflow(self):
        """Test from_cds_cashflow."""
        class CDSCashflow:
            payment_date = date(2024, 3, 20)
            accrual_start = date(2023, 12, 20)
            accrual_end = date(2024, 3, 20)
            accrual_fraction = 0.25

        cf = from_cds_cashflow(CDSCashflow(), notional=10_000_000, spread=0.01)

        assert cf.payment_date == date(2024, 3, 20)
        assert cf.cashflow_type == CashflowType.PREMIUM
        # Amount = -notional * spread * accrual_fraction = -10M * 0.01 * 0.25 = -25000
        assert cf.amount == pytest.approx(-25000.0)
        assert cf.metadata["accrual_fraction"] == 0.25


class TestMultiCurrencySupport:
    """Tests for multi-currency CashflowSchedule support."""

    @pytest.fixture
    def multi_currency_schedule(self):
        """Create a multi-currency cashflow schedule."""
        cashflows = [
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=10000.0,
                cashflow_type=CashflowType.COUPON,
                currency="USD",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 6, 15),
                amount=8000.0,
                cashflow_type=CashflowType.COUPON,
                currency="EUR",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=10000.0,
                cashflow_type=CashflowType.COUPON,
                currency="USD",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=8000.0,
                cashflow_type=CashflowType.COUPON,
                currency="EUR",
            ),
            UnifiedCashflow(
                payment_date=date(2024, 12, 15),
                amount=5000.0,
                cashflow_type=CashflowType.PRINCIPAL,
                currency="GBP",
            ),
        ]
        return CoreCashflowSchedule(cashflows=cashflows, currency="USD")

    def test_currencies_property(self, multi_currency_schedule):
        """Test getting unique currencies."""
        currencies = multi_currency_schedule.currencies
        assert currencies == ["EUR", "GBP", "USD"]

    def test_is_multi_currency(self, multi_currency_schedule):
        """Test multi-currency detection."""
        assert multi_currency_schedule.is_multi_currency is True

        # Single currency schedule
        single = CoreCashflowSchedule(
            cashflows=[
                UnifiedCashflow(
                    payment_date=date(2024, 6, 15),
                    amount=10000.0,
                    cashflow_type=CashflowType.COUPON,
                    currency="USD",
                )
            ],
            currency="USD",
        )
        assert single.is_multi_currency is False

    def test_filter_by_currency(self, multi_currency_schedule):
        """Test filtering by currency."""
        usd_only = multi_currency_schedule.filter_by_currency("USD")
        assert len(usd_only) == 2
        assert all(cf.currency == "USD" for cf in usd_only)

        eur_only = multi_currency_schedule.filter_by_currency("EUR")
        assert len(eur_only) == 2
        assert all(cf.currency == "EUR" for cf in eur_only)

    def test_group_by_currency(self, multi_currency_schedule):
        """Test grouping by currency."""
        grouped = multi_currency_schedule.group_by_currency()

        assert "USD" in grouped
        assert "EUR" in grouped
        assert "GBP" in grouped

        assert len(grouped["USD"]) == 2
        assert len(grouped["EUR"]) == 2
        assert len(grouped["GBP"]) == 1

    def test_total_by_currency(self, multi_currency_schedule):
        """Test totals by currency."""
        totals = multi_currency_schedule.total_by_currency()

        assert totals["USD"] == 20000.0  # 10000 + 10000
        assert totals["EUR"] == 16000.0  # 8000 + 8000
        assert totals["GBP"] == 5000.0

    def test_convert_to_currency(self, multi_currency_schedule):
        """Test currency conversion."""
        fx_rates = {
            "USD": 1.0,
            "EUR": 1.10,  # 1 EUR = 1.10 USD
            "GBP": 1.27,  # 1 GBP = 1.27 USD
        }

        converted = multi_currency_schedule.convert_to_currency("USD", fx_rates)

        # All should now be USD
        assert all(cf.currency == "USD" for cf in converted)
        assert not converted.is_multi_currency

        # Check converted amounts
        total_usd = converted.total_amount()
        expected = 20000.0 + (16000.0 * 1.10) + (5000.0 * 1.27)
        assert abs(total_usd - expected) < 0.01

    def test_convert_to_currency_preserves_metadata(self, multi_currency_schedule):
        """Test that conversion preserves original info in metadata."""
        fx_rates = {"USD": 1.0, "EUR": 1.10, "GBP": 1.27}
        converted = multi_currency_schedule.convert_to_currency("USD", fx_rates)

        # Find a converted EUR cashflow
        eur_converted = [cf for cf in converted if cf.metadata.get("original_currency") == "EUR"]
        assert len(eur_converted) == 2
        assert eur_converted[0].metadata["original_amount"] == 8000.0
        assert eur_converted[0].metadata["fx_rate"] == 1.10

    def test_convert_to_currency_missing_rate_raises(self, multi_currency_schedule):
        """Test that missing FX rate raises error."""
        fx_rates = {"USD": 1.0, "EUR": 1.10}  # Missing GBP

        with pytest.raises(ValueError, match="Missing FX rate"):
            multi_currency_schedule.convert_to_currency("USD", fx_rates)

    def test_present_value_by_currency(self, multi_currency_schedule):
        """Test PV calculation by currency."""
        # Simple discount curve (1% per year)
        def make_curve(rate):
            def curve(d):
                t = (d - date(2024, 1, 1)).days / 365.0
                return 1.0 / (1 + rate) ** t
            return curve

        discount_curves = {
            "USD": make_curve(0.05),
            "EUR": make_curve(0.04),
            "GBP": make_curve(0.05),
        }

        pv_by_ccy = multi_currency_schedule.present_value_by_currency(
            discount_curves, as_of=date(2024, 1, 1)
        )

        # Check each currency has a PV
        assert "USD" in pv_by_ccy
        assert "EUR" in pv_by_ccy
        assert "GBP" in pv_by_ccy

        # PVs should be less than totals due to discounting
        totals = multi_currency_schedule.total_by_currency()
        assert pv_by_ccy["USD"] < totals["USD"]
        assert pv_by_ccy["EUR"] < totals["EUR"]

    def test_present_value_by_currency_missing_curve_raises(self, multi_currency_schedule):
        """Test that missing discount curve raises error."""
        discount_curves = {
            "USD": lambda d: 1.0,
            "EUR": lambda d: 1.0,
            # Missing GBP
        }

        with pytest.raises(ValueError, match="Missing discount curve"):
            multi_currency_schedule.present_value_by_currency(discount_curves)


class TestCashflowScheduleEdgeCases:
    """Tests for edge cases in CashflowSchedule."""

    def test_present_value_without_discount_curve(self):
        """Test PV calculation without discount curve uses cf.discount_factor."""
        cf1 = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
            discount_factor=0.98,  # Preset discount factor
        )
        cf2 = UnifiedCashflow(
            payment_date=date(2024, 12, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
            discount_factor=0.96,
        )

        schedule = CoreCashflowSchedule(cashflows=[cf1, cf2], currency="USD")

        # Without discount curve, should use preset discount_factor
        pv = schedule.present_value(discount_curve=None)
        expected = 10000.0 * 0.98 + 10000.0 * 0.96
        assert abs(pv - expected) < 0.01

    def test_present_value_without_discount_factor_defaults_to_one(self):
        """Test PV defaults to 1.0 when no discount_factor and no curve."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
            # No discount_factor set
        )

        schedule = CoreCashflowSchedule(cashflows=[cf], currency="USD")

        # Without discount curve or preset factor, should use 1.0
        pv = schedule.present_value(discount_curve=None)
        assert pv == 10000.0

    def test_weighted_average_life_skips_past_cashflows(self):
        """Test WAL calculation skips cashflows before as_of date."""
        past_cf = UnifiedCashflow(
            payment_date=date(2024, 1, 15),  # Past
            amount=5000.0,
            cashflow_type=CashflowType.PRINCIPAL,
            currency="USD",
        )
        future_cf = UnifiedCashflow(
            payment_date=date(2024, 12, 15),  # Future
            amount=10000.0,
            cashflow_type=CashflowType.PRINCIPAL,
            currency="USD",
        )

        schedule = CoreCashflowSchedule(cashflows=[past_cf, future_cf], currency="USD")

        # Calculate WAL from June 1 - past_cf should be skipped
        wal = schedule.weighted_average_life(as_of=date(2024, 6, 1))

        # Only future_cf should be counted
        # Time from June 1 to Dec 15 is about 197 days / 365 ≈ 0.54 years
        assert wal > 0
        assert wal < 1.0  # Less than 1 year

    def test_to_dataframe_requires_pandas(self):
        """Test to_dataframe raises ImportError if pandas not available."""
        cf = UnifiedCashflow(
            payment_date=date(2024, 6, 15),
            amount=10000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
        )
        schedule = CoreCashflowSchedule(cashflows=[cf], currency="USD")

        # This should work if pandas is installed
        try:
            df = schedule.to_dataframe()
            assert len(df) == 1
            assert "payment_date" in df.columns
        except ImportError:
            # pandas not available - expected
            pass


class TestFromLegacyCashflowEdgeCases:
    """Tests for from_legacy_cashflow edge cases."""

    def test_convert_to_other_type(self):
        """Test conversion defaults to OTHER when type can't be determined."""
        class SimpleCashflow:
            def __init__(self):
                self.payment_date = date(2024, 6, 15)
                self.amount = 1000.0
                # No is_principal, no accrual_start -> should be OTHER

        cf = SimpleCashflow()
        unified = from_legacy_cashflow(cf)

        assert unified.cashflow_type == CashflowType.OTHER


class TestCashflowScheduleToDataframe:
    """Tests for CashflowSchedule.to_dataframe() (lines 837-838)."""

    def test_to_dataframe_returns_dataframe(self):
        """Test to_dataframe returns a pandas DataFrame."""
        pd = pytest.importorskip("pandas")
        from quantpricer.core.cashflow import CashflowSchedule, UnifiedCashflow, CashflowType

        cfs = CashflowSchedule(cashflows=[
            UnifiedCashflow(
                cashflow_type=CashflowType.COUPON,
                payment_date=date(2024, 6, 15),
                amount=5000.0,
                currency="USD",
            ),
            UnifiedCashflow(
                cashflow_type=CashflowType.PRINCIPAL,
                payment_date=date(2024, 12, 15),
                amount=100000.0,
                currency="USD",
            ),
        ])

        df = cfs.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_to_dataframe_without_pandas(self):
        """Test to_dataframe raises ImportError when pandas is not available (lines 837-838)."""
        import sys
        from unittest.mock import patch
        from quantpricer.core.cashflow import CashflowSchedule, UnifiedCashflow, CashflowType

        cfs = CashflowSchedule(cashflows=[
            UnifiedCashflow(
                cashflow_type=CashflowType.COUPON,
                payment_date=date(2024, 6, 15),
                amount=5000.0,
                currency="USD",
            ),
        ])

        # Mock the import to fail
        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "pandas":
                raise ImportError("No module named 'pandas'")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, '__import__', side_effect=mock_import):
            with pytest.raises(ImportError, match="pandas is required"):
                cfs.to_dataframe()

    def test_group_by_period_same_period(self):
        """Test group_by_period with multiple cashflows in same period (704->706)."""
        from quantpricer.core.cashflow import CashflowSchedule, UnifiedCashflow, CashflowType

        cfs = CashflowSchedule(cashflows=[
            UnifiedCashflow(
                cashflow_type=CashflowType.COUPON,
                payment_date=date(2024, 6, 15),
                amount=5000.0,
                currency="USD",
                period=1,
            ),
            UnifiedCashflow(
                cashflow_type=CashflowType.FEE,
                payment_date=date(2024, 6, 15),
                amount=100.0,
                currency="USD",
                period=1,  # Same period as above
            ),
        ])

        groups = cfs.group_by_period()
        # Both cashflows should be in period 1
        assert 1 in groups
        assert len(groups[1]) == 2


class TestToDataframeNoPaymentDate:
    """Test to_dataframe when DataFrame has no payment_date column (842->844)."""

    def test_empty_cashflow_schedule_no_payment_date_column(self):
        """An empty CashflowSchedule produces a DataFrame with no columns,
        so 'payment_date' is not in df.columns and the pd.to_datetime
        conversion is skipped (branch 842->844)."""
        cfs = CoreCashflowSchedule(cashflows=[])
        df = cfs.to_dataframe()
        assert df.empty
        assert "payment_date" not in df.columns
