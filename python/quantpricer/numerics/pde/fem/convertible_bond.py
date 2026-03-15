"""
Convertible Bond Pricing using FEM
==================================

Implementation of the AFV (Ayache-Forsyth-Vetzal) model for convertible bonds
using finite element methods.

The convertible bond PDE incorporates:
- Stock price dynamics (Black-Scholes framework)
- Credit risk via hazard rate (reduced-form model)
- Conversion feature (holder can convert to shares)
- Call provision (issuer can call the bond)
- Put provision (holder can put back to issuer)

The PDE in log-space (x = ln(S)):
    ∂V/∂t + μ ∂V/∂x + D ∂²V/∂x² - (r + h)V = 0

where:
- μ = r - q - σ²/2 (risk-neutral drift)
- D = σ²/2 (diffusion coefficient)
- h = hazard rate (credit spread / (1 - recovery))
- r = risk-free rate
- q = dividend yield

At each time step, the value is constrained:
    max(parity, put_price) ≤ V ≤ min(call_price, conversion_value)

References:
    Ayache, E., Forsyth, P.A., Vetzal, K.R. (2003)
    "Valuation of convertible bonds with credit risk"
    Journal of Derivatives, 11(1), 9-29.
"""

from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

from quantpricer.numerics.pde.fem.mesh import Mesh1D, create_option_mesh
from quantpricer.numerics.pde.fem.basis_functions import get_basis
from quantpricer.numerics.pde.fem.assembly import assemble_system_matrices


@dataclass
class ConvertibleBondSpec:
    """Specification for a convertible bond."""

    # Bond parameters
    face_value: float = 100.0
    coupon_rate: float = 0.05  # Annual coupon rate
    coupon_frequency: int = 2  # Coupons per year
    maturity: float = 5.0  # Years to maturity

    # Conversion parameters
    conversion_ratio: float = 1.0  # Shares per bond
    conversion_price: Optional[float] = None  # If specified, ratio = face/price

    # Call provision
    callable: bool = False
    call_price: float = 100.0  # Price at which issuer can call
    call_protection: float = 0.0  # Years of call protection

    # Put provision
    putable: bool = False
    put_price: float = 100.0  # Price at which holder can put
    put_protection: float = 0.0  # Years of put protection

    def __post_init__(self):
        if self.conversion_price is not None:
            self.conversion_ratio = self.face_value / self.conversion_price

    def parity(self, spot: float) -> float:
        """Conversion value (parity)."""
        return spot * self.conversion_ratio

    def coupon_amount(self) -> float:
        """Coupon payment per period."""
        return self.face_value * self.coupon_rate / self.coupon_frequency

    def coupon_times(self) -> NDArray[np.float64]:
        """Times of coupon payments (in years from now)."""
        dt = 1.0 / self.coupon_frequency
        n_coupons = int(self.maturity * self.coupon_frequency)
        return np.array([dt * (i + 1) for i in range(n_coupons)])


@dataclass
class ConvertibleBondResult:
    """Result from convertible bond pricing."""

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    bond_floor: Optional[float] = None  # PV of bond without conversion
    parity: Optional[float] = None  # Current conversion value
    conversion_premium: Optional[float] = None  # Price / max(parity, bond_floor) - 1
    conversion_probability: Optional[float] = None

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


@dataclass
class ConvertibleBondPricer:
    """
    FEM-based pricer for convertible bonds using AFV model.

    Uses finite elements for spatial discretization and θ-scheme
    for time stepping. Handles conversion, call, and put constraints.

    Example:
        >>> from quantpricer.numerics.pde.fem import ConvertibleBondPricer
        >>> bond = ConvertibleBondSpec(
        ...     face_value=100, coupon_rate=0.03, maturity=5.0,
        ...     conversion_ratio=1.0, callable=True, call_price=110,
        ... )
        >>> pricer = ConvertibleBondPricer()
        >>> result = pricer.price(
        ...     bond, spot=100, volatility=0.3, rate=0.05,
        ...     credit_spread=0.02, recovery=0.4,
        ... )
        >>> print(f"Price: {result.price:.2f}")

    Attributes:
        n_elements: Number of finite elements
        n_time_steps: Number of time steps
        basis_order: 1 for linear (P1), 2 for quadratic (P2)
        theta: Time-stepping parameter (0.5 = Crank-Nicolson)
        n_stdev: Domain size in standard deviations
    """

    n_elements: int = 100
    n_time_steps: int = 200
    basis_order: int = 1
    theta: float = 0.5
    n_stdev: float = 5.0

    def price(
        self,
        bond: ConvertibleBondSpec,
        spot: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        credit_spread: float = 0.02,
        recovery: float = 0.4,
    ) -> ConvertibleBondResult:
        """
        Price convertible bond using FEM.

        Args:
            bond: Convertible bond specification
            spot: Current stock price
            volatility: Stock volatility
            rate: Risk-free rate
            dividend: Dividend yield
            credit_spread: Credit spread over risk-free rate
            recovery: Recovery rate in default (0 to 1)

        Returns:
            ConvertibleBondResult with price and Greeks
        """
        sigma = volatility
        r = rate
        q = dividend
        T = bond.maturity

        # Hazard rate from credit spread
        # credit_spread ≈ h * (1 - recovery)
        hazard_rate = credit_spread / (1 - recovery) if recovery < 1 else 0.0

        # Domain setup in log-space
        x_spot = np.log(spot)
        sigma_sqrt_T = sigma * np.sqrt(T)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Create mesh
        mesh = create_option_mesh(
            spot=spot,
            strike=bond.face_value / bond.conversion_ratio,  # Conversion price
            volatility=volatility,
            maturity=T,
            n_elements=self.n_elements,
            n_stdev=self.n_stdev,
        )
        x = mesh.nodes
        S = np.exp(x)
        n_nodes = len(x)

        # Basis functions
        basis = get_basis(self.basis_order)

        # PDE coefficients for log-space Black-Scholes with credit
        mu = r - q - 0.5 * sigma**2  # Convection coefficient
        D = 0.5 * sigma**2  # Diffusion coefficient
        discount_rate = r + hazard_rate  # Credit-adjusted discount

        # Assemble FEM matrices
        matrices = assemble_system_matrices(mesh, basis, D, mu)
        M = matrices.M.toarray()
        K = matrices.K.toarray()
        C = matrices.C.toarray()

        # System matrix: M + dt*theta*(K - C + r*M)
        # For backward time stepping: ∂V/∂τ = D*V_xx + μ*V_x - (r+h)*V
        # where τ = T - t
        A = K - C + discount_rate * M

        dt = T / self.n_time_steps

        # LHS and RHS matrices for theta-scheme
        LHS = M + self.theta * dt * A
        RHS = M - (1 - self.theta) * dt * A

        # Convert to sparse
        LHS_sparse = sparse.csr_matrix(LHS)
        RHS_sparse = sparse.csr_matrix(RHS)

        # Terminal condition: max(parity, bond_floor_at_maturity)
        parity = bond.parity(S)
        bond_floor_T = bond.face_value + bond.coupon_amount()  # Face + final coupon
        V = np.maximum(parity, bond_floor_T)

        # Coupon schedule
        coupon_times = bond.coupon_times()
        coupon_amount = bond.coupon_amount()

        # Time stepping (backward from maturity)
        t_current = T
        for n in range(self.n_time_steps):
            t_next = T - (n + 1) * dt

            # Add coupon if crossed
            for tc in coupon_times:
                if t_next < tc <= t_current:
                    V = V + coupon_amount

            # Time step
            rhs = RHS_sparse @ V

            # Boundary conditions
            # At S_min: V ≈ bond floor (pure bond, no conversion)
            # At S_max: V ≈ parity (conversion dominates)
            tau = T - t_next
            bond_floor = self._compute_bond_floor(
                bond, tau, rate, hazard_rate, recovery
            )
            rhs[0] = bond_floor
            rhs[-1] = parity[-1]  # S_max conversion

            # Solve
            V = spsolve(LHS_sparse, rhs)

            # Apply constraints
            V = self._apply_constraints(
                V, S, bond, t_next, rate, hazard_rate, recovery
            )

            t_current = t_next

        # Interpolate at spot
        price = np.interp(x_spot, x, V)

        # Compute Greeks
        delta, gamma = self._compute_greeks(x, V, x_spot, spot)

        # Additional outputs
        current_parity = bond.parity(spot)
        current_bond_floor = self._compute_bond_floor(
            bond, T, rate, hazard_rate, recovery
        )
        conversion_premium = price / max(current_parity, current_bond_floor) - 1

        return ConvertibleBondResult(
            price=price,
            delta=delta,
            gamma=gamma,
            bond_floor=current_bond_floor,
            parity=current_parity,
            conversion_premium=conversion_premium,
        )

    def _compute_bond_floor(
        self,
        bond: ConvertibleBondSpec,
        time_to_maturity: float,
        rate: float,
        hazard_rate: float,
        recovery: float,
    ) -> float:
        """Compute present value of bond without conversion option."""
        coupon_times = bond.coupon_times()
        coupon_amount = bond.coupon_amount()
        face_value = bond.face_value

        # Filter future coupons
        future_coupons = coupon_times[coupon_times <= time_to_maturity]

        # Discount rate including credit
        discount = rate + hazard_rate * (1 - recovery)

        # PV of coupons
        pv_coupons = sum(
            coupon_amount * np.exp(-discount * tc)
            for tc in future_coupons
        )

        # PV of principal
        pv_principal = face_value * np.exp(-discount * time_to_maturity)

        return pv_coupons + pv_principal

    def _apply_constraints(
        self,
        V: NDArray[np.float64],
        S: NDArray[np.float64],
        bond: ConvertibleBondSpec,
        t: float,
        rate: float,
        hazard_rate: float,
        recovery: float,
    ) -> NDArray[np.float64]:
        """Apply conversion, call, and put constraints."""
        tau = bond.maturity - t  # Time to maturity

        # Conversion constraint: V >= parity (holder can convert)
        parity = bond.parity(S)
        V = np.maximum(V, parity)

        # Put constraint: V >= put_price (if putable and after protection)
        if bond.putable and t >= bond.put_protection:
            V = np.maximum(V, bond.put_price)

        # Call constraint: V <= max(call_price, parity) (if callable and after protection)
        # Note: holder will convert if parity > call_price
        if bond.callable and t >= bond.call_protection:
            call_constraint = np.maximum(bond.call_price, parity)
            V = np.minimum(V, call_constraint)

        return V

    def _compute_greeks(
        self,
        x: NDArray[np.float64],
        V: NDArray[np.float64],
        x_spot: float,
        spot: float,
    ) -> Tuple[float, float]:
        """Compute delta and gamma from FEM solution."""
        dx = np.diff(x)

        # dV/dx using finite differences
        dV_dx = np.gradient(V, x)

        # d²V/dx² using finite differences
        d2V_dx2 = np.gradient(dV_dx, x)

        # Interpolate at spot
        dV_dx_spot = np.interp(x_spot, x, dV_dx)
        d2V_dx2_spot = np.interp(x_spot, x, d2V_dx2)

        # Convert to S-space
        delta = dV_dx_spot / spot
        gamma = (d2V_dx2_spot - dV_dx_spot) / spot**2

        return delta, gamma


def get_default_convertible_pricer(
    n_elements: int = 100,
    n_time_steps: int = 200,
) -> ConvertibleBondPricer:
    """Get default convertible bond pricer."""
    return ConvertibleBondPricer(
        n_elements=n_elements,
        n_time_steps=n_time_steps,
    )
