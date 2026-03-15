"""
Correlation surfaces for credit derivatives.

Provides 2D correlation term structures used in CDO and basket pricing:
- Base correlation surfaces (attachment smile + term structure)
- Bilinear/bicubic interpolation
- Serialization support

This is a term structure like DiscountCurve or CreditCurve - it represents
market-implied correlations, not pricing logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np


class CorrelationSmileType(Enum):
    """Type of correlation smile dynamics."""
    FLAT = "flat"
    ATTACHMENT = "attachment"  # Smile by attachment point only
    TERM_STRUCTURE = "term_structure"  # Varies by maturity only
    FULL_SURFACE = "full_surface"  # Full 2D surface


@dataclass
class CorrelationSurfacePoint:
    """Single point on the correlation surface."""
    detachment: float
    maturity: float  # Years
    correlation: float
    is_calibrated: bool = True


@dataclass
class CorrelationSurface:
    """
    2D Correlation Surface.

    Represents base correlation as a function of:
    - Detachment point (attachment smile)
    - Maturity (term structure)

    Standard market quotes are at:
    - Tenors: 3Y, 5Y, 7Y, 10Y
    - Attachment points: 3%, 7%, 10%, 15%, 30%

    Example:
        >>> surface = CorrelationSurface.from_market_data(
        ...     tenors=[3, 5, 7, 10],
        ...     attachment_points=[0.03, 0.07, 0.10, 0.15, 0.30],
        ...     correlations=[
        ...         [0.15, 0.25, 0.32, 0.38, 0.45],  # 3Y
        ...         [0.18, 0.28, 0.35, 0.42, 0.50],  # 5Y
        ...         [0.20, 0.30, 0.38, 0.45, 0.52],  # 7Y
        ...         [0.22, 0.32, 0.40, 0.48, 0.55],  # 10Y
        ...     ],
        ... )
        >>> corr = surface.get_correlation(detachment=0.07, maturity=5.0)
    """
    tenors: List[float]
    attachment_points: List[float]
    correlations: np.ndarray  # Shape: [n_tenors, n_attachments]
    interpolation_method: str = "bilinear"
    smile_type: CorrelationSmileType = CorrelationSmileType.FULL_SURFACE

    @classmethod
    def from_market_data(
        cls,
        tenors: List[float],
        attachment_points: List[float],
        correlations: List[List[float]],
        interpolation_method: str = "bilinear",
    ) -> CorrelationSurface:
        """Create surface from market data."""
        corr_array = np.array(correlations)
        if corr_array.shape != (len(tenors), len(attachment_points)):
            raise ValueError(
                f"Shape {corr_array.shape} doesn't match "
                f"({len(tenors)}, {len(attachment_points)})"
            )
        return cls(
            tenors=list(tenors),
            attachment_points=list(attachment_points),
            correlations=corr_array,
            interpolation_method=interpolation_method,
        )

    @classmethod
    def flat(cls, correlation: float) -> CorrelationSurface:
        """Create flat surface (constant correlation)."""
        return cls(
            tenors=[1.0, 30.0],
            attachment_points=[0.0, 1.0],
            correlations=np.full((2, 2), correlation),
            smile_type=CorrelationSmileType.FLAT,
        )

    def get_correlation(self, detachment: float, maturity: float) -> float:
        """
        Interpolate correlation at (detachment, maturity).

        Args:
            detachment: Detachment point (0 to 1)
            maturity: Maturity in years

        Returns:
            Interpolated correlation
        """
        if self.smile_type == CorrelationSmileType.FLAT:
            return float(self.correlations[0, 0])

        det_clipped = np.clip(
            detachment,
            min(self.attachment_points),
            max(self.attachment_points)
        )
        mat_clipped = np.clip(maturity, min(self.tenors), max(self.tenors))

        if self.interpolation_method == "bicubic":
            return self._bicubic_interpolate(det_clipped, mat_clipped)
        return self._bilinear_interpolate(det_clipped, mat_clipped)

    def _bilinear_interpolate(self, detachment: float, maturity: float) -> float:
        """Bilinear interpolation."""
        tenors = np.array(self.tenors)
        attachments = np.array(self.attachment_points)

        mat_idx = np.clip(np.searchsorted(tenors, maturity), 1, len(tenors) - 1)
        det_idx = np.clip(np.searchsorted(attachments, detachment), 1, len(attachments) - 1)

        t0, t1 = tenors[mat_idx - 1], tenors[mat_idx]
        d0, d1 = attachments[det_idx - 1], attachments[det_idx]

        c00 = self.correlations[mat_idx - 1, det_idx - 1]
        c01 = self.correlations[mat_idx - 1, det_idx]
        c10 = self.correlations[mat_idx, det_idx - 1]
        c11 = self.correlations[mat_idx, det_idx]

        corners = [c00, c01, c10, c11]
        if any(np.isnan(c) for c in corners):
            valid = [c for c in corners if not np.isnan(c)]
            return float(np.mean(valid)) if valid else 0.3

        wt = (maturity - t0) / (t1 - t0) if t1 != t0 else 0.0
        wd = (detachment - d0) / (d1 - d0) if d1 != d0 else 0.0

        c0 = c00 * (1 - wd) + c01 * wd
        c1 = c10 * (1 - wd) + c11 * wd
        return float(np.clip(c0 * (1 - wt) + c1 * wt, 0.001, 0.999))

    def _bicubic_interpolate(self, detachment: float, maturity: float) -> float:
        """Bicubic interpolation using scipy."""
        from scipy.interpolate import RectBivariateSpline

        corr_clean = np.copy(self.correlations)
        mask = np.isnan(corr_clean)
        if mask.any():
            from scipy.ndimage import generic_filter
            filled = generic_filter(
                corr_clean,
                lambda x: np.nanmean(x) if not np.all(np.isnan(x)) else 0.3,
                size=3,
                mode='nearest'
            )
            corr_clean[mask] = filled[mask]

        try:
            spline = RectBivariateSpline(
                self.tenors, self.attachment_points, corr_clean, kx=3, ky=3
            )
            result = spline(maturity, detachment)[0, 0]
            return float(np.clip(result, 0.001, 0.999))
        except (ValueError, np.linalg.LinAlgError) as e:
            # Fall back to bilinear for spline fitting failures
            return self._bilinear_interpolate(detachment, maturity)

    def get_smile(self, maturity: float) -> List[Tuple[float, float]]:
        """
        Extract correlation smile at a maturity.

        Returns:
            List of (attachment_point, correlation) tuples
        """
        return [
            (att, self.get_correlation(att, maturity))
            for att in self.attachment_points
        ]

    def get_term_structure(self, detachment: float) -> List[Tuple[float, float]]:
        """
        Extract term structure at a detachment point.

        Returns:
            List of (tenor, correlation) tuples
        """
        return [
            (t, self.get_correlation(detachment, t))
            for t in self.tenors
        ]

    def shift_parallel(self, shift: float) -> CorrelationSurface:
        """Create surface with parallel shift."""
        return CorrelationSurface(
            tenors=self.tenors.copy(),
            attachment_points=self.attachment_points.copy(),
            correlations=np.clip(self.correlations + shift, 0.001, 0.999),
            interpolation_method=self.interpolation_method,
            smile_type=self.smile_type,
        )

    def scale(self, factor: float) -> CorrelationSurface:
        """Create surface with scaled correlations."""
        return CorrelationSurface(
            tenors=self.tenors.copy(),
            attachment_points=self.attachment_points.copy(),
            correlations=np.clip(self.correlations * factor, 0.001, 0.999),
            interpolation_method=self.interpolation_method,
            smile_type=self.smile_type,
        )

    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "tenors": self.tenors,
            "attachment_points": self.attachment_points,
            "correlations": self.correlations.tolist(),
            "interpolation_method": self.interpolation_method,
            "smile_type": self.smile_type.value,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> CorrelationSurface:
        """Deserialize from dictionary."""
        return cls(
            tenors=data["tenors"],
            attachment_points=data["attachment_points"],
            correlations=np.array(data["correlations"]),
            interpolation_method=data.get("interpolation_method", "bilinear"),
            smile_type=CorrelationSmileType(data.get("smile_type", "full_surface")),
        )
