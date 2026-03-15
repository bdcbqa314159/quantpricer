"""Tests for correlation surfaces."""

import numpy as np
import pytest

from quantpricer.curves.correlation import (
    CorrelationSurface,
    CorrelationSurfacePoint,
    CorrelationSmileType,
)


class TestCorrelationSurface:
    """Tests for CorrelationSurface class."""

    @pytest.fixture
    def sample_surface(self):
        """Create a sample correlation surface."""
        return CorrelationSurface.from_market_data(
            tenors=[3.0, 5.0, 7.0, 10.0],
            attachment_points=[0.03, 0.07, 0.10, 0.15, 0.30],
            correlations=[
                [0.15, 0.25, 0.32, 0.38, 0.45],  # 3Y
                [0.18, 0.28, 0.35, 0.42, 0.50],  # 5Y
                [0.20, 0.30, 0.38, 0.45, 0.52],  # 7Y
                [0.22, 0.32, 0.40, 0.48, 0.55],  # 10Y
            ],
        )

    def test_from_market_data(self, sample_surface):
        """Test creation from market data."""
        assert len(sample_surface.tenors) == 4
        assert len(sample_surface.attachment_points) == 5
        assert sample_surface.correlations.shape == (4, 5)

    def test_from_market_data_shape_mismatch(self):
        """Test that shape mismatch raises error."""
        with pytest.raises(ValueError):
            CorrelationSurface.from_market_data(
                tenors=[3.0, 5.0],
                attachment_points=[0.03, 0.07],
                correlations=[[0.15, 0.25, 0.32]],  # Wrong shape
            )

    def test_flat_surface(self):
        """Test flat correlation surface."""
        surface = CorrelationSurface.flat(0.30)

        assert surface.smile_type == CorrelationSmileType.FLAT
        assert surface.get_correlation(0.05, 5.0) == 0.30
        assert surface.get_correlation(0.20, 10.0) == 0.30

    def test_get_correlation_exact(self, sample_surface):
        """Test getting correlation at exact grid point."""
        # At exact tenor and attachment
        corr = sample_surface.get_correlation(0.07, 5.0)
        assert abs(corr - 0.28) < 0.01

    def test_get_correlation_interpolated(self, sample_surface):
        """Test getting interpolated correlation."""
        # Between grid points
        corr = sample_surface.get_correlation(0.085, 6.0)
        assert 0.25 < corr < 0.45

    def test_get_correlation_clipping(self, sample_surface):
        """Test that values are clipped to grid boundaries."""
        # Below minimum attachment
        corr_low = sample_surface.get_correlation(0.01, 5.0)
        # Above maximum attachment
        corr_high = sample_surface.get_correlation(0.50, 5.0)

        # Should return boundary values
        assert corr_low > 0
        assert corr_high > 0

    def test_bilinear_interpolation(self, sample_surface):
        """Test bilinear interpolation method."""
        # Interior point
        corr = sample_surface.get_correlation(0.10, 6.0)
        assert 0.30 < corr < 0.45

    def test_bicubic_interpolation(self):
        """Test bicubic interpolation method."""
        surface = CorrelationSurface.from_market_data(
            tenors=[3.0, 5.0, 7.0, 10.0],
            attachment_points=[0.03, 0.07, 0.10, 0.15, 0.30],
            correlations=[
                [0.15, 0.25, 0.32, 0.38, 0.45],
                [0.18, 0.28, 0.35, 0.42, 0.50],
                [0.20, 0.30, 0.38, 0.45, 0.52],
                [0.22, 0.32, 0.40, 0.48, 0.55],
            ],
            interpolation_method="bicubic",
        )

        corr = surface.get_correlation(0.10, 6.0)
        assert 0.001 < corr < 0.999

    def test_get_smile(self, sample_surface):
        """Test extraction of correlation smile."""
        smile = sample_surface.get_smile(5.0)

        assert len(smile) == 5
        for att, corr in smile:
            assert 0.001 <= corr <= 0.999

    def test_get_term_structure(self, sample_surface):
        """Test extraction of term structure."""
        ts = sample_surface.get_term_structure(0.10)

        assert len(ts) == 4
        for tenor, corr in ts:
            assert 0.001 <= corr <= 0.999

    def test_shift_parallel(self, sample_surface):
        """Test parallel shift."""
        shifted = sample_surface.shift_parallel(0.05)

        # All correlations should be higher
        for i in range(len(sample_surface.tenors)):
            for j in range(len(sample_surface.attachment_points)):
                diff = shifted.correlations[i, j] - sample_surface.correlations[i, j]
                assert abs(diff - 0.05) < 0.001 or shifted.correlations[i, j] >= 0.999

    def test_scale(self, sample_surface):
        """Test scaling."""
        scaled = sample_surface.scale(0.8)

        # All correlations should be lower
        for i in range(len(sample_surface.tenors)):
            for j in range(len(sample_surface.attachment_points)):
                expected = sample_surface.correlations[i, j] * 0.8
                assert abs(scaled.correlations[i, j] - np.clip(expected, 0.001, 0.999)) < 0.001

    def test_to_dict(self, sample_surface):
        """Test serialization to dict."""
        d = sample_surface.to_dict()

        assert "tenors" in d
        assert "attachment_points" in d
        assert "correlations" in d
        assert d["interpolation_method"] == "bilinear"

    def test_from_dict(self, sample_surface):
        """Test deserialization from dict."""
        d = sample_surface.to_dict()
        restored = CorrelationSurface.from_dict(d)

        assert restored.tenors == sample_surface.tenors
        assert np.allclose(restored.correlations, sample_surface.correlations)

    def test_nan_handling(self):
        """Test handling of NaN values in correlations."""
        surface = CorrelationSurface(
            tenors=[3.0, 5.0],
            attachment_points=[0.03, 0.10],
            correlations=np.array([[0.20, np.nan], [0.25, 0.35]]),
        )

        # Should not raise, should handle NaN gracefully
        corr = surface.get_correlation(0.07, 4.0)
        assert not np.isnan(corr)


class TestCorrelationSurfacePoint:
    """Tests for CorrelationSurfacePoint dataclass."""

    def test_creation(self):
        """Test point creation."""
        point = CorrelationSurfacePoint(
            detachment=0.10,
            maturity=5.0,
            correlation=0.35,
            is_calibrated=True,
        )

        assert point.detachment == 0.10
        assert point.maturity == 5.0
        assert point.correlation == 0.35
        assert point.is_calibrated is True

    def test_default_values(self):
        """Test default values."""
        point = CorrelationSurfacePoint(
            detachment=0.10,
            maturity=5.0,
            correlation=0.35,
        )
        assert point.is_calibrated is True
