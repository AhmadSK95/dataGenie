"""Tests for the ToolRegistry and tool implementations.

Product essentials tested:
- compute_stats returns all expected stat keys
- compute_stats handles empty input gracefully
- correlation returns coefficient and p_value
- compare_groups works with anova and ttest methods
- detect_anomalies works with iqr and zscore methods
- trend_analysis returns direction
- hypothesis_test returns expected keys for ttest_ind
- generate_chart returns a Plotly spec (mocked)
- get_column_info returns column data or handles missing columns
- get_dataset_summary returns summary or handles missing profiles
- execute returns a ToolCall with timing information
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agent.tools import ToolRegistry
from src.models.schemas import ToolCall


@pytest.fixture
def registry():
    """Create a fresh ToolRegistry for each test."""
    return ToolRegistry()


class TestToolComputeStats:
    """Tests for the compute_stats tool implementation."""

    def test_returns_all_stat_keys(self, registry):
        """compute_stats should return all expected descriptive stat keys."""
        result = registry._tool_compute_stats([10, 20, 30, 40, 50])

        expected_keys = {
            "count", "mean", "median", "std", "min", "max",
            "q25", "q75", "skewness", "kurtosis", "iqr",
        }
        assert expected_keys.issubset(result.keys())
        assert result["count"] == 5
        assert result["mean"] == 30.0
        assert result["median"] == 30.0
        assert result["min"] == 10.0
        assert result["max"] == 50.0

    def test_empty_input(self, registry):
        """compute_stats with empty input should return an error."""
        result = registry._tool_compute_stats([])
        assert "error" in result


class TestToolCorrelation:
    """Tests for the correlation tool implementation."""

    def test_returns_coefficient_and_p_value(self, registry):
        """correlation should return coefficient and p_value keys."""
        result = registry._tool_correlation(
            [1, 2, 3, 4, 5],
            [2, 4, 6, 8, 10],
        )

        assert "coefficient" in result
        assert "p_value" in result
        assert abs(result["coefficient"] - 1.0) < 0.001
        assert result["significant"] is True


class TestToolCompareGroups:
    """Tests for the compare_groups tool implementation."""

    def test_anova(self, registry):
        """compare_groups with anova method should return ANOVA results."""
        groups = [
            [10, 12, 14, 11, 13],
            [20, 22, 24, 21, 23],
            [30, 32, 34, 31, 33],
        ]
        result = registry._tool_compare_groups(groups, method="anova")

        assert "f_statistic" in result
        assert "p_value" in result
        assert result["significant"] is True
        assert result["group_count"] == 3

    def test_ttest(self, registry):
        """compare_groups with ttest_ind method should return t-test results."""
        groups = [
            [100, 105, 110, 95, 102],
            [50, 55, 48, 52, 53],
        ]
        result = registry._tool_compare_groups(groups, method="ttest_ind")

        assert "statistic" in result
        assert "p_value" in result
        assert result["significant"] is True


class TestToolDetectAnomalies:
    """Tests for the detect_anomalies tool implementation."""

    def test_iqr_method(self, registry):
        """detect_anomalies with IQR should detect outliers."""
        values = [10, 12, 11, 13, 12, 11, 10, 13, 12, 11, 100]
        result = registry._tool_detect_anomalies(values, method="iqr")

        assert result["anomaly_count"] >= 1
        assert 100 in result["anomaly_values"]
        assert "lower_bound" in result
        assert "upper_bound" in result

    def test_zscore_method(self, registry):
        """detect_anomalies with zscore should detect extreme outliers."""
        values = list(range(100)) + [1000]
        result = registry._tool_detect_anomalies(values, method="zscore")

        assert result["anomaly_count"] >= 1
        assert "anomaly_percentage" in result


class TestToolTrendAnalysis:
    """Tests for the trend_analysis tool implementation."""

    def test_returns_direction(self, registry):
        """trend_analysis should return a direction field."""
        values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        result = registry._tool_trend_analysis(values)

        assert "direction" in result
        assert result["direction"] == "increasing"
        assert "slope" in result
        assert "r_squared" in result
        assert result["slope"] > 0


class TestToolHypothesisTest:
    """Tests for the hypothesis_test tool implementation."""

    def test_ttest_ind(self, registry):
        """hypothesis_test with ttest_ind should return expected keys."""
        result = registry._tool_hypothesis_test(
            test_type="ttest_ind",
            group_a=[100, 105, 110, 95, 102, 108, 103, 107],
            group_b=[50, 55, 48, 52, 53, 49, 51, 54],
        )

        assert "statistic" in result
        assert "p_value" in result
        assert "significant" in result
        assert result["significant"] is True
        assert result["p_value"] < 0.05


class TestToolGenerateChart:
    """Tests for the generate_chart tool implementation (mocked)."""

    @patch("src.analytics.chart_generator.chart_generator")
    def test_returns_plotly_spec(self, mock_chart_gen, registry):
        """generate_chart should return a Plotly spec dict."""
        mock_chart_gen.generate.return_value = {
            "data": [{"type": "bar", "x": ["A", "B"], "y": [10, 20]}],
            "layout": {"title": {"text": "Test Chart"}},
        }

        result = registry._tool_generate_chart(
            chart_type="bar",
            x_column="category",
            y_column="value",
            title="Test Chart",
            data=[{"category": "A", "value": 10}, {"category": "B", "value": 20}],
        )

        assert "data" in result
        assert "layout" in result
        assert result["data"][0]["type"] == "bar"
        mock_chart_gen.generate.assert_called_once()


class TestToolGetColumnInfo:
    """Tests for the get_column_info tool implementation."""

    @patch("src.core.config.settings")
    def test_returns_column_data(self, mock_settings, registry, tmp_path):
        """get_column_info should return column profile data when found."""
        dataset_dir = tmp_path / "test-ds-123"
        dataset_dir.mkdir()
        profile_path = dataset_dir / "profile.json"
        profile_data = {
            "dataset_id": "test-ds-123",
            "columns": [
                {
                    "name": "revenue",
                    "arrow_type": "float64",
                    "total_count": 100,
                    "null_count": 2,
                },
                {
                    "name": "region",
                    "arrow_type": "string",
                    "total_count": 100,
                    "null_count": 0,
                },
            ],
        }
        profile_path.write_text(json.dumps(profile_data))
        mock_settings.datasets_dir = tmp_path

        result = registry._tool_get_column_info("test-ds-123", "revenue")

        assert result["name"] == "revenue"
        assert result["arrow_type"] == "float64"
        assert result["total_count"] == 100

    @patch("src.core.config.settings")
    def test_column_not_found(self, mock_settings, registry, tmp_path):
        """get_column_info should return an error when column does not exist."""
        dataset_dir = tmp_path / "test-ds-456"
        dataset_dir.mkdir()
        profile_path = dataset_dir / "profile.json"
        profile_data = {
            "dataset_id": "test-ds-456",
            "columns": [
                {"name": "revenue", "arrow_type": "float64", "total_count": 100, "null_count": 0},
            ],
        }
        profile_path.write_text(json.dumps(profile_data))
        mock_settings.datasets_dir = tmp_path

        result = registry._tool_get_column_info("test-ds-456", "nonexistent_col")

        assert "error" in result
        assert "nonexistent_col" in result["error"]


class TestToolGetDatasetSummary:
    """Tests for the get_dataset_summary tool implementation."""

    @patch("src.core.config.settings")
    def test_returns_summary(self, mock_settings, registry, tmp_path):
        """get_dataset_summary should return structured summary data."""
        dataset_dir = tmp_path / "test-ds-789"
        dataset_dir.mkdir()
        profile_path = dataset_dir / "profile.json"
        profile_data = {
            "dataset_id": "test-ds-789",
            "row_count": 500,
            "column_count": 8,
            "quality_score": 92.5,
            "completeness": 97.0,
            "columns": [
                {"name": "id"},
                {"name": "revenue"},
                {"name": "region"},
            ],
            "quality_issues": [
                {"issue_type": "null_values", "column_name": "revenue"},
            ],
        }
        profile_path.write_text(json.dumps(profile_data))
        mock_settings.datasets_dir = tmp_path

        result = registry._tool_get_dataset_summary("test-ds-789")

        assert result["dataset_id"] == "test-ds-789"
        assert result["row_count"] == 500
        assert result["column_count"] == 8
        assert result["quality_score"] == 92.5
        assert result["completeness"] == 97.0
        assert result["columns"] == ["id", "revenue", "region"]
        assert result["quality_issues_count"] == 1

    @patch("src.core.config.settings")
    def test_profile_not_found(self, mock_settings, registry, tmp_path):
        """get_dataset_summary should return error when profile file is missing."""
        mock_settings.datasets_dir = tmp_path

        result = registry._tool_get_dataset_summary("nonexistent-dataset")

        assert "error" in result
        assert "Profile not found" in result["error"]


class TestToolRegistryExecute:
    """Tests for the ToolRegistry.execute async method."""

    @pytest.mark.asyncio
    async def test_execute_returns_toolcall_with_timing(self, registry):
        """execute should return a ToolCall with timing information."""
        result = await registry.execute(
            "compute_stats",
            {"values": [1, 2, 3, 4, 5]},
        )

        assert isinstance(result, ToolCall)
        assert result.tool_name == "compute_stats"
        assert result.duration_ms is not None
        assert result.duration_ms >= 0
        assert result.result is not None
        assert result.error is None
        assert result.result["count"] == 5

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self, registry):
        """execute with an unknown tool name should return an error ToolCall."""
        result = await registry.execute("nonexistent_tool", {"arg": "val"})

        assert isinstance(result, ToolCall)
        assert result.error is not None
        assert "Unknown tool" in result.error
