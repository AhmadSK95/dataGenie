"""Tests for the analytics engine (SQL execution, statistics, charts).

Product essentials tested:
- SQL execution against DuckDB returns correct results
- SQL validation blocks dangerous queries
- Descriptive statistics are mathematically correct
- Correlation computation is accurate
- Hypothesis testing returns valid results
- Anomaly detection works
- Chart generation produces valid Plotly specs
"""

from pathlib import Path

import pyarrow as pa
import pytest

from src.analytics.chart_generator import ChartGenerator
from src.analytics.sql_executor import SQLExecutor
from src.analytics.stats_engine import StatsEngine
from src.core.exceptions import SQLExecutionError
from src.ingestion.csv_ingester import CSVIngester
from src.ingestion.normalizer import Normalizer
from src.models.schemas import ChartSpec
from src.storage.duckdb_manager import DuckDBManager


@pytest.fixture
def duckdb_with_data(sample_csv: Path, tmp_path: Path, data_dir: Path):
    """Set up DuckDB with sample data loaded."""
    table = CSVIngester().ingest(sample_csv)
    _, parquet_path = Normalizer().normalize_and_persist(table, "sql-test", "main", tmp_path)

    manager = DuckDBManager()
    manager.register_parquet("ds_sql_test_main", parquet_path)
    return manager


class TestSQLExecution:
    """SQL queries against loaded data must return correct results."""

    def test_simple_select(self, duckdb_with_data):
        """Basic SELECT should return all rows."""
        executor = SQLExecutor()
        result = executor.execute("SELECT * FROM ds_sql_test_main")

        assert result["row_count"] == 20
        assert result["column_count"] == 6

    def test_aggregation(self, duckdb_with_data):
        """GROUP BY + AVG should compute correctly."""
        executor = SQLExecutor()
        result = executor.execute(
            "SELECT region, AVG(revenue) as avg_revenue "
            "FROM ds_sql_test_main GROUP BY region ORDER BY avg_revenue DESC"
        )

        assert result["row_count"] == 4  # 4 regions
        assert "region" in result["columns"]
        assert "avg_revenue" in result["columns"]

        # All avg_revenue values should be positive
        for row in result["rows"]:
            assert row["avg_revenue"] > 0

    def test_filter(self, duckdb_with_data):
        """WHERE clause should filter rows correctly."""
        executor = SQLExecutor()
        result = executor.execute(
            "SELECT * FROM ds_sql_test_main WHERE region = 'North'"
        )

        assert result["row_count"] > 0
        for row in result["rows"]:
            assert row["region"] == "North"

    def test_count(self, duckdb_with_data):
        """COUNT should return accurate counts."""
        executor = SQLExecutor()
        result = executor.execute("SELECT COUNT(*) as cnt FROM ds_sql_test_main")

        assert result["rows"][0]["cnt"] == 20

    def test_validation_blocks_drop(self, duckdb_with_data):
        """DROP statements should be rejected."""
        executor = SQLExecutor()
        is_valid, error = executor.validate_sql("DROP TABLE ds_sql_test_main", "ds_sql_test_main")
        assert not is_valid
        assert "drop" in error.lower()

    def test_validation_blocks_delete(self, duckdb_with_data):
        """DELETE statements should be rejected."""
        executor = SQLExecutor()
        is_valid, error = executor.validate_sql("DELETE FROM ds_sql_test_main", "ds_sql_test_main")
        assert not is_valid

    def test_invalid_sql_raises_error(self, duckdb_with_data):
        """Malformed SQL should raise SQLExecutionError."""
        executor = SQLExecutor()
        with pytest.raises(SQLExecutionError):
            executor.execute("SELECTT * FROMM nowhere")

    def test_nonexistent_table_raises_error(self, duckdb_with_data):
        """Querying a nonexistent table should raise an error."""
        executor = SQLExecutor()
        with pytest.raises(SQLExecutionError):
            executor.execute("SELECT * FROM nonexistent_table_xyz")


class TestStatsEngine:
    """Statistical computations must be mathematically correct."""

    def test_descriptive_stats_mean(self):
        """Mean should be computed correctly."""
        engine = StatsEngine()
        result = engine.descriptive_stats([10, 20, 30, 40, 50])

        assert result["mean"] == 30.0
        assert result["median"] == 30.0
        assert result["min"] == 10.0
        assert result["max"] == 50.0
        assert result["count"] == 5

    def test_descriptive_stats_with_none(self):
        """None values should be filtered out."""
        engine = StatsEngine()
        result = engine.descriptive_stats([10, None, 30, None, 50])

        assert result["count"] == 3
        assert result["mean"] == 30.0

    def test_correlation_perfect_positive(self):
        """Perfectly correlated values should return r=1.0."""
        engine = StatsEngine()
        result = engine.correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])

        assert abs(result["coefficient"] - 1.0) < 0.001
        assert result["strength"] == "strong"
        assert result["significant"] is True

    def test_correlation_no_relationship(self):
        """Uncorrelated values should return r near 0."""
        engine = StatsEngine()
        result = engine.correlation(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [5, 3, 8, 2, 7, 1, 9, 4, 6, 10],
        )

        assert abs(result["coefficient"]) < 0.5

    def test_correlation_insufficient_data(self):
        """Fewer than 3 paired values should return an error."""
        engine = StatsEngine()
        result = engine.correlation([1, 2], [3, 4])
        assert "error" in result

    def test_ttest_significant_difference(self):
        """Groups with clear differences should test as significant."""
        engine = StatsEngine()
        result = engine.hypothesis_test(
            "ttest_ind",
            [100, 105, 110, 95, 102, 108, 103, 107],
            [50, 55, 48, 52, 53, 49, 51, 54],
        )

        assert result["significant"] is True
        assert result["p_value"] < 0.05

    def test_anomaly_detection_iqr(self):
        """Obvious outliers should be detected by IQR method."""
        engine = StatsEngine()
        values = [10, 12, 11, 13, 12, 11, 10, 13, 12, 11, 100]  # 100 is outlier
        result = engine.detect_anomalies(values, method="iqr")

        assert result["anomaly_count"] >= 1
        assert 100 in result["anomaly_values"]

    def test_anomaly_detection_zscore(self):
        """Z-score method should detect extreme outliers."""
        engine = StatsEngine()
        values = list(range(100)) + [1000]  # 1000 is extreme outlier
        result = engine.detect_anomalies(values, method="zscore")

        assert result["anomaly_count"] >= 1


class TestChartGenerator:
    """Chart generation must produce valid Plotly specifications."""

    def test_bar_chart_structure(self):
        """Bar chart spec should have data and layout."""
        gen = ChartGenerator()
        spec = ChartSpec(
            chart_type="bar",
            x_column="region",
            y_column="revenue",
            title="Revenue by Region",
            data=[
                {"region": "North", "revenue": 100},
                {"region": "South", "revenue": 200},
            ],
        )
        result = gen.generate(spec, spec.data)

        assert "data" in result
        assert "layout" in result
        assert len(result["data"]) > 0
        assert result["data"][0]["type"] == "bar"

    def test_pie_chart_structure(self):
        """Pie chart spec should have labels and values."""
        gen = ChartGenerator()
        spec = ChartSpec(
            chart_type="pie",
            x_column="product",
            y_column="count",
            title="Product Distribution",
            data=[
                {"product": "A", "count": 50},
                {"product": "B", "count": 30},
                {"product": "C", "count": 20},
            ],
        )
        result = gen.generate(spec, spec.data)

        assert result["data"][0]["type"] == "pie"
        assert "labels" in result["data"][0]
        assert "values" in result["data"][0]

    def test_empty_data_handled(self):
        """Empty data should produce a valid (empty) chart, not crash."""
        gen = ChartGenerator()
        spec = ChartSpec(chart_type="bar", title="Empty", data=[])
        result = gen.generate(spec, [])

        assert "data" in result
        assert "layout" in result

    def test_line_chart_structure(self):
        """Line chart should use scatter with lines+markers mode."""
        gen = ChartGenerator()
        spec = ChartSpec(
            chart_type="line",
            x_column="date",
            y_column="value",
            title="Trend",
            data=[{"date": "Jan", "value": 10}, {"date": "Feb", "value": 20}],
        )
        result = gen.generate(spec, spec.data)

        assert result["data"][0]["type"] == "scatter"
        assert result["data"][0]["mode"] == "lines+markers"
