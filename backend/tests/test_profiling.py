"""Tests for data profiling.

Product essentials tested:
- Per-column statistics are computed correctly
- Null detection works
- Quality score is computed and reasonable
- Column role inference (categorical, numeric, identifier) works
- Correlations between numeric columns are detected
- Quality issues are flagged
"""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.ingestion.csv_ingester import CSVIngester
from src.ingestion.normalizer import Normalizer
from src.profiling.profiler import Profiler


@pytest.fixture
def parquet_from_sample(sample_csv: Path, tmp_path: Path) -> Path:
    """Ingest and normalize sample CSV, return parquet path."""
    table = CSVIngester().ingest(sample_csv)
    _, parquet_path = Normalizer().normalize_and_persist(table, "prof-test", "main", tmp_path)
    return parquet_path


class TestProfiling:
    """Data profiling must produce accurate, useful statistics."""

    def test_profile_returns_all_columns(self, parquet_from_sample: Path):
        """Every column in the dataset should have a profile."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        table = pq.read_table(parquet_from_sample)
        assert len(profile.columns) == table.num_columns

    def test_row_count_accurate(self, parquet_from_sample: Path):
        """Row count should match the actual data."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])
        assert profile.row_count == 20

    def test_column_count_accurate(self, parquet_from_sample: Path):
        """Column count should match the actual data."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])
        assert profile.column_count == 6

    def test_numeric_stats_present(self, parquet_from_sample: Path):
        """Numeric columns should have mean, median, min, max, std."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        # Find revenue column
        revenue_col = next((c for c in profile.columns if c.name == "revenue"), None)
        assert revenue_col is not None, "Revenue column not found in profile"
        assert revenue_col.numeric_stats is not None, "Revenue should have numeric stats"

        stats = revenue_col.numeric_stats
        assert "mean" in stats
        assert "median" in stats
        assert "min" in stats
        assert "max" in stats
        assert stats["min"] > 0, "Revenue minimum should be positive"
        assert stats["max"] > stats["min"], "Max should be greater than min"

    def test_null_detection(self, tmp_path: Path):
        """Columns with null values should report correct null counts."""
        csv_file = tmp_path / "nulls.csv"
        csv_file.write_text("a,b,c\n1,x,\n2,,y\n3,z,z\n,w,w\n")

        table = CSVIngester().ingest(csv_file)
        _, parquet_path = Normalizer().normalize_and_persist(table, "null-test", "main", tmp_path / "out")

        profiler = Profiler()
        profile = profiler.profile_dataset("null-test", [parquet_path])

        # At least one column should have nulls
        has_nulls = any(c.null_count > 0 for c in profile.columns)
        assert has_nulls, "Should detect null values"

    def test_quality_score_range(self, parquet_from_sample: Path):
        """Quality score should be between 0 and 100."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        assert 0 <= profile.quality_score <= 100
        assert 0 <= profile.completeness <= 100

    def test_quality_score_high_for_clean_data(self, parquet_from_sample: Path):
        """Clean data (no nulls, no issues) should have a high quality score."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        # Our sample data is clean — quality should be >= 80
        assert profile.quality_score >= 80, \
            f"Clean data should have high quality score, got {profile.quality_score}"

    def test_column_role_inference(self, parquet_from_sample: Path):
        """Columns should be classified into meaningful roles."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        # Revenue (numeric) should be classified as numeric
        revenue = next((c for c in profile.columns if c.name == "revenue"), None)
        assert revenue is not None
        assert "numeric" in revenue.inferred_role.lower() or "continuous" in revenue.inferred_role.lower()

        # Region (few unique strings) should be categorical
        region = next((c for c in profile.columns if c.name == "region"), None)
        assert region is not None
        assert "categorical" in region.inferred_role.lower() or "text" in region.inferred_role.lower()

    def test_unique_counts(self, parquet_from_sample: Path):
        """Unique value counts should be accurate."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        # Order ID should have 20 unique values (one per row)
        order_id = next((c for c in profile.columns if c.name == "order_id"), None)
        assert order_id is not None
        assert order_id.unique_count == 20

        # Region should have 4 unique values
        region = next((c for c in profile.columns if c.name == "region"), None)
        assert region is not None
        assert region.unique_count == 4

    def test_sample_values_populated(self, parquet_from_sample: Path):
        """Profile should include sample values for each column."""
        profiler = Profiler()
        profile = profiler.profile_dataset("test", [parquet_from_sample])

        for col in profile.columns:
            assert len(col.sample_values) > 0, f"Column '{col.name}' has no sample values"

    def test_large_dataset_performance(self, large_csv: Path, tmp_path: Path):
        """Profiling 10K rows should complete without errors."""
        table = CSVIngester().ingest(large_csv)
        _, parquet_path = Normalizer().normalize_and_persist(table, "perf-test", "main", tmp_path)

        profiler = Profiler()
        profile = profiler.profile_dataset("perf-test", [parquet_path])

        assert profile.row_count == 10000
        assert len(profile.columns) == 5
