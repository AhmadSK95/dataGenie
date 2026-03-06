"""Tests for CSV ingestion and data normalization.

Product essentials tested:
- CSV files parse correctly into Arrow tables
- Encoding detection works (UTF-8, UTF-8-BOM)
- Delimiter detection works (comma, tab, semicolon)
- Header row detection skips metadata rows
- Column name cleaning produces valid identifiers
- Type coercion converts string numbers to proper types
- Malformed CSVs don't crash — they degrade gracefully
- Parquet persistence works correctly
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.ingestion.csv_ingester import CSVIngester
from src.ingestion.normalizer import Normalizer


class TestCSVIngestion:
    """CSV parsing should handle common real-world formats."""

    def test_basic_csv_parsing(self, sample_csv: Path):
        """A standard CSV should parse into an Arrow table with correct shape."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        assert isinstance(table, pa.Table)
        assert table.num_rows == 20
        assert table.num_columns == 6
        assert "order_id" in table.column_names
        assert "revenue" in table.column_names

    def test_column_names_preserved(self, sample_csv: Path):
        """Column names from the CSV header should be preserved."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        expected = {"order_id", "product", "region", "revenue", "quantity", "date"}
        assert set(table.column_names) == expected

    def test_encoding_detection_utf8(self, tmp_path: Path):
        """UTF-8 encoded CSV should be detected and parsed."""
        csv_file = tmp_path / "utf8.csv"
        csv_file.write_text("name,city\nAlice,München\nBob,São Paulo\n", encoding="utf-8")

        ingester = CSVIngester()
        table = ingester.ingest(csv_file)
        assert table.num_rows == 2

    def test_encoding_detection_utf8_bom(self, tmp_path: Path):
        """UTF-8 with BOM should be handled transparently."""
        csv_file = tmp_path / "bom.csv"
        csv_file.write_bytes(b"\xef\xbb\xbfname,value\nA,1\nB,2\n")

        ingester = CSVIngester()
        table = ingester.ingest(csv_file)
        assert table.num_rows == 2

    def test_delimiter_detection_semicolon(self, tmp_path: Path):
        """Semicolon-delimited CSV should be auto-detected."""
        csv_file = tmp_path / "semi.csv"
        csv_file.write_text("name;value;grade\nAlice;95;A\nBob;87;B\n")

        ingester = CSVIngester()
        table = ingester.ingest(csv_file)
        assert table.num_columns == 3
        assert table.num_rows == 2

    def test_delimiter_detection_tab(self, tmp_path: Path):
        """Tab-delimited CSV should be auto-detected."""
        csv_file = tmp_path / "tab.csv"
        csv_file.write_text("name\tvalue\nAlice\t100\nBob\t200\n")

        ingester = CSVIngester()
        table = ingester.ingest(csv_file)
        assert table.num_columns == 2

    def test_metadata_rows_skipped(self, malformed_csv: Path):
        """Metadata/comment rows before the header should be skipped."""
        ingester = CSVIngester()
        table = ingester.ingest(malformed_csv)

        # Should detect the header at row 3 (after 2 comment lines)
        assert "name" in table.column_names or "category" in table.column_names
        # Data rows should be parsed
        assert table.num_rows >= 4

    def test_empty_csv_handled(self, tmp_path: Path):
        """An empty CSV should either parse empty or raise IngestionError — not crash."""
        csv_file = tmp_path / "empty.csv"
        csv_file.write_text("")

        ingester = CSVIngester()
        with pytest.raises(Exception):
            # Should raise an error, not a crash
            ingester.ingest(csv_file)


class TestNormalization:
    """Data normalization should clean and type-coerce Arrow tables."""

    def test_column_name_cleaning(self, sample_csv: Path, tmp_path: Path):
        """Column names should be lowercased and cleaned."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        norm = Normalizer()
        result, _ = norm.normalize_and_persist(table, "test-id", "main", tmp_path)

        for name in result.column_names:
            assert name == name.lower(), f"Column '{name}' should be lowercase"
            assert " " not in name, f"Column '{name}' should not contain spaces"

    def test_column_name_dedup(self, tmp_path: Path):
        """Duplicate column names should get suffixes."""
        csv_file = tmp_path / "dupes.csv"
        csv_file.write_text("name,name,value\nA,B,1\nC,D,2\n")

        ingester = CSVIngester()
        table = ingester.ingest(csv_file)

        norm = Normalizer()
        result, _ = norm.normalize_and_persist(table, "test-id", "main", tmp_path / "out")

        # Should have unique names
        assert len(set(result.column_names)) == len(result.column_names)

    def test_numeric_type_coercion(self, sample_csv: Path, tmp_path: Path):
        """String columns that are actually numbers should be coerced."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        norm = Normalizer()
        result, _ = norm.normalize_and_persist(table, "test-id", "main", tmp_path)

        revenue_col = result.column("revenue")
        # Revenue should be float, not string
        assert pa.types.is_floating(revenue_col.type) or pa.types.is_integer(revenue_col.type), \
            f"Revenue column type is {revenue_col.type}, expected numeric"

    def test_parquet_persistence(self, sample_csv: Path, tmp_path: Path):
        """Normalized data should be saved as valid Parquet."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        norm = Normalizer()
        _, parquet_path = norm.normalize_and_persist(table, "test-id", "main", tmp_path)

        # File should exist
        assert parquet_path.exists()
        assert parquet_path.suffix == ".parquet"

        # Should be readable
        loaded = pq.read_table(parquet_path)
        assert loaded.num_rows == 20
        assert loaded.num_columns == 6

    def test_roundtrip_data_integrity(self, sample_csv: Path, tmp_path: Path):
        """Data should survive the CSV → Arrow → Parquet roundtrip."""
        ingester = CSVIngester()
        table = ingester.ingest(sample_csv)

        norm = Normalizer()
        _, parquet_path = norm.normalize_and_persist(table, "test-id", "main", tmp_path)

        loaded = pq.read_table(parquet_path)
        # Row count must match
        assert loaded.num_rows == table.num_rows
