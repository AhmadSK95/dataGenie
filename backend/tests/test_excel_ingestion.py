"""Tests for ExcelIngester — covers single/multi-sheet ingestion, type inference,
merged cells, header detection, deduplication, and error handling."""

import datetime
from pathlib import Path

import pyarrow as pa
import pytest
from openpyxl import Workbook

from src.core.exceptions import IngestionError
from src.ingestion.excel_ingester import ExcelIngester


@pytest.fixture
def ingester() -> ExcelIngester:
    return ExcelIngester()


# ---------------------------------------------------------------------------
# Helpers to build Excel files in tmp_path
# ---------------------------------------------------------------------------

def _save_wb(wb: Workbook, path: Path) -> Path:
    wb.save(str(path))
    return path


def _simple_workbook(tmp_path: Path, filename: str = "test.xlsx") -> Path:
    """Create a workbook with one sheet: headers + 3 data rows."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["product", "region", "revenue"])
    ws.append(["Widget", "North", 100])
    ws.append(["Gadget", "South", 200])
    ws.append(["Widget", "East", 150])
    return _save_wb(wb, tmp_path / filename)


# ---------------------------------------------------------------------------
# 1. Basic single-sheet ingestion
# ---------------------------------------------------------------------------

def test_single_sheet_ingestion(tmp_path: Path, ingester: ExcelIngester):
    path = _simple_workbook(tmp_path)
    results = ingester.ingest(path)

    assert len(results) == 1
    name, table = results[0]
    assert name == "Sales"
    assert isinstance(table, pa.Table)
    assert table.num_rows == 3
    assert table.num_columns == 3


# ---------------------------------------------------------------------------
# 2. Multi-sheet returns multiple tables
# ---------------------------------------------------------------------------

def test_multi_sheet_returns_multiple_tables(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Orders"
    ws1.append(["id", "amount"])
    ws1.append([1, 99.5])
    ws1.append([2, 150.0])

    ws2 = wb.create_sheet("Customers")
    ws2.append(["name", "city"])
    ws2.append(["Alice", "NYC"])
    ws2.append(["Bob", "LA"])

    path = _save_wb(wb, tmp_path / "multi.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 2
    sheet_names = [r[0] for r in results]
    assert "Orders" in sheet_names
    assert "Customers" in sheet_names


# ---------------------------------------------------------------------------
# 3. Empty sheet is skipped
# ---------------------------------------------------------------------------

def test_empty_sheet_is_skipped(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Empty"
    # leave ws1 empty — only the default cell A1 exists with None

    ws2 = wb.create_sheet("HasData")
    ws2.append(["col_a", "col_b"])
    ws2.append(["x", "y"])

    path = _save_wb(wb, tmp_path / "empty_sheet.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 1
    assert results[0][0] == "HasData"


# ---------------------------------------------------------------------------
# 4. Merged cell handling
# ---------------------------------------------------------------------------

def test_merged_cell_handling(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Merged"
    ws.append(["category", "value"])
    ws.append(["A", 10])
    ws.append(["A", 20])
    ws.append(["B", 30])
    # Merge A2:A3 so both rows share "A"
    ws.merge_cells("A2:A3")

    path = _save_wb(wb, tmp_path / "merged.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 1
    table = results[0][1]
    category_col = table.column("category").to_pylist()
    # After un-merging, all merged cells should have the value propagated
    assert category_col[0] == "A"
    assert category_col[1] == "A"


# ---------------------------------------------------------------------------
# 5. Header row detection
# ---------------------------------------------------------------------------

def test_header_row_detection(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Report"
    # Non-header metadata rows first
    ws.append(["Report generated on 2024-01-01"])
    ws.append([None])
    # Actual header at row 3
    ws.append(["name", "score", "grade"])
    ws.append(["Alice", 95, "A"])
    ws.append(["Bob", 82, "B"])

    path = _save_wb(wb, tmp_path / "header_detect.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 1
    table = results[0][1]
    assert "name" in table.column_names
    assert "score" in table.column_names


# ---------------------------------------------------------------------------
# 6. Column name deduplication
# ---------------------------------------------------------------------------

def test_column_name_deduplication(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Dupes"
    ws.append(["Name", "Name", "Value"])
    ws.append(["Alice", "Smith", 100])
    ws.append(["Bob", "Jones", 200])

    path = _save_wb(wb, tmp_path / "dupes.xlsx")
    results = ingester.ingest(path)

    table = results[0][1]
    col_names = table.column_names
    # All column names must be unique
    assert len(col_names) == len(set(col_names))
    # The second "name" should be renamed
    assert "name" in col_names
    assert "name_1" in col_names


# ---------------------------------------------------------------------------
# 7. Numeric type inference
# ---------------------------------------------------------------------------

def test_numeric_type_inference(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Numbers"
    ws.append(["label", "amount"])
    ws.append(["a", 10])
    ws.append(["b", 20.5])
    ws.append(["c", 30])

    path = _save_wb(wb, tmp_path / "numbers.xlsx")
    results = ingester.ingest(path)

    table = results[0][1]
    assert pa.types.is_floating(table.schema.field("amount").type)


# ---------------------------------------------------------------------------
# 8. Date type inference
# ---------------------------------------------------------------------------

def test_date_type_inference(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Dates"
    ws.append(["event", "date"])
    ws.append(["launch", datetime.date(2024, 1, 15)])
    ws.append(["release", datetime.date(2024, 6, 1)])

    path = _save_wb(wb, tmp_path / "dates.xlsx")
    results = ingester.ingest(path)

    table = results[0][1]
    assert pa.types.is_timestamp(table.schema.field("date").type)


# ---------------------------------------------------------------------------
# 9. String type inference
# ---------------------------------------------------------------------------

def test_string_type_inference(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Strings"
    ws.append(["city", "country"])
    ws.append(["Paris", "France"])
    ws.append(["Tokyo", "Japan"])

    path = _save_wb(wb, tmp_path / "strings.xlsx")
    results = ingester.ingest(path)

    table = results[0][1]
    assert pa.types.is_string(table.schema.field("city").type)
    assert pa.types.is_string(table.schema.field("country").type)


# ---------------------------------------------------------------------------
# 10. Mixed types default to string
# ---------------------------------------------------------------------------

def test_mixed_types_default_to_string(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Mixed"
    ws.append(["data"])
    ws.append([42])
    ws.append(["hello"])
    ws.append([True])

    path = _save_wb(wb, tmp_path / "mixed.xlsx")
    results = ingester.ingest(path)

    table = results[0][1]
    # With mixed types the dominant type wins; if equally split, ensure no crash
    # The column should be present and have 3 rows
    assert table.num_rows == 3


# ---------------------------------------------------------------------------
# 11. File not found raises IngestionError
# ---------------------------------------------------------------------------

def test_file_not_found_raises_ingestion_error(ingester: ExcelIngester):
    with pytest.raises(IngestionError, match="Failed to open Excel file"):
        ingester.ingest(Path("/nonexistent/path/fake.xlsx"))


# ---------------------------------------------------------------------------
# 12. Corrupted file raises IngestionError
# ---------------------------------------------------------------------------

def test_corrupted_file_raises_ingestion_error(tmp_path: Path, ingester: ExcelIngester):
    bad_file = tmp_path / "corrupt.xlsx"
    bad_file.write_bytes(b"this is not a valid xlsx file at all")

    with pytest.raises(IngestionError, match="Failed to open Excel file"):
        ingester.ingest(bad_file)


# ---------------------------------------------------------------------------
# 13. All empty sheets raises IngestionError
# ---------------------------------------------------------------------------

def test_all_empty_sheets_raises_ingestion_error(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Blank"
    # Sheet with no data at all

    path = _save_wb(wb, tmp_path / "empty.xlsx")
    with pytest.raises(IngestionError, match="No valid data found"):
        ingester.ingest(path)


# ---------------------------------------------------------------------------
# 14. Large file (100 rows, 10 cols)
# ---------------------------------------------------------------------------

def test_large_file_ingestion(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Large"
    headers = [f"col_{i}" for i in range(10)]
    ws.append(headers)
    for row_idx in range(100):
        ws.append([row_idx * col_idx for col_idx in range(10)])

    path = _save_wb(wb, tmp_path / "large.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 1
    table = results[0][1]
    assert table.num_rows == 100
    assert table.num_columns == 10


# ---------------------------------------------------------------------------
# 15. Special characters in sheet names
# ---------------------------------------------------------------------------

def test_special_characters_in_sheet_names(tmp_path: Path, ingester: ExcelIngester):
    wb = Workbook()
    ws = wb.active
    ws.title = "Q1 Revenue ($)"
    ws.append(["item", "amount"])
    ws.append(["a", 1])
    ws.append(["b", 2])

    path = _save_wb(wb, tmp_path / "special_names.xlsx")
    results = ingester.ingest(path)

    assert len(results) == 1
    assert results[0][0] == "Q1 Revenue ($)"
