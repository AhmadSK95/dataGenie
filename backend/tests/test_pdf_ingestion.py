"""Tests for PDFIngester — covers HTML-to-Arrow conversion, fallback table
extraction, text extraction, delimiter detection, and error handling.

Heavy PDF libraries (unstructured, pdfplumber) are mocked to keep tests fast
and dependency-free.  The parsing/conversion logic is tested directly."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pytest

from src.core.exceptions import IngestionError
from src.ingestion.pdf_ingester import PDFIngester


@pytest.fixture
def ingester() -> PDFIngester:
    return PDFIngester()


# ---------------------------------------------------------------------------
# 1. Text extraction fallback (mock unstructured, return text)
# ---------------------------------------------------------------------------

def test_text_extraction_fallback(tmp_path: Path, ingester: PDFIngester):
    """When _extract_tables returns nothing, ingester falls back to text."""
    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4 fake content")

    with patch.object(ingester, "_extract_tables", return_value=[]), \
         patch.object(ingester, "_extract_text", return_value="Line one\nLine two\nLine three"):
        results = ingester.ingest(dummy_pdf)

    assert len(results) == 1
    name, table = results[0]
    assert name == "text"
    assert "text_content" in table.column_names
    assert table.num_rows == 3


# ---------------------------------------------------------------------------
# 2. html_table_to_arrow
# ---------------------------------------------------------------------------

def test_html_table_to_arrow(ingester: PDFIngester):
    html = (
        "<table>"
        "<tr><th>Name</th><th>Age</th></tr>"
        "<tr><td>Alice</td><td>30</td></tr>"
        "<tr><td>Bob</td><td>25</td></tr>"
        "</table>"
    )
    table = ingester._html_table_to_arrow(html)

    assert isinstance(table, pa.Table)
    assert table.num_rows == 2
    assert "name" in table.column_names
    assert "age" in table.column_names
    assert table.column("name").to_pylist() == ["Alice", "Bob"]


# ---------------------------------------------------------------------------
# 3. Fallback table extraction from delimited text (tab-delimited)
# ---------------------------------------------------------------------------

def test_fallback_table_extraction_tab_delimited(tmp_path: Path, ingester: PDFIngester):
    text = "Name\tScore\tGrade\nAlice\t95\tA\nBob\t82\tB\n"
    dummy_pdf = tmp_path / "tab.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with patch.object(ingester, "_extract_text", return_value=text):
        results = ingester._extract_tables_fallback(dummy_pdf)

    assert len(results) == 1
    name, table = results[0]
    assert name == "table_1"
    assert table.num_rows == 2
    assert "name" in table.column_names


# ---------------------------------------------------------------------------
# 4. Empty PDF raises IngestionError
# ---------------------------------------------------------------------------

def test_empty_pdf_raises_ingestion_error(tmp_path: Path, ingester: PDFIngester):
    dummy_pdf = tmp_path / "empty.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with patch.object(ingester, "_extract_tables", return_value=[]), \
         patch.object(ingester, "_extract_text", return_value="   "):
        with pytest.raises(IngestionError, match="No tables or text content found"):
            ingester.ingest(dummy_pdf)


# ---------------------------------------------------------------------------
# 5. Multiple tables extracted
# ---------------------------------------------------------------------------

def test_multiple_tables_extracted(tmp_path: Path, ingester: PDFIngester):
    dummy_pdf = tmp_path / "multi.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    table_a = pa.table({"x": pa.array(["1", "2"], type=pa.string())})
    table_b = pa.table({"y": pa.array(["a", "b"], type=pa.string())})

    with patch.object(
        ingester, "_extract_tables",
        return_value=[("table_1", table_a), ("table_2", table_b)],
    ):
        results = ingester.ingest(dummy_pdf)

    assert len(results) == 2
    names = [r[0] for r in results]
    assert "table_1" in names
    assert "table_2" in names


# ---------------------------------------------------------------------------
# 6. Tab-delimited text parsing via _extract_tables_fallback
# ---------------------------------------------------------------------------

def test_tab_delimited_text_parsing(tmp_path: Path, ingester: PDFIngester):
    text = "col_a\tcol_b\n1\t2\n3\t4\n5\t6\n"
    dummy_pdf = tmp_path / "tabs.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with patch.object(ingester, "_extract_text", return_value=text):
        results = ingester._extract_tables_fallback(dummy_pdf)

    assert len(results) == 1
    table = results[0][1]
    assert table.num_rows == 3
    assert table.column("col_a").to_pylist() == ["1", "3", "5"]


# ---------------------------------------------------------------------------
# 7. Comma-delimited text parsing via _extract_tables_fallback
# ---------------------------------------------------------------------------

def test_comma_delimited_text_parsing(tmp_path: Path, ingester: PDFIngester):
    text = "fruit,count\napple,10\nbanana,20\n"
    dummy_pdf = tmp_path / "csv.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with patch.object(ingester, "_extract_text", return_value=text):
        results = ingester._extract_tables_fallback(dummy_pdf)

    assert len(results) == 1
    table = results[0][1]
    assert table.num_rows == 2
    assert "fruit" in table.column_names
    assert table.column("fruit").to_pylist() == ["apple", "banana"]


# ---------------------------------------------------------------------------
# 8. Single-column text content (no delimiter detected)
# ---------------------------------------------------------------------------

def test_single_column_text_content(tmp_path: Path, ingester: PDFIngester):
    """When no delimiter is detected, fallback returns empty and
    ingest() falls back to text extraction."""
    dummy_pdf = tmp_path / "plain.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    with patch.object(ingester, "_extract_tables", return_value=[]), \
         patch.object(ingester, "_extract_text", return_value="Hello world\nSecond line"):
        results = ingester.ingest(dummy_pdf)

    assert len(results) == 1
    assert results[0][0] == "text"
    assert results[0][1].column("text_content").to_pylist() == ["Hello world", "Second line"]


# ---------------------------------------------------------------------------
# 9. Ingester returns list of tuples
# ---------------------------------------------------------------------------

def test_ingester_returns_list_of_tuples(tmp_path: Path, ingester: PDFIngester):
    dummy_pdf = tmp_path / "format.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    table = pa.table({"a": pa.array(["1"], type=pa.string())})
    with patch.object(ingester, "_extract_tables", return_value=[("t", table)]):
        results = ingester.ingest(dummy_pdf)

    assert isinstance(results, list)
    for item in results:
        assert isinstance(item, tuple)
        assert len(item) == 2
        assert isinstance(item[0], str)
        assert isinstance(item[1], pa.Table)


# ---------------------------------------------------------------------------
# 10. File path handling — ingest accepts Path objects
# ---------------------------------------------------------------------------

def test_file_path_handling(tmp_path: Path, ingester: PDFIngester):
    dummy_pdf = tmp_path / "path_test.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4")

    table = pa.table({"v": pa.array(["x"], type=pa.string())})
    with patch.object(ingester, "_extract_tables", return_value=[("t1", table)]):
        results = ingester.ingest(Path(str(dummy_pdf)))

    assert len(results) == 1
