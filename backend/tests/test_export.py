"""Tests for the export engine (chart, data, and report exporters).

Product essentials tested:
- Chart exporter renders PNG and SVG via Plotly (mocked)
- Chart exporter raises ExportError on empty data
- Data exporter converts Arrow tables to CSV correctly
- Data exporter converts Arrow tables to Excel correctly
- Data exporter export_from_table delegates to correct format
- Data exporter handles special characters in data
- Report exporter builds valid HTML with proper structure
- Report exporter escapes HTML special characters
- Report exporter renders data tables as HTML tables
- Report exporter export_session integrates with metadata DB (mocked)
"""

from io import BytesIO
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pytest

from src.export.chart_exporter import ChartExporter
from src.export.data_exporter import DataExporter
from src.export.report_exporter import ReportExporter
from src.models.schemas import ChartSpec
from src.core.exceptions import ExportError


# === Chart Exporter Tests ===


class TestChartExporter:
    """Chart export should render Plotly figures to static image bytes."""

    @patch("src.export.chart_exporter.chart_generator")
    def test_export_png(self, mock_chart_gen):
        """Exporting as PNG should call to_image with format='png' and return bytes."""
        mock_chart_gen.generate.return_value = {
            "data": [{"type": "bar", "x": ["A", "B"], "y": [10, 20]}],
            "layout": {"title": "Test"},
        }

        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        with patch("plotly.graph_objects.Figure") as MockFigure:
            mock_fig = MockFigure.return_value
            mock_fig.to_image.return_value = fake_png

            exporter = ChartExporter()
            spec = ChartSpec(
                chart_type="bar",
                x_column="cat",
                y_column="val",
                title="Test Chart",
                data=[{"cat": "A", "val": 10}, {"cat": "B", "val": 20}],
            )
            result = exporter.export(spec, fmt="png")

        assert result == fake_png
        mock_fig.to_image.assert_called_once_with(
            format="png", width=800, height=600, engine="kaleido"
        )

    @patch("src.export.chart_exporter.chart_generator")
    def test_export_svg(self, mock_chart_gen):
        """Exporting as SVG should call to_image with format='svg' and return bytes."""
        mock_chart_gen.generate.return_value = {
            "data": [{"type": "bar", "x": ["A"], "y": [5]}],
            "layout": {"title": "SVG Test"},
        }

        fake_svg = b"<svg>...</svg>"
        with patch("plotly.graph_objects.Figure") as MockFigure:
            mock_fig = MockFigure.return_value
            mock_fig.to_image.return_value = fake_svg

            exporter = ChartExporter()
            spec = ChartSpec(
                chart_type="bar",
                x_column="x",
                y_column="y",
                title="SVG",
                data=[{"x": "A", "y": 5}],
            )
            result = exporter.export(spec, fmt="svg", width=1024, height=768)

        assert result == fake_svg
        mock_fig.to_image.assert_called_once_with(
            format="svg", width=1024, height=768, engine="kaleido"
        )

    @patch("src.export.chart_exporter.chart_generator")
    def test_export_raises_on_empty_data(self, mock_chart_gen):
        """Exporting a chart with no data should raise ExportError."""
        mock_chart_gen.generate.return_value = {
            "data": [],
            "layout": {"title": "Empty"},
        }

        exporter = ChartExporter()
        spec = ChartSpec(chart_type="bar", title="Empty", data=[])

        with pytest.raises(ExportError, match="No data available"):
            exporter.export(spec)


# === Data Exporter Tests ===


class TestDataExporter:
    """Data export should convert Arrow tables to CSV/Excel bytes."""

    def _make_table(self) -> pa.Table:
        """Create a simple Arrow table for testing."""
        return pa.table({
            "name": ["Alice", "Bob", "Charlie"],
            "score": [95, 87, 72],
            "grade": ["A", "B", "C"],
        })

    def test_to_csv(self):
        """_to_csv should produce valid CSV bytes with correct filename."""
        exporter = DataExporter()
        table = self._make_table()
        csv_bytes, filename = exporter._to_csv(table, "ds123", "main")

        assert filename == "ds123_main.csv"
        csv_text = csv_bytes.decode("utf-8")
        assert "name" in csv_text
        assert "Alice" in csv_text
        assert "Bob" in csv_text
        assert "Charlie" in csv_text

        # Verify all rows are present (header + 3 data rows)
        lines = [line for line in csv_text.strip().split("\n") if line]
        assert len(lines) == 4

    def test_to_excel(self):
        """_to_excel should produce valid Excel bytes with correct filename."""
        exporter = DataExporter()
        table = self._make_table()
        excel_bytes, filename = exporter._to_excel(table, "ds456", "sheet1")

        assert filename == "ds456_sheet1.xlsx"
        assert len(excel_bytes) > 0

        # Verify it's a valid XLSX file (starts with PK zip header)
        assert excel_bytes[:2] == b"PK"

    def test_export_from_table_csv(self):
        """export_from_table with fmt='csv' should delegate to _to_csv."""
        exporter = DataExporter()
        table = self._make_table()
        csv_bytes, filename = exporter.export_from_table(table, fmt="csv", name="my_export")

        assert filename == "my_export_data.csv"
        csv_text = csv_bytes.decode("utf-8")
        assert "Alice" in csv_text
        assert "score" in csv_text

    def test_export_from_table_excel(self):
        """export_from_table with fmt='excel' should delegate to _to_excel."""
        exporter = DataExporter()
        table = self._make_table()
        excel_bytes, filename = exporter.export_from_table(table, fmt="excel", name="my_export")

        assert filename == "my_export_data.xlsx"
        assert excel_bytes[:2] == b"PK"

    def test_export_from_table_unsupported_format(self):
        """export_from_table with unsupported format should raise ExportError."""
        exporter = DataExporter()
        table = self._make_table()

        with pytest.raises(ExportError, match="Unsupported format"):
            exporter.export_from_table(table, fmt="parquet", name="test")

    def test_handles_special_characters(self):
        """Data with special characters (quotes, commas, unicode) should export without error."""
        table = pa.table({
            "name": ["O'Brien", 'She said "hello"', "Caf\u00e9"],
            "value": [1, 2, 3],
        })
        exporter = DataExporter()

        # CSV export
        csv_bytes, _ = exporter._to_csv(table, "special", "chars")
        csv_text = csv_bytes.decode("utf-8")
        assert "O'Brien" in csv_text
        assert "Caf\u00e9" in csv_text

        # Excel export
        excel_bytes, _ = exporter._to_excel(table, "special", "chars")
        assert len(excel_bytes) > 0


# === Report Exporter Tests ===


class TestReportExporter:
    """Report export should generate valid HTML reports from session data."""

    def test_escape_html(self):
        """_escape_html should escape all HTML special characters."""
        exporter = ReportExporter()

        assert exporter._escape_html("a < b") == "a &lt; b"
        assert exporter._escape_html("a > b") == "a &gt; b"
        assert exporter._escape_html('a "b"') == "a &quot;b&quot;"
        assert exporter._escape_html("a & b") == "a &amp; b"
        assert exporter._escape_html('<script>alert("xss")</script>') == (
            "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;"
        )

    def test_render_table(self):
        """_render_table should produce an HTML table with headers and rows."""
        exporter = ReportExporter()
        data = [
            {"product": "Widget", "revenue": 100},
            {"product": "Gadget", "revenue": 200},
        ]
        html = exporter._render_table(data)

        assert "<table>" in html
        assert "<th>product</th>" in html
        assert "<th>revenue</th>" in html
        assert "<td>Widget</td>" in html
        assert "<td>200</td>" in html
        assert "<thead>" in html
        assert "<tbody>" in html

    def test_render_table_empty(self):
        """_render_table with empty data should return empty string."""
        exporter = ReportExporter()
        assert exporter._render_table([]) == ""

    def test_build_html_generates_valid_html(self):
        """_build_html should produce a complete HTML document with expected structure."""
        exporter = ReportExporter()

        session = {
            "dataset_name": "Sales Data",
            "title": "Q1 Analysis",
            "created_at": "2024-03-01 10:00:00",
        }
        messages = [
            {
                "role": "user",
                "content": "What is the total revenue?",
                "table_data_json": None,
                "reasoning_trace_json": None,
                "confidence_score": None,
                "sql_query": None,
            },
            {
                "role": "assistant",
                "content": "The total revenue is $3,500.",
                "table_data_json": None,
                "reasoning_trace_json": None,
                "confidence_score": 85.0,
                "sql_query": "SELECT SUM(revenue) FROM sales",
            },
        ]

        html = exporter._build_html(session, messages, include_charts=True, include_data=True, include_reasoning=False)

        assert "<!DOCTYPE html>" in html
        assert "<html" in html
        assert "Q1 Analysis" in html
        assert "Sales Data" in html
        assert "What is the total revenue?" in html
        assert "The total revenue is $3,500." in html
        assert "Confidence: 85%" in html
        assert "SELECT SUM(revenue) FROM sales" in html
        assert "dataGenie Analysis Report" in html
        assert "user-msg" in html
        assert "assistant-msg" in html

    @patch("src.export.report_exporter.get_db")
    def test_export_session_with_mock_db(self, mock_get_db):
        """export_session should load data from DB and return HTML bytes."""
        # Build mock database connection with context manager support
        mock_conn = MagicMock()

        # Mock session query result
        mock_session_row = MagicMock()
        mock_session_row.__getitem__ = lambda self, key: {
            "dataset_name": "Test Dataset",
            "title": "Mock Session",
            "created_at": "2024-06-01 09:00:00",
        }[key]

        # Mock messages query result
        mock_msg = MagicMock()
        mock_msg.__getitem__ = lambda self, key: {
            "role": "user",
            "content": "Show me the data",
            "table_data_json": None,
            "reasoning_trace_json": None,
            "confidence_score": None,
            "sql_query": None,
        }[key]

        # Wire up execute().fetchone() and execute().fetchall()
        def execute_side_effect(query, params=None):
            result = MagicMock()
            if "sessions" in query.lower() or "SELECT s.*" in query:
                result.fetchone.return_value = mock_session_row
            elif "messages" in query.lower():
                result.fetchall.return_value = [mock_msg]
            else:
                result.fetchone.return_value = None
                result.fetchall.return_value = []
            return result

        mock_conn.execute.side_effect = execute_side_effect
        mock_get_db.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_get_db.return_value.__exit__ = MagicMock(return_value=False)

        exporter = ReportExporter()
        html_bytes, filename = exporter.export_session("sess-12345678-abcd")

        assert isinstance(html_bytes, bytes)
        assert filename.startswith("report_sess-123")
        assert filename.endswith(".html")

        html_text = html_bytes.decode("utf-8")
        assert "Mock Session" in html_text
        assert "Test Dataset" in html_text
        assert "Show me the data" in html_text

    @patch("src.export.report_exporter.get_db")
    def test_export_session_not_found(self, mock_get_db):
        """export_session for a nonexistent session should raise ExportError."""
        mock_conn = MagicMock()
        mock_result = MagicMock()
        mock_result.fetchone.return_value = None
        mock_conn.execute.return_value = mock_result

        mock_get_db.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_get_db.return_value.__exit__ = MagicMock(return_value=False)

        exporter = ReportExporter()
        with pytest.raises(ExportError, match="not found"):
            exporter.export_session("nonexistent-session")
