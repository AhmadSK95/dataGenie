"""Data exporter — export datasets as CSV or Excel files."""

from io import BytesIO
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.csv as pcsv
import structlog

from src.core.exceptions import ExportError
from src.storage.duckdb_manager import duckdb_manager, make_view_name

logger = structlog.get_logger()


class DataExporter:
    """Export dataset data as CSV or Excel."""

    def export(
        self,
        dataset_id: str,
        table_name: str = "main",
        fmt: Literal["csv", "excel"] = "csv",
    ) -> tuple[bytes, str]:
        """Export data and return (bytes, filename).

        Returns:
            Tuple of (file_bytes, suggested_filename)
        """
        view_name = make_view_name(dataset_id, table_name)

        if not duckdb_manager.view_exists(view_name):
            raise ExportError(f"Dataset view '{view_name}' not found")

        try:
            arrow_table = duckdb_manager.execute_query(f'SELECT * FROM "{view_name}"')
        except Exception as e:
            raise ExportError(f"Failed to read dataset: {e}") from e

        if fmt == "csv":
            return self._to_csv(arrow_table, dataset_id, table_name)
        elif fmt == "excel":
            return self._to_excel(arrow_table, dataset_id, table_name)
        else:
            raise ExportError(f"Unsupported format: {fmt}")

    def export_query(
        self,
        sql: str,
        fmt: Literal["csv", "excel"] = "csv",
        name: str = "query_result",
    ) -> tuple[bytes, str]:
        """Execute a SQL query and export the result."""
        try:
            arrow_table = duckdb_manager.execute_query(sql)
        except Exception as e:
            raise ExportError(f"Query execution failed: {e}") from e

        if fmt == "csv":
            return self._to_csv(arrow_table, name, "query")
        elif fmt == "excel":
            return self._to_excel(arrow_table, name, "query")
        else:
            raise ExportError(f"Unsupported format: {fmt}")

    def export_from_table(
        self,
        arrow_table: pa.Table,
        fmt: Literal["csv", "excel"] = "csv",
        name: str = "export",
    ) -> tuple[bytes, str]:
        """Export an Arrow table directly."""
        if fmt == "csv":
            return self._to_csv(arrow_table, name, "data")
        elif fmt == "excel":
            return self._to_excel(arrow_table, name, "data")
        else:
            raise ExportError(f"Unsupported format: {fmt}")

    def _to_csv(self, table: pa.Table, dataset_id: str, table_name: str) -> tuple[bytes, str]:
        """Convert Arrow table to CSV bytes."""
        buf = BytesIO()
        pcsv.write_csv(table, buf)
        filename = f"{dataset_id}_{table_name}.csv"
        logger.info("data_exported", format="csv", rows=table.num_rows)
        return buf.getvalue(), filename

    def _to_excel(self, table: pa.Table, dataset_id: str, table_name: str) -> tuple[bytes, str]:
        """Convert Arrow table to Excel bytes."""
        try:
            from openpyxl import Workbook
        except ImportError:
            raise ExportError("openpyxl is required for Excel export")

        wb = Workbook()
        ws = wb.active
        ws.title = table_name

        # Write headers
        for col_idx, col_name in enumerate(table.column_names, 1):
            ws.cell(row=1, column=col_idx, value=col_name)

        # Write data
        rows = table.to_pylist()
        for row_idx, row in enumerate(rows, 2):
            for col_idx, col_name in enumerate(table.column_names, 1):
                val = row.get(col_name)
                # Convert non-serializable types
                if isinstance(val, (list, dict)):
                    val = str(val)
                ws.cell(row=row_idx, column=col_idx, value=val)

        buf = BytesIO()
        wb.save(buf)
        filename = f"{dataset_id}_{table_name}.xlsx"
        logger.info("data_exported", format="excel", rows=table.num_rows)
        return buf.getvalue(), filename


data_exporter = DataExporter()
