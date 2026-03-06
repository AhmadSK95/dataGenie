"""Excel ingester — handles .xlsx and .xls files with multi-sheet, merged cell support."""

from pathlib import Path

import pyarrow as pa
import structlog
from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell

from src.core.exceptions import IngestionError

logger = structlog.get_logger()


class ExcelIngester:
    """Ingest Excel files into Arrow tables, one per sheet."""

    def ingest(self, file_path: Path) -> list[tuple[str, pa.Table]]:
        """Parse an Excel file and return (sheet_name, arrow_table) pairs.

        Handles merged cells, auto-detects header rows, and skips empty sheets.
        """
        logger.info("excel_ingest_start", file=str(file_path))

        try:
            wb = load_workbook(str(file_path), data_only=True)
        except Exception as e:
            raise IngestionError(f"Failed to open Excel file: {e}") from e

        results: list[tuple[str, pa.Table]] = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]

            # Skip empty sheets
            if ws.max_row is None or ws.max_row < 2 or ws.max_column is None:
                logger.info("excel_skip_empty_sheet", sheet=sheet_name)
                continue

            try:
                # Un-merge cells first
                self._unmerge_cells(ws)

                # Detect header row
                header_row = self._detect_header_row(ws)

                # Convert to Arrow table
                table = self._sheet_to_arrow(ws, header_row)
                if table.num_rows > 0:
                    results.append((sheet_name, table))
                    logger.info(
                        "excel_sheet_ingested",
                        sheet=sheet_name,
                        rows=table.num_rows,
                        cols=table.num_columns,
                    )
            except Exception as e:
                logger.warning("excel_sheet_failed", sheet=sheet_name, error=str(e))
                continue

        if not results:
            raise IngestionError("No valid data found in any sheet")

        logger.info("excel_ingest_complete", sheets=len(results))
        return results

    def _detect_header_row(self, ws) -> int:
        """Detect the header row index (0-based).

        Heuristics:
        - The header row is the first row where all cells are strings
        - Or the first row with mostly non-empty cells
        """
        for row_idx in range(1, min(ws.max_row + 1, 11)):  # Check first 10 rows
            row = [ws.cell(row=row_idx, column=col).value for col in range(1, ws.max_column + 1)]

            non_empty = [v for v in row if v is not None]
            if not non_empty:
                continue

            # Check if most cells are strings (header indicator)
            string_count = sum(1 for v in non_empty if isinstance(v, str))
            if string_count >= len(non_empty) * 0.7 and len(non_empty) >= ws.max_column * 0.5:
                return row_idx - 1  # 0-based

        return 0  # Default to first row

    def _unmerge_cells(self, ws) -> None:
        """Un-merge all merged cells by propagating values."""
        merged_ranges = list(ws.merged_cells.ranges)
        for merged_range in merged_ranges:
            # Get the value from the top-left cell
            min_row, min_col = merged_range.min_row, merged_range.min_col
            value = ws.cell(row=min_row, column=min_col).value

            # Unmerge
            ws.unmerge_cells(str(merged_range))

            # Propagate value to all cells in the range
            for row in range(merged_range.min_row, merged_range.max_row + 1):
                for col in range(merged_range.min_col, merged_range.max_col + 1):
                    ws.cell(row=row, column=col).value = value

    def _sheet_to_arrow(self, ws, skip_rows: int) -> pa.Table:
        """Convert a worksheet to an Arrow table."""
        rows = list(ws.iter_rows(min_row=skip_rows + 1, values_only=True))

        if not rows:
            return pa.table({})

        # First row is headers
        raw_headers = rows[0]
        data_rows = rows[1:]

        if not data_rows:
            return pa.table({})

        # Clean headers
        headers = []
        seen: dict[str, int] = {}
        for i, h in enumerate(raw_headers):
            name = str(h).strip() if h is not None else f"column_{i}"
            name = name.replace(" ", "_").replace(".", "_").lower()
            if not name or name == "none":
                name = f"column_{i}"

            # Deduplicate
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 0

            headers.append(name)

        # Build column arrays
        n_cols = len(headers)
        columns: dict[str, list] = {h: [] for h in headers}

        for row in data_rows:
            for i, header in enumerate(headers):
                val = row[i] if i < len(row) else None
                # Convert MergedCell placeholders
                if isinstance(val, MergedCell):
                    val = None
                columns[header].append(val)

        # Convert to Arrow arrays with type inference
        arrow_arrays = {}
        for header, values in columns.items():
            arrow_arrays[header] = self._infer_arrow_array(values)

        return pa.table(arrow_arrays)

    def _infer_arrow_array(self, values: list) -> pa.Array:
        """Convert a list of mixed Python values to an Arrow array with type inference."""
        # Check predominant type
        non_null = [v for v in values if v is not None]
        if not non_null:
            return pa.array(values, type=pa.string())

        type_counts: dict[str, int] = {}
        for v in non_null:
            t = type(v).__name__
            type_counts[t] = type_counts.get(t, 0) + 1

        dominant_type = max(type_counts, key=type_counts.get)

        try:
            if dominant_type in ("int", "float"):
                return pa.array([float(v) if v is not None else None for v in values], type=pa.float64())
            elif dominant_type == "datetime":
                return pa.array(values, type=pa.timestamp("us"))
            elif dominant_type == "date":
                from datetime import datetime
                return pa.array(
                    [datetime.combine(v, datetime.min.time()) if v is not None else None for v in values],
                    type=pa.timestamp("us"),
                )
            elif dominant_type == "bool":
                return pa.array(values, type=pa.bool_())
            else:
                return pa.array([str(v) if v is not None else None for v in values], type=pa.string())
        except (TypeError, ValueError):
            return pa.array([str(v) if v is not None else None for v in values], type=pa.string())


excel_ingester = ExcelIngester()
