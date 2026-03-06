"""PDF ingester — extracts tables and text from PDF documents."""

from pathlib import Path

import pyarrow as pa
import structlog

from src.core.exceptions import IngestionError

logger = structlog.get_logger()


class PDFIngester:
    """Ingest PDF files, extracting tables as Arrow tables and text as metadata."""

    def ingest(self, file_path: Path) -> list[tuple[str, pa.Table]]:
        """Extract tables from PDF and return as (table_name, arrow_table) pairs.

        Uses unstructured library with hi_res strategy for table extraction.
        Falls back to text extraction for PDFs without structured tables.
        """
        logger.info("pdf_ingest_start", file=str(file_path))

        try:
            tables = self._extract_tables(file_path)
        except Exception as e:
            logger.warning("pdf_table_extraction_failed", error=str(e))
            tables = []

        if not tables:
            # Fall back to text extraction — store as single-column table
            text = self._extract_text(file_path)
            if text.strip():
                lines = [line.strip() for line in text.split("\n") if line.strip()]
                table = pa.table({"text_content": pa.array(lines, type=pa.string())})
                tables = [("text", table)]
            else:
                raise IngestionError("No tables or text content found in PDF")

        logger.info("pdf_ingest_complete", tables=len(tables))
        return tables

    def _extract_tables(self, file_path: Path) -> list[tuple[str, pa.Table]]:
        """Extract structured tables from PDF using unstructured."""
        try:
            from unstructured.partition.pdf import partition_pdf
        except ImportError:
            logger.warning("unstructured_not_available")
            return self._extract_tables_fallback(file_path)

        try:
            elements = partition_pdf(
                str(file_path),
                strategy="hi_res",
                infer_table_structure=True,
            )
        except Exception:
            # Try fast strategy as fallback
            try:
                elements = partition_pdf(str(file_path), strategy="fast")
            except Exception as e:
                logger.warning("pdf_partition_failed", error=str(e))
                return self._extract_tables_fallback(file_path)

        results: list[tuple[str, pa.Table]] = []
        table_idx = 0

        for element in elements:
            if hasattr(element, "metadata") and hasattr(element.metadata, "text_as_html"):
                html = element.metadata.text_as_html
                if html and "<table" in html.lower():
                    try:
                        table = self._html_table_to_arrow(html)
                        if table.num_rows > 0:
                            table_idx += 1
                            results.append((f"table_{table_idx}", table))
                    except Exception as e:
                        logger.warning("pdf_table_parse_failed", error=str(e))
                        continue

        return results

    def _extract_tables_fallback(self, file_path: Path) -> list[tuple[str, pa.Table]]:
        """Fallback table extraction using basic text parsing."""
        text = self._extract_text(file_path)
        if not text:
            return []

        # Try to detect CSV-like structures in the text
        lines = text.strip().split("\n")
        if len(lines) < 2:
            return []

        # Detect delimiter (tab, comma, pipe)
        delimiters = ["\t", ",", "|"]
        best_delim = None
        best_consistency = 0

        for delim in delimiters:
            counts = [line.count(delim) for line in lines[:10] if line.strip()]
            if counts and min(counts) > 0 and max(counts) - min(counts) <= 1:
                consistency = min(counts)
                if consistency > best_consistency:
                    best_consistency = consistency
                    best_delim = delim

        if not best_delim:
            return []

        # Parse as delimited data
        headers_raw = lines[0].split(best_delim)
        headers = [h.strip().replace(" ", "_").lower() or f"col_{i}" for i, h in enumerate(headers_raw)]

        columns: dict[str, list[str]] = {h: [] for h in headers}
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split(best_delim)
            for i, header in enumerate(headers):
                val = parts[i].strip() if i < len(parts) else ""
                columns[header].append(val)

        if not any(columns.values()):
            return []

        arrow_cols = {k: pa.array(v, type=pa.string()) for k, v in columns.items()}
        return [("table_1", pa.table(arrow_cols))]

    def _extract_text(self, file_path: Path) -> str:
        """Extract all text content from PDF."""
        try:
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(str(file_path), strategy="fast")
            return "\n".join(str(el) for el in elements)
        except ImportError:
            pass

        # Fallback to PyPDF2 or pdfplumber if available
        try:
            import pdfplumber

            text_parts = []
            with pdfplumber.open(str(file_path)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            return "\n".join(text_parts)
        except ImportError:
            pass

        raise IngestionError("No PDF parsing library available. Install 'unstructured[pdf]' or 'pdfplumber'.")

    def _html_table_to_arrow(self, html: str) -> pa.Table:
        """Convert an HTML table string to an Arrow table."""
        import re

        # Extract rows
        rows_match = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        if not rows_match:
            return pa.table({})

        parsed_rows: list[list[str]] = []
        for row_html in rows_match:
            cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row_html, re.DOTALL | re.IGNORECASE)
            # Strip HTML tags from cell content
            cleaned = [re.sub(r"<[^>]+>", "", cell).strip() for cell in cells]
            parsed_rows.append(cleaned)

        if len(parsed_rows) < 2:
            return pa.table({})

        # First row as headers
        headers = [h.replace(" ", "_").lower() or f"col_{i}" for i, h in enumerate(parsed_rows[0])]
        data_rows = parsed_rows[1:]

        columns: dict[str, list[str]] = {h: [] for h in headers}
        for row in data_rows:
            for i, header in enumerate(headers):
                val = row[i] if i < len(row) else ""
                columns[header].append(val)

        arrow_cols = {k: pa.array(v, type=pa.string()) for k, v in columns.items()}
        return pa.table(arrow_cols)


pdf_ingester = PDFIngester()
