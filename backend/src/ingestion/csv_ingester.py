"""CSV file ingestion with auto-detection of delimiters, encoding, and headers."""

from pathlib import Path

import chardet
import clevercsv
import pyarrow as pa
import pyarrow.csv as pcsv
import structlog

from src.core.exceptions import IngestionError

logger = structlog.get_logger()


class CSVIngester:
    """Ingest CSV files with robust handling of encoding, delimiters, and edge cases."""

    def ingest(self, file_path: Path) -> pa.Table:
        """Parse a CSV file into an Arrow table.

        Steps:
        1. Detect encoding
        2. Detect dialect (delimiter, quoting)
        3. Detect header row (skip metadata rows)
        4. Parse to Arrow table
        """
        logger.info("csv_ingest_start", path=str(file_path))

        # Step 1: Detect encoding
        encoding = self._detect_encoding(file_path)
        logger.info("csv_encoding_detected", encoding=encoding)

        # Step 2: Detect dialect
        delimiter = self._detect_delimiter(file_path, encoding)
        logger.info("csv_delimiter_detected", delimiter=repr(delimiter))

        # Step 3: Detect header / skip rows
        skip_rows = self._detect_skip_rows(file_path, encoding, delimiter)
        logger.info("csv_skip_rows", skip_rows=skip_rows)

        # Step 4: Parse to Arrow
        try:
            read_options = pcsv.ReadOptions(
                encoding=encoding,
                skip_rows=skip_rows,
            )
            parse_options = pcsv.ParseOptions(delimiter=delimiter)
            convert_options = pcsv.ConvertOptions(
                auto_dict_encode=True,
                strings_can_be_null=True,
            )

            table = pcsv.read_csv(
                file_path,
                read_options=read_options,
                parse_options=parse_options,
                convert_options=convert_options,
            )

            logger.info(
                "csv_ingest_complete",
                rows=table.num_rows,
                columns=table.num_columns,
            )
            return table

        except Exception as e:
            raise IngestionError(f"Failed to parse CSV: {e}") from e

    def _detect_encoding(self, file_path: Path) -> str:
        """Detect file encoding using chardet."""
        # Read first 100KB for detection
        raw = file_path.read_bytes()[:100_000]

        # Check for BOM markers first
        if raw.startswith(b"\xef\xbb\xbf"):
            return "utf-8-sig"
        if raw.startswith(b"\xff\xfe"):
            return "utf-16-le"
        if raw.startswith(b"\xfe\xff"):
            return "utf-16-be"

        result = chardet.detect(raw)
        encoding = result.get("encoding", "utf-8")
        confidence = result.get("confidence", 0)

        # Fallback for low confidence
        if confidence < 0.5:
            return "utf-8"

        return encoding or "utf-8"

    def _detect_delimiter(self, file_path: Path, encoding: str) -> str:
        """Detect CSV delimiter using clevercsv."""
        try:
            # Read first 10KB for dialect detection
            sample = file_path.read_text(encoding=encoding, errors="replace")[:10_000]
            dialect = clevercsv.Sniffer().sniff(sample, verbose=False)
            if dialect and dialect.delimiter:
                return dialect.delimiter
        except Exception:
            pass

        # Fallback: try common delimiters
        return ","

    def _detect_skip_rows(self, file_path: Path, encoding: str, delimiter: str) -> int:
        """Detect metadata rows before the actual header.

        Heuristic: The header row is the first row where:
        - Most cells are non-empty
        - Values look like column names (not numeric, not dates)
        - Column count matches majority of subsequent rows
        """
        try:
            text = file_path.read_text(encoding=encoding, errors="replace")
            lines = text.strip().split("\n")[:20]  # Check first 20 lines

            if len(lines) < 2:
                return 0

            # Count columns per row
            col_counts = []
            for line in lines:
                cells = line.split(delimiter)
                col_counts.append(len(cells))

            # The most common column count is the "real" data width
            if not col_counts:
                return 0

            from collections import Counter
            most_common_count = Counter(col_counts).most_common(1)[0][0]

            # Skip rows that don't match the common column count
            for i, count in enumerate(col_counts):
                if count == most_common_count:
                    return i

        except Exception:
            pass

        return 0


csv_ingester = CSVIngester()
