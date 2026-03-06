"""Data normalization — convert raw Arrow tables to clean, typed, consistent tables."""

import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import structlog

logger = structlog.get_logger()


class Normalizer:
    """Clean, type-coerce, and persist Arrow tables as Parquet."""

    def normalize_and_persist(
        self,
        table: pa.Table,
        dataset_id: str,
        table_name: str,
        output_dir: Path,
    ) -> tuple[pa.Table, Path]:
        """Normalize an Arrow table and save as Parquet.

        Returns the normalized table and the Parquet file path.
        """
        # Step 1: Clean column names
        table = self._clean_column_names(table)

        # Step 2: Coerce types (strings that look like numbers/dates → proper types)
        table = self._coerce_types(table)

        # Step 3: Save as Parquet
        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = tables_dir / f"{table_name}.parquet"
        pq.write_table(table, parquet_path, compression="snappy")

        logger.info(
            "normalize_complete",
            dataset_id=dataset_id,
            table_name=table_name,
            rows=table.num_rows,
            columns=table.num_columns,
            parquet_path=str(parquet_path),
        )

        return table, parquet_path

    def _clean_column_names(self, table: pa.Table) -> pa.Table:
        """Clean column names: lowercase, replace special chars, deduplicate."""
        seen: dict[str, int] = {}
        new_names: list[str] = []

        for name in table.column_names:
            # Strip whitespace, lowercase
            clean = name.strip().lower()
            # Replace spaces and special chars with underscore
            clean = re.sub(r"[^a-z0-9_]", "_", clean)
            # Remove consecutive underscores
            clean = re.sub(r"_+", "_", clean)
            # Remove leading/trailing underscores
            clean = clean.strip("_")
            # Prefix with col_ if starts with number
            if clean and clean[0].isdigit():
                clean = f"col_{clean}"
            # Empty name fallback
            if not clean:
                clean = "column"

            # Deduplicate
            if clean in seen:
                seen[clean] += 1
                clean = f"{clean}_{seen[clean]}"
            else:
                seen[clean] = 0

            new_names.append(clean)

        return table.rename_columns(new_names)

    def _coerce_types(self, table: pa.Table) -> pa.Table:
        """Attempt to coerce string columns to more specific types."""
        for i, field in enumerate(table.schema):
            if not pa.types.is_string(field.type) and not pa.types.is_large_string(field.type):
                continue

            column = table.column(i)

            # Try integer
            try:
                casted = pa.compute.cast(column, pa.int64(), safe=False)
                null_increase = casted.null_count - column.null_count
                if null_increase <= len(column) * 0.05:  # Allow 5% parse failures
                    table = table.set_column(i, field.name, casted)
                    continue
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                pass

            # Try float
            try:
                casted = pa.compute.cast(column, pa.float64(), safe=False)
                null_increase = casted.null_count - column.null_count
                if null_increase <= len(column) * 0.05:
                    table = table.set_column(i, field.name, casted)
                    continue
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                pass

            # Keep as string — date parsing is complex and handled separately

        return table


normalizer = Normalizer()
