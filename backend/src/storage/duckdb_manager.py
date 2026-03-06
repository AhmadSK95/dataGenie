"""DuckDB manager for analytical queries against Parquet files."""

from pathlib import Path

import duckdb
import pyarrow as pa

from src.core.config import settings
from src.core.exceptions import SQLExecutionError


def make_view_name(dataset_id: str, table_name: str) -> str:
    """Create a DuckDB-safe view name (no hyphens)."""
    safe_id = dataset_id.replace("-", "_")
    return f"ds_{safe_id}_{table_name}"


class DuckDBManager:
    """Manages DuckDB connections and query execution."""

    def __init__(self) -> None:
        self._db_path = str(settings.duckdb_path)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(self._db_path)

    def register_parquet(self, view_name: str, parquet_path: Path) -> None:
        """Register a Parquet file as a DuckDB view for querying."""
        con = self._connect()
        try:
            con.execute(
                f'CREATE OR REPLACE VIEW "{view_name}" AS '
                f"SELECT * FROM read_parquet('{parquet_path}')"
            )
        finally:
            con.close()

    def execute_query(self, sql: str) -> pa.Table:
        """Execute a SQL query and return results as Arrow table."""
        con = self._connect()
        try:
            result = con.execute(sql)
            return result.fetch_arrow_table()
        except duckdb.Error as e:
            raise SQLExecutionError(f"SQL execution failed: {e}") from e
        finally:
            con.close()

    def execute_query_to_dicts(self, sql: str) -> list[dict]:
        """Execute a SQL query and return results as list of dicts."""
        table = self.execute_query(sql)
        return table.to_pylist()

    def get_table_schema(self, view_name: str) -> list[dict]:
        """Get column names and types for a registered view."""
        con = self._connect()
        try:
            result = con.execute(f'DESCRIBE "{view_name}"')
            rows = result.fetchall()
            return [
                {"name": row[0], "type": row[1], "nullable": row[2] == "YES"}
                for row in rows
            ]
        finally:
            con.close()

    def view_exists(self, view_name: str) -> bool:
        """Check if a view is registered."""
        con = self._connect()
        try:
            result = con.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
                [view_name],
            )
            return result.fetchone()[0] > 0
        finally:
            con.close()

    def drop_view(self, view_name: str) -> None:
        """Remove a registered view."""
        con = self._connect()
        try:
            con.execute(f'DROP VIEW IF EXISTS "{view_name}"')
        finally:
            con.close()

    def list_views_for_dataset(self, dataset_id: str) -> list[str]:
        """List all registered views for a dataset."""
        safe_id = dataset_id.replace("-", "_")
        prefix = f"ds_{safe_id}_"
        con = self._connect()
        try:
            result = con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_type = 'VIEW' AND table_name LIKE ?",
                [f"{prefix}%"],
            )
            return [row[0] for row in result.fetchall()]
        finally:
            con.close()


duckdb_manager = DuckDBManager()
