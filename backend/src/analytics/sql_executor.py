"""SQL execution engine — runs generated SQL against DuckDB and returns structured results."""

import re

import pyarrow as pa
import structlog

from src.core.exceptions import SQLExecutionError
from src.storage.duckdb_manager import duckdb_manager

logger = structlog.get_logger()


class SQLExecutor:
    """Execute SQL queries against registered datasets and return structured results."""

    def execute(self, sql: str) -> dict:
        """Execute SQL and return results as dict with columns and rows.

        Returns:
            {
                "columns": ["col_a", "col_b"],
                "rows": [{"col_a": 1, "col_b": "x"}, ...],
                "row_count": 42,
                "column_count": 2,
            }
        """
        logger.info("sql_execute", sql=sql[:200])

        try:
            arrow_table = duckdb_manager.execute_query(sql)
        except SQLExecutionError:
            raise
        except Exception as e:
            raise SQLExecutionError(f"Query failed: {e}") from e

        rows = arrow_table.to_pylist()

        result = {
            "columns": arrow_table.column_names,
            "rows": rows,
            "row_count": len(rows),
            "column_count": arrow_table.num_columns,
        }

        logger.info(
            "sql_execute_complete",
            row_count=result["row_count"],
            column_count=result["column_count"],
        )
        return result

    def validate_sql(self, sql: str, view_name: str) -> tuple[bool, str]:
        """Validate SQL syntax and column references against actual schema.

        Returns (is_valid, error_message).
        """
        try:
            schema = duckdb_manager.get_table_schema(view_name)
            valid_columns = {col["name"].lower() for col in schema}
        except Exception as e:
            return False, f"Cannot read schema for {view_name}: {e}"

        # Basic checks — DuckDB will catch syntax errors at execution
        sql_lower = sql.lower()

        # Block dangerous statements
        dangerous = ["drop ", "delete ", "update ", "insert ", "alter ", "create ", "truncate "]
        for keyword in dangerous:
            if keyword in sql_lower and "create or replace" not in sql_lower:
                return False, f"Write operations not allowed: found '{keyword.strip()}'"

        # Validate column references against actual schema
        sql_keywords = {
            'select', 'from', 'where', 'group', 'order', 'by', 'and', 'or',
            'as', 'on', 'join', 'left', 'right', 'inner', 'outer', 'is',
            'not', 'null', 'count', 'sum', 'avg', 'min', 'max', 'distinct',
            'case', 'when', 'then', 'else', 'end', 'between', 'like', 'in',
            'having', 'limit', 'offset', 'asc', 'desc', 'true', 'false',
            'date_trunc', 'try_cast', 'cast', 'timestamp', 'date', 'int',
            'varchar', 'integer', 'float', 'double', 'boolean', 'bigint',
            'cross', 'full', 'natural', 'using', 'union', 'all', 'except',
            'intersect', 'exists', 'any', 'some', 'over', 'partition',
            'row_number', 'rank', 'dense_rank', 'coalesce', 'ifnull',
            'upper', 'lower', 'trim', 'length', 'substring', 'replace',
            'round', 'abs', 'ceil', 'floor', 'extract', 'epoch', 'interval',
            'with', 'recursive', 'values', 'row', 'rows', 'range',
            'preceding', 'following', 'unbounded', 'current', 'first',
            'last', 'nulls', 'filter', 'within', 'string_agg', 'list',
            'strftime', 'year', 'month', 'day', 'hour', 'minute', 'second',
        }
        # Find quoted identifiers and identifiers after SQL keywords
        tokens = re.findall(r'"(\w+)"|(?:SELECT|WHERE|AND|OR|BY|ON)\s+(\w+)', sql_lower)
        referenced = {t[0] or t[1] for t in tokens if t[0] or t[1]} - sql_keywords

        invalid = referenced - valid_columns
        if invalid:
            return False, (
                f"Column(s) not found in table: {', '.join(sorted(invalid))}. "
                f"Valid columns: {', '.join(sorted(valid_columns))}"
            )

        return True, ""

    def get_row_count(self, view_name: str) -> int:
        """Get the total row count for a view."""
        result = duckdb_manager.execute_query(f'SELECT COUNT(*) as cnt FROM "{view_name}"')
        return result.to_pylist()[0]["cnt"]


sql_executor = SQLExecutor()
