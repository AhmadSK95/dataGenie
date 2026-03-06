"""Database ingester — imports tables from external databases."""

from typing import Any

import pyarrow as pa
import structlog

from src.core.exceptions import DatabaseConnectionError

logger = structlog.get_logger()


class DatabaseIngester:
    """Ingest data from external databases into Arrow tables."""

    def ingest(
        self,
        connection_string: str,
        tables: list[str] | None = None,
        query: str | None = None,
    ) -> list[tuple[str, pa.Table]]:
        """Import tables from an external database.

        Args:
            connection_string: Database connection string
            tables: List of table names to import. If None, imports all tables.
            query: Custom SQL query to execute instead of importing tables.

        Returns:
            List of (table_name, arrow_table) pairs.
        """
        logger.info("database_ingest_start", tables=tables)

        if query:
            return self._execute_query(connection_string, query)

        if not tables:
            tables = self._list_tables(connection_string)

        if not tables:
            raise DatabaseConnectionError("No tables found in database")

        results: list[tuple[str, pa.Table]] = []
        for table_name in tables:
            try:
                arrow_table = self._import_table(connection_string, table_name)
                if arrow_table.num_rows > 0:
                    results.append((table_name, arrow_table))
                    logger.info(
                        "database_table_imported",
                        table=table_name,
                        rows=arrow_table.num_rows,
                    )
            except Exception as e:
                logger.warning("database_table_failed", table=table_name, error=str(e))
                continue

        if not results:
            raise DatabaseConnectionError("No data imported from database")

        logger.info("database_ingest_complete", tables_imported=len(results))
        return results

    def _import_table(self, connection_string: str, table_name: str) -> pa.Table:
        """Import a single table using connectorx."""
        try:
            import connectorx as cx

            return cx.read_sql(
                connection_string,
                f"SELECT * FROM {table_name}",
                return_type="arrow",
            )
        except ImportError:
            # Fallback to SQLAlchemy + manual Arrow conversion
            return self._import_table_sqlalchemy(connection_string, table_name)

    def _import_table_sqlalchemy(self, connection_string: str, table_name: str) -> pa.Table:
        """Fallback import using SQLAlchemy."""
        from sqlalchemy import create_engine, text

        engine = create_engine(connection_string)
        try:
            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT * FROM {table_name}"))
                columns = list(result.keys())
                rows = result.fetchall()

                if not rows:
                    return pa.table({col: pa.array([], type=pa.string()) for col in columns})

                data = {col: [row[i] for row in rows] for i, col in enumerate(columns)}
                return pa.table(data)
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to import table '{table_name}': {e}") from e
        finally:
            engine.dispose()

    def _execute_query(
        self, connection_string: str, query: str
    ) -> list[tuple[str, pa.Table]]:
        """Execute a custom query and return results."""
        try:
            import connectorx as cx

            table = cx.read_sql(connection_string, query, return_type="arrow")
            return [("query_result", table)]
        except ImportError:
            from sqlalchemy import create_engine, text

            engine = create_engine(connection_string)
            try:
                with engine.connect() as conn:
                    result = conn.execute(text(query))
                    columns = list(result.keys())
                    rows = result.fetchall()

                    if not rows:
                        return [("query_result", pa.table({col: pa.array([], type=pa.string()) for col in columns}))]

                    data = {col: [row[i] for row in rows] for i, col in enumerate(columns)}
                    return [("query_result", pa.table(data))]
            except Exception as e:
                raise DatabaseConnectionError(f"Query execution failed: {e}") from e
            finally:
                engine.dispose()

    def introspect_schema(self, connection_string: str) -> dict[str, Any]:
        """Introspect database schema — list tables and their columns."""
        from sqlalchemy import create_engine, inspect

        engine = create_engine(connection_string)
        try:
            inspector = inspect(engine)
            schema: dict[str, Any] = {"tables": {}}

            for table_name in inspector.get_table_names():
                columns = []
                for col in inspector.get_columns(table_name):
                    columns.append({
                        "name": col["name"],
                        "type": str(col["type"]),
                        "nullable": col.get("nullable", True),
                    })
                schema["tables"][table_name] = {
                    "columns": columns,
                    "column_count": len(columns),
                }

            return schema
        except Exception as e:
            raise DatabaseConnectionError(f"Schema introspection failed: {e}") from e
        finally:
            engine.dispose()

    def _list_tables(self, connection_string: str) -> list[str]:
        """List all tables in the database."""
        schema = self.introspect_schema(connection_string)
        return list(schema.get("tables", {}).keys())

    def test_connection(self, connection_string: str) -> tuple[bool, str]:
        """Test database connectivity."""
        from sqlalchemy import create_engine, text

        engine = create_engine(connection_string)
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, "Connection successful"
        except Exception as e:
            return False, str(e)
        finally:
            engine.dispose()


database_ingester = DatabaseIngester()
