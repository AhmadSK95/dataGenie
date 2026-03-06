"""Tests for DatabaseIngester — covers SQLite connectivity, schema introspection,
table import, custom queries, error handling, and type preservation.

Uses SQLite databases created in tmp_path via SQLAlchemy."""

from pathlib import Path

import pyarrow as pa
import pytest
from sqlalchemy import Column, Float, Integer, MetaData, String, Table, create_engine, text

from src.core.exceptions import DatabaseConnectionError
from src.ingestion.database_ingester import DatabaseIngester


@pytest.fixture
def ingester() -> DatabaseIngester:
    return DatabaseIngester()


def _sqlite_url(tmp_path: Path, name: str = "test.db") -> str:
    return f"sqlite:///{tmp_path / name}"


def _create_test_db(tmp_path: Path, name: str = "test.db") -> str:
    """Create a SQLite database with two tables: orders and customers."""
    url = _sqlite_url(tmp_path, name)
    engine = create_engine(url)
    metadata = MetaData()

    Table(
        "orders", metadata,
        Column("id", Integer, primary_key=True),
        Column("product", String(100)),
        Column("amount", Float),
    )

    Table(
        "customers", metadata,
        Column("id", Integer, primary_key=True),
        Column("name", String(100)),
        Column("city", String(100)),
    )

    metadata.create_all(engine)

    with engine.connect() as conn:
        conn.execute(text(
            "INSERT INTO orders (id, product, amount) VALUES "
            "(1, 'Widget', 99.5), (2, 'Gadget', 150.0), (3, 'Widget', 200.0)"
        ))
        conn.execute(text(
            "INSERT INTO customers (id, name, city) VALUES "
            "(1, 'Alice', 'NYC'), (2, 'Bob', 'LA')"
        ))
        conn.commit()

    engine.dispose()
    return url


# ---------------------------------------------------------------------------
# 1. SQLite connection and import
# ---------------------------------------------------------------------------

def test_sqlite_connection_and_import(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(url)

    assert len(results) >= 1
    names = [r[0] for r in results]
    assert "orders" in names or "customers" in names


# ---------------------------------------------------------------------------
# 2. introspect_schema returns tables and columns
# ---------------------------------------------------------------------------

def test_introspect_schema(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    schema = ingester.introspect_schema(url)

    assert "tables" in schema
    assert "orders" in schema["tables"]
    assert "customers" in schema["tables"]

    orders_info = schema["tables"]["orders"]
    col_names = [c["name"] for c in orders_info["columns"]]
    assert "id" in col_names
    assert "product" in col_names
    assert "amount" in col_names
    assert orders_info["column_count"] == 3


# ---------------------------------------------------------------------------
# 3. Import specific tables
# ---------------------------------------------------------------------------

def test_import_specific_tables(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(url, tables=["orders"])

    assert len(results) == 1
    name, table = results[0]
    assert name == "orders"
    assert table.num_rows == 3


# ---------------------------------------------------------------------------
# 4. Import all tables
# ---------------------------------------------------------------------------

def test_import_all_tables(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(url)

    names = [r[0] for r in results]
    assert "orders" in names
    assert "customers" in names
    assert len(results) == 2


# ---------------------------------------------------------------------------
# 5. Custom query execution
# ---------------------------------------------------------------------------

def test_custom_query_execution(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(
        url, query="SELECT product, SUM(amount) as total FROM orders GROUP BY product"
    )

    assert len(results) == 1
    name, table = results[0]
    assert name == "query_result"
    assert table.num_rows == 2  # Widget and Gadget


# ---------------------------------------------------------------------------
# 6. Empty database returns error
# ---------------------------------------------------------------------------

def test_empty_database_returns_error(tmp_path: Path, ingester: DatabaseIngester):
    url = _sqlite_url(tmp_path, "empty.db")
    engine = create_engine(url)
    # Create the file but no tables
    with engine.connect():
        pass
    engine.dispose()

    with pytest.raises(DatabaseConnectionError, match="No tables found"):
        ingester.ingest(url)


# ---------------------------------------------------------------------------
# 7. Invalid connection string
# ---------------------------------------------------------------------------

def test_invalid_connection_string(ingester: DatabaseIngester):
    with pytest.raises(Exception):
        ingester.ingest("not_a_valid_connection_string_at_all://xyz")


# ---------------------------------------------------------------------------
# 8. test_connection success
# ---------------------------------------------------------------------------

def test_test_connection_success(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    success, message = ingester.test_connection(url)

    assert success is True
    assert "successful" in message.lower()


# ---------------------------------------------------------------------------
# 9. test_connection failure
# ---------------------------------------------------------------------------

def test_test_connection_failure(ingester: DatabaseIngester):
    # Use a SQLite path whose parent directory does not exist
    success, message = ingester.test_connection("sqlite:////nonexistent_dir_12345/path/no.db")
    assert success is False
    assert len(message) > 0


# ---------------------------------------------------------------------------
# 10. _list_tables
# ---------------------------------------------------------------------------

def test_list_tables(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    tables = ingester._list_tables(url)

    assert isinstance(tables, list)
    assert "orders" in tables
    assert "customers" in tables


# ---------------------------------------------------------------------------
# 11. Multi-table import preserves row counts
# ---------------------------------------------------------------------------

def test_multi_table_import_row_counts(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(url)

    result_map = {name: table for name, table in results}
    assert result_map["orders"].num_rows == 3
    assert result_map["customers"].num_rows == 2


# ---------------------------------------------------------------------------
# 12. Column types preserved
# ---------------------------------------------------------------------------

def test_column_types_preserved(tmp_path: Path, ingester: DatabaseIngester):
    url = _create_test_db(tmp_path)
    results = ingester.ingest(url, tables=["orders"])

    table = results[0][1]
    # The table should have recognisable column names
    assert "id" in table.column_names
    assert "product" in table.column_names
    assert "amount" in table.column_names

    # Verify that numeric data came through as numeric types (int or float)
    id_type = table.schema.field("id").type
    amount_type = table.schema.field("amount").type
    assert pa.types.is_integer(id_type) or pa.types.is_floating(id_type)
    assert pa.types.is_floating(amount_type) or pa.types.is_integer(amount_type)
