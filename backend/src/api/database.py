"""Database connectivity API — connect, introspect, and import from external databases."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from uuid_extensions import uuid7str

from src.core.exceptions import DatabaseConnectionError
from src.ingestion.database_ingester import database_ingester
from src.models.schemas import DatabaseConnectionRequest, DatabaseImportRequest
from src.storage.metadata_db import get_db

router = APIRouter()


@router.post("/connect")
async def connect_database(request: DatabaseConnectionRequest) -> dict:
    """Test connection and introspect database schema."""
    # Test connection
    success, message = database_ingester.test_connection(request.connection_string)
    if not success:
        raise HTTPException(status_code=400, detail=f"Connection failed: {message}")

    # Introspect schema
    try:
        schema = database_ingester.introspect_schema(request.connection_string)
    except DatabaseConnectionError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Save connection
    conn_id = uuid7str()
    name = request.name or f"db_{conn_id[:8]}"

    with get_db() as db:
        db.execute(
            "INSERT INTO database_connections (id, name, db_type, connection_string, schema_info) "
            "VALUES (?, ?, ?, ?, ?)",
            (conn_id, name, request.db_type, request.connection_string,
             str(schema)),
        )

    return {
        "connection_id": conn_id,
        "name": name,
        "status": "connected",
        "schema": schema,
    }


@router.post("/import")
async def import_from_database(request: DatabaseImportRequest) -> dict:
    """Import tables from a connected database."""
    # Look up connection
    with get_db() as db:
        conn = db.execute(
            "SELECT * FROM database_connections WHERE id = ?",
            (request.connection_id,),
        ).fetchone()

    if not conn:
        raise HTTPException(status_code=404, detail="Connection not found")

    connection_string = conn["connection_string"]

    # Create dataset entry
    dataset_id = uuid7str()
    name = request.dataset_name or f"db_import_{dataset_id[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    with get_db() as db:
        db.execute(
            "INSERT INTO datasets (id, name, source_type, source_name, status, created_at) "
            "VALUES (?, ?, 'database', ?, 'processing', ?)",
            (dataset_id, name, conn["name"], now),
        )

    # Trigger async pipeline
    from src.tasks.pipeline import process_database_import

    tables = request.tables if request.tables else None
    query = request.query

    try:
        process_database_import.delay(dataset_id, connection_string, tables, query)
    except Exception:
        # If Celery is not running, execute synchronously
        try:
            process_database_import(dataset_id, connection_string, tables, query)
        except Exception as e:
            with get_db() as db:
                db.execute(
                    "UPDATE datasets SET status = 'error' WHERE id = ?",
                    (dataset_id,),
                )
            raise HTTPException(status_code=500, detail=f"Import failed: {e}")

    return {
        "dataset_id": dataset_id,
        "name": name,
        "status": "processing",
        "source": conn["name"],
    }


@router.get("/connections")
async def list_connections() -> list[dict]:
    """List all saved database connections."""
    with get_db() as db:
        rows = db.execute(
            "SELECT id, name, db_type, status, created_at FROM database_connections ORDER BY created_at DESC"
        ).fetchall()

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "db_type": row["db_type"],
            "status": row["status"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]


@router.delete("/connections/{connection_id}")
async def delete_connection(connection_id: str) -> dict:
    """Delete a saved database connection."""
    with get_db() as db:
        db.execute("DELETE FROM database_connections WHERE id = ?", (connection_id,))
    return {"status": "deleted"}
