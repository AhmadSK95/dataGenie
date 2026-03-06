"""Dataset management API routes."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from uuid_extensions import uuid7str
from typing import Optional

from src.core.config import settings
from src.models.schemas import (
    DatasetCreate,
    DatasetDetail,
    DatasetProfile,
    DatasetSummary,
    SemanticModel,
    Insight,
)
from src.storage.metadata_db import get_db

router = APIRouter()


@router.post("/upload", response_model=DatasetCreate)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetCreate:
    """Upload a file and start the processing pipeline."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    # Determine source type from extension
    suffix = Path(file.filename).suffix.lower()
    source_type_map = {".csv": "csv", ".xlsx": "excel", ".xls": "excel", ".pdf": "pdf"}
    source_type = source_type_map.get(suffix)
    if not source_type:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    # Check file size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f}MB). Max: {settings.max_upload_size_mb}MB",
        )

    # Create dataset record
    dataset_id = uuid7str()
    dataset_dir = settings.datasets_dir / dataset_id
    raw_dir = dataset_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Save raw file
    raw_path = raw_dir / file.filename
    raw_path.write_bytes(content)

    # Insert into database
    with get_db() as db:
        db.execute(
            "INSERT INTO datasets (id, name, source_type, source_name, size_bytes, status) "
            "VALUES (?, ?, ?, ?, ?, 'processing')",
            (dataset_id, file.filename, source_type, file.filename, len(content)),
        )

    # Trigger async processing pipeline
    from src.tasks.pipeline import process_dataset

    process_dataset.delay(dataset_id)

    return DatasetCreate(
        id=dataset_id,
        name=file.filename,
        source_type=source_type,
        status="processing",
    )


@router.post("/upload-batch", response_model=DatasetCreate)
async def upload_dataset_batch(
    files: list[UploadFile] = File(...),
    name: Optional[str] = Form(None),
) -> DatasetCreate:
    """Upload multiple files as a single dataset with multiple tables."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Validate all files first
    source_type_map = {".csv": "csv", ".xlsx": "excel", ".xls": "excel", ".pdf": "pdf"}
    total_size = 0

    for f in files:
        if not f.filename:
            raise HTTPException(status_code=400, detail="One or more files missing filename")
        suffix = Path(f.filename).suffix.lower()
        if suffix not in source_type_map:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    # Create single dataset
    dataset_id = uuid7str()
    dataset_dir = settings.datasets_dir / dataset_id
    raw_dir = dataset_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Save all files into the same raw directory
    file_names = []
    for f in files:
        content = await f.read()
        size_mb = len(content) / (1024 * 1024)
        if size_mb > settings.max_upload_size_mb:
            # Clean up on failure
            shutil.rmtree(dataset_dir, ignore_errors=True)
            raise HTTPException(
                status_code=413,
                detail=f"File {f.filename} too large ({size_mb:.1f}MB). Max: {settings.max_upload_size_mb}MB",
            )
        total_size += len(content)
        raw_path = raw_dir / f.filename
        raw_path.write_bytes(content)
        file_names.append(f.filename)

    # Determine a display name
    dataset_name = name or (
        files[0].filename if len(files) == 1 else f"{len(files)} files ({', '.join(file_names[:3])}{'...' if len(file_names) > 3 else ''})"
    )

    # Determine source type (use the first file's type, or 'mixed' if heterogeneous)
    suffixes = {Path(fn).suffix.lower() for fn in file_names}
    if len(suffixes) == 1:
        source_type = source_type_map[suffixes.pop()]
    else:
        source_type = "mixed"

    with get_db() as db:
        db.execute(
            "INSERT INTO datasets (id, name, source_type, source_name, size_bytes, status) "
            "VALUES (?, ?, ?, ?, ?, 'processing')",
            (dataset_id, dataset_name, source_type, dataset_name, total_size),
        )

    from src.tasks.pipeline import process_dataset
    process_dataset.delay(dataset_id)

    return DatasetCreate(
        id=dataset_id,
        name=dataset_name,
        source_type=source_type,
        status="processing",
    )


@router.get("/", response_model=list[DatasetSummary])
async def list_datasets() -> list[DatasetSummary]:
    """List all datasets."""
    with get_db() as db:
        rows = db.execute(
            "SELECT id, name, source_type, row_count, column_count, quality_score, "
            "status, created_at FROM datasets ORDER BY created_at DESC"
        ).fetchall()

    return [
        DatasetSummary(
            id=row["id"],
            name=row["name"],
            source_type=row["source_type"],
            row_count=row["row_count"],
            column_count=row["column_count"],
            quality_score=row["quality_score"],
            status=row["status"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


@router.get("/{dataset_id}", response_model=DatasetDetail)
async def get_dataset(dataset_id: str) -> DatasetDetail:
    """Get dataset details including profile, semantic model, and insights."""
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Dataset not found")

    dataset_dir = settings.datasets_dir / dataset_id

    # Load profile if available
    profile = None
    profile_path = dataset_dir / "profile.json"
    if profile_path.exists():
        profile = DatasetProfile(**json.loads(profile_path.read_text()))

    # Load semantic model if available
    semantic_model = None
    semantic_path = dataset_dir / "semantic_model.json"
    if semantic_path.exists():
        semantic_model = SemanticModel(**json.loads(semantic_path.read_text()))

    # Load insights if available
    insights = []
    insights_path = dataset_dir / "insights.json"
    if insights_path.exists():
        insights_data = json.loads(insights_path.read_text())
        insights = [Insight(**i) for i in insights_data]

    return DatasetDetail(
        id=row["id"],
        name=row["name"],
        source_type=row["source_type"],
        row_count=row["row_count"],
        column_count=row["column_count"],
        quality_score=row["quality_score"],
        status=row["status"],
        created_at=row["created_at"],
        profile=profile,
        semantic_model=semantic_model,
        insights=insights,
    )


@router.get("/{dataset_id}/preview")
async def preview_dataset(dataset_id: str, rows: int = 20) -> dict:
    """Get sample rows from the dataset."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, status FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if row["status"] == "processing":
        raise HTTPException(status_code=202, detail="Dataset still processing")

    # Read from Parquet via DuckDB
    from src.storage.duckdb_manager import duckdb_manager

    from src.storage.duckdb_manager import make_view_name

    # Prefer _main view, fall back to first available view
    view_name = make_view_name(dataset_id, "main")
    if not duckdb_manager.view_exists(view_name):
        views = duckdb_manager.list_views_for_dataset(dataset_id)
        if views:
            view_name = views[0]
    try:
        result = duckdb_manager.execute_query(f'SELECT * FROM "{view_name}" LIMIT {rows}')
        return {
            "columns": result.column_names,
            "rows": result.to_pylist(),
            "total_rows": rows,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/{dataset_id}/tables")
async def get_dataset_tables(dataset_id: str) -> list[dict]:
    """Get information about all tables (views) in a dataset."""
    with get_db() as db:
        row = db.execute(
            "SELECT id, status FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if row["status"] != "ready":
        raise HTTPException(status_code=202, detail="Dataset still processing")

    from src.storage.duckdb_manager import duckdb_manager, make_view_name

    views = duckdb_manager.list_views_for_dataset(dataset_id)
    if not views:
        return []

    safe_id = dataset_id.replace("-", "_")
    prefix = f"ds_{safe_id}_"

    tables = []
    for view_name in views:
        try:
            columns = duckdb_manager.get_table_schema(view_name)
            count_result = duckdb_manager.execute_query(
                f'SELECT COUNT(*) as cnt FROM "{view_name}"'
            )
            row_count = count_result.to_pylist()[0]["cnt"]

            # Parse display name from view name
            display_name = view_name
            if view_name.startswith(prefix):
                display_name = view_name[len(prefix):]

            tables.append({
                "view_name": view_name,
                "display_name": display_name,
                "columns": columns,
                "row_count": row_count,
            })
        except Exception:
            continue

    return tables


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str) -> dict:
    """Delete a dataset and all associated data."""
    with get_db() as db:
        row = db.execute(
            "SELECT id FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Dataset not found")

        # Delete from database (cascades to tables, columns, sessions, messages)
        db.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    # Delete files
    dataset_dir = settings.datasets_dir / dataset_id
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    # Drop DuckDB views
    from src.storage.duckdb_manager import duckdb_manager

    from src.storage.duckdb_manager import make_view_name

    # Drop all views for this dataset
    views = duckdb_manager.list_views_for_dataset(dataset_id)
    for view in views:
        duckdb_manager.drop_view(view)
    if not views:
        duckdb_manager.drop_view(make_view_name(dataset_id, "main"))

    return {"status": "deleted", "dataset_id": dataset_id}
