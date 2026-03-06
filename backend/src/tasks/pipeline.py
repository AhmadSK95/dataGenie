"""Celery task pipeline — orchestrates dataset processing from upload to insights."""

import asyncio
import json
from pathlib import Path

import pyarrow as pa
import structlog

from src.core.config import settings
from src.core.exceptions import UnsupportedFormatError
from src.ingestion.csv_ingester import csv_ingester
from src.ingestion.normalizer import normalizer
from src.profiling.profiler import profiler
from src.storage.duckdb_manager import duckdb_manager, make_view_name
from src.storage.metadata_db import get_db
from src.tasks.celery_app import celery_app

logger = structlog.get_logger()


def _run_async(coro):
    """Run an async function from sync Celery task context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


def _ingest_file(raw_file: Path) -> list[tuple[str, pa.Table]]:
    """Route file ingestion by format. Returns (table_name, arrow_table) pairs."""
    suffix = raw_file.suffix.lower()

    if suffix == ".csv":
        return [("main", csv_ingester.ingest(raw_file))]
    elif suffix in (".xlsx", ".xls"):
        from src.ingestion.excel_ingester import excel_ingester
        return excel_ingester.ingest(raw_file)
    elif suffix == ".pdf":
        from src.ingestion.pdf_ingester import pdf_ingester
        return pdf_ingester.ingest(raw_file)
    else:
        raise UnsupportedFormatError(f"Unsupported file format: {suffix}")


@celery_app.task(bind=True, max_retries=1, name="pipeline.process_dataset")
def process_dataset(self, dataset_id: str):
    """Full pipeline: parse → normalize → profile → understand → insights.

    This is the main entry point triggered after file upload.
    Supports CSV, Excel (.xlsx/.xls), and PDF files.
    Multi-sheet Excel and multi-table PDF files produce multiple DuckDB views.
    """
    logger.info("pipeline_start", dataset_id=dataset_id)

    try:
        # Step 1: Parse
        _update_status(dataset_id, "parsing")
        dataset_dir = settings.datasets_dir / dataset_id
        raw_dir = dataset_dir / "raw"
        raw_files = list(raw_dir.iterdir())

        if not raw_files:
            _update_status(dataset_id, "error")
            logger.error("pipeline_no_files", dataset_id=dataset_id)
            return

        # Process ALL raw files — multi-file uploads create one dataset with multiple tables
        is_multi_file = len(raw_files) > 1
        table_pairs: list[tuple[str, pa.Table]] = []

        for raw_file in sorted(raw_files, key=lambda p: p.name):
            try:
                file_tables = _ingest_file(raw_file)
            except UnsupportedFormatError as e:
                _update_status(dataset_id, "error")
                logger.error("pipeline_unsupported_format", error=str(e), file=raw_file.name)
                return

            if is_multi_file:
                # Prefix table names with the filename stem for multi-file datasets
                file_stem = raw_file.stem.lower().replace(" ", "_")
                prefixed = []
                for tname, table in file_tables:
                    # For single-table files (CSV → "main"), use the file stem as the table name
                    # For multi-table files (Excel sheets), use "filestem_sheetname"
                    if tname == "main":
                        prefixed.append((file_stem, table))
                    else:
                        prefixed.append((f"{file_stem}_{tname}", table))
                table_pairs.extend(prefixed)
            else:
                table_pairs.extend(file_tables)

        # Step 2: Normalize and register each table
        _update_status(dataset_id, "normalizing")
        all_parquet_paths: list[Path] = []
        total_rows = 0
        total_cols = 0

        for table_name, arrow_table in table_pairs:
            normalized_table, parquet_path = normalizer.normalize_and_persist(
                arrow_table, dataset_id, table_name, dataset_dir
            )
            all_parquet_paths.append(parquet_path)

            # Register in DuckDB
            view_name = make_view_name(dataset_id, table_name)
            duckdb_manager.register_parquet(view_name, parquet_path)

            total_rows += normalized_table.num_rows
            total_cols = max(total_cols, normalized_table.num_columns)

            logger.info(
                "pipeline_table_registered",
                dataset_id=dataset_id,
                table=table_name,
                rows=normalized_table.num_rows,
                cols=normalized_table.num_columns,
            )

        # Update metadata
        with get_db() as db:
            db.execute(
                "UPDATE datasets SET row_count = ?, column_count = ?, status = 'profiling' "
                "WHERE id = ?",
                (total_rows, total_cols, dataset_id),
            )

        # Step 3: Profile
        _update_status(dataset_id, "profiling")
        profile = profiler.profile_dataset(dataset_id, all_parquet_paths)

        # Save profile
        profile_path = dataset_dir / "profile.json"
        profile_path.write_text(profile.model_dump_json(indent=2))

        with get_db() as db:
            db.execute(
                "UPDATE datasets SET quality_score = ?, status = 'understanding' WHERE id = ?",
                (profile.quality_score, dataset_id),
            )

        # Step 4: Semantic understanding (LLM)
        _update_status(dataset_id, "understanding")
        try:
            from src.understanding.semantic_engine import semantic_engine

            # Sample from ALL tables so LLM sees cross-table context
            sample_rows = []
            for tname, _ in table_pairs:
                view = make_view_name(dataset_id, tname)
                try:
                    result = duckdb_manager.execute_query(f'SELECT * FROM "{view}" LIMIT 5')
                    rows = result.to_pylist()
                    # Tag rows with source table for multi-table datasets
                    if len(table_pairs) > 1:
                        for row in rows:
                            row["__source_table__"] = tname
                    sample_rows.extend(rows)
                except Exception:
                    pass  # Skip tables that fail to sample

            semantic_model = _run_async(
                semantic_engine.understand_columns(dataset_id, profile.columns, sample_rows)
            )
            semantic_engine.save(semantic_model, dataset_dir)
        except Exception as e:
            logger.warning("semantic_understanding_skipped", error=str(e))

        # Step 5: Insight generation (LLM)
        _update_status(dataset_id, "generating_insights")
        try:
            from src.understanding.insight_generator import insight_generator

            semantic_path = dataset_dir / "semantic_model.json"
            semantic_model_loaded = None
            if semantic_path.exists():
                from src.models.schemas import SemanticModel
                semantic_model_loaded = SemanticModel(**json.loads(semantic_path.read_text()))

            insights = _run_async(
                insight_generator.generate(dataset_id, profile, semantic_model_loaded)
            )
            insight_generator.save(insights, dataset_dir)
        except Exception as e:
            logger.warning("insight_generation_skipped", error=str(e))

        # Step 6: Mark ready
        _update_status(dataset_id, "ready")
        logger.info("pipeline_complete", dataset_id=dataset_id, tables=len(table_pairs))

    except Exception as e:
        logger.error("pipeline_failed", dataset_id=dataset_id, error=str(e))
        _update_status(dataset_id, "error")
        raise


@celery_app.task(name="pipeline.process_database_import")
def process_database_import(dataset_id: str, connection_string: str, tables: list[str] | None = None, query: str | None = None):
    """Pipeline for database imports."""
    logger.info("pipeline_db_import_start", dataset_id=dataset_id)

    try:
        _update_status(dataset_id, "importing")
        dataset_dir = settings.datasets_dir / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)

        from src.ingestion.database_ingester import database_ingester
        table_pairs = database_ingester.ingest(connection_string, tables, query)

        # Normalize and register each table
        _update_status(dataset_id, "normalizing")
        all_parquet_paths: list[Path] = []
        total_rows = 0
        total_cols = 0

        for table_name, arrow_table in table_pairs:
            normalized_table, parquet_path = normalizer.normalize_and_persist(
                arrow_table, dataset_id, table_name, dataset_dir
            )
            all_parquet_paths.append(parquet_path)

            view_name = make_view_name(dataset_id, table_name)
            duckdb_manager.register_parquet(view_name, parquet_path)

            total_rows += normalized_table.num_rows
            total_cols = max(total_cols, normalized_table.num_columns)

        with get_db() as db:
            db.execute(
                "UPDATE datasets SET row_count = ?, column_count = ?, status = 'profiling' WHERE id = ?",
                (total_rows, total_cols, dataset_id),
            )

        # Profile
        _update_status(dataset_id, "profiling")
        profile = profiler.profile_dataset(dataset_id, all_parquet_paths)
        profile_path = dataset_dir / "profile.json"
        profile_path.write_text(profile.model_dump_json(indent=2))

        with get_db() as db:
            db.execute(
                "UPDATE datasets SET quality_score = ? WHERE id = ?",
                (profile.quality_score, dataset_id),
            )

        _update_status(dataset_id, "ready")
        logger.info("pipeline_db_import_complete", dataset_id=dataset_id, tables=len(table_pairs))

    except Exception as e:
        logger.error("pipeline_db_import_failed", dataset_id=dataset_id, error=str(e))
        _update_status(dataset_id, "error")
        raise


@celery_app.task(name="pipeline.profile_only")
def profile_only(dataset_id: str):
    """Run profiling only (useful for re-profiling after corrections)."""
    dataset_dir = settings.datasets_dir / dataset_id
    tables_dir = dataset_dir / "tables"
    parquet_files = list(tables_dir.glob("*.parquet"))

    if not parquet_files:
        logger.error("profile_no_parquet", dataset_id=dataset_id)
        return

    profile = profiler.profile_dataset(dataset_id, parquet_files)
    profile_path = dataset_dir / "profile.json"
    profile_path.write_text(profile.model_dump_json(indent=2))

    with get_db() as db:
        db.execute(
            "UPDATE datasets SET quality_score = ? WHERE id = ?",
            (profile.quality_score, dataset_id),
        )


def _update_status(dataset_id: str, status: str):
    """Update dataset processing status in the database."""
    with get_db() as db:
        db.execute(
            "UPDATE datasets SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, dataset_id),
        )
    logger.info("pipeline_status", dataset_id=dataset_id, status=status)
