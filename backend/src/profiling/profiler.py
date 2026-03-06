"""Data profiling — statistical fingerprinting of datasets."""

import json
from collections import Counter
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import structlog

from src.models.schemas import ColumnProfile, DatasetProfile, QualityIssue

logger = structlog.get_logger()


class Profiler:
    """Generate comprehensive statistical profiles for datasets."""

    def profile_dataset(self, dataset_id: str, parquet_paths: list[Path]) -> DatasetProfile:
        """Profile all tables in a dataset."""
        all_columns: list[ColumnProfile] = []
        total_rows = 0
        total_cols = 0

        for parquet_path in parquet_paths:
            table = pq.read_table(parquet_path)
            df = pl.from_arrow(table)
            total_rows += len(df)
            total_cols += len(df.columns)

            for col_name in df.columns:
                profile = self._profile_column(df[col_name], col_name)
                all_columns.append(profile)

        # Compute quality
        quality_issues = self._detect_quality_issues(all_columns)
        quality_score = self._compute_quality_score(quality_issues)
        completeness = self._compute_completeness(all_columns)

        # Compute correlations
        correlations = []
        for parquet_path in parquet_paths:
            table = pq.read_table(parquet_path)
            df = pl.from_arrow(table)
            correlations.extend(self._compute_correlations(df))

        profile = DatasetProfile(
            dataset_id=dataset_id,
            row_count=total_rows,
            column_count=total_cols,
            table_count=len(parquet_paths),
            completeness=completeness,
            quality_score=quality_score,
            quality_issues=quality_issues,
            columns=all_columns,
            correlations=correlations,
        )

        logger.info(
            "profiling_complete",
            dataset_id=dataset_id,
            rows=total_rows,
            columns=total_cols,
            quality_score=quality_score,
        )

        return profile

    def _profile_column(self, col: pl.Series, name: str) -> ColumnProfile:
        """Generate profile for a single column."""
        total = len(col)
        null_count = col.null_count()
        non_null = col.drop_nulls()
        unique_count = col.n_unique()

        profile = ColumnProfile(
            name=name,
            arrow_type=str(col.dtype),
            total_count=total,
            null_count=null_count,
            null_percentage=round(null_count / total * 100, 2) if total > 0 else 0,
            unique_count=unique_count,
            unique_percentage=round(unique_count / total * 100, 2) if total > 0 else 0,
            sample_values=non_null.head(5).to_list() if len(non_null) > 0 else [],
        )

        # Numeric stats
        if col.dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64):
            profile.inferred_role = "numeric_continuous"
            if unique_count < 20 and total > 100:
                profile.inferred_role = "numeric_discrete"

            profile.numeric_stats = {
                "mean": round(col.mean(), 4) if col.mean() is not None else None,
                "median": round(col.median(), 4) if col.median() is not None else None,
                "std": round(col.std(), 4) if col.std() is not None else None,
                "min": col.min(),
                "max": col.max(),
                "q25": col.quantile(0.25, interpolation="nearest"),
                "q75": col.quantile(0.75, interpolation="nearest"),
                "zeros": int((col == 0).sum()) if len(non_null) > 0 else 0,
            }

        # String stats
        elif col.dtype in (pl.Utf8, pl.Categorical, pl.String):
            if unique_count < 50 or (unique_count / total < 0.05 and total > 100):
                profile.inferred_role = "categorical"
            elif unique_count == total or (unique_count / total > 0.95):
                profile.inferred_role = "identifier"
            else:
                profile.inferred_role = "text"

            # Cast Categorical to Utf8 for string operations
            str_col = non_null.cast(pl.Utf8) if col.dtype == pl.Categorical else non_null
            lengths = str_col.str.len_chars()
            value_counts = str_col.value_counts().sort("count", descending=True)
            top_values = value_counts.head(10).to_dicts() if len(value_counts) > 0 else []

            profile.string_stats = {
                "min_length": int(lengths.min()) if len(lengths) > 0 else 0,
                "max_length": int(lengths.max()) if len(lengths) > 0 else 0,
                "avg_length": round(float(lengths.mean()), 1) if len(lengths) > 0 else 0,
                "most_common": top_values[:5],
            }

        # Boolean
        elif col.dtype == pl.Boolean:
            profile.inferred_role = "boolean"

        # Temporal
        elif col.dtype in (pl.Date, pl.Datetime):
            profile.inferred_role = "temporal"
            profile.temporal_stats = {
                "min_date": str(col.min()),
                "max_date": str(col.max()),
            }

        else:
            profile.inferred_role = "unknown"

        return profile

    def _detect_quality_issues(self, columns: list[ColumnProfile]) -> list[QualityIssue]:
        """Detect data quality issues across all columns."""
        issues: list[QualityIssue] = []

        for col in columns:
            # High nulls
            if col.null_percentage > 50:
                issues.append(QualityIssue(
                    issue_type="high_nulls",
                    column_name=col.name,
                    severity="critical",
                    description=f"{col.null_percentage:.1f}% null values",
                ))
            elif col.null_percentage > 10:
                issues.append(QualityIssue(
                    issue_type="moderate_nulls",
                    column_name=col.name,
                    severity="warning",
                    description=f"{col.null_percentage:.1f}% null values",
                ))

            # Constant columns
            if col.unique_count == 1:
                issues.append(QualityIssue(
                    issue_type="constant_column",
                    column_name=col.name,
                    severity="info",
                    description="Column has only one unique value",
                ))

            # Zero variance numeric
            if col.numeric_stats and col.numeric_stats.get("std") == 0:
                issues.append(QualityIssue(
                    issue_type="zero_variance",
                    column_name=col.name,
                    severity="warning",
                    description="Numeric column has zero variance",
                ))

            # Suspected identifier with low uniqueness
            if col.inferred_role == "identifier" and col.unique_percentage < 95:
                issues.append(QualityIssue(
                    issue_type="low_uniqueness_id",
                    column_name=col.name,
                    severity="warning",
                    description=f"Potential ID column with only {col.unique_percentage:.1f}% unique values",
                ))

        return issues

    def _compute_quality_score(self, issues: list[QualityIssue]) -> float:
        """Compute overall quality score (0-100) based on issues."""
        critical_penalty = sum(15 for i in issues if i.severity == "critical")
        warning_penalty = sum(5 for i in issues if i.severity == "warning")
        return max(0.0, 100.0 - critical_penalty - warning_penalty)

    def _compute_completeness(self, columns: list[ColumnProfile]) -> float:
        """Compute overall data completeness (0-100)."""
        if not columns:
            return 100.0
        total_cells = sum(c.total_count for c in columns)
        null_cells = sum(c.null_count for c in columns)
        if total_cells == 0:
            return 100.0
        return round((1 - null_cells / total_cells) * 100, 2)

    def _compute_correlations(self, df: pl.DataFrame) -> list[dict]:
        """Compute pairwise correlations for numeric columns."""
        numeric_cols = [
            c for c in df.columns
            if df[c].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)
        ]
        correlations = []

        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1:]:
                valid = df.select([col_a, col_b]).drop_nulls()
                if len(valid) < 10:
                    continue

                try:
                    pearson = valid[col_a].pearson_corr(valid[col_b])
                    if pearson is not None and abs(pearson) > 0.5:
                        correlations.append({
                            "column_a": col_a,
                            "column_b": col_b,
                            "pearson": round(pearson, 4),
                            "strength": "strong" if abs(pearson) > 0.7 else "moderate",
                        })
                except Exception:
                    continue

        return correlations


profiler = Profiler()
