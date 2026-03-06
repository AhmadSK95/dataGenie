"""Semantic understanding engine — uses LLM to generate column descriptions and relationships."""

import asyncio
import json
from pathlib import Path

import structlog

from src.llm.orchestrator import llm_orchestrator
from src.llm.prompts import COLUMN_UNDERSTANDING_PROMPT
from src.models.schemas import ColumnDescription, ColumnProfile, Relationship, SemanticModel

logger = structlog.get_logger()

# Maximum columns per LLM batch to stay within token limits
BATCH_SIZE = 25

# Maximum concurrent LLM batch calls to avoid rate-limiting
MAX_CONCURRENT_BATCHES = 5


class SemanticEngine:
    """Generate semantic understanding of dataset columns via LLM."""

    async def understand_columns(
        self,
        dataset_id: str,
        columns: list[ColumnProfile],
        sample_rows: list[dict] | None = None,
    ) -> SemanticModel:
        """Generate column descriptions, semantic types, and relationships."""
        logger.info("semantic_understanding_start", dataset_id=dataset_id, columns=len(columns))

        # --- Fast-track trivial columns (skip LLM) ---
        trivial_cols: list[ColumnProfile] = []
        llm_cols: list[ColumnProfile] = []
        for col in columns:
            if self._is_trivial_column(col):
                trivial_cols.append(col)
            else:
                llm_cols.append(col)

        trivial_descriptions = self._fallback_descriptions(trivial_cols) if trivial_cols else []
        if trivial_cols:
            logger.info(
                "semantic_trivial_skipped",
                count=len(trivial_cols),
                columns=[c.name for c in trivial_cols],
            )

        # --- Deduplicate identical columns ---
        dedup_map: dict[tuple[str, str, str], list[int]] = {}
        unique_llm_cols: list[ColumnProfile] = []
        for idx, col in enumerate(llm_cols):
            key = (col.name, col.arrow_type or "", col.inferred_role or "")
            if key not in dedup_map:
                dedup_map[key] = [idx]
                unique_llm_cols.append(col)
            else:
                dedup_map[key].append(idx)

        dedup_count = len(llm_cols) - len(unique_llm_cols)
        if dedup_count > 0:
            logger.info("semantic_dedup_columns", duplicates_removed=dedup_count)

        # --- LLM understanding ---
        if len(unique_llm_cols) <= BATCH_SIZE:
            llm_descriptions = await self._understand_batch(unique_llm_cols, sample_rows)
        else:
            llm_descriptions = await self._understand_in_batches(unique_llm_cols, sample_rows)

        # --- Expand deduplicated descriptions back ---
        if dedup_count > 0:
            desc_by_key: dict[tuple[str, str, str], ColumnDescription] = {}
            for col, desc in zip(unique_llm_cols, llm_descriptions):
                key = (col.name, col.arrow_type or "", col.inferred_role or "")
                desc_by_key[key] = desc

            expanded_descriptions: list[ColumnDescription] = []
            for col in llm_cols:
                key = (col.name, col.arrow_type or "", col.inferred_role or "")
                original = desc_by_key[key]
                expanded_descriptions.append(ColumnDescription(
                    column_name=col.name,
                    semantic_type=original.semantic_type,
                    description=original.description,
                    confidence=original.confidence,
                    sample_interpretation=original.sample_interpretation,
                ))
            llm_descriptions = expanded_descriptions

        # --- Merge all descriptions in original order ---
        trivial_iter = iter(trivial_descriptions)
        llm_iter = iter(llm_descriptions)
        descriptions: list[ColumnDescription] = []
        for col in columns:
            if self._is_trivial_column(col):
                descriptions.append(next(trivial_iter))
            else:
                descriptions.append(next(llm_iter))

        relationships = self._detect_relationships(columns, descriptions)
        domain = self._classify_domain(descriptions)

        model = SemanticModel(
            dataset_id=dataset_id,
            columns=descriptions,
            relationships=relationships,
            domain=domain,
            domain_confidence=0.6,
        )

        logger.info(
            "semantic_understanding_complete",
            dataset_id=dataset_id,
            columns_described=len(descriptions),
            trivial_skipped=len(trivial_cols),
            duplicates_reused=dedup_count,
            relationships=len(relationships),
            domain=domain,
        )
        return model

    async def _understand_batch(
        self,
        columns: list[ColumnProfile],
        sample_rows: list[dict] | None = None,
    ) -> list[ColumnDescription]:
        """Send a single batch of columns to the LLM."""
        context = self._build_context(columns, sample_rows)

        try:
            return await llm_orchestrator.complete_structured(
                messages=[
                    {"role": "system", "content": COLUMN_UNDERSTANDING_PROMPT},
                    {"role": "user", "content": context},
                ],
                response_model=list[ColumnDescription],
            )
        except Exception as e:
            logger.error("semantic_understanding_failed", error=str(e))
            return self._fallback_descriptions(columns)

    async def _understand_in_batches(
        self,
        columns: list[ColumnProfile],
        sample_rows: list[dict] | None = None,
    ) -> list[ColumnDescription]:
        """Split wide datasets into batches and process concurrently with a semaphore."""
        all_column_names = [c.name for c in columns]
        overview = f"FULL DATASET OVERVIEW: This dataset has {len(columns)} columns: {', '.join(all_column_names)}\n"
        overview += "Below is a batch of columns to describe. Use the full column list above for domain context.\n\n"

        batches = [columns[i : i + BATCH_SIZE] for i in range(0, len(columns), BATCH_SIZE)]
        total_batches = len(batches)
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

        async def process_batch(batch: list[ColumnProfile], batch_num: int) -> list[ColumnDescription]:
            async with semaphore:
                logger.info(
                    "semantic_batch_processing",
                    batch=batch_num,
                    total=total_batches,
                    columns=[c.name for c in batch],
                )

                context = overview + self._build_context(batch, sample_rows)

                try:
                    return await llm_orchestrator.complete_structured(
                        messages=[
                            {"role": "system", "content": COLUMN_UNDERSTANDING_PROMPT},
                            {"role": "user", "content": context},
                        ],
                        response_model=list[ColumnDescription],
                    )
                except Exception as e:
                    logger.warning(
                        "semantic_batch_failed",
                        batch=batch_num,
                        error=str(e),
                    )
                    return self._fallback_descriptions(batch)

        tasks = [process_batch(batch, i + 1) for i, batch in enumerate(batches)]
        results = await asyncio.gather(*tasks)
        return [desc for batch_result in results for desc in batch_result]

    @staticmethod
    def _is_trivial_column(col: ColumnProfile) -> bool:
        """Check if a column is trivial enough to skip LLM analysis."""
        name_lower = col.name.lower()
        arrow_lower = (col.arrow_type or "").lower()

        # ID columns with obvious names
        if col.inferred_role == "identifier" and ("id" in name_lower or "_id" in name_lower):
            return True

        # Date/timestamp columns
        if "date" in arrow_lower or "timestamp" in arrow_lower:
            return True

        # Boolean columns with ≤2 unique values
        if "bool" in arrow_lower and col.unique_count is not None and col.unique_count <= 2:
            return True

        return False

    def _build_context(
        self, columns: list[ColumnProfile], sample_rows: list[dict] | None
    ) -> str:
        """Build the context string sent to the LLM with rich statistics."""
        parts = [f"Dataset has {len(columns)} columns.\n"]

        for col in columns:
            part = f"\nColumn: {col.name}\n"
            part += f"  Type: {col.arrow_type}\n"
            part += f"  Non-null: {col.total_count - col.null_count}/{col.total_count}"
            if col.total_count > 0:
                pct = ((col.total_count - col.null_count) / col.total_count) * 100
                part += f" ({pct:.1f}% populated)"
            part += "\n"
            part += f"  Unique: {col.unique_count} ({col.unique_percentage:.1f}%)\n"
            part += f"  Inferred role: {col.inferred_role}\n"

            if col.sample_values:
                part += f"  Sample values: {col.sample_values[:5]}\n"

            # Rich numeric stats
            if col.numeric_stats:
                stats = col.numeric_stats
                part += f"  Range: {stats.get('min')} to {stats.get('max')}\n"
                part += f"  Mean: {stats.get('mean')}, Median: {stats.get('median', 'N/A')}\n"
                if stats.get('std') is not None:
                    part += f"  Std dev: {stats.get('std')}\n"
                if stats.get('q25') is not None and stats.get('q75') is not None:
                    part += f"  Quartiles: Q1={stats.get('q25')}, Q3={stats.get('q75')}\n"

            # Rich string stats
            if col.string_stats:
                ss = col.string_stats
                if ss.get("most_common"):
                    top = ss["most_common"][:5]
                    part += f"  Top values: {top}\n"
                if ss.get("min_length") is not None:
                    part += f"  String length: {ss.get('min_length')} to {ss.get('max_length')}\n"
                if ss.get("avg_length") is not None:
                    part += f"  Avg length: {ss.get('avg_length')}\n"

            # Temporal stats
            if col.arrow_type and ("date" in col.arrow_type.lower() or "timestamp" in col.arrow_type.lower()):
                if col.numeric_stats:
                    part += f"  Date range: {col.numeric_stats.get('min')} to {col.numeric_stats.get('max')}\n"

            parts.append(part)

        if sample_rows:
            parts.append("\nSample rows (first 5):\n")
            for row in sample_rows[:5]:
                parts.append(f"  {row}\n")

        return "".join(parts)

    def _fallback_descriptions(self, columns: list[ColumnProfile]) -> list[ColumnDescription]:
        """Generate descriptive fallbacks using actual stats when LLM is unavailable."""
        descriptions = []
        for col in columns:
            parts = []

            if col.numeric_stats:
                stats = col.numeric_stats
                mn, mx = stats.get("min"), stats.get("max")
                mean = stats.get("mean")
                parts.append(f"Numeric column ranging from {mn} to {mx}")
                if mean is not None:
                    parts.append(f"(mean: {mean:.2f})")
            elif col.arrow_type and ("date" in col.arrow_type.lower() or "timestamp" in col.arrow_type.lower()):
                if col.numeric_stats:
                    parts.append(f"Date column from {col.numeric_stats.get('min')} to {col.numeric_stats.get('max')}")
                else:
                    parts.append("Date/time column")
            elif col.inferred_role == "identifier":
                parts.append(f"Identifier column with {col.unique_count} unique values")
            elif col.inferred_role == "categorical" or (col.unique_count and col.unique_count <= 50):
                parts.append(f"Categorical column with {col.unique_count} categories")
                if col.string_stats and col.string_stats.get("most_common"):
                    top_vals = [str(v) for v, _ in col.string_stats["most_common"][:3]] if isinstance(col.string_stats["most_common"][0], (list, tuple)) else [str(v) for v in col.string_stats["most_common"][:3]]
                    parts.append(f"(top: {', '.join(top_vals)})")
            elif col.unique_percentage and col.unique_percentage > 90:
                parts.append(f"High-cardinality column with {col.unique_count} unique values ({col.unique_percentage:.0f}% unique)")
            else:
                role = col.inferred_role.replace("_", " ").title() if col.inferred_role else "Unknown"
                parts.append(f"{role} column")

            # Append population info
            if col.total_count > 0 and col.null_count > 0:
                pop_pct = ((col.total_count - col.null_count) / col.total_count) * 100
                parts.append(f"- {pop_pct:.0f}% populated")

            desc = " ".join(parts)

            descriptions.append(ColumnDescription(
                column_name=col.name,
                semantic_type=col.inferred_role or "unknown",
                description=desc,
                confidence=0.3,
                sample_interpretation="Generated without LLM — statistical inference only",
            ))
        return descriptions

    def _detect_relationships(
        self, columns: list[ColumnProfile], descriptions: list[ColumnDescription]
    ) -> list[Relationship]:
        """Detect relationships between columns based on profiles."""
        relationships: list[Relationship] = []

        # Find potential primary/foreign key relationships
        id_columns = [c for c in columns if c.inferred_role == "identifier"]
        other_columns = [c for c in columns if c.inferred_role != "identifier"]

        for id_col in id_columns:
            for other in other_columns:
                if other.unique_count > 1 and other.unique_count < id_col.unique_count:
                    if other.inferred_role == "categorical":
                        relationships.append(Relationship(
                            type="semantic",
                            column_a=id_col.name,
                            column_b=other.name,
                            description=f"{id_col.name} is likely a key; {other.name} groups entries",
                            confidence=0.5,
                        ))

        return relationships

    def _classify_domain(self, descriptions: list[ColumnDescription]) -> str:
        """Classify the dataset domain based on column descriptions."""
        all_text = " ".join(d.description.lower() + " " + d.semantic_type.lower() for d in descriptions)

        domain_signals = {
            "finance": ["revenue", "price", "cost", "profit", "currency", "transaction", "payment", "invoice"],
            "healthcare": ["patient", "diagnosis", "medical", "health", "clinical", "icd", "treatment"],
            "retail": ["product", "sku", "order", "customer", "purchase", "inventory", "cart"],
            "hr": ["employee", "salary", "department", "hire", "position", "manager"],
            "marketing": ["campaign", "click", "impression", "conversion", "channel", "lead"],
            "education": ["student", "grade", "course", "enrollment", "teacher", "school"],
        }

        scores: dict[str, int] = {}
        for domain, signals in domain_signals.items():
            scores[domain] = sum(1 for s in signals if s in all_text)

        best_domain = max(scores, key=scores.get)
        if scores[best_domain] >= 2:
            return best_domain
        return "generic"

    def save(self, model: SemanticModel, dataset_dir: Path) -> None:
        """Persist semantic model to disk."""
        path = dataset_dir / "semantic_model.json"
        path.write_text(model.model_dump_json(indent=2))


semantic_engine = SemanticEngine()
