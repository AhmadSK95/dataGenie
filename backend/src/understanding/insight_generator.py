"""Insight generation — uses LLM + profile to surface key patterns and suggested questions."""

import json
from pathlib import Path

import structlog

from src.llm.orchestrator import llm_orchestrator
from src.llm.prompts import INSIGHT_GENERATION_PROMPT
from src.models.schemas import DatasetProfile, Insight, SemanticModel

logger = structlog.get_logger()


class InsightGenerator:
    """Auto-generate insights from dataset profile and semantic model."""

    async def generate(
        self,
        dataset_id: str,
        profile: DatasetProfile,
        semantic_model: SemanticModel | None = None,
    ) -> list[Insight]:
        """Generate top insights from the dataset."""
        logger.info("insight_generation_start", dataset_id=dataset_id)

        context = self._build_context(profile, semantic_model)

        try:
            insights = await llm_orchestrator.complete_structured(
                messages=[
                    {"role": "system", "content": INSIGHT_GENERATION_PROMPT},
                    {"role": "user", "content": context},
                ],
                response_model=list[Insight],
            )
        except Exception as e:
            logger.error("insight_generation_failed", error=str(e))
            # Fallback: generate basic insights from profile stats
            insights = self._fallback_insights(profile)

        # Sort by importance and limit
        insights.sort(key=lambda i: i.importance, reverse=True)
        insights = insights[:10]

        logger.info(
            "insight_generation_complete",
            dataset_id=dataset_id,
            count=len(insights),
        )
        return insights

    def _build_context(
        self, profile: DatasetProfile, semantic_model: SemanticModel | None
    ) -> str:
        """Build context for LLM insight generation."""
        parts = []
        parts.append(f"Dataset: {profile.row_count} rows, {profile.column_count} columns")
        parts.append(f"Quality score: {profile.quality_score}/100")
        parts.append(f"Completeness: {profile.completeness}%")
        parts.append("")

        # Quality issues
        if profile.quality_issues:
            parts.append("Quality issues:")
            for issue in profile.quality_issues:
                parts.append(f"  - [{issue.severity}] {issue.column_name}: {issue.description}")
            parts.append("")

        # Column summaries
        parts.append("Columns:")
        for col in profile.columns:
            line = f"  {col.name} ({col.arrow_type}, {col.inferred_role})"
            line += f" — {col.null_percentage:.1f}% null, {col.unique_count} unique"
            if col.numeric_stats:
                s = col.numeric_stats
                line += f", mean={s.get('mean')}, std={s.get('std')}"
            parts.append(line)
        parts.append("")

        # Correlations
        if profile.correlations:
            parts.append("Correlations found:")
            for corr in profile.correlations:
                parts.append(
                    f"  {corr['column_a']} ↔ {corr['column_b']}: "
                    f"r={corr['pearson']} ({corr['strength']})"
                )
            parts.append("")

        # Semantic descriptions if available
        if semantic_model:
            parts.append("Column descriptions (AI-inferred):")
            for desc in semantic_model.columns:
                parts.append(f"  {desc.column_name}: {desc.description}")
            parts.append(f"\nDomain: {semantic_model.domain}")

        return "\n".join(parts)

    def _fallback_insights(self, profile: DatasetProfile) -> list[Insight]:
        """Generate basic insights without LLM."""
        insights: list[Insight] = []

        # Data quality insight
        if profile.quality_score < 80:
            insights.append(Insight(
                title="Data quality needs attention",
                description=f"The dataset quality score is {profile.quality_score}/100. "
                f"There are {len(profile.quality_issues)} issues to review.",
                category="quality",
                importance=0.9,
                confidence=0.95,
                supporting_data=f"{len(profile.quality_issues)} quality issues detected",
                suggested_question="What are the data quality issues in this dataset?",
            ))

        # Completeness insight
        if profile.completeness < 95:
            null_cols = [c for c in profile.columns if c.null_percentage > 5]
            if null_cols:
                worst = max(null_cols, key=lambda c: c.null_percentage)
                insights.append(Insight(
                    title=f"Missing data in {len(null_cols)} columns",
                    description=f"The dataset is {profile.completeness:.1f}% complete. "
                    f"'{worst.name}' has the most missing values ({worst.null_percentage:.1f}%).",
                    category="quality",
                    importance=0.8,
                    confidence=0.95,
                    supporting_data=f"{worst.name}: {worst.null_percentage:.1f}% null",
                    suggested_question=f"Which rows have missing values in {worst.name}?",
                ))

        # High cardinality categorical
        for col in profile.columns:
            if col.inferred_role == "categorical" and col.unique_count > 20:
                insights.append(Insight(
                    title=f"'{col.name}' has {col.unique_count} categories",
                    description=f"Column '{col.name}' has many distinct values. "
                    f"Consider whether this is truly categorical or needs grouping.",
                    category="distribution",
                    importance=0.5,
                    confidence=0.85,
                    supporting_data=f"{col.unique_count} unique values out of {col.total_count}",
                    suggested_question=f"What are the most common values in {col.name}?",
                ))

        # Correlations
        for corr in profile.correlations:
            insights.append(Insight(
                title=f"Strong correlation: {corr['column_a']} and {corr['column_b']}",
                description=f"These columns have a {corr['strength']} correlation (r={corr['pearson']}).",
                category="correlation",
                importance=0.7,
                confidence=0.85,
                supporting_data=f"Pearson r = {corr['pearson']}",
                suggested_question=f"Is there a causal relationship between {corr['column_a']} and {corr['column_b']}?",
            ))

        # Dataset size insight
        insights.append(Insight(
            title=f"Dataset overview: {profile.row_count:,} rows, {profile.column_count} columns",
            description=f"The dataset contains {profile.row_count:,} records across "
            f"{profile.column_count} columns with {profile.completeness:.1f}% completeness.",
            category="pattern",
            importance=0.6,
            confidence=1.0,
            supporting_data=f"{profile.row_count} rows, {profile.column_count} columns",
            suggested_question="Summarize this dataset for me",
        ))

        return insights

    def save(self, insights: list[Insight], dataset_dir: Path) -> None:
        """Persist insights to disk."""
        path = dataset_dir / "insights.json"
        data = [i.model_dump() for i in insights]
        path.write_text(json.dumps(data, indent=2, default=str))


insight_generator = InsightGenerator()
