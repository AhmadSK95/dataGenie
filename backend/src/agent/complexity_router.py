"""Complexity router — decides whether a query needs the agent system or direct path."""

import structlog

from src.models.schemas import ComplexityAssessment

logger = structlog.get_logger()

# Keywords that suggest complex multi-step analysis
COMPLEX_KEYWORDS = [
    "why", "root cause", "explain why", "reason for",
    "compare all", "compare every", "across all",
    "find patterns", "discover patterns", "identify patterns",
    "segment", "cluster", "group by similarity",
    "predict", "forecast", "what if", "what would happen",
    "anomalies and", "outliers and then", "investigate",
    "correlate with", "relationship between multiple",
    "step by step", "deep dive", "comprehensive analysis",
    "trend and", "change over time and",
]

# Keywords that suggest simple direct queries
SIMPLE_KEYWORDS = [
    "average", "mean", "sum", "count", "total",
    "top", "bottom", "highest", "lowest",
    "show me", "list", "what is the",
    "how many", "how much",
    "filter", "where",
]


class ComplexityRouter:
    """Decides whether a query is simple (direct SQL) or complex (needs agent)."""

    async def assess(self, message: str, context: dict) -> ComplexityAssessment:
        """Assess query complexity.

        Uses heuristic first, then LLM classification for ambiguous cases.
        """
        # Heuristic assessment
        heuristic = self._heuristic_assess(message)
        if heuristic is not None:
            return heuristic

        # LLM assessment for ambiguous cases
        return await self._llm_assess(message, context)

    def _heuristic_assess(self, message: str) -> ComplexityAssessment | None:
        """Quick heuristic check based on keywords."""
        msg_lower = message.lower()

        # Check for complex indicators
        complex_score = sum(1 for kw in COMPLEX_KEYWORDS if kw in msg_lower)
        simple_score = sum(1 for kw in SIMPLE_KEYWORDS if kw in msg_lower)

        # Multiple sentences/questions also indicate complexity
        sentence_count = msg_lower.count("?") + msg_lower.count(".")
        if sentence_count > 2:
            complex_score += 1

        # Word count heuristic
        word_count = len(message.split())
        if word_count > 30:
            complex_score += 1

        # Clear decision
        if complex_score >= 2 and simple_score == 0:
            specialists = self._suggest_specialists(msg_lower)
            return ComplexityAssessment(
                is_complex=True,
                reasoning=f"Detected {complex_score} complexity indicators",
                estimated_steps=min(complex_score + 2, 8),
                suggested_specialists=specialists,
            )

        if simple_score >= 2 and complex_score == 0:
            return ComplexityAssessment(
                is_complex=False,
                reasoning=f"Simple query with {simple_score} direct-query indicators",
                estimated_steps=1,
            )

        # Ambiguous — return None to trigger LLM assessment
        return None

    async def _llm_assess(self, message: str, context: dict) -> ComplexityAssessment:
        """Use LLM to assess complexity for ambiguous queries."""
        try:
            from src.llm.orchestrator import llm_orchestrator
            from src.llm.prompts import COMPLEXITY_ASSESSMENT_PROMPT

            schema_summary = context.get("schema_summary", "")
            result = await llm_orchestrator.complete_structured(
                messages=[
                    {"role": "system", "content": COMPLEXITY_ASSESSMENT_PROMPT},
                    {
                        "role": "user",
                        "content": f"Dataset: {schema_summary}\n\nQuestion: {message}",
                    },
                ],
                response_model=ComplexityAssessment,
            )
            return result
        except Exception as e:
            logger.warning("llm_complexity_assessment_failed", error=str(e))
            # Default to simple when LLM is unavailable
            return ComplexityAssessment(
                is_complex=False,
                reasoning="LLM unavailable, defaulting to direct path",
                estimated_steps=1,
            )

    def _suggest_specialists(self, msg_lower: str) -> list[str]:
        """Suggest specialist agents based on query content."""
        specialists = []

        if any(kw in msg_lower for kw in ["anomal", "outlier", "unusual", "quality"]):
            specialists.append("data_quality")
        if any(kw in msg_lower for kw in ["correlat", "significant", "test", "anova", "regression"]):
            specialists.append("statistical")
        if any(kw in msg_lower for kw in ["chart", "plot", "visual", "graph", "show"]):
            specialists.append("visualization")
        if any(kw in msg_lower for kw in ["explain", "why", "reason", "cause"]):
            specialists.append("explanation")
        if any(kw in msg_lower for kw in ["verify", "check", "confirm", "validate"]):
            specialists.append("verification")

        return specialists if specialists else ["statistical", "explanation"]


complexity_router = ComplexityRouter()
