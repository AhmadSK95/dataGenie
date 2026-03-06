"""Output validators for LLM structured responses.

Validates LLM output before the product acts on it. Catches garbage JSON
that parses as valid, hallucinated columns, invalid tool names, and other
quality issues that could crash downstream logic or produce wrong results.
"""

import structlog

from src.models.schemas import IntentResult, QueryPlan, ThoughtAction

logger = structlog.get_logger()


class OutputValidator:
    """Validates LLM structured output before the product acts on it."""

    @staticmethod
    def validate_query_plan(
        plan: QueryPlan, schema_columns: list[str], view_name: str
    ) -> tuple[bool, list[str]]:
        """Check QueryPlan quality. Returns (is_valid, list of issues)."""
        issues = []

        if not plan.sql or len(plan.sql.strip()) < 10:
            issues.append("SQL is empty or too short")

        if not plan.interpretation:
            issues.append("No interpretation provided")

        if not plan.columns_used:
            issues.append("No columns referenced")

        # Check columns exist in schema
        for col in plan.columns_used:
            if col.name not in schema_columns:
                issues.append(f"Column '{col.name}' not in schema: {schema_columns[:10]}")

        # Check SQL references the correct table
        if view_name and view_name.lower() not in plan.sql.lower():
            issues.append(f"SQL doesn't reference table '{view_name}'")

        # Check method is non-empty
        if not plan.method:
            issues.append("No analytical method specified")

        if issues:
            logger.warning("query_plan_invalid", issues=issues)

        return (len(issues) == 0, issues)

    @staticmethod
    def validate_thought_action(
        ta: ThoughtAction, available_tools: list[str]
    ) -> tuple[bool, list[str]]:
        """Check ThoughtAction validity."""
        issues = []

        if not ta.thought:
            issues.append("Empty thought")

        if ta.tool_name and ta.tool_name not in available_tools:
            issues.append(
                f"Tool '{ta.tool_name}' not in available tools: {available_tools}"
            )

        if ta.tool_name and ta.tool_arguments is None:
            issues.append("Tool selected but no arguments provided")

        if not ta.tool_name and not ta.final_answer:
            issues.append("Neither tool nor final_answer specified")

        return (len(issues) == 0, issues)

    @staticmethod
    def validate_intent(result: IntentResult) -> tuple[bool, list[str]]:
        """Check IntentResult quality."""
        issues = []

        if result.confidence < 0.3:
            issues.append(f"Very low confidence: {result.confidence}")

        return (len(issues) == 0, issues)

    @staticmethod
    def validate_decomposition(
        sub_tasks: list, valid_specialists: list[str]
    ) -> tuple[bool, list[str]]:
        """Check DecompositionResult validity."""
        issues = []

        if not sub_tasks:
            issues.append("Empty sub_tasks list")

        for st in sub_tasks:
            if hasattr(st, "specialist") and st.specialist not in valid_specialists:
                issues.append(
                    f"Invalid specialist '{st.specialist}', "
                    f"valid: {valid_specialists}"
                )

        return (len(issues) == 0, issues)
