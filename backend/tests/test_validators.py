"""Tests for LLM output validators.

Verifies that OutputValidator catches all known categories of invalid
LLM output: empty SQL, hallucinated columns, invalid tool names,
low confidence, and invalid specialist assignments.
"""

import os
import tempfile

import pytest

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="datagenie_test_"))
os.environ.setdefault("DEBUG", "true")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/1")

from src.llm.validators import OutputValidator
from src.models.schemas import (
    ColumnUsage,
    IntentResult,
    QueryPlan,
    ThoughtAction,
)
from src.agent.orchestrator_agent import SubTask


# === QueryPlan Validator Tests ===


class TestValidateQueryPlan:
    """OutputValidator.validate_query_plan edge cases."""

    COLUMNS = ["id", "name", "revenue", "date", "region"]
    VIEW = "ds_test_main"

    def _valid_plan(self):
        return QueryPlan(
            interpretation="Get average revenue",
            columns_used=[ColumnUsage(name="revenue", reason="aggregation target")],
            sql="SELECT AVG(revenue) FROM ds_test_main",
            method="descriptive_aggregate",
            method_rationale="Simple average",
        )

    def test_valid_plan(self):
        is_valid, issues = OutputValidator.validate_query_plan(
            self._valid_plan(), self.COLUMNS, self.VIEW
        )
        assert is_valid
        assert len(issues) == 0

    def test_empty_sql(self):
        plan = self._valid_plan()
        plan.sql = ""
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("empty" in i.lower() for i in issues)

    def test_very_short_sql(self):
        plan = self._valid_plan()
        plan.sql = "SELECT 1"
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid

    def test_no_interpretation(self):
        plan = self._valid_plan()
        plan.interpretation = ""
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("interpretation" in i.lower() for i in issues)

    def test_no_columns(self):
        plan = self._valid_plan()
        plan.columns_used = []
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("columns" in i.lower() for i in issues)

    def test_hallucinated_column(self):
        plan = self._valid_plan()
        plan.columns_used.append(ColumnUsage(name="nonexistent_col", reason="test"))
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("nonexistent_col" in i for i in issues)

    def test_wrong_table(self):
        plan = self._valid_plan()
        plan.sql = "SELECT AVG(revenue) FROM other_table"
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("table" in i.lower() for i in issues)

    def test_no_method(self):
        plan = self._valid_plan()
        plan.method = ""
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid
        assert any("method" in i.lower() for i in issues)

    def test_multiple_columns_all_valid(self):
        plan = self._valid_plan()
        plan.columns_used = [
            ColumnUsage(name="revenue", reason="target"),
            ColumnUsage(name="region", reason="grouping"),
        ]
        plan.sql = "SELECT region, AVG(revenue) FROM ds_test_main GROUP BY region"
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert is_valid

    def test_multiple_columns_one_invalid(self):
        plan = self._valid_plan()
        plan.columns_used = [
            ColumnUsage(name="revenue", reason="target"),
            ColumnUsage(name="fake_col", reason="fake"),
        ]
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert not is_valid

    def test_case_insensitive_table_check(self):
        """Table check should be case-insensitive."""
        plan = self._valid_plan()
        plan.sql = "SELECT AVG(revenue) FROM DS_TEST_MAIN"
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, self.VIEW)
        assert is_valid

    def test_empty_view_name_skips_table_check(self):
        plan = self._valid_plan()
        plan.sql = "SELECT AVG(revenue) FROM anything"
        is_valid, issues = OutputValidator.validate_query_plan(plan, self.COLUMNS, "")
        # Should not flag table issue when view_name is empty
        assert all("table" not in i.lower() for i in issues)


# === ThoughtAction Validator Tests ===


class TestValidateThoughtAction:
    """OutputValidator.validate_thought_action edge cases."""

    TOOLS = ["execute_sql", "get_column_stats", "compute_correlation"]

    def test_valid_tool_action(self):
        ta = ThoughtAction(
            thought="Query the data",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert is_valid

    def test_valid_final_answer(self):
        ta = ThoughtAction(
            thought="I know the answer",
            final_answer="The average is 42",
        )
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert is_valid

    def test_invalid_tool_name(self):
        ta = ThoughtAction(
            thought="Use unknown",
            tool_name="delete_database",
            tool_arguments={},
        )
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert not is_valid
        assert any("delete_database" in i for i in issues)

    def test_tool_without_arguments(self):
        ta = ThoughtAction(
            thought="Run it",
            tool_name="execute_sql",
            tool_arguments=None,
        )
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert not is_valid

    def test_empty_thought(self):
        ta = ThoughtAction(
            thought="",
            tool_name="execute_sql",
            tool_arguments={"sql": "SELECT 1"},
        )
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert not is_valid
        assert any("empty thought" in i.lower() for i in issues)

    def test_neither_tool_nor_answer(self):
        ta = ThoughtAction(thought="Hmm")
        is_valid, issues = OutputValidator.validate_thought_action(ta, self.TOOLS)
        assert not is_valid


# === IntentResult Validator Tests ===


class TestValidateIntent:
    """OutputValidator.validate_intent edge cases."""

    def test_good_confidence(self):
        result = IntentResult(intent="query", confidence=0.9)
        is_valid, issues = OutputValidator.validate_intent(result)
        assert is_valid

    def test_low_confidence(self):
        result = IntentResult(intent="query", confidence=0.1)
        is_valid, issues = OutputValidator.validate_intent(result)
        assert not is_valid

    def test_borderline_confidence(self):
        result = IntentResult(intent="query", confidence=0.3)
        is_valid, issues = OutputValidator.validate_intent(result)
        assert is_valid  # 0.3 is the threshold, so exactly 0.3 should pass

    def test_zero_confidence(self):
        result = IntentResult(intent="query", confidence=0.0)
        is_valid, issues = OutputValidator.validate_intent(result)
        assert not is_valid


# === Decomposition Validator Tests ===


class TestValidateDecomposition:
    """OutputValidator.validate_decomposition edge cases."""

    VALID_SPECIALISTS = ["data_quality", "statistical", "visualization", "explanation", "verification"]

    def test_valid_decomposition(self):
        sub_tasks = [
            SubTask(task_description="Analyze", specialist="statistical"),
            SubTask(task_description="Explain", specialist="explanation"),
        ]
        is_valid, issues = OutputValidator.validate_decomposition(
            sub_tasks, self.VALID_SPECIALISTS
        )
        assert is_valid

    def test_empty_subtasks(self):
        is_valid, issues = OutputValidator.validate_decomposition(
            [], self.VALID_SPECIALISTS
        )
        assert not is_valid

    def test_invalid_specialist(self):
        sub_tasks = [
            SubTask(task_description="ML", specialist="machine_learning"),
        ]
        is_valid, issues = OutputValidator.validate_decomposition(
            sub_tasks, self.VALID_SPECIALISTS
        )
        assert not is_valid
        assert any("machine_learning" in i for i in issues)

    def test_mix_valid_and_invalid(self):
        sub_tasks = [
            SubTask(task_description="Good", specialist="statistical"),
            SubTask(task_description="Bad", specialist="psychic"),
        ]
        is_valid, issues = OutputValidator.validate_decomposition(
            sub_tasks, self.VALID_SPECIALISTS
        )
        assert not is_valid
