"""Tests for the OrchestratorAgent — decomposition, aggregation, and orchestration.

Product essentials tested:
- OrchestratorAgent initializes correctly
- _aggregate_confidence handles edge cases (no results, one, multiple)
- _aggregate_confidence boosts score for 3+ specialists
- SubTask and DecompositionResult models are valid
- SPECIALIST_MAP has all 5 specialist types
- _decompose falls back on LLM failure
- run returns AgentResult (fully mocked)
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent.orchestrator_agent import (
    OrchestratorAgent,
    SPECIALIST_MAP,
    SubTask,
    DecompositionResult,
)
from src.models.schemas import AgentResult, ConfidenceScore


class TestOrchestratorInit:
    """OrchestratorAgent should initialize with dataset_id and context."""

    def test_init(self):
        """OrchestratorAgent should store dataset_id and context."""
        agent = OrchestratorAgent(dataset_id="ds-001", context={"schema_summary": "test"})

        assert agent.dataset_id == "ds-001"
        assert agent.context == {"schema_summary": "test"}

    def test_init_default_context(self):
        """OrchestratorAgent should default context to empty dict."""
        agent = OrchestratorAgent(dataset_id="ds-002")

        assert agent.context == {}


class TestAggregateConfidence:
    """_aggregate_confidence should combine specialist scores correctly."""

    def test_no_results(self):
        """No specialist results should return low confidence (30)."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        result = agent._aggregate_confidence([])

        assert isinstance(result, ConfidenceScore)
        assert result.overall == 30
        assert "No specialist results" in result.explanation

    def test_one_result(self):
        """A single specialist result should return its confidence."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        specialist_results = [
            (
                "statistical",
                AgentResult(
                    answer="Analysis done",
                    confidence=ConfidenceScore(overall=75, explanation="test"),
                ),
            ),
        ]

        result = agent._aggregate_confidence(specialist_results)

        assert isinstance(result, ConfidenceScore)
        assert result.overall == 75

    def test_multiple_results(self):
        """Multiple specialist results should be averaged."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        specialist_results = [
            (
                "statistical",
                AgentResult(
                    answer="Stats done",
                    confidence=ConfidenceScore(overall=80, explanation="stats"),
                ),
            ),
            (
                "visualization",
                AgentResult(
                    answer="Chart done",
                    confidence=ConfidenceScore(overall=70, explanation="viz"),
                ),
            ),
        ]

        result = agent._aggregate_confidence(specialist_results)

        assert isinstance(result, ConfidenceScore)
        assert result.overall == 75  # average of 80 and 70

    def test_boosts_for_three_plus_specialists(self):
        """3+ specialist results should boost the aggregated score by 5."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        specialist_results = [
            (
                "statistical",
                AgentResult(
                    answer="Stats",
                    confidence=ConfidenceScore(overall=70, explanation="stats"),
                ),
            ),
            (
                "data_quality",
                AgentResult(
                    answer="Quality",
                    confidence=ConfidenceScore(overall=70, explanation="quality"),
                ),
            ),
            (
                "visualization",
                AgentResult(
                    answer="Viz",
                    confidence=ConfidenceScore(overall=70, explanation="viz"),
                ),
            ),
        ]

        result = agent._aggregate_confidence(specialist_results)

        # average=70, boosted by 5 => 75
        assert result.overall == 75

    def test_boost_capped_at_95(self):
        """Boosted confidence should never exceed 95."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        specialist_results = [
            (
                "statistical",
                AgentResult(
                    answer="Stats",
                    confidence=ConfidenceScore(overall=92, explanation="stats"),
                ),
            ),
            (
                "data_quality",
                AgentResult(
                    answer="Quality",
                    confidence=ConfidenceScore(overall=94, explanation="quality"),
                ),
            ),
            (
                "visualization",
                AgentResult(
                    answer="Viz",
                    confidence=ConfidenceScore(overall=93, explanation="viz"),
                ),
            ),
        ]

        result = agent._aggregate_confidence(specialist_results)

        # average ~93, boosted to 98 but capped at 95
        assert result.overall <= 95

    def test_no_confidence_scores(self):
        """Results without confidence should return default score of 50."""
        agent = OrchestratorAgent(dataset_id="ds-001")

        specialist_results = [
            (
                "statistical",
                AgentResult(answer="Stats done", confidence=None),
            ),
        ]

        result = agent._aggregate_confidence(specialist_results)

        assert result.overall == 50
        assert "No confidence scores" in result.explanation


class TestSubTaskModel:
    """SubTask pydantic model should validate correctly."""

    def test_subtask_creation(self):
        """SubTask should accept valid fields."""
        task = SubTask(
            task_description="Analyze revenue trends",
            specialist="statistical",
            priority=1,
        )

        assert task.task_description == "Analyze revenue trends"
        assert task.specialist == "statistical"
        assert task.priority == 1

    def test_subtask_default_priority(self):
        """SubTask priority should default to 1."""
        task = SubTask(
            task_description="Check quality",
            specialist="data_quality",
        )

        assert task.priority == 1


class TestDecompositionResultModel:
    """DecompositionResult pydantic model should validate correctly."""

    def test_decomposition_result(self):
        """DecompositionResult should hold sub_tasks and reasoning."""
        result = DecompositionResult(
            sub_tasks=[
                SubTask(task_description="Analyze stats", specialist="statistical"),
                SubTask(task_description="Explain results", specialist="explanation", priority=2),
            ],
            reasoning="Need stats then explanation",
        )

        assert len(result.sub_tasks) == 2
        assert result.reasoning == "Need stats then explanation"

    def test_decomposition_result_defaults(self):
        """DecompositionResult should default to empty sub_tasks and reasoning."""
        result = DecompositionResult()

        assert result.sub_tasks == []
        assert result.reasoning == ""


class TestSpecialistMap:
    """SPECIALIST_MAP should contain all 5 specialist agent types."""

    def test_has_all_five_specialists(self):
        """SPECIALIST_MAP should have entries for all specialist types."""
        expected_keys = {
            "data_quality",
            "statistical",
            "visualization",
            "explanation",
            "verification",
        }
        assert set(SPECIALIST_MAP.keys()) == expected_keys

    def test_values_are_specialist_subclasses(self):
        """All SPECIALIST_MAP values should be SpecialistAgent subclasses."""
        from src.agent.specialists.base import SpecialistAgent

        for name, cls in SPECIALIST_MAP.items():
            assert issubclass(cls, SpecialistAgent), (
                f"SPECIALIST_MAP['{name}'] = {cls.__name__} is not a SpecialistAgent subclass"
            )


class TestDecomposeFallback:
    """_decompose should fall back to statistical + explanation on LLM failure."""

    @pytest.mark.asyncio
    @patch("src.agent.orchestrator_agent.llm_orchestrator")
    async def test_fallback_on_llm_failure(self, mock_llm):
        """_decompose should return fallback tasks when LLM call fails."""
        mock_llm.complete_structured = AsyncMock(side_effect=Exception("LLM unavailable"))

        agent = OrchestratorAgent(dataset_id="ds-001", context={})
        result = await agent._decompose("What is the average revenue?")

        assert isinstance(result, DecompositionResult)
        assert len(result.sub_tasks) == 2
        assert result.sub_tasks[0].specialist == "statistical"
        assert result.sub_tasks[1].specialist == "explanation"
        assert "Fallback" in result.reasoning


class TestOrchestratorRun:
    """OrchestratorAgent.run should orchestrate specialists and return AgentResult."""

    @pytest.mark.asyncio
    @patch("src.agent.orchestrator_agent.llm_orchestrator")
    @patch("src.agent.orchestrator_agent.VerificationAgent")
    @patch("src.agent.orchestrator_agent.StatisticalAgent")
    @patch("src.agent.orchestrator_agent.ExplanationAgent")
    async def test_run_returns_agent_result(
        self, MockExplanation, MockStatistical, MockVerification, mock_llm
    ):
        """run should return an AgentResult after orchestrating specialists."""
        # Mock _decompose via LLM to fail, triggering fallback
        mock_llm.complete_structured = AsyncMock(side_effect=Exception("LLM unavailable"))
        mock_llm.complete = AsyncMock(
            return_value=MagicMock(content="Synthesized answer from specialists")
        )

        # Mock statistical specialist
        mock_stat_instance = AsyncMock()
        mock_stat_instance.run.return_value = AgentResult(
            answer="Revenue mean is 200",
            steps=[],
            total_steps=1,
            tools_used=["compute_stats"],
            confidence=ConfidenceScore(overall=80, explanation="statistical analysis"),
        )
        MockStatistical.return_value = mock_stat_instance

        # Mock explanation specialist
        mock_explain_instance = AsyncMock()
        mock_explain_instance.run.return_value = AgentResult(
            answer="The average revenue indicates moderate sales",
            steps=[],
            total_steps=1,
            tools_used=["get_dataset_summary"],
            confidence=ConfidenceScore(overall=70, explanation="explanation"),
        )
        MockExplanation.return_value = mock_explain_instance

        # Mock verification specialist (used in post-verification step)
        mock_verify_instance = AsyncMock()
        mock_verify_instance.run.return_value = AgentResult(
            answer="Results verified",
            steps=[],
            total_steps=1,
            tools_used=["execute_sql"],
            confidence=ConfidenceScore(overall=85, explanation="verified"),
        )
        MockVerification.return_value = mock_verify_instance

        # Patch SPECIALIST_MAP to use our mocked classes
        with patch.dict(
            "src.agent.orchestrator_agent.SPECIALIST_MAP",
            {
                "statistical": MockStatistical,
                "explanation": MockExplanation,
                "verification": MockVerification,
                "data_quality": MagicMock(),
                "visualization": MagicMock(),
            },
        ):
            agent = OrchestratorAgent(dataset_id="ds-001", context={})
            result = await agent.run("What is the average revenue?")

        assert isinstance(result, AgentResult)
        assert result.answer is not None
        assert len(result.answer) > 0
        assert result.total_steps >= 1
        assert result.confidence is not None
