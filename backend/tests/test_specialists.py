"""Tests for specialist agents — configuration, prompt construction, and helper methods.

Product essentials tested:
- Each specialist has the correct TOOL_NAMES
- SpecialistAgent._build_messages includes schema and tools
- SpecialistAgent._estimate_confidence returns appropriate scores
- SpecialistAgent._compile_answer produces expected output
- Each specialist has an appropriate SYSTEM_PROMPT
- Specialist tools are a valid subset of the global registry
- MAX_STEPS default is correct
"""

from unittest.mock import MagicMock, patch

import pytest

from src.agent.specialists.base import SpecialistAgent
from src.agent.specialists.data_quality_agent import DataQualityAgent
from src.agent.specialists.statistical_agent import StatisticalAgent
from src.agent.specialists.visualization_agent import VisualizationAgent
from src.agent.specialists.explanation_agent import ExplanationAgent
from src.agent.specialists.verification_agent import VerificationAgent
from src.models.schemas import AgentStep, ToolCall, ConfidenceScore


@pytest.fixture
def mock_tool_registry():
    """Patch the global tool_registry so specialists don't depend on real tools."""
    with patch("src.agent.specialists.base.tool_registry") as mock_reg:
        mock_subset = MagicMock()
        mock_subset.list_tools.return_value = [
            {"name": "compute_stats", "description": "Compute stats"},
            {"name": "execute_sql", "description": "Execute SQL"},
        ]
        mock_reg.get_subset.return_value = mock_subset
        yield mock_reg


class TestDataQualityAgentConfig:
    """DataQualityAgent should have the correct tool and prompt configuration."""

    def test_has_correct_tool_names(self):
        """DataQualityAgent TOOL_NAMES should include quality-related tools."""
        expected = ["get_dataset_summary", "get_column_info", "execute_sql", "detect_anomalies", "change_point_detection", "benford_test", "cross_column_analysis"]
        assert DataQualityAgent.TOOL_NAMES == expected

    def test_system_prompt_mentions_quality(self):
        """DataQualityAgent SYSTEM_PROMPT should reference data quality."""
        prompt = DataQualityAgent.SYSTEM_PROMPT.lower()
        assert "quality" in prompt


class TestStatisticalAgentConfig:
    """StatisticalAgent should have the correct tool and prompt configuration."""

    def test_has_correct_tool_names(self):
        """StatisticalAgent TOOL_NAMES should include statistical tools."""
        expected = ["compute_stats", "correlation", "compare_groups", "hypothesis_test", "execute_sql", "linear_regression", "forecast", "what_if", "change_point_detection", "cross_column_analysis"]
        assert StatisticalAgent.TOOL_NAMES == expected

    def test_system_prompt_mentions_statistical(self):
        """StatisticalAgent SYSTEM_PROMPT should reference statistical analysis."""
        prompt = StatisticalAgent.SYSTEM_PROMPT.lower()
        assert "statistical" in prompt


class TestVisualizationAgentConfig:
    """VisualizationAgent should have the correct tool and prompt configuration."""

    def test_has_correct_tool_names(self):
        """VisualizationAgent TOOL_NAMES should include visualization tools."""
        expected = ["generate_chart", "execute_sql", "get_column_info"]
        assert VisualizationAgent.TOOL_NAMES == expected


class TestExplanationAgentConfig:
    """ExplanationAgent should have the correct tool and prompt configuration."""

    def test_has_correct_tool_names(self):
        """ExplanationAgent TOOL_NAMES should include explanation tools."""
        expected = ["get_dataset_summary", "get_column_info", "execute_sql"]
        assert ExplanationAgent.TOOL_NAMES == expected


class TestVerificationAgentConfig:
    """VerificationAgent should have the correct tool and prompt configuration."""

    def test_has_correct_tool_names(self):
        """VerificationAgent TOOL_NAMES should include verification tools."""
        expected = ["execute_sql", "compute_stats", "cross_column_analysis"]
        assert VerificationAgent.TOOL_NAMES == expected


class TestSpecialistBuildMessages:
    """_build_messages should construct correct prompt messages."""

    def test_includes_schema(self, mock_tool_registry):
        """_build_messages should include the schema summary from context."""
        agent = DataQualityAgent(
            dataset_id="ds-123",
            context={"schema_summary": "columns: id, revenue, region"},
        )

        messages = agent._build_messages("Check data quality")

        system_msg = messages[0]["content"]
        assert "columns: id, revenue, region" in system_msg

    def test_includes_tools(self, mock_tool_registry):
        """_build_messages should include tool descriptions in the system prompt."""
        agent = DataQualityAgent(
            dataset_id="ds-123",
            context={},
        )

        messages = agent._build_messages("Check data quality")

        system_msg = messages[0]["content"]
        assert "compute_stats" in system_msg or "Available tools" in system_msg

    def test_message_structure(self, mock_tool_registry):
        """_build_messages should return system message and user message."""
        agent = StatisticalAgent(
            dataset_id="ds-456",
            context={"schema_summary": "test schema"},
        )

        messages = agent._build_messages("Run correlation analysis")

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Run correlation analysis"


class TestSpecialistEstimateConfidence:
    """_estimate_confidence should produce appropriate scores based on step success."""

    def test_high_success(self, mock_tool_registry):
        """High success rate should produce a high confidence score."""
        agent = StatisticalAgent(dataset_id="ds-123")

        steps = [
            AgentStep(
                step_number=1,
                thought="Computing stats",
                action=ToolCall(
                    tool_name="compute_stats",
                    tool_arguments={"values": [1, 2, 3]},
                    result={"mean": 2.0},
                ),
                observation="Stats computed",
            ),
            AgentStep(
                step_number=2,
                thought="Running correlation",
                action=ToolCall(
                    tool_name="correlation",
                    tool_arguments={"values_a": [1, 2], "values_b": [3, 4]},
                    result={"coefficient": 0.9},
                ),
                observation="Correlation computed",
            ),
        ]

        confidence = agent._estimate_confidence(steps)

        assert isinstance(confidence, ConfidenceScore)
        # 2/2 successful => (2/2)*80 + 10 = 90, capped at 90
        assert confidence.overall >= 80

    def test_low_success(self, mock_tool_registry):
        """Low success rate should produce a lower confidence score."""
        agent = StatisticalAgent(dataset_id="ds-123")

        steps = [
            AgentStep(
                step_number=1,
                thought="Trying something",
                action=ToolCall(
                    tool_name="compute_stats",
                    tool_arguments={"values": []},
                    error="No non-null values",
                ),
                observation="Error",
            ),
            AgentStep(
                step_number=2,
                thought="Trying again",
                observation="No observation",
            ),
        ]

        confidence = agent._estimate_confidence(steps)

        assert isinstance(confidence, ConfidenceScore)
        # 0/2 successful => (0/2)*80 + 10 = 10 => clamped to 30
        assert confidence.overall <= 50

    def test_empty_steps(self, mock_tool_registry):
        """Empty steps list should not crash and should produce a low score."""
        agent = VerificationAgent(dataset_id="ds-123")

        confidence = agent._estimate_confidence([])

        assert isinstance(confidence, ConfidenceScore)
        # 0/1 successful => (0/1)*80 + 10 = 10 => clamped to 30
        assert confidence.overall <= 50


class TestSpecialistCompileAnswer:
    """_compile_answer should combine step observations into a coherent response."""

    def test_with_observations(self, mock_tool_registry):
        """_compile_answer with observations should include them in the answer."""
        agent = DataQualityAgent(dataset_id="ds-123")

        steps = [
            AgentStep(
                step_number=1,
                thought="Checking nulls",
                observation="Found 5% null values in revenue column",
            ),
            AgentStep(
                step_number=2,
                thought="Checking outliers",
                observation="Detected 3 outliers in quantity column",
            ),
        ]

        answer = agent._compile_answer(steps)

        assert "data_quality" in answer.lower() or "analysis" in answer.lower()
        assert "null values" in answer.lower() or "5%" in answer
        assert "outliers" in answer.lower() or "3" in answer

    def test_no_observations(self, mock_tool_registry):
        """_compile_answer with no meaningful observations should return a default message."""
        agent = ExplanationAgent(dataset_id="ds-123")

        steps = [
            AgentStep(
                step_number=1,
                thought="Thinking",
                observation="Final answer reached",
            ),
        ]

        answer = agent._compile_answer(steps)

        assert "could not be completed" in answer.lower()


class TestSpecialistToolSubset:
    """Specialist tool names must be a valid subset of the global tool registry."""

    def test_tools_subset_is_correct(self):
        """All specialist TOOL_NAMES should be found in the global ToolRegistry."""
        from src.agent.tools import ToolRegistry as RealRegistry

        real_registry = RealRegistry()
        all_tool_names = {t["name"] for t in real_registry.list_tools()}

        all_specialists = [
            DataQualityAgent,
            StatisticalAgent,
            VisualizationAgent,
            ExplanationAgent,
            VerificationAgent,
        ]

        for specialist_cls in all_specialists:
            for tool_name in specialist_cls.TOOL_NAMES:
                assert tool_name in all_tool_names, (
                    f"{specialist_cls.__name__}.TOOL_NAMES contains '{tool_name}' "
                    f"which is not in the global ToolRegistry"
                )


class TestSpecialistMaxSteps:
    """Specialist MAX_STEPS default should be reasonable."""

    def test_max_steps_default(self):
        """SpecialistAgent.MAX_STEPS default should be 5."""
        assert SpecialistAgent.MAX_STEPS == 5
        assert DataQualityAgent.MAX_STEPS == 5
        assert StatisticalAgent.MAX_STEPS == 5
