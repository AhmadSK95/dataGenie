"""Base class for specialist agents."""

from abc import ABC, abstractmethod
from typing import Any

import structlog

from src.agent.tools import ToolRegistry, tool_registry
from src.storage.duckdb_manager import make_view_name
from src.llm.orchestrator import llm_orchestrator
from src.llm.prompt_adapter import prompt_adapter
from src.llm.token_counter import truncate_for_context
from src.llm.validators import OutputValidator
from src.models.schemas import AgentResult, AgentStep, ConfidenceScore, ThoughtAction

logger = structlog.get_logger()


class SpecialistAgent(ABC):
    """Abstract base class for specialist agents.

    Specialist agents are domain-specific sub-agents that receive a
    subset of tools relevant to their specialization. They run a
    simplified ReAct loop focused on their domain.
    """

    # Subclasses define these
    SPECIALIST_NAME: str = "base"
    TOOL_NAMES: list[str] = []
    SYSTEM_PROMPT: str = ""
    MAX_STEPS: int = 5

    def __init__(self, dataset_id: str, context: dict | None = None):
        self.dataset_id = dataset_id
        self.context = context or {}
        self.tools = tool_registry.get_subset(self.TOOL_NAMES)

    async def run(self, task: str) -> AgentResult:
        """Execute the specialist's analysis for a specific task."""
        logger.info("specialist_start", specialist=self.SPECIALIST_NAME, task=task[:100])

        steps: list[AgentStep] = []
        tools_used: list[str] = []

        messages = self._build_messages(task)
        available_tool_names = [t["name"] for t in self.tools.list_tools()]
        invalid_tool_count = 0
        last_action = None

        for step_num in range(1, self.MAX_STEPS + 1):
            try:
                thought_action = await llm_orchestrator.complete_structured(
                    messages=messages,
                    response_model=ThoughtAction,
                    temperature=0.0,
                )
            except Exception as e:
                logger.error("specialist_llm_failed", specialist=self.SPECIALIST_NAME, error=str(e))
                break

            # Validate thought action
            is_valid, issues = OutputValidator.validate_thought_action(
                thought_action, available_tool_names
            )
            if not is_valid and thought_action.tool_name:
                invalid_tool_count += 1
                if invalid_tool_count >= 3:
                    logger.error("specialist_too_many_invalid_tools", specialist=self.SPECIALIST_NAME)
                    break
                messages.append({
                    "role": "assistant",
                    "content": f"Thought: {thought_action.thought}\nAction: {thought_action.tool_name}",
                })
                messages.append({
                    "role": "user",
                    "content": f"Error: {'; '.join(issues)}. Available tools: {available_tool_names}",
                })
                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought_action.thought,
                    observation=f"Invalid action: {'; '.join(issues)}",
                ))
                continue

            if thought_action.final_answer:
                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought_action.thought,
                    observation="Final answer reached",
                ))
                return AgentResult(
                    answer=thought_action.final_answer,
                    steps=steps,
                    total_steps=step_num,
                    tools_used=list(set(tools_used)),
                    confidence=self._estimate_confidence(steps),
                )

            # Detect repeat actions
            current_action = (thought_action.tool_name, str(thought_action.tool_arguments))
            if current_action == last_action:
                logger.warning("specialist_repeat_action", specialist=self.SPECIALIST_NAME)
                break
            last_action = current_action

            if thought_action.tool_name and thought_action.tool_arguments is not None:
                tool_call = await self.tools.execute(
                    thought_action.tool_name,
                    thought_action.tool_arguments,
                )
                tools_used.append(thought_action.tool_name)

                import json
                observation = json.dumps(tool_call.result, default=str)[:1500] if tool_call.result else f"Error: {tool_call.error}"

                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought_action.thought,
                    action=tool_call,
                    observation=observation,
                ))

                messages.append({
                    "role": "assistant",
                    "content": f"Thought: {thought_action.thought}\nAction: {thought_action.tool_name}",
                })
                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}",
                })
            else:
                break

        # Compile answer from steps
        answer = self._compile_answer(steps)
        return AgentResult(
            answer=answer,
            steps=steps,
            total_steps=len(steps),
            tools_used=list(set(tools_used)),
            confidence=self._estimate_confidence(steps),
        )

    def _build_messages(self, task: str) -> list[dict[str, str]]:
        """Build the initial prompt for the specialist."""
        import json

        tools_desc = "\n".join(
            f"- {t['name']}: {t['description']}"
            for t in self.tools.list_tools()
        )

        schema = self.context.get("schema_summary", "No schema available")

        # Truncate schema for local LLMs to prevent context overflow
        provider = llm_orchestrator._get_active_provider_name()
        max_ctx = prompt_adapter.get_max_context_tokens(provider)
        schema = truncate_for_context(schema, max_ctx // 3, provider)

        anti_hallucination = (
            "\n\nCRITICAL ANTI-HALLUCINATION RULES:\n"
            "- NEVER invent, fabricate, or assume data values that were not returned by a tool.\n"
            "- ONLY cite specific numbers that appear in tool observations.\n"
            "- If a tool call fails or returns no data, say so — do NOT make up results.\n"
            "- If you don't have enough data to answer, say 'Insufficient data' rather than guessing.\n"
            "- Clearly distinguish between facts from data vs. your interpretations.\n"
            "- When uncertain, state your uncertainty explicitly and lower confidence.\n"
        )

        adapted_prompt = prompt_adapter.adapt_for_structured(
            self.SYSTEM_PROMPT, provider, output_type="thought_action"
        )

        return [
            {
                "role": "system",
                "content": (
                    f"{adapted_prompt}\n\n"
                    f"Available tools:\n{tools_desc}\n\n"
                    f"Dataset ID: {self.dataset_id}\n"
                    f"Schema: {schema}\n"
                    f"Table: {make_view_name(self.dataset_id, 'main')}"
                    f"{anti_hallucination}"
                ),
            },
            {"role": "user", "content": task},
        ]

    def _estimate_confidence(self, steps: list[AgentStep]) -> ConfidenceScore:
        successful = sum(1 for s in steps if s.action and not s.action.error)
        total = max(len(steps), 1)
        score = min(90, max(30, (successful / total) * 80 + 10))
        return ConfidenceScore(
            overall=round(score),
            explanation=f"{self.SPECIALIST_NAME}: {successful}/{total} successful steps",
        )

    def _compile_answer(self, steps: list[AgentStep]) -> str:
        """Compile an answer from incomplete steps."""
        observations = [s.observation for s in steps if s.observation and s.observation != "Final answer reached"]
        if observations:
            return f"Analysis by {self.SPECIALIST_NAME}:\n" + "\n".join(observations[-3:])
        return f"{self.SPECIALIST_NAME} analysis could not be completed."
