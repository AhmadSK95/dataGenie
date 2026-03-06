"""ReAct agent — core reasoning loop for complex multi-step analysis."""

import json
from typing import Any

import structlog

from src.agent.tools import ToolRegistry, tool_registry
from src.storage.duckdb_manager import make_view_name
from src.core.exceptions import AgentError
from src.llm.orchestrator import llm_orchestrator
from src.llm.prompt_adapter import prompt_adapter
from src.llm.validators import OutputValidator
from src.llm.prompts import REACT_SYSTEM_PROMPT
from src.models.schemas import (
    AgentResult,
    AgentStep,
    ChartSpec,
    ConfidenceScore,
    ThoughtAction,
    ToolCall,
)

logger = structlog.get_logger()

MAX_STEPS = 10


class ReactAgent:
    """ReAct (Reason + Act) agent for complex analytical queries.

    Manual implementation — no framework. Full control and debuggability.
    """

    def __init__(
        self,
        dataset_id: str,
        context: dict | None = None,
        tools: ToolRegistry | None = None,
        max_steps: int = MAX_STEPS,
        primary_view: str | None = None,
    ):
        self.dataset_id = dataset_id
        self.context = context or {}
        self.tools = tools or tool_registry
        self.max_steps = max_steps
        self.primary_view = primary_view or make_view_name(dataset_id, "main")

    async def run(self, question: str) -> AgentResult:
        """Execute the ReAct loop to answer a complex question.

        Loop:
        1. Think about what to do next
        2. Choose a tool and arguments
        3. Execute the tool
        4. Observe the result
        5. Repeat until final answer or max steps
        """
        logger.info("agent_start", question=question[:100])

        steps: list[AgentStep] = []
        tools_used: list[str] = []
        charts: list[ChartSpec] = []
        data_tables: list[list[dict]] = []

        # Build initial context
        messages = self._build_initial_messages(question)

        available_tool_names = [t["name"] for t in self.tools.list_tools()]
        invalid_tool_count = 0
        last_action = None

        for step_num in range(1, self.max_steps + 1):
            logger.info("agent_step", step=step_num)

            # Get thought + action from LLM
            try:
                thought_action = await llm_orchestrator.complete_structured(
                    messages=messages,
                    response_model=ThoughtAction,
                    temperature=0.0,
                )
            except Exception as e:
                logger.error("agent_llm_failed", step=step_num, error=str(e))
                break

            # Validate thought action
            is_valid, issues = OutputValidator.validate_thought_action(
                thought_action, available_tool_names
            )
            if not is_valid and thought_action.tool_name:
                invalid_tool_count += 1
                logger.warning(
                    "agent_invalid_action",
                    step=step_num,
                    issues=issues,
                    invalid_count=invalid_tool_count,
                )
                if invalid_tool_count >= 3:
                    logger.error("agent_too_many_invalid_tools", count=invalid_tool_count)
                    break
                # Inject corrective message instead of executing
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

            # Check for final answer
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
                    confidence=self._estimate_confidence(steps, tools_used),
                    charts=charts,
                    data_tables=data_tables,
                )

            # Detect repeat actions
            current_action = (thought_action.tool_name, str(thought_action.tool_arguments))
            if current_action == last_action:
                logger.warning("agent_repeat_action", action=current_action)
                break
            last_action = current_action

            # Execute tool
            if thought_action.tool_name and thought_action.tool_arguments is not None:
                tool_call = await self.tools.execute(
                    thought_action.tool_name,
                    thought_action.tool_arguments,
                )
                tools_used.append(thought_action.tool_name)

                # Extract charts and data tables from tool results
                if tool_call.result and thought_action.tool_name == "generate_chart":
                    try:
                        chart_data = thought_action.tool_arguments
                        charts.append(ChartSpec(
                            chart_type=chart_data.get("chart_type", "bar"),
                            x_column=chart_data.get("x_column"),
                            y_column=chart_data.get("y_column"),
                            title=chart_data.get("title", ""),
                            data=chart_data.get("data", []),
                        ))
                    except Exception:
                        pass

                if tool_call.result and thought_action.tool_name == "execute_sql":
                    try:
                        rows = tool_call.result.get("rows", [])
                        if rows:
                            data_tables.append(rows[:50])
                    except (AttributeError, TypeError):
                        pass

                observation = self._format_observation(tool_call)

                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought_action.thought,
                    action=tool_call,
                    observation=observation,
                ))

                # Append observation to messages for next iteration
                messages.append({
                    "role": "assistant",
                    "content": f"Thought: {thought_action.thought}\nAction: {thought_action.tool_name}({json.dumps(thought_action.tool_arguments, default=str)})",
                })
                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}",
                })
            else:
                # No tool or final answer — something went wrong
                steps.append(AgentStep(
                    step_number=step_num,
                    thought=thought_action.thought,
                    observation="No action taken",
                ))
                break

        # Max steps reached without final answer — synthesize from what we have
        logger.warning("agent_max_steps_reached", steps=len(steps))
        answer = await self._synthesize_answer(question, steps)

        return AgentResult(
            answer=answer,
            steps=steps,
            total_steps=len(steps),
            tools_used=list(set(tools_used)),
            confidence=self._estimate_confidence(steps, tools_used),
            charts=charts,
            data_tables=data_tables,
        )

    def _build_initial_messages(self, question: str) -> list[dict[str, str]]:
        """Build the initial message context for the agent."""
        tools_description = "\n".join(
            f"- **{t['name']}**: {t['description']}\n  Parameters: {json.dumps(t['parameters'])}"
            for t in self.tools.list_tools()
        )

        schema_summary = self.context.get("schema_summary", "No schema available")
        dataset_id = self.dataset_id

        system_msg = (
            f"{REACT_SYSTEM_PROMPT}\n\n"
            f"## Available Tools\n{tools_description}\n\n"
            f"## Dataset Context\n"
            f"Dataset ID: {dataset_id}\n"
            f"Schema: {schema_summary}\n"
            f"Use table name '{self.primary_view}' for SQL queries.\n\n"
            f"## Response Format\n"
            f"For each step, provide:\n"
            f"- thought: Your reasoning\n"
            f"- tool_name: Tool to use (or null if providing final_answer)\n"
            f"- tool_arguments: Dict of arguments for the tool\n"
            f"- final_answer: Your complete answer (only when done analyzing)"
        )

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"Question: {question}"},
        ]

    def _format_observation(self, tool_call: ToolCall) -> str:
        """Format a tool result as a readable observation."""
        if tool_call.error:
            return f"Error: {tool_call.error}"

        result = tool_call.result
        if isinstance(result, dict):
            # Truncate large results
            result_str = json.dumps(result, default=str)
            if len(result_str) > 2000:
                # Summarize large SQL results
                if "rows" in result and "row_count" in result:
                    summary = {
                        "columns": result.get("columns", []),
                        "row_count": result.get("row_count", 0),
                        "sample_rows": result.get("rows", [])[:5],
                    }
                    return json.dumps(summary, default=str)
                return result_str[:2000] + "... [truncated]"
            return result_str
        return str(result)[:2000]

    def _estimate_confidence(self, steps: list[AgentStep], tools_used: list[str]) -> ConfidenceScore:
        """Estimate confidence based on agent execution."""
        # More steps with successful tool calls = higher confidence
        successful_steps = sum(
            1 for s in steps
            if s.action and not s.action.error
        )
        failed_steps = sum(
            1 for s in steps
            if s.action and s.action.error
        )

        total_steps = len(steps)
        if total_steps == 0:
            return ConfidenceScore(overall=30, explanation="No analysis performed")

        success_rate = successful_steps / max(total_steps, 1)
        tool_variety = len(set(tools_used))

        # Base score from success rate
        score = success_rate * 70

        # Bonus for using multiple tools (cross-validation)
        if tool_variety >= 3:
            score += 15
        elif tool_variety >= 2:
            score += 10

        # Penalty for failures
        score -= failed_steps * 5

        score = max(20, min(95, score))

        return ConfidenceScore(
            overall=round(score),
            data_quality_factor=round(success_rate, 3),
            method_fit_factor=round(min(tool_variety / 3, 1.0), 3),
            sample_size_factor=round(min(total_steps / 3, 1.0), 3),
            explanation=f"Agent analysis: {successful_steps}/{total_steps} successful steps, {tool_variety} tools used",
        )

    async def _synthesize_answer(self, question: str, steps: list[AgentStep]) -> str:
        """Synthesize a final answer from incomplete agent execution."""
        observations = "\n".join(
            f"Step {s.step_number}: {s.thought}\nResult: {s.observation}"
            for s in steps if s.observation
        )

        try:
            response = await llm_orchestrator.complete(
                messages=[
                    {
                        "role": "system",
                        "content": "Synthesize a clear answer from the analysis steps below. "
                        "Use specific numbers from the observations. Note limitations.",
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nAnalysis steps:\n{observations}",
                    },
                ],
                max_tokens=1000,
            )
            return response.content
        except Exception:
            return "Analysis was incomplete. Please try rephrasing your question or breaking it into smaller parts."
