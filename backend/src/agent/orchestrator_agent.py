"""Orchestrator agent — decomposes complex questions and delegates to specialists."""

import asyncio
import json
from typing import Any

import structlog
from pydantic import BaseModel, Field

from src.agent.specialists.base import SpecialistAgent
from src.agent.specialists.data_quality_agent import DataQualityAgent
from src.agent.specialists.explanation_agent import ExplanationAgent
from src.agent.specialists.statistical_agent import StatisticalAgent
from src.agent.specialists.verification_agent import VerificationAgent
from src.agent.specialists.visualization_agent import VisualizationAgent
from src.llm.orchestrator import llm_orchestrator
from src.llm.validators import OutputValidator
from src.models.schemas import AgentResult, AgentStep, ConfidenceScore

logger = structlog.get_logger()


class SubTask(BaseModel):
    """A sub-task to delegate to a specialist agent."""
    task_description: str
    specialist: str  # data_quality, statistical, visualization, explanation, verification
    priority: int = 1


class DecompositionResult(BaseModel):
    """Result of question decomposition."""
    sub_tasks: list[SubTask] = Field(default_factory=list)
    reasoning: str = ""


SPECIALIST_MAP: dict[str, type[SpecialistAgent]] = {
    "data_quality": DataQualityAgent,
    "statistical": StatisticalAgent,
    "visualization": VisualizationAgent,
    "explanation": ExplanationAgent,
    "verification": VerificationAgent,
}


class OrchestratorAgent:
    """Orchestrates multi-agent analysis by decomposing questions and coordinating specialists."""

    def __init__(self, dataset_id: str, context: dict | None = None, primary_view: str | None = None):
        self.dataset_id = dataset_id
        self.context = context or {}
        self.primary_view = primary_view

    async def _run_specialist(self, sub_task: SubTask) -> tuple[str, AgentResult | None, str | None]:
        """Run a single specialist agent. Returns (specialist_name, result, error)."""
        specialist_class = SPECIALIST_MAP.get(sub_task.specialist)
        if not specialist_class:
            logger.warning("unknown_specialist", specialist=sub_task.specialist)
            return sub_task.specialist, None, f"Unknown specialist: {sub_task.specialist}"

        try:
            specialist = specialist_class(
                dataset_id=self.dataset_id,
                context=self.context,
            )
            result = await specialist.run(sub_task.task_description)
            return sub_task.specialist, result, None
        except Exception as e:
            logger.error("specialist_failed", specialist=sub_task.specialist, error=str(e))
            return sub_task.specialist, None, str(e)

    async def run(self, question: str) -> AgentResult:
        """Orchestrate multi-agent analysis.

        Steps:
        1. Decompose question into sub-tasks
        2. Execute specialists IN PARALLEL using asyncio.gather
        3. Collect and synthesize results
        4. Verify key findings
        """
        logger.info("orchestrator_start", question=question[:100])

        # Step 1: Decompose
        decomposition = await self._decompose(question)
        logger.info("orchestrator_decomposed", sub_tasks=len(decomposition.sub_tasks))

        if not decomposition.sub_tasks:
            return AgentResult(
                answer="I couldn't determine how to analyze this question. Try rephrasing.",
                steps=[],
                total_steps=0,
                tools_used=[],
            )

        # Step 2: Execute specialists IN PARALLEL
        all_steps: list[AgentStep] = []
        specialist_results: list[tuple[str, AgentResult]] = []
        all_tools: list[str] = []
        step_counter = 0

        # Log delegation steps
        for sub_task in decomposition.sub_tasks:
            step_counter += 1
            all_steps.append(AgentStep(
                step_number=step_counter,
                thought=f"Delegating to {sub_task.specialist}: {sub_task.task_description}",
                observation=f"Assigned to {sub_task.specialist} specialist (running in parallel)",
            ))

        # Run all specialists in parallel
        tasks = [self._run_specialist(sub_task) for sub_task in decomposition.sub_tasks]
        parallel_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect results
        for outcome in parallel_results:
            if isinstance(outcome, Exception):
                step_counter += 1
                all_steps.append(AgentStep(
                    step_number=step_counter,
                    thought=f"Specialist failed with exception: {outcome}",
                    observation=f"Error: {outcome}",
                ))
                continue

            specialist_name, result, error = outcome
            if error:
                step_counter += 1
                all_steps.append(AgentStep(
                    step_number=step_counter,
                    thought=f"{specialist_name} failed: {error}",
                    observation=f"Error: {error}",
                ))
                continue

            if result:
                specialist_results.append((specialist_name, result))
                all_tools.extend(result.tools_used)

                # Record specialist steps
                for s in result.steps:
                    step_counter += 1
                    all_steps.append(AgentStep(
                        step_number=step_counter,
                        thought=f"[{specialist_name}] {s.thought}",
                        action=s.action,
                        observation=s.observation,
                    ))

        # Step 3: Synthesize results
        answer = await self._synthesize(question, specialist_results, decomposition.reasoning)

        # Step 4: Optional verification
        if any(s == "verification" for s, _ in specialist_results):
            pass  # Already included verification
        elif len(specialist_results) >= 2:
            try:
                verifier = VerificationAgent(
                    dataset_id=self.dataset_id,
                    context=self.context,
                )
                verification = await verifier.run(
                    f"Verify the following analysis: {answer[:500]}"
                )
                if verification.answer:
                    answer += f"\n\n**Verification:** {verification.answer}"
                    all_tools.extend(verification.tools_used)
            except Exception:
                pass

        # Aggregate confidence
        confidence = self._aggregate_confidence(specialist_results)

        # Collect charts and data
        charts = []
        data_tables = []
        for _, result in specialist_results:
            charts.extend(result.charts)
            data_tables.extend(result.data_tables)

        return AgentResult(
            answer=answer,
            steps=all_steps,
            total_steps=len(all_steps),
            tools_used=list(set(all_tools)),
            confidence=confidence,
            charts=charts,
            data_tables=data_tables,
        )

    async def _decompose(self, question: str) -> DecompositionResult:
        """Decompose a complex question into specialist sub-tasks."""
        schema = self.context.get("schema_summary", "")
        specialists_list = ", ".join(SPECIALIST_MAP.keys())

        try:
            result = await llm_orchestrator.complete_structured(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You decompose complex data analysis questions into sub-tasks "
                            f"for specialist agents.\n\n"
                            f"Available specialists: {specialists_list}\n\n"
                            f"Each specialist can:\n"
                            f"- data_quality: Analyze nulls, outliers, consistency\n"
                            f"- statistical: Run statistical tests, correlations, comparisons\n"
                            f"- visualization: Create charts and visual analysis\n"
                            f"- explanation: Provide plain-language narratives\n"
                            f"- verification: Cross-check and validate results\n\n"
                            f"Decompose into 2-4 sub-tasks. Assign priority (1=highest)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Dataset schema: {schema}\n\nQuestion: {question}",
                    },
                ],
                response_model=DecompositionResult,
            )

            # Validate decomposition — filter out invalid specialists
            valid_specialists = list(SPECIALIST_MAP.keys())
            is_valid, issues = OutputValidator.validate_decomposition(
                result.sub_tasks, valid_specialists
            )
            if not is_valid:
                logger.warning("decomposition_invalid", issues=issues)
                # Filter to only valid specialists
                result.sub_tasks = [
                    st for st in result.sub_tasks
                    if st.specialist in valid_specialists
                ]
                if not result.sub_tasks:
                    raise ValueError("No valid sub-tasks after filtering")

            return result
        except Exception as e:
            logger.warning("decomposition_failed", error=str(e))
            # Fallback: use statistical + explanation
            return DecompositionResult(
                sub_tasks=[
                    SubTask(task_description=question, specialist="statistical", priority=1),
                    SubTask(task_description=f"Explain the results of: {question}", specialist="explanation", priority=2),
                ],
                reasoning="Fallback decomposition: statistical analysis + explanation",
            )

    async def _synthesize(
        self,
        question: str,
        specialist_results: list[tuple[str, AgentResult]],
        decomposition_reasoning: str,
    ) -> str:
        """Synthesize specialist results into a coherent answer."""
        findings = "\n\n".join(
            f"**{name} specialist:**\n{result.answer}"
            for name, result in specialist_results
            if result.answer
        )

        if not findings:
            return "The analysis could not be completed. Please try a simpler question."

        synthesis_prompt = """\
You are a team of 5 data analysts who have each independently analyzed this data. \
Now synthesize ALL findings into one comprehensive report that goes DEEPER than \
any single human could.

FORMAT:
**Key Findings** (3-5 bullets — lead with the most important insight)
- Each bullet: specific number + context + "so what" interpretation
- Include findings the user DIDN'T ask about but SHOULD know

**Deep Analysis** (2-3 paragraphs)
- Weave together findings from all specialists
- Connect data quality issues to statistical conclusions
- Identify hidden patterns and unexpected correlations discovered
- Note concentration risks, anomalies, or suspicious patterns

**Data Integrity & Risks** (if any issues found)
- Fraud indicators, impossible values, suspicious patterns
- Data quality issues that could mislead decisions

**Proactive Insights** (things the user didn't ask but should know)
- Unexpected correlations or patterns
- Recommendations for deeper investigation

**Methodology** (brief)
- What analyses were run, which tools used

RULES:
- Use specific numbers. NEVER say "significant" without a p-value or effect size.
- If findings contradict common assumptions, call it out PROMINENTLY.
- Flag what you're NOT confident about.
- Be honest about limitations — what CAN'T this data tell us?

ANTI-HALLUCINATION:
- ONLY include numbers and facts that appear in the specialist findings above.
- NEVER invent data points, percentages, or statistics not in the specialist reports.
- If a specialist reported an error or no results, acknowledge it — don't fill the gap with guesses.
- Clearly label interpretations as interpretations, not facts.
- If the data is insufficient to draw a conclusion, say so explicitly.
"""

        try:
            response = await llm_orchestrator.complete(
                messages=[
                    {"role": "system", "content": synthesis_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n\n"
                            f"Specialist findings:\n{findings}"
                        ),
                    },
                ],
                max_tokens=2000,
            )
            return response.content
        except Exception:
            return findings

    def _aggregate_confidence(
        self, specialist_results: list[tuple[str, AgentResult]]
    ) -> ConfidenceScore:
        """Aggregate confidence scores from multiple specialists."""
        if not specialist_results:
            return ConfidenceScore(overall=30, explanation="No specialist results")

        scores = [
            r.confidence.overall for _, r in specialist_results
            if r.confidence
        ]

        if not scores:
            return ConfidenceScore(overall=50, explanation="No confidence scores from specialists")

        avg_score = sum(scores) / len(scores)
        # Boost for multiple agreeing specialists
        if len(scores) >= 3:
            avg_score = min(avg_score + 5, 95)

        specialists_used = [name for name, _ in specialist_results]

        return ConfidenceScore(
            overall=round(avg_score),
            explanation=f"Aggregated from {len(scores)} specialists: {', '.join(specialists_used)}",
        )
