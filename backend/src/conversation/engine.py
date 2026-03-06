"""Conversation engine — translates natural language to analytics and assembles rich responses."""

import json
from datetime import datetime, timezone

import structlog
from uuid_extensions import uuid7str

from src.analytics.chart_generator import chart_generator
from src.analytics.sql_executor import sql_executor
from src.analytics.stats_engine import stats_engine
from src.core.config import settings
from src.core.exceptions import SQLExecutionError
from src.explainability.confidence import compute_confidence
from src.llm.orchestrator import llm_orchestrator
from src.llm.prompt_adapter import prompt_adapter
from src.llm.token_counter import truncate_for_context
from src.llm.validators import OutputValidator
from src.llm.prompts import (
    ANOMALY_DETECTION_PROMPT,
    CROSS_TABLE_PROMPT,
    FOLLOW_UP_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    QUERY_PLANNING_PROMPT,
    RESULT_SUMMARY_PROMPT,
    SEGMENTATION_PROMPT,
    TREND_ANALYSIS_PROMPT,
)
from src.models.schemas import (
    ChatMessage,
    ChartSpec,
    ColumnUsage,
    ConfidenceScore,
    DatasetProfile,
    IntentResult,
    QueryPlan,
    ReasoningTrace,
    SemanticModel,
)
from src.storage.duckdb_manager import duckdb_manager, make_view_name
from src.storage.metadata_db import get_db

logger = structlog.get_logger()

# Maximum conversation turns to include in context
MAX_HISTORY_TURNS = 10


class ConversationEngine:
    """Core engine: takes a user message + dataset context, returns a rich analytical response."""

    def _get_primary_view(self, dataset_id: str) -> str:
        """Get the primary view name for a dataset.

        Prefers '_main' view; falls back to first available view.
        """
        main_view = make_view_name(dataset_id, "main")
        if duckdb_manager.view_exists(main_view):
            return main_view
        views = duckdb_manager.list_views_for_dataset(dataset_id)
        # Filter to only sanitized views (ignore old hyphenated ones)
        safe_prefix = f"ds_{dataset_id.replace('-', '_')}_"
        sanitized = [v for v in views if v.startswith(safe_prefix)]
        if sanitized:
            return sanitized[0]
        if views:
            return views[0]
        return main_view  # fallback, will error at query time

    async def process_message(
        self,
        session_id: str,
        dataset_id: str,
        user_message: str,
    ) -> ChatMessage:
        """Process a user message and generate a full response.

        Steps:
        1. Assemble context (schema, profile, conversation history)
        2. Classify intent
        3. Route to handler (query, explain, suggest, trend, anomaly, etc.)
        4. Optionally route complex queries through the agent system
        5. Assemble and return rich response
        """
        logger.info("conversation_start", session_id=session_id, message=user_message[:100])

        # Load dataset context
        context = await self._load_context(dataset_id, session_id)

        # Step 1: Classify intent
        intent = await self._classify_intent(user_message, context)
        logger.info("intent_classified", intent=intent.intent, confidence=intent.confidence)

        # Step 2: Route to handler
        # All analytical intents go through the OrchestratorAgent for deep analysis.
        # Non-analytical intents keep their existing handlers.
        if intent.intent in ("query", "trend_analysis", "anomaly_detection",
                              "segmentation", "cross_table_query"):
            response = await self._handle_with_orchestrator(user_message, context, dataset_id)
        elif intent.intent == "explain_dataset":
            response = await self._handle_explain_dataset(context)
        elif intent.intent == "explain_column":
            response = await self._handle_explain_column(intent.target_column, context)
        elif intent.intent == "suggest_questions":
            response = await self._handle_suggest_questions(context)
        elif intent.intent == "clarify":
            response = await self._handle_clarify(intent.clarification_needed or user_message, context)
        else:
            response = await self._handle_general(user_message, context)

        # Save to database
        self._save_message(session_id, "user", user_message)
        msg_id = self._save_message(
            session_id, "assistant", response["content"],
            chart=response.get("chart"),
            plotly_spec=response.get("plotly_spec"),
            additional_charts=response.get("additional_charts"),
            result_table=response.get("result_table"),
            confidence=response.get("confidence"),
            reasoning=response.get("reasoning"),
            sql_query=response.get("sql_query"),
            follow_ups=response.get("follow_up_questions"),
        )

        return ChatMessage(
            id=msg_id,
            role="assistant",
            content=response["content"],
            chart=response.get("chart"),
            plotly_spec=response.get("plotly_spec"),
            additional_charts=response.get("additional_charts", []),
            result_table=response.get("result_table"),
            confidence=response.get("confidence"),
            reasoning=response.get("reasoning"),
            follow_up_questions=response.get("follow_up_questions", []),
            created_at=datetime.now(timezone.utc),
        )

    async def _handle_with_orchestrator(self, message: str, context: dict, dataset_id: str) -> dict:
        """Route analytical queries through the OrchestratorAgent for deep multi-specialist analysis."""
        try:
            from src.agent.orchestrator_agent import OrchestratorAgent

            primary_view = self._get_primary_view(dataset_id)
            agent = OrchestratorAgent(
                dataset_id=dataset_id,
                context=context,
                primary_view=primary_view,
            )
            result = await agent.run(message)

            # Extract ALL charts (not just first)
            charts = result.charts or []
            primary_chart = charts[0] if charts else None

            # Generate plotly_specs for all charts
            plotly_specs = []
            for chart_item in charts:
                spec = chart_generator.generate(chart_item, chart_item.data)
                plotly_specs.append(spec)

            # Build rich reasoning from agent steps
            reasoning = ReasoningTrace(
                question_interpretation=f"Analyzed in {result.total_steps} steps using {len(result.tools_used)} tools",
                data_selected=[],
                method_chosen="orchestrated_analysis",
                method_justification=f"Specialists used: {', '.join(result.tools_used)}",
                computation_description="\n".join(
                    f"Step {s.step_number}: {s.thought}" for s in result.steps
                ),
                assumptions=[],
                limitations=[],
                sql_query=None,
                agent_steps=result.steps,
                specialist_reports=[
                    {"specialist": name, "findings": r.answer}
                    for name, r in []  # Will be populated in Phase 6 if needed
                ],
                data_quality_notes=[],
                statistical_findings=[],
            )

            follow_ups = await self._generate_follow_ups(message, result.answer, context)

            return {
                "content": result.answer,
                "chart": primary_chart,
                "plotly_spec": plotly_specs[0] if plotly_specs else None,
                "additional_charts": plotly_specs[1:] if len(plotly_specs) > 1 else [],
                "result_table": result.data_tables[0] if result.data_tables else None,
                "confidence": result.confidence,
                "reasoning": reasoning,
                "sql_query": None,
                "follow_up_questions": follow_ups,
            }
        except Exception as e:
            logger.warning("orchestrator_failed", error=str(e))
            # Fallback to direct query path
            return await self._handle_query(message, context, dataset_id)

    async def _route_query(self, message: str, context: dict, dataset_id: str) -> dict:
        """Route query through direct path or agent system based on complexity."""
        try:
            from src.agent.complexity_router import complexity_router
            assessment = await complexity_router.assess(message, context)
            logger.info("complexity_assessed", is_complex=assessment.is_complex, reasoning=assessment.reasoning)

            if assessment.is_complex:
                return await self._handle_complex_query(message, context, dataset_id, assessment)
        except ImportError:
            logger.debug("agent_system_not_available")
        except Exception as e:
            logger.warning("complexity_assessment_failed", error=str(e))

        return await self._handle_query(message, context, dataset_id)

    async def _handle_complex_query(self, message: str, context: dict, dataset_id: str, assessment) -> dict:
        """Handle complex queries using the ReAct agent."""
        try:
            from src.agent.react_agent import ReactAgent

            primary_view = self._get_primary_view(dataset_id)
            agent = ReactAgent(dataset_id=dataset_id, context=context, primary_view=primary_view)
            result = await agent.run(message)

            # Build response from agent result
            charts = result.charts if result.charts else None
            chart = charts[0] if charts else None

            reasoning = ReasoningTrace(
                question_interpretation=f"Complex query analyzed in {result.total_steps} steps",
                data_selected=[],
                method_chosen="agentic_react",
                method_justification=f"Multi-step analysis using tools: {', '.join(result.tools_used)}",
                computation_description="\n".join(
                    f"Step {s.step_number}: {s.thought}" for s in result.steps
                ),
                assumptions=["Agent-based multi-step analysis"],
                limitations=["Results depend on tool chain accuracy"],
            )

            follow_ups = await self._generate_follow_ups(message, result.answer, context)

            return {
                "content": result.answer,
                "chart": chart,
                "result_table": result.data_tables[0] if result.data_tables else None,
                "confidence": result.confidence,
                "reasoning": reasoning,
                "follow_up_questions": follow_ups,
            }
        except Exception as e:
            logger.warning("agent_execution_failed", error=str(e))
            # Fall back to direct query path
            return await self._handle_query(message, context, dataset_id)

    async def _classify_intent(self, message: str, context: dict) -> IntentResult:
        """Classify the user's intent using LLM."""
        schema_summary = context.get("schema_summary", "No schema available")

        provider = llm_orchestrator._get_active_provider_name()
        adapted_prompt = prompt_adapter.adapt_for_structured(
            INTENT_CLASSIFICATION_PROMPT, provider
        )

        try:
            result = await llm_orchestrator.complete_structured(
                messages=[
                    {"role": "system", "content": adapted_prompt},
                    {
                        "role": "user",
                        "content": f"Dataset columns: {schema_summary}\n\nUser message: {message}",
                    },
                ],
                response_model=IntentResult,
            )
            # Validate intent quality
            is_valid, issues = OutputValidator.validate_intent(result)
            if not is_valid:
                logger.warning("intent_low_confidence", issues=issues, intent=result.intent)
            return result
        except Exception as e:
            logger.warning("intent_classification_failed", error=str(e))
            # Default to query intent
            return IntentResult(intent="query", confidence=0.5)

    async def _handle_query(self, message: str, context: dict, dataset_id: str) -> dict:
        """Handle analytical queries: generate SQL, execute, summarize, chart."""
        view_name = self._get_primary_view(dataset_id)

        # Generate query plan with graceful degradation
        try:
            plan = await self._generate_query_plan(message, context, view_name)

            # Validate the plan
            schema_columns = [
                col_name
                for col_name in context.get("schema_summary", "").replace(",", " ").split()
                if col_name.strip()
            ]
            # Try to get column names from profile if available
            profile = context.get("profile")
            if profile and hasattr(profile, "columns"):
                schema_columns = [c.name for c in profile.columns]

            is_valid, issues = OutputValidator.validate_query_plan(
                plan, schema_columns, view_name
            )
            if not is_valid:
                logger.warning("query_plan_invalid", issues=issues)
                # Retry once with the original method — sometimes minor issues
                # (like missing interpretation) don't prevent execution
                if "SQL is empty or too short" in str(issues):
                    return {
                        "content": "I couldn't generate a valid query for this question. Try rephrasing with specific column names.",
                        "chart": None,
                        "plotly_spec": None,
                        "additional_charts": [],
                        "result_table": None,
                        "confidence": ConfidenceScore(overall=20, explanation="Query plan generation produced invalid SQL"),
                        "reasoning": None,
                        "sql_query": None,
                        "follow_up_questions": [],
                    }
        except Exception as e:
            logger.error("query_plan_generation_failed", error=str(e))
            return {
                "content": "I couldn't generate a query for this question. Try rephrasing with specific column names.",
                "chart": None,
                "plotly_spec": None,
                "additional_charts": [],
                "result_table": None,
                "confidence": ConfidenceScore(overall=20, explanation="Query plan generation failed"),
                "reasoning": None,
                "sql_query": None,
                "follow_up_questions": [],
            }

        # Execute SQL
        try:
            is_valid, error = sql_executor.validate_sql(plan.sql, view_name)
            if not is_valid:
                # Try to fix SQL
                plan = await self._fix_sql(plan, error, context, view_name)

            result = sql_executor.execute(plan.sql)
        except SQLExecutionError as e:
            # One retry with error feedback to LLM
            try:
                plan = await self._fix_sql(plan, str(e), context, view_name)
                result = sql_executor.execute(plan.sql)
            except SQLExecutionError as e2:
                return {
                    "content": f"I couldn't execute this query. Error: {e2}\n\n"
                    f"SQL attempted:\n```sql\n{plan.sql}\n```\n\n"
                    "Try rephrasing your question.",
                    "confidence": ConfidenceScore(overall=0, explanation="Query execution failed"),
                    "reasoning": ReasoningTrace(
                        question_interpretation=plan.interpretation,
                        data_selected=plan.columns_used,
                        method_chosen=plan.method,
                        method_justification=plan.method_rationale,
                        computation_description=f"SQL failed: {e2}",
                        assumptions=plan.assumptions,
                        limitations=plan.limitations + ["Query execution failed"],
                        sql_query=plan.sql,
                    ),
                }

        # Generate natural language summary
        summary = await self._summarize_results(message, plan, result)

        # Generate chart if specified
        chart = None
        plotly_spec = None
        if plan.visualization:
            chart = plan.visualization.model_copy()
            chart.data = result["rows"]
            plotly_spec = chart_generator.generate(chart, result["rows"])

        # Compute confidence
        total_rows = sql_executor.get_row_count(view_name)
        profile = context.get("profile")
        quality_score = profile.quality_score if profile else 80.0
        null_count = sum(
            c.null_count for c in (profile.columns if profile else [])
            if c.name in [cu.name for cu in plan.columns_used]
        )

        confidence = compute_confidence(
            method=plan.method,
            total_rows=total_rows,
            result_rows=result["row_count"],
            null_count=null_count,
            data_quality_score=quality_score,
        )

        # Build reasoning trace
        reasoning = ReasoningTrace(
            question_interpretation=plan.interpretation,
            data_selected=plan.columns_used,
            method_chosen=plan.method,
            method_justification=plan.method_rationale,
            computation_description=f"Executed SQL query returning {result['row_count']} rows",
            assumptions=plan.assumptions,
            limitations=plan.limitations,
            sql_query=plan.sql,
        )

        # Generate follow-up questions
        follow_ups = await self._generate_follow_ups(message, summary, context)

        return {
            "content": summary,
            "chart": chart,
            "plotly_spec": plotly_spec,
            "result_table": result["rows"][:200],  # Limit to 50 rows for display
            "confidence": confidence,
            "reasoning": reasoning,
            "sql_query": plan.sql,
            "follow_up_questions": follow_ups,
        }

    # === New Phase 2 Intent Handlers ===

    async def _handle_trend_analysis(self, message: str, context: dict, dataset_id: str) -> dict:
        """Handle trend analysis queries using stats_engine.trend_analysis()."""
        view_name = self._get_primary_view(dataset_id)

        # Generate a query plan to get time series data
        plan = await self._generate_query_plan(message, context, view_name)

        try:
            result = sql_executor.execute(plan.sql)
        except SQLExecutionError:
            return await self._handle_query(message, context, dataset_id)

        # Extract numeric values for trend analysis
        if not result["rows"]:
            return {"content": "No data available for trend analysis.", "chart": None, "plotly_spec": None, "additional_charts": [], "result_table": None, "confidence": None, "reasoning": None, "sql_query": None, "follow_up_questions": []}

        # Find numeric column for trend
        numeric_col = None
        for col in result["columns"]:
            sample = result["rows"][0].get(col)
            if isinstance(sample, (int, float)):
                numeric_col = col
                break

        if not numeric_col:
            return await self._handle_query(message, context, dataset_id)

        values = [row.get(numeric_col) for row in result["rows"]]
        trend_result = stats_engine.trend_analysis(values)

        if "error" in trend_result:
            return await self._handle_query(message, context, dataset_id)

        # Summarize with LLM
        summary_data = json.dumps({
            "query_results": result["rows"][:20],
            "trend_analysis": trend_result,
        }, default=str)

        summary = await llm_orchestrator.complete(
            messages=[
                {"role": "system", "content": TREND_ANALYSIS_PROMPT},
                {"role": "user", "content": f"Question: {message}\nAnalysis:\n{summary_data}"},
            ],
        )

        # Build chart
        chart = ChartSpec(
            chart_type="line",
            x_column=result["columns"][0] if result["columns"] else None,
            y_column=numeric_col,
            title=f"Trend Analysis: {numeric_col}",
            data=result["rows"],
        )

        total_rows = sql_executor.get_row_count(view_name)
        confidence = compute_confidence(
            method="trend_linear",
            total_rows=total_rows,
            result_rows=result["row_count"],
            null_count=0,
            data_quality_score=context.get("profile", DatasetProfile(dataset_id=dataset_id, row_count=0, column_count=0, table_count=1, completeness=100, quality_score=80)).quality_score,
        )

        follow_ups = await self._generate_follow_ups(message, summary.content, context)

        return {
            "content": summary.content,
            "chart": chart,
            "result_table": result["rows"][:200],
            "confidence": confidence,
            "reasoning": ReasoningTrace(
                question_interpretation=plan.interpretation,
                data_selected=plan.columns_used,
                method_chosen="trend_linear",
                method_justification="Time series trend analysis with linear fit and change point detection",
                computation_description=f"Trend: {trend_result['direction']}, R²={trend_result['r_squared']:.3f}",
                assumptions=plan.assumptions,
                limitations=plan.limitations,
                sql_query=plan.sql,
            ),
            "sql_query": plan.sql,
            "follow_up_questions": follow_ups,
        }

    async def _handle_anomaly_detection(self, message: str, context: dict, dataset_id: str) -> dict:
        """Handle anomaly detection queries."""
        view_name = self._get_primary_view(dataset_id)

        plan = await self._generate_query_plan(message, context, view_name)

        try:
            result = sql_executor.execute(plan.sql)
        except SQLExecutionError:
            return await self._handle_query(message, context, dataset_id)

        if not result["rows"]:
            return {"content": "No data available for anomaly detection.", "chart": None, "plotly_spec": None, "additional_charts": [], "result_table": None, "confidence": None, "reasoning": None, "sql_query": None, "follow_up_questions": []}

        # Find numeric columns for anomaly detection
        numeric_cols = []
        for col in result["columns"]:
            sample = result["rows"][0].get(col)
            if isinstance(sample, (int, float)):
                numeric_cols.append(col)

        if not numeric_cols:
            return await self._handle_query(message, context, dataset_id)

        # Run anomaly detection on each numeric column
        anomaly_results = {}
        for col in numeric_cols[:5]:  # Limit to 5 columns
            values = [row.get(col) for row in result["rows"]]
            anomaly_results[col] = stats_engine.detect_anomalies(values, method="iqr")

        # Summarize with LLM
        summary_data = json.dumps(anomaly_results, default=str)
        summary = await llm_orchestrator.complete(
            messages=[
                {"role": "system", "content": ANOMALY_DETECTION_PROMPT},
                {"role": "user", "content": f"Question: {message}\nAnomaly analysis:\n{summary_data}"},
            ],
        )

        total_rows = sql_executor.get_row_count(view_name)
        confidence = compute_confidence(
            method="anomaly_iqr",
            total_rows=total_rows,
            result_rows=result["row_count"],
            null_count=0,
            data_quality_score=context.get("profile", DatasetProfile(dataset_id=dataset_id, row_count=0, column_count=0, table_count=1, completeness=100, quality_score=80)).quality_score,
        )

        follow_ups = await self._generate_follow_ups(message, summary.content, context)

        return {
            "content": summary.content,
            "result_table": result["rows"][:200],
            "confidence": confidence,
            "reasoning": ReasoningTrace(
                question_interpretation=plan.interpretation,
                data_selected=plan.columns_used,
                method_chosen="anomaly_iqr",
                method_justification="IQR-based anomaly detection on numeric columns",
                computation_description=f"Analyzed {len(numeric_cols)} columns for anomalies",
                assumptions=plan.assumptions,
                limitations=plan.limitations,
                sql_query=plan.sql,
            ),
            "sql_query": plan.sql,
            "follow_up_questions": follow_ups,
        }

    async def _handle_segmentation(self, message: str, context: dict, dataset_id: str) -> dict:
        """Handle segmentation/clustering queries."""
        view_name = self._get_primary_view(dataset_id)

        plan = await self._generate_query_plan(message, context, view_name)

        try:
            result = sql_executor.execute(plan.sql)
        except SQLExecutionError:
            return await self._handle_query(message, context, dataset_id)

        if not result["rows"] or len(result["rows"]) < 5:
            return {"content": "Not enough data for segmentation (need at least 5 rows).", "chart": None, "plotly_spec": None, "additional_charts": [], "result_table": None, "confidence": None, "reasoning": None, "sql_query": None, "follow_up_questions": []}

        # Collect numeric columns for clustering
        numeric_cols = []
        for col in result["columns"]:
            sample = result["rows"][0].get(col)
            if isinstance(sample, (int, float)):
                numeric_cols.append(col)

        if len(numeric_cols) < 1:
            return await self._handle_query(message, context, dataset_id)

        # Prepare data matrix
        data_matrix = []
        for row in result["rows"]:
            vals = [float(row.get(col, 0) or 0) for col in numeric_cols]
            data_matrix.append(vals)

        # Determine optimal cluster count (2-5)
        n_clusters = min(max(2, len(data_matrix) // 10), 5)
        cluster_result = stats_engine.kmeans_clustering(data_matrix, n_clusters=n_clusters)

        if "error" in cluster_result:
            return await self._handle_query(message, context, dataset_id)

        # Summarize with LLM
        summary_data = json.dumps({
            "clustering": cluster_result,
            "features_used": numeric_cols,
            "sample_data": result["rows"][:10],
        }, default=str)

        summary = await llm_orchestrator.complete(
            messages=[
                {"role": "system", "content": SEGMENTATION_PROMPT},
                {"role": "user", "content": f"Question: {message}\nSegmentation results:\n{summary_data}"},
            ],
        )

        total_rows = sql_executor.get_row_count(view_name)
        confidence = compute_confidence(
            method="segmentation_kmeans",
            total_rows=total_rows,
            result_rows=result["row_count"],
            null_count=0,
            data_quality_score=context.get("profile", DatasetProfile(dataset_id=dataset_id, row_count=0, column_count=0, table_count=1, completeness=100, quality_score=80)).quality_score,
        )

        follow_ups = await self._generate_follow_ups(message, summary.content, context)

        return {
            "content": summary.content,
            "result_table": result["rows"][:200],
            "confidence": confidence,
            "reasoning": ReasoningTrace(
                question_interpretation=plan.interpretation,
                data_selected=plan.columns_used,
                method_chosen="segmentation_kmeans",
                method_justification=f"K-Means clustering with {n_clusters} clusters on {len(numeric_cols)} features",
                computation_description=f"Silhouette score: {cluster_result.get('silhouette_score', 'N/A')}",
                assumptions=plan.assumptions + ["Features are numeric and meaningful for clustering"],
                limitations=plan.limitations + ["K-means assumes spherical clusters"],
                sql_query=plan.sql,
            ),
            "sql_query": plan.sql,
            "follow_up_questions": follow_ups,
        }

    async def _handle_cross_table(self, message: str, context: dict, dataset_id: str) -> dict:
        """Handle cross-table JOIN queries across multi-sheet/multi-table datasets."""
        # Get all views for this dataset
        views = duckdb_manager.list_views_for_dataset(dataset_id)

        if len(views) < 2:
            # Fall back to regular query if only one table
            return await self._handle_query(message, context, dataset_id)

        # Build schema info for all tables
        table_schemas = {}
        for view in views:
            try:
                schema = duckdb_manager.get_table_schema(view)
                table_schemas[view] = schema
            except Exception:
                continue

        schema_description = "\n".join(
            f"Table: {name}\n  Columns: {', '.join(c['name'] + ' (' + c['type'] + ')' for c in cols)}"
            for name, cols in table_schemas.items()
        )

        # Generate cross-table query using LLM
        cross_table_prompt = (
            f"Available tables:\n{schema_description}\n\n"
            f"User question: {message}"
        )

        plan = await llm_orchestrator.complete_structured(
            messages=[
                {"role": "system", "content": CROSS_TABLE_PROMPT + "\n\n" + QUERY_PLANNING_PROMPT},
                {"role": "user", "content": cross_table_prompt},
            ],
            response_model=QueryPlan,
        )

        try:
            result = sql_executor.execute(plan.sql)
        except SQLExecutionError as e:
            return {
                "content": f"Cross-table query failed: {e}\n\nAvailable tables: {', '.join(views)}",
                "confidence": ConfidenceScore(overall=0, explanation="Cross-table query failed"),
            }

        summary = await self._summarize_results(message, plan, result)
        follow_ups = await self._generate_follow_ups(message, summary, context)

        total_rows = max(1, sum(
            sql_executor.get_row_count(v) for v in views
        ))

        confidence = compute_confidence(
            method="cross_table_join",
            total_rows=total_rows,
            result_rows=result["row_count"],
            null_count=0,
            data_quality_score=context.get("profile", DatasetProfile(dataset_id=dataset_id, row_count=0, column_count=0, table_count=len(views), completeness=100, quality_score=80)).quality_score,
        )

        chart = None
        if plan.visualization:
            chart = plan.visualization.model_copy()
            chart.data = result["rows"]

        return {
            "content": summary,
            "chart": chart,
            "result_table": result["rows"][:200],
            "confidence": confidence,
            "reasoning": ReasoningTrace(
                question_interpretation=plan.interpretation,
                data_selected=plan.columns_used,
                method_chosen="cross_table_join",
                method_justification=f"JOIN across {len(views)} tables",
                computation_description=f"Cross-table query returned {result['row_count']} rows",
                assumptions=plan.assumptions,
                limitations=plan.limitations,
                sql_query=plan.sql,
            ),
            "sql_query": plan.sql,
            "follow_up_questions": follow_ups,
        }

    # === Existing handlers ===

    async def _generate_query_plan(
        self, message: str, context: dict, view_name: str
    ) -> QueryPlan:
        """Generate a structured query plan from natural language."""
        schema_detail = context.get("schema_detail", "")
        history = context.get("history_summary", "")

        # Truncate schema for local LLMs
        provider = llm_orchestrator._get_active_provider_name()
        max_ctx = prompt_adapter.get_max_context_tokens(provider)
        schema_detail = truncate_for_context(schema_detail, max_ctx // 3, provider)

        # For multi-table datasets, list all available tables so the LLM
        # can pick the right one (or JOIN) instead of blindly using the default.
        available_tables = context.get("available_tables", [])
        if len(available_tables) > 1:
            table_info = "Available tables:\n" + "\n".join(f"- {v}" for v in available_tables)
            table_info += f"\n\nDefault table: {view_name}\n"
            table_info += "Use the table whose columns match the user's question. You may JOIN tables if needed.\n\n"
        else:
            table_info = f"Table name for SQL: {view_name}\n\n"

        prompt = (
            f"{table_info}"
            f"Schema:\n{schema_detail}\n\n"
        )
        if history:
            prompt += f"Conversation history:\n{history}\n\n"
        prompt += f"User question: {message}"

        adapted_system = prompt_adapter.adapt_for_structured(
            QUERY_PLANNING_PROMPT, provider, output_type="query_plan"
        )

        return await llm_orchestrator.complete_structured(
            messages=[
                {"role": "system", "content": adapted_system},
                {"role": "user", "content": prompt},
            ],
            response_model=QueryPlan,
        )

    async def _fix_sql(
        self, plan: QueryPlan, error: str, context: dict, view_name: str
    ) -> QueryPlan:
        """Ask LLM to fix a failed SQL query."""
        schema_detail = context.get("schema_detail", "")

        fix_prompt = (
            f"The SQL query you generated failed.\n\n"
            f"Original SQL:\n{plan.sql}\n\n"
            f"Error: {error}\n\n"
            f"Table: {view_name}\n"
            f"Schema:\n{schema_detail}\n\n"
            f"Please fix the SQL query. Common issues:\n"
            f"- Column name doesn't exist (check schema above)\n"
            f"- DuckDB syntax differs from PostgreSQL/MySQL\n"
            f"- Ambiguous column reference\n"
        )

        return await llm_orchestrator.complete_structured(
            messages=[
                {"role": "system", "content": QUERY_PLANNING_PROMPT},
                {"role": "user", "content": fix_prompt},
            ],
            response_model=QueryPlan,
        )

    async def _summarize_results(self, question: str, plan: QueryPlan, result: dict) -> str:
        """Generate natural language summary of query results."""
        # For small results, include all data
        data_str = json.dumps(result["rows"][:20], default=str)

        response = await llm_orchestrator.complete(
            messages=[
                {"role": "system", "content": RESULT_SUMMARY_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n"
                        f"Method: {plan.method}\n"
                        f"Interpretation: {plan.interpretation}\n"
                        f"Results ({result['row_count']} rows):\n{data_str}"
                    ),
                },
            ],
        )
        return response.content

    async def _handle_explain_dataset(self, context: dict) -> dict:
        """Handle 'explain this dataset' requests."""
        profile: DatasetProfile | None = context.get("profile")
        semantic_model: SemanticModel | None = context.get("semantic_model")
        insights = context.get("insights", [])

        parts = []
        if profile:
            parts.append(f"This dataset has **{profile.row_count:,} rows** and **{profile.column_count} columns**.")
            parts.append(f"Data completeness: **{profile.completeness:.1f}%** | Quality score: **{profile.quality_score:.0f}/100**")
            parts.append("")

        if semantic_model and semantic_model.columns:
            parts.append("**Columns:**")
            for col in semantic_model.columns:
                conf = f" ({col.confidence*100:.0f}% confident)" if col.confidence < 0.9 else ""
                parts.append(f"- **{col.column_name}** — {col.description}{conf}")
            parts.append("")
        elif profile and profile.columns:
            parts.append("**Columns:**")
            for col in profile.columns:
                role = f" ({col.inferred_role})" if col.inferred_role and col.inferred_role != "unknown" else ""
                pct = 100 - col.null_percentage
                parts.append(f"- **{col.name}** — type: {col.arrow_type}{role}, {pct:.0f}% populated, {col.unique_count:,} unique values")
            parts.append("")

        if semantic_model and semantic_model.domain != "generic":
            parts.append(f"This appears to be **{semantic_model.domain}** data.")
            parts.append("")

        if insights:
            parts.append("**Key findings:**")
            for insight in insights[:5]:
                parts.append(f"- {insight.title}: {insight.description}")
            parts.append("")

        if profile and profile.quality_issues:
            parts.append("**Data quality alerts:**")
            for issue in profile.quality_issues[:5]:
                parts.append(f"- [{issue.severity}] {issue.column_name}: {issue.description}")

        content = "\n".join(parts) if parts else "No profile information available yet. The dataset may still be processing."

        return {
            "content": content,
            "chart": None, "plotly_spec": None, "additional_charts": [],
            "result_table": None, "reasoning": None, "sql_query": None,
            "confidence": ConfidenceScore(overall=90, explanation="Based on statistical profiling"),
            "follow_up_questions": [
                "What can I ask about this data?",
                "Show me the distribution of the main numeric columns",
                "Are there any anomalies in this dataset?",
            ],
        }

    async def _handle_explain_column(self, column_name: str | None, context: dict) -> dict:
        """Handle 'what is column X?' requests."""
        if not column_name:
            return {"content": "Which column would you like me to explain?", "chart": None, "plotly_spec": None, "additional_charts": [], "result_table": None, "confidence": None, "reasoning": None, "sql_query": None, "follow_up_questions": []}

        semantic_model: SemanticModel | None = context.get("semantic_model")
        profile: DatasetProfile | None = context.get("profile")

        col_desc = None
        if semantic_model:
            for col in semantic_model.columns:
                if col.column_name.lower() == column_name.lower():
                    col_desc = col
                    break

        col_profile = None
        if profile:
            for col in profile.columns:
                if col.name.lower() == column_name.lower():
                    col_profile = col
                    break

        if not col_desc and not col_profile:
            return {"content": f"Column '{column_name}' not found in this dataset.", "chart": None, "plotly_spec": None, "additional_charts": [], "result_table": None, "confidence": None, "reasoning": None, "sql_query": None, "follow_up_questions": []}

        parts = [f"**{column_name}**\n"]
        if col_desc:
            parts.append(f"{col_desc.description}")
            parts.append(f"- Semantic type: {col_desc.semantic_type}")
            parts.append(f"- Confidence: {col_desc.confidence*100:.0f}%")
        if col_profile:
            parts.append(f"- Data type: {col_profile.arrow_type}")
            parts.append(f"- Non-null: {col_profile.total_count - col_profile.null_count:,}/{col_profile.total_count:,} ({100 - col_profile.null_percentage:.1f}%)")
            parts.append(f"- Unique values: {col_profile.unique_count:,}")
            if col_profile.numeric_stats:
                s = col_profile.numeric_stats
                parts.append(f"- Range: {s.get('min')} to {s.get('max')}")
                parts.append(f"- Mean: {s.get('mean')}, Median: {s.get('median')}")
            if col_profile.sample_values:
                parts.append(f"- Sample values: {col_profile.sample_values[:5]}")

        return {
            "content": "\n".join(parts),
            "chart": None, "plotly_spec": None, "additional_charts": [],
            "result_table": None, "reasoning": None, "sql_query": None,
            "confidence": ConfidenceScore(
                overall=col_desc.confidence * 100 if col_desc else 50,
                explanation="Based on AI inference and statistical profiling",
            ),
            "follow_up_questions": [
                f"What is the distribution of {column_name}?",
                f"Are there any anomalies in {column_name}?",
                f"Show me the top values for {column_name}",
            ],
        }

    async def _handle_suggest_questions(self, context: dict) -> dict:
        """Generate suggested questions based on the dataset."""
        insights = context.get("insights", [])
        semantic_model: SemanticModel | None = context.get("semantic_model")

        questions = []
        for insight in insights:
            if insight.suggested_question:
                questions.append(insight.suggested_question)

        if semantic_model:
            cols = semantic_model.columns
            numeric = [c for c in cols if "numeric" in c.semantic_type or "currency" in c.semantic_type]
            categorical = [c for c in cols if "categorical" in c.semantic_type]

            if numeric and categorical:
                questions.append(
                    f"What is the average {numeric[0].column_name} by {categorical[0].column_name}?"
                )

        if not questions:
            questions = [
                "Summarize this dataset",
                "What are the main patterns in this data?",
                "Are there any data quality issues?",
            ]

        parts = ["Here are some questions you can ask:\n"]
        for i, q in enumerate(questions[:10], 1):
            parts.append(f"{i}. {q}")

        return {
            "content": "\n".join(parts),
            "chart": None, "plotly_spec": None, "additional_charts": [],
            "result_table": None, "confidence": None, "reasoning": None, "sql_query": None,
            "follow_up_questions": questions[:5],
        }

    async def _handle_clarify(self, clarification: str, context: dict) -> dict:
        """Ask the user for clarification."""
        return {
            "content": clarification,
            "chart": None, "plotly_spec": None, "additional_charts": [],
            "result_table": None, "confidence": None, "reasoning": None, "sql_query": None,
            "follow_up_questions": [],
        }

    async def _handle_general(self, message: str, context: dict) -> dict:
        """Handle non-analytical general conversation."""
        response = await llm_orchestrator.complete(
            messages=[
                {
                    "role": "system",
                    "content": "You are dataGenie, an AI data analytics assistant. "
                    "Respond helpfully to the user's message. If they seem to be "
                    "asking about data, suggest they try a specific analytical question.",
                },
                {"role": "user", "content": message},
            ],
        )
        return {
            "content": response.content,
            "chart": None, "plotly_spec": None, "additional_charts": [],
            "result_table": None, "confidence": None, "reasoning": None, "sql_query": None,
            "follow_up_questions": [],
        }

    async def _generate_follow_ups(
        self, question: str, answer: str, context: dict
    ) -> list[str]:
        """Generate follow-up question suggestions."""
        try:
            response = await llm_orchestrator.complete(
                messages=[
                    {"role": "system", "content": FOLLOW_UP_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Dataset columns: {context.get('schema_summary', '')}\n"
                            f"User asked: {question}\n"
                            f"Answer given: {answer[:500]}\n\n"
                            "Suggest 3-5 follow-up questions as a JSON array of strings."
                        ),
                    },
                ],
                max_tokens=500,
            )
            # Parse JSON array from response
            text = response.content.strip()
            if text.startswith("["):
                return json.loads(text)[:5]
            # Try to extract from markdown code block
            if "```" in text:
                json_part = text.split("```")[1].strip()
                if json_part.startswith("json"):
                    json_part = json_part[4:].strip()
                return json.loads(json_part)[:5]
            return []
        except Exception:
            return []

    async def _load_context(self, dataset_id: str, session_id: str) -> dict:
        """Load all context needed for processing a message."""
        context: dict = {}

        # Load profile
        profile_path = settings.datasets_dir / dataset_id / "profile.json"
        if profile_path.exists():
            context["profile"] = DatasetProfile(**json.loads(profile_path.read_text()))

        # Load semantic model
        semantic_path = settings.datasets_dir / dataset_id / "semantic_model.json"
        if semantic_path.exists():
            context["semantic_model"] = SemanticModel(**json.loads(semantic_path.read_text()))

        # Load insights
        insights_path = settings.datasets_dir / dataset_id / "insights.json"
        if insights_path.exists():
            from src.models.schemas import Insight
            context["insights"] = [Insight(**i) for i in json.loads(insights_path.read_text())]

        # Build schema summary for prompts
        profile: DatasetProfile | None = context.get("profile")
        semantic: SemanticModel | None = context.get("semantic_model")

        if semantic and semantic.columns:
            context["schema_summary"] = ", ".join(
                f"{c.column_name} ({c.semantic_type})" for c in semantic.columns
            )
            context["schema_detail"] = "\n".join(
                f"- {c.column_name} | {c.semantic_type} | {c.description}"
                for c in semantic.columns
            )
        elif profile and profile.columns:
            context["schema_summary"] = ", ".join(
                f"{c.name} ({c.arrow_type})" for c in profile.columns
            )
            context["schema_detail"] = "\n".join(
                f"- {c.name} | {c.arrow_type} | {c.inferred_role}"
                for c in profile.columns
            )
        else:
            context["schema_summary"] = "Schema not yet available"
            context["schema_detail"] = ""

        # Load multi-table info for cross-table queries
        views = duckdb_manager.list_views_for_dataset(dataset_id)
        context["available_tables"] = views
        if len(views) > 1:
            multi_schema = {}
            for view in views:
                try:
                    multi_schema[view] = duckdb_manager.get_table_schema(view)
                except Exception:
                    continue
            context["multi_table_schemas"] = multi_schema

            # Rebuild schema_detail per-table from actual DuckDB schemas
            # so the LLM sees which columns belong to which table
            if multi_schema:
                parts = []
                for view, cols in multi_schema.items():
                    display = view.split("_", 3)[-1] if "_" in view else view
                    col_lines = [f"  - {c['name']} ({c['type']})" for c in cols]
                    parts.append(f"TABLE: {view}\nColumns:\n" + "\n".join(col_lines))
                context["schema_detail"] = "\n\n".join(parts)
                context["schema_summary"] = ", ".join(
                    f"{c['name']} ({c['type']})"
                    for cols in multi_schema.values()
                    for c in cols
                )

        # Load conversation history
        context["history_summary"] = self._load_history(session_id)

        return context

    def _load_history(self, session_id: str) -> str:
        """Load recent conversation history as context string."""
        with get_db() as db:
            rows = db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (session_id, MAX_HISTORY_TURNS * 2),
            ).fetchall()

        if not rows:
            return ""

        # Reverse to chronological order
        rows = list(reversed(rows))
        parts = []
        for row in rows:
            role = "User" if row["role"] == "user" else "Assistant"
            # Truncate long messages
            content = row["content"][:300]
            parts.append(f"{role}: {content}")

        return "\n".join(parts)

    def _save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        chart: ChartSpec | None = None,
        plotly_spec: dict | None = None,
        additional_charts: list[dict] | None = None,
        result_table: list[dict] | None = None,
        confidence: ConfidenceScore | None = None,
        reasoning: ReasoningTrace | None = None,
        sql_query: str | None = None,
        follow_ups: list[str] | None = None,
    ) -> str:
        """Save a message to the database."""
        msg_id = uuid7str()
        now = datetime.now(timezone.utc).isoformat()

        with get_db() as db:
            db.execute(
                "INSERT INTO messages (id, session_id, role, content, chart_spec_json, "
                "plotly_spec_json, additional_charts_json, "
                "table_data_json, confidence_json, reasoning_trace_json, sql_query, "
                "follow_up_questions, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    msg_id,
                    session_id,
                    role,
                    content,
                    chart.model_dump_json() if chart else None,
                    json.dumps(plotly_spec, default=str) if plotly_spec else None,
                    json.dumps(additional_charts, default=str) if additional_charts else None,
                    json.dumps(result_table, default=str) if result_table else None,
                    confidence.model_dump_json() if confidence else None,
                    reasoning.model_dump_json() if reasoning else None,
                    sql_query,
                    json.dumps(follow_ups) if follow_ups else None,
                    now,
                ),
            )
            db.execute(
                "UPDATE sessions SET message_count = message_count + 1, updated_at = ? WHERE id = ?",
                (now, session_id),
            )

        return msg_id


conversation_engine = ConversationEngine()
