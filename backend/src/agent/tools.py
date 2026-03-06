"""Tool registry — wraps existing engines as callable tools for the agent system."""

import json
import time
from typing import Any, Callable, Awaitable

import structlog

from src.core.exceptions import ToolExecutionError
from src.models.schemas import ToolCall

logger = structlog.get_logger()


class ToolDefinition:
    """A tool available to agents."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., Any] | Callable[..., Awaitable[Any]],
        is_async: bool = False,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.is_async = is_async


class ToolRegistry:
    """Registry of tools available to the agent system.

    Tools are thin wrappers around existing engines — they contain
    zero business logic and delegate entirely.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the 10 default tools wrapping existing engines."""

        self.register(ToolDefinition(
            name="execute_sql",
            description="Execute a SQL query against the dataset. Returns columns, rows, and counts.",
            parameters={
                "sql": {"type": "string", "description": "DuckDB-compatible SQL query"},
            },
            handler=self._tool_execute_sql,
        ))

        self.register(ToolDefinition(
            name="compute_stats",
            description="Compute descriptive statistics (mean, median, std, quantiles, skewness, kurtosis) for a numeric column.",
            parameters={
                "values": {"type": "array", "description": "List of numeric values"},
            },
            handler=self._tool_compute_stats,
        ))

        self.register(ToolDefinition(
            name="correlation",
            description="Compute correlation between two numeric columns. Returns coefficient, p-value, and strength.",
            parameters={
                "values_a": {"type": "array", "description": "First numeric column values"},
                "values_b": {"type": "array", "description": "Second numeric column values"},
                "method": {"type": "string", "description": "pearson or spearman", "default": "pearson"},
            },
            handler=self._tool_correlation,
        ))

        self.register(ToolDefinition(
            name="compare_groups",
            description="Compare groups using ANOVA or t-test. Use for A/B testing or group comparison.",
            parameters={
                "groups": {"type": "array", "description": "List of numeric arrays, one per group"},
                "method": {"type": "string", "description": "anova or ttest_ind", "default": "anova"},
            },
            handler=self._tool_compare_groups,
        ))

        self.register(ToolDefinition(
            name="detect_anomalies",
            description="Detect outliers/anomalies in numeric data using IQR, z-score, or Isolation Forest.",
            parameters={
                "values": {"type": "array", "description": "Numeric values to analyze"},
                "method": {"type": "string", "description": "iqr, zscore, or isolation_forest", "default": "iqr"},
            },
            handler=self._tool_detect_anomalies,
        ))

        self.register(ToolDefinition(
            name="trend_analysis",
            description="Analyze trends in time series data. Returns direction, slope, R², change points.",
            parameters={
                "values": {"type": "array", "description": "Numeric values in time order"},
                "timestamps": {"type": "array", "description": "Optional timestamp values", "default": None},
            },
            handler=self._tool_trend_analysis,
        ))

        self.register(ToolDefinition(
            name="hypothesis_test",
            description="Run statistical hypothesis tests (t-test, chi-square).",
            parameters={
                "test_type": {"type": "string", "description": "ttest_ind, ttest_1samp, or chi_square"},
                "group_a": {"type": "array", "description": "First group of values"},
                "group_b": {"type": "array", "description": "Second group (optional for 1-sample)", "default": None},
            },
            handler=self._tool_hypothesis_test,
        ))

        self.register(ToolDefinition(
            name="generate_chart",
            description="Generate a chart specification. Returns Plotly JSON.",
            parameters={
                "chart_type": {"type": "string", "description": "bar, line, scatter, histogram, pie, box, heatmap"},
                "x_column": {"type": "string", "description": "X-axis column name"},
                "y_column": {"type": "string", "description": "Y-axis column name"},
                "title": {"type": "string", "description": "Chart title"},
                "data": {"type": "array", "description": "Chart data as list of dicts"},
            },
            handler=self._tool_generate_chart,
        ))

        self.register(ToolDefinition(
            name="get_column_info",
            description="Get detailed profile info for a specific column (type, stats, nulls, sample values).",
            parameters={
                "dataset_id": {"type": "string", "description": "Dataset ID"},
                "column_name": {"type": "string", "description": "Column name"},
            },
            handler=self._tool_get_column_info,
        ))

        self.register(ToolDefinition(
            name="get_dataset_summary",
            description="Get dataset summary: row count, column count, quality score, column list.",
            parameters={
                "dataset_id": {"type": "string", "description": "Dataset ID"},
            },
            handler=self._tool_get_dataset_summary,
        ))

        # === Phase 3: Advanced analytics tools ===

        self.register(ToolDefinition(
            name="linear_regression",
            description="Fit a simple linear regression. Returns slope, intercept, R², p-value, interpretation.",
            parameters={
                "x_values": {"type": "array", "description": "Independent variable values"},
                "y_values": {"type": "array", "description": "Dependent variable values"},
            },
            handler=self._tool_linear_regression,
        ))

        self.register(ToolDefinition(
            name="forecast",
            description="Time series forecasting. Returns predicted values and confidence intervals.",
            parameters={
                "values": {"type": "array", "description": "Numeric values in time order"},
                "periods": {"type": "integer", "description": "Number of periods to forecast", "default": 5},
                "method": {"type": "string", "description": "arima or linear", "default": "arima"},
            },
            handler=self._tool_forecast,
        ))

        self.register(ToolDefinition(
            name="what_if",
            description="What-if scenario analysis using linear model. Returns predictions with confidence intervals.",
            parameters={
                "x_values": {"type": "array", "description": "Historical X values"},
                "y_values": {"type": "array", "description": "Historical Y values"},
                "scenarios": {"type": "array", "description": "Scenario X values to predict"},
            },
            handler=self._tool_what_if,
        ))

        self.register(ToolDefinition(
            name="change_point_detection",
            description="Detect change points in a time series using CUSUM algorithm.",
            parameters={
                "values": {"type": "array", "description": "Numeric values in time order"},
                "threshold": {"type": "number", "description": "Detection threshold", "default": 1.0},
            },
            handler=self._tool_change_point_detection,
        ))

        self.register(ToolDefinition(
            name="dbscan_clustering",
            description="DBSCAN density-based clustering. Finds clusters of arbitrary shape and identifies noise.",
            parameters={
                "data": {"type": "array", "description": "2D data array (list of lists)"},
                "eps": {"type": "number", "description": "Max distance between neighbors", "default": 0.5},
                "min_samples": {"type": "integer", "description": "Min samples per cluster", "default": 5},
            },
            handler=self._tool_dbscan_clustering,
        ))

        self.register(ToolDefinition(
            name="benford_test",
            description="Benford's Law first-digit test. Detects potential fraud or data fabrication in numeric columns.",
            parameters={
                "values": {"type": "array", "description": "Numeric values to test (amounts, counts, IDs)"},
            },
            handler=self._tool_benford_test,
        ))

        self.register(ToolDefinition(
            name="cross_column_analysis",
            description="Compute ALL pairwise correlations across numeric columns. Flags unexpected correlations.",
            parameters={
                "dataset_id": {"type": "string", "description": "Dataset ID"},
                "columns": {"type": "array", "description": "Column names to analyze (optional — defaults to all numeric)", "default": None},
            },
            handler=self._tool_cross_column_analysis,
        ))

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """List all registered tools with their descriptions and parameters."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    def get_subset(self, tool_names: list[str]) -> "ToolRegistry":
        """Create a new registry with only the specified tools."""
        subset = ToolRegistry.__new__(ToolRegistry)
        subset._tools = {name: self._tools[name] for name in tool_names if name in self._tools}
        return subset

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolCall:
        """Execute a tool and return the result."""
        tool = self._tools.get(tool_name)
        if not tool:
            return ToolCall(
                tool_name=tool_name,
                tool_arguments=arguments,
                error=f"Unknown tool: {tool_name}",
            )

        start = time.time()
        try:
            if tool.is_async:
                result = await tool.handler(**arguments)
            else:
                result = tool.handler(**arguments)

            duration_ms = (time.time() - start) * 1000
            logger.info("tool_executed", tool=tool_name, duration_ms=round(duration_ms))

            return ToolCall(
                tool_name=tool_name,
                tool_arguments=arguments,
                result=result,
                duration_ms=round(duration_ms, 1),
            )
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            logger.error("tool_execution_failed", tool=tool_name, error=str(e))
            return ToolCall(
                tool_name=tool_name,
                tool_arguments=arguments,
                error=str(e),
                duration_ms=round(duration_ms, 1),
            )

    # === Tool implementations (thin wrappers) ===

    def _tool_execute_sql(self, sql: str) -> dict[str, Any]:
        from src.analytics.sql_executor import sql_executor
        return sql_executor.execute(sql)

    def _tool_compute_stats(self, values: list) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.descriptive_stats(values)

    def _tool_correlation(self, values_a: list, values_b: list, method: str = "pearson") -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.correlation(values_a, values_b, method)

    def _tool_compare_groups(self, groups: list[list], method: str = "anova") -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        if method == "anova":
            return stats_engine.anova(*groups)
        elif method == "ttest_ind" and len(groups) >= 2:
            return stats_engine.hypothesis_test("ttest_ind", groups[0], groups[1])
        return {"error": f"Unknown comparison method: {method}"}

    def _tool_detect_anomalies(self, values: list, method: str = "iqr") -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        if method == "isolation_forest":
            # Reshape for isolation forest (expects 2D)
            data = [[v] for v in values if v is not None]
            return stats_engine.isolation_forest(data)
        return stats_engine.detect_anomalies(values, method)

    def _tool_trend_analysis(self, values: list, timestamps: list | None = None) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.trend_analysis(values, timestamps)

    def _tool_hypothesis_test(self, test_type: str, group_a: list, group_b: list | None = None) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.hypothesis_test(test_type, group_a, group_b)

    def _tool_generate_chart(
        self, chart_type: str, x_column: str, y_column: str, title: str, data: list[dict]
    ) -> dict[str, Any]:
        from src.analytics.chart_generator import chart_generator
        from src.models.schemas import ChartSpec

        spec = ChartSpec(
            chart_type=chart_type,
            x_column=x_column,
            y_column=y_column,
            title=title,
            data=data,
        )
        return chart_generator.generate(spec, data)

    def _tool_get_column_info(self, dataset_id: str, column_name: str) -> dict[str, Any]:
        from src.core.config import settings

        profile_path = settings.datasets_dir / dataset_id / "profile.json"
        if not profile_path.exists():
            return {"error": "Profile not found"}

        profile = json.loads(profile_path.read_text())
        for col in profile.get("columns", []):
            if col["name"].lower() == column_name.lower():
                return col

        return {"error": f"Column '{column_name}' not found"}

    def _tool_get_dataset_summary(self, dataset_id: str) -> dict[str, Any]:
        from src.core.config import settings

        profile_path = settings.datasets_dir / dataset_id / "profile.json"
        if not profile_path.exists():
            return {"error": "Profile not found"}

        profile = json.loads(profile_path.read_text())
        return {
            "dataset_id": profile.get("dataset_id"),
            "row_count": profile.get("row_count"),
            "column_count": profile.get("column_count"),
            "quality_score": profile.get("quality_score"),
            "completeness": profile.get("completeness"),
            "columns": [c["name"] for c in profile.get("columns", [])],
            "quality_issues_count": len(profile.get("quality_issues", [])),
        }

    # === Phase 3: Advanced analytics tool implementations ===

    def _tool_linear_regression(self, x_values: list, y_values: list) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.linear_regression(x_values, y_values)

    def _tool_forecast(self, values: list, periods: int = 5, method: str = "arima") -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.forecast(values, periods, method)

    def _tool_what_if(self, x_values: list, y_values: list, scenarios: list) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.what_if(x_values, y_values, scenarios)

    def _tool_change_point_detection(self, values: list, threshold: float = 1.0) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.change_point_detection(values, threshold)

    def _tool_dbscan_clustering(self, data: list, eps: float = 0.5, min_samples: int = 5) -> dict[str, Any]:
        from src.analytics.stats_engine import stats_engine
        return stats_engine.dbscan_clustering(data, eps, min_samples)

    def _tool_benford_test(self, values: list) -> dict[str, Any]:
        """Benford's Law first-digit test for fraud/data fabrication detection."""
        import math
        import numpy as np
        from scipy import stats as scipy_stats

        # Filter to positive, non-zero values
        clean = [abs(v) for v in values if v is not None and v != 0]
        if len(clean) < 50:
            return {"error": "Need at least 50 non-zero values for Benford's Law test"}

        # Extract first digits
        first_digits = []
        for v in clean:
            d = int(str(abs(v)).lstrip("0").lstrip(".").lstrip("0")[0]) if v != 0 else 0
            if 1 <= d <= 9:
                first_digits.append(d)

        if len(first_digits) < 50:
            return {"error": "Could not extract sufficient first digits"}

        # Observed distribution
        observed = np.zeros(9)
        for d in first_digits:
            observed[d - 1] += 1

        # Expected Benford distribution
        total = len(first_digits)
        expected = np.array([total * math.log10(1 + 1 / d) for d in range(1, 10)])

        # Chi-square test
        chi2, p_value = scipy_stats.chisquare(observed, expected)

        observed_pct = (observed / total * 100).tolist()
        expected_pct = (expected / total * 100).tolist()

        return {
            "test": "Benford's Law First-Digit Test",
            "chi_square_statistic": float(chi2),
            "p_value": float(p_value),
            "passes_test": bool(p_value > 0.05),
            "n_values": total,
            "observed_distribution": {str(d): round(pct, 2) for d, pct in zip(range(1, 10), observed_pct)},
            "expected_distribution": {str(d): round(pct, 2) for d, pct in zip(range(1, 10), expected_pct)},
            "interpretation": (
                "Data follows Benford's Law (p > 0.05) — consistent with naturally occurring data"
                if p_value > 0.05
                else f"Data DEVIATES from Benford's Law (p={p_value:.4f}) — possible fraud, fabrication, or data manipulation"
            ),
        }

    def _tool_cross_column_analysis(self, dataset_id: str, columns: list | None = None) -> dict[str, Any]:
        """Compute all pairwise correlations and flag unexpected ones."""
        from src.analytics.sql_executor import sql_executor
        from src.analytics.stats_engine import stats_engine
        from src.storage.duckdb_manager import make_view_name

        view = make_view_name(dataset_id, "main")

        # Get numeric columns if none specified
        if not columns:
            try:
                schema = sql_executor.execute(f"SELECT * FROM {view} LIMIT 1")
                if not schema["rows"]:
                    return {"error": "No data in table"}
                # Identify numeric columns
                columns = [col for col, val in schema["rows"][0].items() if isinstance(val, (int, float))]
            except Exception as e:
                return {"error": f"Could not get schema: {e}"}

        if len(columns) < 2:
            return {"error": "Need at least 2 numeric columns for cross-column analysis"}

        # Fetch data for all columns
        cols_str = ", ".join(f'"{c}"' for c in columns)
        try:
            result = sql_executor.execute(f"SELECT {cols_str} FROM {view} LIMIT 10000")
        except Exception as e:
            return {"error": f"Query failed: {e}"}

        rows = result["rows"]
        if len(rows) < 5:
            return {"error": "Need at least 5 rows for correlation analysis"}

        # Compute all pairwise correlations
        correlations = []
        unexpected = []
        for i, col_a in enumerate(columns):
            for col_b in columns[i + 1:]:
                vals_a = [r.get(col_a) for r in rows if r.get(col_a) is not None and r.get(col_b) is not None]
                vals_b = [r.get(col_b) for r in rows if r.get(col_a) is not None and r.get(col_b) is not None]

                if len(vals_a) < 5:
                    continue

                corr_result = stats_engine.correlation(vals_a, vals_b, "pearson")
                if "error" in corr_result:
                    continue

                entry = {
                    "column_a": col_a,
                    "column_b": col_b,
                    "coefficient": corr_result["coefficient"],
                    "p_value": corr_result["p_value"],
                    "strength": corr_result["strength"],
                }
                correlations.append(entry)

                if abs(corr_result["coefficient"]) > 0.5 and corr_result["p_value"] < 0.05:
                    unexpected.append(entry)

        return {
            "columns_analyzed": columns,
            "n_pairs": len(correlations),
            "correlations": sorted(correlations, key=lambda x: abs(x["coefficient"]), reverse=True)[:20],
            "notable_correlations": unexpected,
            "n_notable": len(unexpected),
        }


# Singleton registry
tool_registry = ToolRegistry()
