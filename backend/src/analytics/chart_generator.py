"""Chart generation — convert query results + chart specs into Plotly JSON."""

from typing import Any

import structlog

from src.models.schemas import ChartSpec

logger = structlog.get_logger()

# Default color palette
COLORS = [
    "#6366f1",  # indigo
    "#f59e0b",  # amber
    "#10b981",  # emerald
    "#ef4444",  # red
    "#8b5cf6",  # violet
    "#06b6d4",  # cyan
    "#f97316",  # orange
    "#ec4899",  # pink
]


class ChartGenerator:
    """Generate Plotly chart specifications from data and chart specs."""

    def generate(self, chart_spec: ChartSpec, data: list[dict[str, Any]]) -> dict[str, Any]:
        """Convert a ChartSpec + data into a full Plotly JSON figure."""
        if not data:
            return self._empty_chart(chart_spec.title)

        chart_type = chart_spec.chart_type
        spec = chart_spec.model_copy()
        spec.data = data

        generators = {
            "bar": self._bar_chart,
            "line": self._line_chart,
            "scatter": self._scatter_chart,
            "histogram": self._histogram_chart,
            "pie": self._pie_chart,
            "box": self._box_chart,
            "heatmap": self._heatmap_chart,
        }

        generator = generators.get(chart_type, self._bar_chart)
        return generator(spec)

    def _bar_chart(self, spec: ChartSpec) -> dict[str, Any]:
        if spec.color_column:
            # Grouped bar chart — one trace per color_column value
            groups: dict[str, list] = {}
            for row in spec.data:
                g = str(row.get(spec.color_column, "Other"))
                groups.setdefault(g, []).append(row)
            traces = []
            for i, (name, rows) in enumerate(groups.items()):
                traces.append({
                    "type": "bar",
                    "name": name,
                    "x": [r.get(spec.x_column, "") for r in rows],
                    "y": [r.get(spec.y_column, 0) for r in rows],
                    "marker": {"color": COLORS[i % len(COLORS)]},
                })
            layout = self._base_layout(spec.title, spec.x_column, spec.y_column)
            layout["barmode"] = "group"
            return {"data": traces, "layout": layout}

        x_vals = [row.get(spec.x_column, "") for row in spec.data] if spec.x_column else []
        y_vals = [row.get(spec.y_column, 0) for row in spec.data] if spec.y_column else []

        return {
            "data": [
                {
                    "type": "bar",
                    "x": x_vals,
                    "y": y_vals,
                    "marker": {"color": COLORS[0]},
                }
            ],
            "layout": self._base_layout(spec.title, spec.x_column, spec.y_column),
        }

    def _line_chart(self, spec: ChartSpec) -> dict[str, Any]:
        if spec.color_column:
            # Multi-line chart — one trace per color_column value
            groups: dict[str, list] = {}
            for row in spec.data:
                g = str(row.get(spec.color_column, "Other"))
                groups.setdefault(g, []).append(row)
            traces = []
            for i, (name, rows) in enumerate(groups.items()):
                traces.append({
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": name,
                    "x": [r.get(spec.x_column, "") for r in rows],
                    "y": [r.get(spec.y_column, 0) for r in rows],
                    "line": {"color": COLORS[i % len(COLORS)], "width": 2},
                    "marker": {"size": 6},
                })
            return {"data": traces, "layout": self._base_layout(spec.title, spec.x_column, spec.y_column)}

        x_vals = [row.get(spec.x_column, "") for row in spec.data] if spec.x_column else []
        y_vals = [row.get(spec.y_column, 0) for row in spec.data] if spec.y_column else []

        return {
            "data": [
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "x": x_vals,
                    "y": y_vals,
                    "line": {"color": COLORS[0], "width": 2},
                    "marker": {"size": 6},
                }
            ],
            "layout": self._base_layout(spec.title, spec.x_column, spec.y_column),
        }

    def _scatter_chart(self, spec: ChartSpec) -> dict[str, Any]:
        x_vals = [row.get(spec.x_column, 0) for row in spec.data] if spec.x_column else []
        y_vals = [row.get(spec.y_column, 0) for row in spec.data] if spec.y_column else []

        return {
            "data": [
                {
                    "type": "scatter",
                    "mode": "markers",
                    "x": x_vals,
                    "y": y_vals,
                    "marker": {"color": COLORS[0], "size": 8, "opacity": 0.7},
                }
            ],
            "layout": self._base_layout(spec.title, spec.x_column, spec.y_column),
        }

    def _histogram_chart(self, spec: ChartSpec) -> dict[str, Any]:
        x_vals = [row.get(spec.x_column, 0) for row in spec.data] if spec.x_column else []

        return {
            "data": [
                {
                    "type": "histogram",
                    "x": x_vals,
                    "marker": {"color": COLORS[0]},
                }
            ],
            "layout": self._base_layout(spec.title, spec.x_column, "Count"),
        }

    def _pie_chart(self, spec: ChartSpec) -> dict[str, Any]:
        labels = [row.get(spec.x_column, "") for row in spec.data] if spec.x_column else []
        values = [row.get(spec.y_column, 0) for row in spec.data] if spec.y_column else []

        return {
            "data": [
                {
                    "type": "pie",
                    "labels": labels,
                    "values": values,
                    "marker": {"colors": COLORS[: len(labels)]},
                    "textinfo": "label+percent",
                }
            ],
            "layout": {
                "title": {"text": spec.title, "font": {"size": 16}},
                "showlegend": True,
                "template": "plotly_white",
                "margin": {"l": 40, "r": 40, "t": 60, "b": 40},
            },
        }

    def _box_chart(self, spec: ChartSpec) -> dict[str, Any]:
        y_vals = [row.get(spec.y_column, 0) for row in spec.data] if spec.y_column else []

        traces = []
        if spec.x_column:
            # Grouped box plot
            groups: dict[str, list] = {}
            for row in spec.data:
                group = str(row.get(spec.x_column, ""))
                val = row.get(spec.y_column, 0)
                groups.setdefault(group, []).append(val)

            for i, (group, vals) in enumerate(groups.items()):
                traces.append({
                    "type": "box",
                    "y": vals,
                    "name": group,
                    "marker": {"color": COLORS[i % len(COLORS)]},
                })
        else:
            traces.append({
                "type": "box",
                "y": y_vals,
                "marker": {"color": COLORS[0]},
            })

        return {
            "data": traces,
            "layout": self._base_layout(spec.title, spec.x_column, spec.y_column),
        }

    def _heatmap_chart(self, spec: ChartSpec) -> dict[str, Any]:
        if not spec.data:
            return self._empty_chart(spec.title)
        # Basic heatmap from tabular data
        return {
            "data": [
                {
                    "type": "heatmap",
                    "z": [[row.get(col, 0) for col in spec.data[0].keys()] for row in spec.data]
                    if spec.data
                    else [],
                    "colorscale": "Viridis",
                }
            ],
            "layout": {
                "title": {"text": spec.title, "font": {"size": 16}},
                "template": "plotly_white",
            },
        }

    def _base_layout(
        self, title: str, x_label: str | None, y_label: str | None
    ) -> dict[str, Any]:
        return {
            "title": {"text": title, "font": {"size": 16}},
            "xaxis": {"title": x_label or "", "gridcolor": "#f0f0f0"},
            "yaxis": {"title": y_label or "", "gridcolor": "#f0f0f0"},
            "template": "plotly_white",
            "margin": {"l": 60, "r": 30, "t": 60, "b": 60},
            "plot_bgcolor": "rgba(0,0,0,0)",
        }

    def _empty_chart(self, title: str) -> dict[str, Any]:
        return {
            "data": [],
            "layout": {
                "title": {"text": title or "No data"},
                "annotations": [
                    {
                        "text": "No data available for this chart",
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                        "showarrow": False,
                        "font": {"size": 16, "color": "#888"},
                    }
                ],
            },
        }


chart_generator = ChartGenerator()
