"""Chart exporter — renders Plotly charts to PNG/SVG using Kaleido."""

from io import BytesIO
from typing import Literal

import structlog

from src.analytics.chart_generator import chart_generator
from src.core.exceptions import ExportError
from src.models.schemas import ChartSpec

logger = structlog.get_logger()


class ChartExporter:
    """Export charts as static images."""

    def export(
        self,
        chart_spec: ChartSpec,
        data: list[dict] | None = None,
        fmt: Literal["png", "svg"] = "png",
        width: int = 800,
        height: int = 600,
    ) -> bytes:
        """Render a chart to PNG or SVG bytes.

        Args:
            chart_spec: Chart specification with type, axes, etc.
            data: Optional data override (uses chart_spec.data if not provided)
            fmt: Output format — "png" or "svg"
            width: Image width in pixels
            height: Image height in pixels

        Returns:
            Image bytes (PNG or SVG)
        """
        try:
            import plotly.graph_objects as go
        except ImportError:
            raise ExportError("plotly is required for chart export")

        chart_data = data if data is not None else chart_spec.data
        plotly_spec = chart_generator.generate(chart_spec, chart_data)

        if not plotly_spec.get("data"):
            raise ExportError("No data available for chart rendering")

        fig = go.Figure(plotly_spec)

        try:
            img_bytes = fig.to_image(
                format=fmt,
                width=width,
                height=height,
                engine="kaleido",
            )
        except Exception as e:
            raise ExportError(f"Chart rendering failed: {e}") from e

        logger.info("chart_exported", format=fmt, size=len(img_bytes))
        return img_bytes

    def export_to_file(
        self,
        chart_spec: ChartSpec,
        output_path: str,
        data: list[dict] | None = None,
        fmt: Literal["png", "svg"] = "png",
        width: int = 800,
        height: int = 600,
    ) -> str:
        """Render a chart and save to file."""
        img_bytes = self.export(chart_spec, data, fmt, width, height)

        with open(output_path, "wb") as f:
            f.write(img_bytes)

        return output_path


chart_exporter = ChartExporter()
