"""Export API routes (charts, data, reports)."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from io import BytesIO

from src.core.exceptions import ExportError
from src.export.chart_exporter import chart_exporter
from src.export.data_exporter import data_exporter
from src.export.report_exporter import report_exporter
from src.models.schemas import ChartExportRequest, DataExportRequest, ReportExportRequest

router = APIRouter()


@router.post("/chart")
async def export_chart(request: ChartExportRequest) -> Response:
    """Export a chart as PNG or SVG."""
    try:
        img_bytes = chart_exporter.export(
            chart_spec=request.chart_spec,
            fmt=request.format,
            width=request.width,
            height=request.height,
        )
    except ExportError as e:
        raise HTTPException(status_code=400, detail=str(e))

    media_type = "image/png" if request.format == "png" else "image/svg+xml"
    filename = f"chart.{request.format}"

    return Response(
        content=img_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/data")
async def export_data(request: DataExportRequest) -> Response:
    """Export data as CSV or Excel."""
    try:
        if request.query:
            file_bytes, filename = data_exporter.export_query(
                sql=request.query,
                fmt=request.format,
                name=request.dataset_id,
            )
        else:
            file_bytes, filename = data_exporter.export(
                dataset_id=request.dataset_id,
                table_name=request.table_name,
                fmt=request.format,
            )
    except ExportError as e:
        raise HTTPException(status_code=400, detail=str(e))

    media_type = (
        "text/csv" if request.format == "csv"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    return Response(
        content=file_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/report")
async def export_report(request: ReportExportRequest) -> Response:
    """Export a conversation session as an HTML report."""
    try:
        html_bytes, filename = report_exporter.export_session(
            session_id=request.session_id,
            include_charts=request.include_charts,
            include_data=request.include_data,
            include_reasoning=request.include_reasoning,
        )
    except ExportError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return Response(
        content=html_bytes,
        media_type="text/html",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
