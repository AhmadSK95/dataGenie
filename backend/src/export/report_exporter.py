"""Report exporter — generates HTML/PDF conversation reports."""

import json
from datetime import datetime, timezone
from io import BytesIO

import structlog

from src.core.exceptions import ExportError
from src.storage.metadata_db import get_db

logger = structlog.get_logger()


class ReportExporter:
    """Export conversation sessions as HTML reports."""

    def export_session(
        self,
        session_id: str,
        include_charts: bool = True,
        include_data: bool = True,
        include_reasoning: bool = False,
    ) -> tuple[bytes, str]:
        """Generate an HTML report for a conversation session.

        Returns:
            Tuple of (html_bytes, filename)
        """
        # Load session data
        with get_db() as db:
            session = db.execute(
                "SELECT s.*, d.name as dataset_name FROM sessions s "
                "JOIN datasets d ON s.dataset_id = d.id WHERE s.id = ?",
                (session_id,),
            ).fetchone()

            if not session:
                raise ExportError(f"Session '{session_id}' not found")

            messages = db.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()

        # Build HTML report
        html = self._build_html(session, messages, include_charts, include_data, include_reasoning)

        filename = f"report_{session_id[:8]}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.html"
        logger.info("report_exported", session_id=session_id, messages=len(messages))
        return html.encode("utf-8"), filename

    def _build_html(
        self,
        session: dict,
        messages: list,
        include_charts: bool,
        include_data: bool,
        include_reasoning: bool,
    ) -> str:
        """Build the HTML report content."""
        dataset_name = session["dataset_name"] if hasattr(session, "__getitem__") else "Unknown"
        session_title = session["title"] or "Untitled Session"
        created_at = session["created_at"]

        msg_html_parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            role_label = "You" if role == "user" else "dataGenie"
            role_class = "user-msg" if role == "user" else "assistant-msg"

            parts = [f'<div class="message {role_class}">']
            parts.append(f'<div class="role">{role_label}</div>')
            parts.append(f'<div class="content">{self._escape_html(content)}</div>')

            if include_data and msg["table_data_json"]:
                try:
                    table_data = json.loads(msg["table_data_json"])
                    if table_data:
                        parts.append(self._render_table(table_data[:20]))
                except (json.JSONDecodeError, TypeError):
                    pass

            if include_reasoning and msg["reasoning_trace_json"]:
                try:
                    reasoning = json.loads(msg["reasoning_trace_json"])
                    parts.append(self._render_reasoning(reasoning))
                except (json.JSONDecodeError, TypeError):
                    pass

            if msg["confidence_score"] is not None:
                score = msg["confidence_score"]
                color = "#10b981" if score >= 80 else "#f59e0b" if score >= 60 else "#ef4444"
                parts.append(
                    f'<div class="confidence" style="color:{color}">'
                    f"Confidence: {score:.0f}%</div>"
                )

            if msg["sql_query"]:
                parts.append(
                    f'<div class="sql"><pre>{self._escape_html(msg["sql_query"])}</pre></div>'
                )

            parts.append("</div>")
            msg_html_parts.append("\n".join(parts))

        messages_html = "\n".join(msg_html_parts)

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>dataGenie Report — {self._escape_html(session_title)}</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           max-width: 800px; margin: 0 auto; padding: 2rem; background: #fafafa; }}
    h1 {{ color: #6366f1; margin-bottom: 0.5rem; }}
    .meta {{ color: #666; margin-bottom: 2rem; }}
    .message {{ margin: 1rem 0; padding: 1rem; border-radius: 8px; }}
    .user-msg {{ background: #eef2ff; border-left: 4px solid #6366f1; }}
    .assistant-msg {{ background: #fff; border-left: 4px solid #10b981;
                     box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
    .role {{ font-weight: 600; font-size: 0.85rem; color: #666; margin-bottom: 0.5rem; }}
    .content {{ line-height: 1.6; white-space: pre-wrap; }}
    .confidence {{ font-size: 0.85rem; margin-top: 0.5rem; font-weight: 500; }}
    .sql {{ margin-top: 0.5rem; }}
    .sql pre {{ background: #1e1e2e; color: #cdd6f4; padding: 0.75rem;
                border-radius: 4px; overflow-x: auto; font-size: 0.85rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 0.5rem 0; font-size: 0.85rem; }}
    th, td {{ border: 1px solid #e0e0e0; padding: 0.4rem 0.6rem; text-align: left; }}
    th {{ background: #f0f0f0; font-weight: 600; }}
    .reasoning {{ background: #fffbeb; border: 1px solid #fbbf24; padding: 0.75rem;
                  border-radius: 4px; margin-top: 0.5rem; font-size: 0.85rem; }}
    .footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #e0e0e0;
              color: #999; font-size: 0.8rem; text-align: center; }}
</style>
</head>
<body>
<h1>dataGenie Analysis Report</h1>
<div class="meta">
    <strong>Dataset:</strong> {self._escape_html(dataset_name)}<br>
    <strong>Session:</strong> {self._escape_html(session_title)}<br>
    <strong>Generated:</strong> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
</div>

{messages_html}

<div class="footer">
    Generated by dataGenie — AI-powered data analytics
</div>
</body>
</html>"""

    def _render_table(self, data: list[dict]) -> str:
        """Render a data table as HTML."""
        if not data:
            return ""

        headers = list(data[0].keys())
        header_row = "".join(f"<th>{self._escape_html(str(h))}</th>" for h in headers)

        rows = []
        for row in data:
            cells = "".join(
                f"<td>{self._escape_html(str(row.get(h, '')))}</td>" for h in headers
            )
            rows.append(f"<tr>{cells}</tr>")

        return f"<table><thead><tr>{header_row}</tr></thead><tbody>{''.join(rows)}</tbody></table>"

    def _render_reasoning(self, reasoning: dict) -> str:
        """Render reasoning trace as HTML."""
        parts = ['<div class="reasoning"><strong>Reasoning:</strong><br>']
        if reasoning.get("question_interpretation"):
            parts.append(f"Interpretation: {self._escape_html(reasoning['question_interpretation'])}<br>")
        if reasoning.get("method_chosen"):
            parts.append(f"Method: {self._escape_html(reasoning['method_chosen'])}<br>")
        if reasoning.get("method_justification"):
            parts.append(f"Why: {self._escape_html(reasoning['method_justification'])}<br>")
        parts.append("</div>")
        return "\n".join(parts)

    def _escape_html(self, text: str) -> str:
        """Escape HTML special characters."""
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )


report_exporter = ReportExporter()
