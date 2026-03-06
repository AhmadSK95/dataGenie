"""Chat / conversation API routes."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from uuid_extensions import uuid7str

from src.models.schemas import (
    ConfidenceScore,
    MessageRequest,
    SessionCreate,
    SessionDetail,
    SessionSummary,
    ChatMessage,
)
from src.storage.metadata_db import get_db

router = APIRouter()


@router.post("/sessions", response_model=SessionSummary)
async def create_session(request: SessionCreate) -> SessionSummary:
    """Create a new conversation session for a dataset."""
    # Verify dataset exists
    with get_db() as db:
        dataset = db.execute(
            "SELECT id, name FROM datasets WHERE id = ?", (request.dataset_id,)
        ).fetchone()

        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found")

        session_id = uuid7str()
        now = datetime.now(timezone.utc).isoformat()

        db.execute(
            "INSERT INTO sessions (id, dataset_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, request.dataset_id, now, now),
        )

    return SessionSummary(
        id=session_id,
        dataset_id=request.dataset_id,
        message_count=0,
        created_at=now,
        updated_at=now,
    )


@router.get("/sessions", response_model=list[SessionSummary])
async def list_sessions(dataset_id: str | None = None) -> list[SessionSummary]:
    """List conversation sessions, optionally filtered by dataset."""
    with get_db() as db:
        if dataset_id:
            rows = db.execute(
                "SELECT * FROM sessions WHERE dataset_id = ? ORDER BY updated_at DESC",
                (dataset_id,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC"
            ).fetchall()

    return [
        SessionSummary(
            id=row["id"],
            dataset_id=row["dataset_id"],
            title=row["title"],
            message_count=row["message_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        for row in rows
    ]


@router.get("/sessions/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str) -> SessionDetail:
    """Get a session with full message history."""
    with get_db() as db:
        session = db.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        message_rows = db.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()

    import json

    # Get column names available in the messages table
    col_names = [desc[0] for desc in db.execute("PRAGMA table_info(messages)").fetchall()] if message_rows else []

    def _safe_col(row: dict, col: str) -> str | None:
        """Safely get a column value, returning None if column doesn't exist."""
        try:
            return row[col]
        except (IndexError, KeyError):
            return None

    messages = []
    for msg in message_rows:
        # Reconstruct confidence from confidence_json (new) or legacy confidence_score
        confidence_raw = _safe_col(msg, "confidence_json")
        legacy_score = _safe_col(msg, "confidence_score")
        if confidence_raw:
            try:
                confidence = ConfidenceScore(**json.loads(confidence_raw))
            except Exception:
                confidence = ConfidenceScore(overall=float(confidence_raw) if confidence_raw else 0, explanation="Loaded from database") if confidence_raw else None
        elif legacy_score:
            confidence = ConfidenceScore(overall=float(legacy_score), explanation="Loaded from database")
        else:
            confidence = None

        # Load plotly_spec and additional_charts (new columns, may not exist)
        plotly_raw = _safe_col(msg, "plotly_spec_json")
        additional_raw = _safe_col(msg, "additional_charts_json")

        messages.append(
            ChatMessage(
                id=msg["id"],
                role=msg["role"],
                content=msg["content"],
                chart=json.loads(msg["chart_spec_json"]) if msg["chart_spec_json"] else None,
                plotly_spec=json.loads(plotly_raw) if plotly_raw else None,
                additional_charts=json.loads(additional_raw) if additional_raw else [],
                result_table=json.loads(msg["table_data_json"]) if msg["table_data_json"] else None,
                confidence=confidence,
                reasoning=json.loads(msg["reasoning_trace_json"]) if msg["reasoning_trace_json"] else None,
                follow_up_questions=json.loads(msg["follow_up_questions"]) if msg["follow_up_questions"] else [],
                created_at=msg["created_at"],
            )
        )

    return SessionDetail(
        id=session["id"],
        dataset_id=session["dataset_id"],
        title=session["title"],
        messages=messages,
        created_at=session["created_at"],
        updated_at=session["updated_at"],
    )


@router.post("/sessions/{session_id}/messages", response_model=ChatMessage)
async def send_message(session_id: str, request: MessageRequest) -> ChatMessage:
    """Send a message and get an AI response with chart, confidence, and reasoning."""
    with get_db() as db:
        session = db.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

    dataset_id = session["dataset_id"]

    # Verify dataset is ready
    with get_db() as db:
        dataset = db.execute(
            "SELECT status FROM datasets WHERE id = ?", (dataset_id,)
        ).fetchone()

    if not dataset or dataset["status"] != "ready":
        raise HTTPException(
            status_code=400,
            detail=f"Dataset not ready (status: {dataset['status'] if dataset else 'not found'}). "
            "Please wait for processing to complete.",
        )

    from src.conversation.engine import conversation_engine

    try:
        response = await conversation_engine.process_message(
            session_id=session_id,
            dataset_id=dataset_id,
            user_message=request.content,
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing message: {e}") from e


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    """Delete a conversation session and all its messages."""
    with get_db() as db:
        session = db.execute(
            "SELECT id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()

        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    return {"status": "deleted", "session_id": session_id}
