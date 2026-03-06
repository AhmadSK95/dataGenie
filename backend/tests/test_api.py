"""Tests for FastAPI API endpoints.

Product essentials tested:
- Health check returns ok
- Dataset upload accepts CSV and rejects unsupported formats
- Dataset listing returns proper structure
- Dataset detail returns 404 for nonexistent
- Session creation and listing work
- Message endpoint validates dataset readiness
- LLM config CRUD works
- Error responses are proper HTTP status codes
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

# Set test environment before any imports
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="datagenie_api_test_")
os.environ["DEBUG"] = "true"
os.environ["REDIS_URL"] = "redis://localhost:6379/1"

from src.main import app
from src.storage.metadata_db import get_db, init_db


@pytest.fixture(scope="module")
def client():
    """Create a test client with initialized database."""
    init_db()
    # Mock celery task to avoid Redis dependency
    with patch("src.tasks.pipeline.process_dataset") as mock_task:
        mock_task.delay = MagicMock()
        with TestClient(app) as c:
            yield c


@pytest.fixture(scope="module")
def sample_csv_bytes():
    """Simple CSV file content for upload testing."""
    return b"name,value,category\nAlice,100,A\nBob,200,B\nCharlie,150,A\n"


class TestHealthCheck:
    """Health endpoint must always respond."""

    def test_health_returns_ok(self, client):
        """GET /api/v1/health should return status ok."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data


class TestDatasetAPI:
    """Dataset CRUD operations must work correctly."""

    def test_upload_csv(self, client, sample_csv_bytes):
        """POST /api/v1/datasets/upload should accept CSV files."""
        response = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("test.csv", sample_csv_bytes, "text/csv")},
        )

        assert response.status_code == 200
        data = response.json()
        assert "id" in data
        assert data["source_type"] == "csv"
        assert data["status"] == "processing"

    def test_upload_unsupported_format(self, client):
        """Uploading a .txt file should be rejected."""
        response = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("data.txt", b"hello world", "text/plain")},
        )

        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]

    def test_list_datasets(self, client, sample_csv_bytes):
        """GET /api/v1/datasets/ should return a list."""
        # Upload a dataset first
        client.post(
            "/api/v1/datasets/upload",
            files={"file": ("list_test.csv", sample_csv_bytes, "text/csv")},
        )

        response = client.get("/api/v1/datasets/")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1

    def test_get_nonexistent_dataset(self, client):
        """GET /api/v1/datasets/{id} should return 404 for nonexistent ID."""
        response = client.get("/api/v1/datasets/nonexistent-id-xyz")
        assert response.status_code == 404

    def test_delete_nonexistent_dataset(self, client):
        """DELETE /api/v1/datasets/{id} should return 404 for nonexistent ID."""
        response = client.delete("/api/v1/datasets/nonexistent-id-xyz")
        assert response.status_code == 404

    def test_upload_and_get_detail(self, client, sample_csv_bytes):
        """Upload then GET detail should return the dataset."""
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("detail_test.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]

        detail_resp = client.get(f"/api/v1/datasets/{dataset_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["id"] == dataset_id
        assert detail["source_type"] == "csv"

    def test_delete_dataset(self, client, sample_csv_bytes):
        """DELETE should remove the dataset."""
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("delete_test.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]

        delete_resp = client.delete(f"/api/v1/datasets/{dataset_id}")
        assert delete_resp.status_code == 200
        assert delete_resp.json()["status"] == "deleted"

        # Should be gone now
        get_resp = client.get(f"/api/v1/datasets/{dataset_id}")
        assert get_resp.status_code == 404


class TestSessionAPI:
    """Chat session endpoints must work correctly."""

    def test_create_session_for_existing_dataset(self, client, sample_csv_bytes):
        """Creating a session for an existing dataset should work."""
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("session_test.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]

        session_resp = client.post(
            "/api/v1/chat/sessions",
            json={"dataset_id": dataset_id},
        )
        assert session_resp.status_code == 200
        data = session_resp.json()
        assert data["dataset_id"] == dataset_id
        assert data["message_count"] == 0

    def test_create_session_for_nonexistent_dataset(self, client):
        """Creating a session for a nonexistent dataset should fail."""
        session_resp = client.post(
            "/api/v1/chat/sessions",
            json={"dataset_id": "nonexistent-id"},
        )
        assert session_resp.status_code == 404

    def test_list_sessions(self, client, sample_csv_bytes):
        """GET /api/v1/chat/sessions should return sessions."""
        # Create a dataset and session first
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("sessions_list.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]
        client.post("/api/v1/chat/sessions", json={"dataset_id": dataset_id})

        response = client.get("/api/v1/chat/sessions")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_get_nonexistent_session(self, client):
        """GET for nonexistent session should 404."""
        response = client.get("/api/v1/chat/sessions/nonexistent-session-id")
        assert response.status_code == 404

    def test_delete_session(self, client, sample_csv_bytes):
        """DELETE should remove the session."""
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("del_session.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]
        session_resp = client.post(
            "/api/v1/chat/sessions",
            json={"dataset_id": dataset_id},
        )
        session_id = session_resp.json()["id"]

        del_resp = client.delete(f"/api/v1/chat/sessions/{session_id}")
        assert del_resp.status_code == 200

    def test_send_message_requires_ready_dataset(self, client, sample_csv_bytes):
        """Sending a message should fail if dataset is not 'ready'."""
        upload_resp = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("msg_test.csv", sample_csv_bytes, "text/csv")},
        )
        dataset_id = upload_resp.json()["id"]
        session_resp = client.post(
            "/api/v1/chat/sessions",
            json={"dataset_id": dataset_id},
        )
        session_id = session_resp.json()["id"]

        # Dataset is still "processing" — should reject the message
        msg_resp = client.post(
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": "What is the average value?"},
        )
        assert msg_resp.status_code == 400
        assert "not ready" in msg_resp.json()["detail"].lower()


class TestLLMConfigAPI:
    """LLM configuration endpoints must work."""

    def test_get_default_config(self, client):
        """GET /api/v1/config/llm should return default config."""
        response = client.get("/api/v1/config/llm")
        assert response.status_code == 200
        data = response.json()
        assert "active_provider" in data
        assert "claude_model" in data

    def test_update_config(self, client):
        """PUT /api/v1/config/llm should update the configuration."""
        new_config = {
            "active_provider": "ollama",
            "claude_model": "claude-sonnet-4-6",
            "openai_model": "gpt-4o",
            "ollama_model": "llama3.1",
            "ollama_base_url": "http://localhost:11434",
        }

        response = client.put("/api/v1/config/llm", json=new_config)
        assert response.status_code == 200
        data = response.json()
        assert data["active_provider"] == "ollama"

        # Verify it persisted
        get_resp = client.get("/api/v1/config/llm")
        assert get_resp.json()["active_provider"] == "ollama"

    def test_list_models(self, client):
        """GET /api/v1/config/llm/models should return provider model lists."""
        response = client.get("/api/v1/config/llm/models")
        assert response.status_code == 200
        data = response.json()
        assert "claude" in data
        assert "openai" in data
        assert "ollama" in data


class TestExportAPI:
    """Export endpoints should respond without crashing."""

    def test_chart_export_empty_data(self, client):
        """Chart export with empty data should return 400."""
        response = client.post(
            "/api/v1/export/chart",
            json={
                "chart_spec": {
                    "chart_type": "bar",
                    "title": "Test",
                    "data": [],
                },
                "format": "png",
                "width": 800,
                "height": 600,
            },
        )
        assert response.status_code == 400
