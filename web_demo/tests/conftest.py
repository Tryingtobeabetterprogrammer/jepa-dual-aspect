import pytest
from fastapi.testclient import TestClient

from app.main import create_app


class ModelUnavailableTestService:
    """Explicit test double for the no-model fail-safe; it never returns scores."""

    def score_account(self, account_user_id, events):
        return {"status": "model_unavailable", "reason": "TEST FIXTURE: model execution intentionally unavailable",
                "diagnostics": {"test_fixture": True}}

    def runtime_status(self):
        return {"configured": True, "dependencies_present": False,
                "missing_dependencies": ["TEST FIXTURE: model execution unavailable"],
                "inference_loaded": False, "load_error": None,
                "checkpoint": "outputs/jepa_medium_node/checkpoints/checkpoint_epoch_0010.pt"}


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "securecredits-test.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as test_client:
        yield test_client


def login(client, username="alice_demo", password="AliceDemo!2026"):
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    client.headers.update({"X-CSRF-Token": response.json()["csrf_token"]})
    return response.json()
