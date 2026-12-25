from fastapi.testclient import TestClient

from app.remote_jepa import RemoteJEPAInferenceService


def test_remote_client_without_configuration_emits_no_score():
    service = RemoteJEPAInferenceService(url="", token="")
    result = service.score_account("account-id", [{"event_type": "login_success"}])
    assert result["status"] == "model_unavailable"
    assert "threat_score" not in result


def test_remote_endpoint_requires_service_bearer_token(monkeypatch):
    monkeypatch.setenv("SECURECREDITS_JEPA_SERVICE_TOKEN", "test-token-that-is-longer-than-thirty-two-characters")
    from inference_service.main import app

    with TestClient(app) as client:
        assert client.get("/health").status_code == 401
        assert client.get("/health", headers={"Authorization": "Bearer wrong-token"}).status_code == 401
        response = client.get("/health", headers={
            "Authorization": "Bearer test-token-that-is-longer-than-thirty-two-characters",
        })
        assert response.status_code == 200
        assert response.json()["service"] == "SecureCredits JEPA"
        assert "model_runtime" in response.json()
