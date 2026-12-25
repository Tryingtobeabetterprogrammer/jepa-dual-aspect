"""Authenticated client for an approved Linux inference service."""
from __future__ import annotations

import math
import os
from urllib.parse import urlparse
from typing import Any

import httpx


class RemoteJEPAInferenceService:
    def __init__(self, url: str | None = None, token: str | None = None, timeout: float = 60.0):
        self.url = (url if url is not None else os.getenv("SECURECREDITS_JEPA_SERVICE_URL", "")).rstrip("/")
        self.token = token if token is not None else os.getenv("SECURECREDITS_JEPA_SERVICE_TOKEN", "")
        self.timeout = timeout

    def _configuration_error(self) -> str | None:
        if not self.url or not self.token:
            return "Remote JEPA URL and service token must both be configured."
        parsed = urlparse(self.url)
        if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            return "Remote JEPA endpoint must use HTTPS except for loopback development."
        if len(self.token) < 32:
            return "Remote JEPA service token must contain at least 32 characters."
        return None

    def runtime_status(self) -> dict[str, Any]:
        error = self._configuration_error()
        if error:
            return {"configured": True, "remote": True, "dependencies_present": False,
                    "inference_loaded": False, "load_error": error, "endpoint_configured": bool(self.url)}
        try:
            response = httpx.get(self.url + "/health", headers={"Authorization": f"Bearer {self.token}"}, timeout=3.0)
            response.raise_for_status()
            health = response.json()
            return {"configured": True, "remote": True, "dependencies_present": True,
                    "inference_loaded": bool(health.get("model_runtime", {}).get("dependencies_present")),
                    "endpoint_configured": True, "health": health}
        except Exception as exc:
            return {"configured": True, "remote": True, "dependencies_present": False,
                    "inference_loaded": False, "endpoint_configured": True,
                    "load_error": f"Remote inference service health check failed: {type(exc).__name__}: {exc}"}

    def score_account(self, account_user_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        error = self._configuration_error()
        if error:
            return {"status": "model_unavailable", "reason": error}
        if not account_user_id or not isinstance(events, list) or len(events) > 80:
            return {"status": "invalid_input", "reason": "Account ID is required and event window must contain at most 80 rows."}
        try:
            response = httpx.post(
                self.url + "/score",
                headers={"Authorization": f"Bearer {self.token}"},
                json={"account_user_id": account_user_id, "events": events},
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
            if result.get("status") == "scored":
                threat = float(result["threat_score"])
                assurance = float(result["assurance_score"])
                loss = float(result["jepa_prediction_loss"])
                if not all(math.isfinite(v) for v in (threat, assurance, loss)) or not 0 <= threat <= 1 or not 0 <= assurance <= 1 or loss < 0:
                    return {"status": "uncertain", "reason": "Remote service returned invalid numerical output."}
                for key, value in (("threat_score", threat), ("assurance_score", assurance), ("jepa_prediction_loss", loss)):
                    result[key] = value
                if result.get("checkpoint_epoch") != 10 or not result.get("checkpoint_sha256"):
                    return {"status": "uncertain", "reason": "Remote result does not identify the required epoch 10 checkpoint."}
            elif result.get("status") not in {"invalid_input", "uncertain", "model_unavailable"}:
                return {"status": "uncertain", "reason": "Remote service returned an unknown inference status."}
            return result
        except Exception as exc:
            return {"status": "model_unavailable", "reason": f"Remote inference request failed: {type(exc).__name__}: {exc}"}
