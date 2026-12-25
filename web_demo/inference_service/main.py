"""Small service wrapper around the same actual SecureCredits JEPA loader."""
from __future__ import annotations

import hmac
import importlib.metadata
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "web_demo") not in sys.path:
    sys.path.insert(0, str(ROOT / "web_demo"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.jepa_inference import ActualJEPAInferenceService

app = FastAPI(title="SecureCredits JEPA Inference", docs_url=None, redoc_url=None)
service = ActualJEPAInferenceService(ROOT)


def runtime_environment():
    packages = {}
    for name in ("torch", "torch-geometric", "pandas", "numpy", "networkx"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": sys.platform, "packages": packages}


class ScoreRequest(BaseModel):
    account_user_id: str = Field(min_length=1, max_length=128)
    events: list[dict[str, Any]] = Field(max_length=80)


def authorize(authorization: str | None):
    expected = os.getenv("SECURECREDITS_JEPA_SERVICE_TOKEN", "")
    if len(expected) < 32 or not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Service authentication required")
    provided = authorization[7:]
    if not hmac.compare_digest(expected, provided):
        raise HTTPException(status_code=401, detail="Invalid service credential")


@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    authorize(authorization)
    return {"status": "ok", "service": "SecureCredits JEPA", "model_runtime": service.runtime_status(),
            "runtime_environment": runtime_environment()}


@app.post("/score")
def score(request: ScoreRequest, authorization: str | None = Header(default=None)):
    authorize(authorization)
    return service.score_account(request.account_user_id, request.events)
