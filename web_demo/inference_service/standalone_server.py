"""Stdlib loopback server for the existing model environment on Windows.

Use on 127.0.0.1 only. It shares the JSON/auth contract with main.py but does
not require FastAPI inside the model environment.
"""
from __future__ import annotations

import hmac
import importlib.metadata
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "web_demo") not in sys.path:
    sys.path.insert(0, str(ROOT / "web_demo"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.jepa_inference import ActualJEPAInferenceService

service = ActualJEPAInferenceService(ROOT)
token = os.getenv("SECURECREDITS_JEPA_SERVICE_TOKEN", "")
host = os.getenv("SECURECREDITS_JEPA_SERVICE_HOST", "127.0.0.1")
port = int(os.getenv("SECURECREDITS_JEPA_SERVICE_PORT", "8091"))


def runtime_environment():
    packages = {}
    for name in ("torch", "torch-geometric", "pandas", "numpy", "networkx"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": sys.platform, "packages": packages}
if host not in {"127.0.0.1", "localhost", "::1"}:
    raise SystemExit("This stdlib server is loopback-only; use inference_service.main behind a TLS reverse proxy for remote hosts.")


class Handler(BaseHTTPRequestHandler):
    server_version = "SecureCreditsJEPA/1"

    def _send(self, status: int, payload: dict):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        value = self.headers.get("Authorization", "")
        return len(token) >= 32 and value.startswith("Bearer ") and hmac.compare_digest(value[7:], token)

    def do_GET(self):
        if self.path != "/health":
            self._send(404, {"detail": "Not found"})
        elif not self._authorized():
            self._send(401, {"detail": "Service authentication required"})
        else:
            self._send(200, {"status": "ok", "service": "SecureCredits JEPA", "model_runtime": service.runtime_status(),
                             "runtime_environment": runtime_environment()})

    def do_POST(self):
        if self.path != "/score":
            self._send(404, {"detail": "Not found"})
            return
        if not self._authorized():
            self._send(401, {"detail": "Service authentication required"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 2_000_000:
                self._send(413, {"status": "invalid_input", "reason": "Request body must be 1 byte to 2 MB."})
                return
            payload = json.loads(self.rfile.read(size))
            account = payload.get("account_user_id")
            events = payload.get("events")
            if not isinstance(account, str) or not account or not isinstance(events, list) or len(events) > 80:
                self._send(422, {"status": "invalid_input", "reason": "Expected account_user_id and at most 80 event rows."})
                return
            result = service.score_account(account, events)
            print(json.dumps({"event": "inference_request", "status": result.get("status"),
                              "checkpoint_epoch": result.get("checkpoint_epoch"),
                              "threat_score": result.get("threat_score")}, sort_keys=True), flush=True)
            self._send(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(400, {"status": "invalid_input", "reason": f"{type(exc).__name__}: {exc}"})

    def log_message(self, format, *args):
        # Avoid logging authorization headers or event payloads.
        print(f"{self.log_date_time_string()} {self.address_string()} {format % args}", flush=True)


if __name__ == "__main__":
    if len(token) < 32:
        raise SystemExit("Set SECURECREDITS_JEPA_SERVICE_TOKEN to a random secret of at least 32 characters.")
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving authenticated inference on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
