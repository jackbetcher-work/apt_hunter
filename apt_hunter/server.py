"""Cloud Run HTTP server exposing /healthz, /status, and POST /tick for Cloud Scheduler."""

from __future__ import annotations

import hmac
import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .config import AppConfig, load_config, resolve_identity
from .connectors import GoogleCalendarConnector, GoogleGmailConnector, GoogleOAuthClient
from .gcs_sync import GCSStateSync
from .llm import GeminiLLM
from .memory import MemoryBank
from .model_armor import ArmoredEmailConnector, ModelArmorClient
from .orchestrator import ApartmentOrchestrator
from .store import Store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("apt_hunter.server")


class AptHunterService:
    """Stateless-friendly Cloud Run service wrapping GCS sync + ApartmentOrchestrator."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.sync = GCSStateSync(cfg)
        self._lock = threading.Lock()

    def _check_auth(self, auth_header: str) -> bool:
        expected = self.cfg.tick_auth_token
        if not expected:
            return True
        if not auth_header.startswith("Bearer "):
            return False
        provided = auth_header[len("Bearer ") :].strip()
        return hmac.compare_digest(provided, expected)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self.cfg.ensure_dirs()
            if self.sync.enabled:
                self.sync.download_all()
            self.cfg.materialize_secret_files()
            memory = MemoryBank(self.cfg.memory_dir)
            store = Store(self.cfg.db_path)
            ident = resolve_identity(self.cfg, memory.load_profile())
            constraints = memory.load_constraints()
            top_n = int((constraints.get("scoring") or {}).get("top_candidates") or 5)
            counts = store.summary_counts()
            awaiting = counts["awaiting_review_items"]
            return {
                "status": "ok",
                "model": self.cfg.gemini_model,
                "gemini_configured": self.cfg.has_gemini_key,
                "google_credentials_present": self.cfg.has_google_credentials,
                "google_token_present": self.cfg.has_google_token,
                "owner_email": ident.owner_email or None,
                "agent_email": ident.agent_email or None,
                "dedicated_agent_inbox": ident.dedicated_agent_inbox,
                "owner_calendar_id": ident.owner_calendar_id or None,
                "model_armor": {
                    "enabled": self.cfg.has_model_armor,
                    "required": self.cfg.model_armor_required,
                    "fail_closed": self.cfg.model_armor_fail_closed,
                    "template": self.cfg.model_armor_template,
                    "emails_blocked": counts["emails_blocked_model_armor"],
                },
                "manually_paused": store.is_manually_paused(),
                "gcs_state_bucket": self.cfg.state_gcs_bucket or None,
                "inbox_review_queue": {
                    "awaiting": awaiting,
                    "capacity": top_n,
                    "slots_available": max(0, top_n - awaiting),
                    "backpressure_paused": awaiting >= top_n,
                },
                "memory_entries": len(memory.list_learning_entries()),
                "counts": counts,
            }

    def run_tick(self, *, top_n: int | None = None, max_steps: int | None = None) -> dict[str, Any]:
        """Run one full scheduled cycle: GCS download -> Orchestrator -> GCS upload."""
        if not self._lock.acquire(blocking=False):
            return {"status": "busy", "error": "Another tick is currently running."}

        store: Store | None = None
        sync_down: dict[str, Any] = {}
        sync_up: dict[str, Any] = {}
        try:
            self.cfg.ensure_dirs()
            if self.sync.enabled:
                sync_down = self.sync.download_all()
            self.cfg.materialize_secret_files()

            if not self.cfg.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is required to run /tick.")
            if self.cfg.model_armor_required and not self.cfg.model_armor_template:
                raise RuntimeError(
                    "MODEL_ARMOR_TEMPLATE is required when MODEL_ARMOR_REQUIRED=true."
                )

            memory = MemoryBank(self.cfg.memory_dir)
            store = Store(self.cfg.db_path)
            ident = resolve_identity(self.cfg, memory.load_profile())
            oauth = GoogleOAuthClient(self.cfg.credentials_path, self.cfg.token_path)
            raw_email_conn = GoogleGmailConnector(oauth)
            if self.cfg.model_armor_template:
                armor = ModelArmorClient(
                    self.cfg.model_armor_template,
                    fail_closed=self.cfg.model_armor_fail_closed,
                )
                email_conn = ArmoredEmailConnector(
                    inner=raw_email_conn,
                    armor=armor,
                    store=store,
                    agent_email=ident.agent_email,
                )
            else:
                email_conn = raw_email_conn
            extra_cals = [ident.owner_calendar_id] if ident.owner_calendar_id else []
            cal_conn = GoogleCalendarConnector(
                oauth,
                calendar_id=self.cfg.google_calendar_id,
                extra_freebusy_calendar_ids=extra_cals,
            )
            llm = GeminiLLM(self.cfg.gemini_api_key, model=self.cfg.gemini_model)

            orch = ApartmentOrchestrator(
                llm=llm,
                memory=memory,
                store=store,
                email_conn=email_conn,
                cal_conn=cal_conn,
                ics_dir=self.cfg.ics_dir,
                agent_email=ident.agent_email or None,
                nyc_app_token=self.cfg.nyc_app_token,
            )
            result = orch.run(
                top_n=top_n,
                max_steps=max_steps,
                on_stage=lambda msg: log.info("%s", msg),
            )
            counts = store.summary_counts()
            return {
                "status": result.status,
                "final_answer": result.final_answer,
                "commands": result.commands_result,
                "inbox_review": result.inbox_review_result,
                "search_run_id": result.search_run.run_id if result.search_run else None,
                "schedule_run_id": result.schedule_run.run_id if result.schedule_run else None,
                "counts": counts,
                "gcs_sync_down": sync_down,
            }
        finally:
            try:
                if self.sync.enabled and store is not None:
                    sync_up = self.sync.upload_all(store=store)
                    log.info("Uploaded %d state file(s) to GCS.", len(sync_up.get("uploaded") or []))
            except Exception:
                log.exception("Failed to upload state to GCS.")
            finally:
                self._lock.release()


def make_handler(service: AptHunterService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _require_auth(self) -> bool:
            if not service._check_auth(self.headers.get("Authorization", "")):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return
            if parsed.path == "/status":
                if not self._require_auth():
                    return
                try:
                    self._send_json(HTTPStatus.OK, service.get_status())
                except Exception as exc:
                    log.exception("Error in GET /status")
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/tick":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})
                return
            if not self._require_auth():
                return
            qs = parse_qs(parsed.query)
            body_data: dict[str, Any] = {}
            content_len = int(self.headers.get("Content-Length") or "0")
            if content_len > 0:
                raw_body = self.rfile.read(content_len)
                try:
                    decoded = json.loads(raw_body.decode("utf-8"))
                    if isinstance(decoded, dict):
                        body_data = decoded
                except Exception:
                    pass
            top_n_raw = body_data.get("top_n") or (qs.get("top_n") or [None])[0]
            max_steps_raw = body_data.get("max_steps") or (qs.get("max_steps") or [None])[0]
            top_n = int(top_n_raw) if top_n_raw is not None else None
            max_steps = int(max_steps_raw) if max_steps_raw is not None else None
            try:
                res = service.run_tick(top_n=top_n, max_steps=max_steps)
                code = HTTPStatus.CONFLICT if res.get("status") == "busy" else HTTPStatus.OK
                self._send_json(code, res)
            except Exception as exc:
                log.exception("Error in POST /tick")
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            log.info("%s - %s", self.address_string(), format % args)

    return Handler


def create_server(cfg: AppConfig, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    service = AptHunterService(cfg)
    return ThreadingHTTPServer((host, cfg.port), make_handler(service))


def serve(cfg: AppConfig | None = None) -> int:
    app_cfg = cfg or load_config()
    httpd = create_server(app_cfg)
    log.info(
        "apt_hunter Cloud Run service listening on 0.0.0.0:%d (model=%s, gcs_bucket=%s)",
        app_cfg.port,
        app_cfg.gemini_model,
        app_cfg.state_gcs_bucket or "local-only",
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down server.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())
