"""Lightweight GCS state sync (SQLite DB, OAuth token, and memory files) for Cloud Run."""

from __future__ import annotations

import os
import urllib.parse
from pathlib import Path
from typing import Any

import requests

from .config import AppConfig
from .store import Store

METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)
GCS_DOWNLOAD_BASE = "https://storage.googleapis.com/storage/v1/b"
GCS_UPLOAD_BASE = "https://storage.googleapis.com/upload/storage/v1/b"

SYNCED_MEMORY_FILES: tuple[str, ...] = (
    "constraints.yaml",
    "preferences.md",
    "profile.yaml",
    "learnings.md",
    "feedback_signals.yaml",
)


def fetch_gcp_access_token(timeout: int = 5) -> str:
    """Fetch an OAuth2 access token from the Cloud Run / GCE metadata server."""
    env_tok = (os.environ.get("GCS_ACCESS_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    resp = requests.get(
        METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
        timeout=timeout,
    )
    resp.raise_for_status()
    token = str(resp.json().get("access_token") or "").strip()
    if not token:
        raise RuntimeError("GCE metadata server returned an empty access_token.")
    return token


class GCSStateSync:
    """Syncs local SQLite DB, refreshed OAuth token, and memory/ files with a private GCS bucket."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.bucket = cfg.state_gcs_bucket
        self.prefix = cfg.state_gcs_prefix

    @property
    def enabled(self) -> bool:
        return bool(self.bucket)

    def _object_name(self, rel_path: str) -> str:
        rel = rel_path.lstrip("/")
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def _sync_manifest(self) -> list[tuple[str, Path]]:
        pairs: list[tuple[str, Path]] = [
            ("data/apt_hunter.db", self.cfg.db_path),
            ("data/google_token.json", self.cfg.token_path),
        ]
        for fname in SYNCED_MEMORY_FILES:
            pairs.append((f"memory/{fname}", self.cfg.memory_dir / fname))
        return pairs

    def download_all(self) -> dict[str, Any]:
        """Download existing state files from GCS into local directories (404s skipped on first boot)."""
        if not self.enabled or not self.bucket:
            return {"enabled": False, "downloaded": [], "missing": []}
        token = fetch_gcp_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        downloaded: list[str] = []
        missing: list[str] = []

        for rel_path, local_path in self._sync_manifest():
            obj_name = self._object_name(rel_path)
            encoded = urllib.parse.quote(obj_name, safe="")
            url = f"{GCS_DOWNLOAD_BASE}/{self.bucket}/o/{encoded}"
            resp = requests.get(url, headers=headers, params={"alt": "media"}, timeout=30)
            if resp.status_code == 404:
                missing.append(rel_path)
                continue
            resp.raise_for_status()
            local_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
            tmp_path.write_bytes(resp.content)
            os.replace(tmp_path, local_path)
            if local_path == self.cfg.token_path:
                try:
                    os.chmod(local_path, 0o600)
                except OSError:
                    pass
            # Clean stale WAL/SHM sidecars after replacing SQLite DB from GCS.
            if local_path == self.cfg.db_path:
                for ext in ("-wal", "-shm"):
                    sidecar = Path(f"{local_path}{ext}")
                    sidecar.unlink(missing_ok=True)
            downloaded.append(rel_path)

        return {"enabled": True, "downloaded": downloaded, "missing": missing}

    def upload_all(self, *, store: Store | None = None) -> dict[str, Any]:
        """Checkpoint SQLite WAL and upload updated state files back to GCS."""
        if not self.enabled or not self.bucket:
            return {"enabled": False, "uploaded": []}
        if store is not None:
            store.checkpoint()
        token = fetch_gcp_access_token()
        uploaded: list[str] = []

        for rel_path, local_path in self._sync_manifest():
            if not local_path.is_file():
                continue
            obj_name = self._object_name(rel_path)
            url = f"{GCS_UPLOAD_BASE}/{self.bucket}/o"
            content_type = "application/octet-stream" if local_path.suffix == ".db" else "text/plain; charset=utf-8"
            resp = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": content_type,
                },
                params={"uploadType": "media", "name": obj_name},
                data=local_path.read_bytes(),
                timeout=30,
            )
            resp.raise_for_status()
            uploaded.append(rel_path)

        return {"enabled": True, "uploaded": uploaded}
