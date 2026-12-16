"""Configuration and environment loading for the apt_hunter Cloud Run service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-2.5-pro"


def load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE lines into os.environ without overwriting existing keys."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ and value != "":
            os.environ[key] = value


@dataclass(frozen=True)
class EmailIdentity:
    """Resolved separation between the human owner and the dedicated bot/agent mailbox."""

    owner_email: str
    agent_email: str
    owner_calendar_id: str

    @property
    def dedicated_agent_inbox(self) -> bool:
        return bool(self.agent_email and self.owner_email and self.agent_email != self.owner_email)


@dataclass(frozen=True)
class AppConfig:
    root_dir: Path
    memory_dir: Path
    data_dir: Path
    db_path: Path
    ics_dir: Path
    credentials_path: Path
    token_path: Path
    gemini_api_key: str | None
    gemini_model: str
    nyc_app_token: str | None
    state_gcs_bucket: str | None = None
    state_gcs_prefix: str = "apt_hunter"
    tick_auth_token: str | None = None
    agent_email: str | None = None
    google_calendar_id: str = "primary"
    owner_calendar_id: str | None = None
    model_armor_template: str | None = None
    model_armor_fail_closed: bool = True
    model_armor_required: bool = False
    port: int = 8080

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_google_credentials(self) -> bool:
        return self.credentials_path.is_file() or bool(os.environ.get("GOOGLE_CREDENTIALS_JSON"))

    @property
    def has_google_token(self) -> bool:
        return self.token_path.is_file() or bool(os.environ.get("GOOGLE_TOKEN_JSON"))

    @property
    def has_model_armor(self) -> bool:
        return bool(self.model_armor_template)

    def ensure_dirs(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ics_dir.mkdir(parents=True, exist_ok=True)

    def materialize_secret_files(self) -> None:
        """Write Secret Manager JSON env vars to local files if the files do not exist yet."""
        self.ensure_dirs()
        cred_json = (os.environ.get("GOOGLE_CREDENTIALS_JSON") or "").strip()
        if cred_json and not self.credentials_path.is_file():
            self.credentials_path.parent.mkdir(parents=True, exist_ok=True)
            self.credentials_path.write_text(cred_json, encoding="utf-8")
            try:
                os.chmod(self.credentials_path, 0o600)
            except OSError:
                pass
        tok_json = (os.environ.get("GOOGLE_TOKEN_JSON") or "").strip()
        if tok_json and not self.token_path.is_file():
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(tok_json, encoding="utf-8")
            try:
                os.chmod(self.token_path, 0o600)
            except OSError:
                pass


def load_config(
    root_dir: Path | None = None,
    *,
    model_override: str | None = None,
) -> AppConfig:
    root = (root_dir or DEFAULT_ROOT).resolve()
    load_dotenv(root / ".env")
    data_dir = Path(os.environ.get("APT_HUNTER_DATA_DIR") or (root / "data"))
    if not data_dir.is_absolute():
        data_dir = (root / data_dir).resolve()
    memory_dir = Path(os.environ.get("APT_HUNTER_MEMORY_DIR") or (root / "memory"))
    if not memory_dir.is_absolute():
        memory_dir = (root / memory_dir).resolve()

    cred_env = os.environ.get("GOOGLE_CREDENTIALS_PATH", "credentials.json")
    cred_path = Path(cred_env)
    if not cred_path.is_absolute():
        cred_path = root / cred_path

    tok_env = os.environ.get("GOOGLE_TOKEN_PATH", str(data_dir / "google_token.json"))
    tok_path = Path(tok_env)
    if not tok_path.is_absolute():
        tok_path = root / tok_path

    ma_template = (os.environ.get("MODEL_ARMOR_TEMPLATE") or "").strip()
    if not ma_template:
        ma_proj = (os.environ.get("MODEL_ARMOR_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
        ma_loc = (os.environ.get("MODEL_ARMOR_LOCATION") or "").strip()
        ma_id = (os.environ.get("MODEL_ARMOR_TEMPLATE_ID") or "").strip()
        if ma_proj and ma_loc and ma_id:
            ma_template = f"projects/{ma_proj}/locations/{ma_loc}/templates/{ma_id}"

    def _env_bool(name: str, default: bool) -> bool:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            return default
        return raw.strip().lower() in ("1", "true", "yes", "on")

    cfg = AppConfig(
        root_dir=root,
        memory_dir=memory_dir,
        data_dir=data_dir,
        db_path=data_dir / "apt_hunter.db",
        ics_dir=data_dir / "ics",
        credentials_path=cred_path,
        token_path=tok_path,
        gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
        gemini_model=model_override or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        nyc_app_token=os.environ.get("NYC_OPEN_DATA_APP_TOKEN") or None,
        state_gcs_bucket=(os.environ.get("STATE_GCS_BUCKET") or "").strip() or None,
        state_gcs_prefix=(os.environ.get("STATE_GCS_PREFIX") or "apt_hunter").strip().strip("/"),
        tick_auth_token=(os.environ.get("TICK_AUTH_TOKEN") or "").strip() or None,
        agent_email=(os.environ.get("AGENT_EMAIL") or "").strip().lower() or None,
        google_calendar_id=(os.environ.get("GOOGLE_CALENDAR_ID") or "primary").strip() or "primary",
        owner_calendar_id=(os.environ.get("OWNER_CALENDAR_ID") or "").strip() or None,
        model_armor_template=ma_template or None,
        model_armor_fail_closed=_env_bool("MODEL_ARMOR_FAIL_CLOSED", True),
        model_armor_required=_env_bool("MODEL_ARMOR_REQUIRED", False),
        port=int(os.environ.get("PORT") or "8080"),
    )
    cfg.ensure_dirs()
    return cfg


def resolve_identity(cfg: AppConfig | None, profile: dict[str, object]) -> EmailIdentity:
    """Single source of truth resolving owner_email vs agent_email and shared read-only owner calendar."""
    applicant = profile.get("applicant") if isinstance(profile.get("applicant"), dict) else {}
    agent_sec = profile.get("agent") if isinstance(profile.get("agent"), dict) else {}

    owner_email = str(applicant.get("email") or "").strip().lower()
    agent_email = (
        (cfg.agent_email if cfg and cfg.agent_email else "")
        or str(agent_sec.get("email") or "").strip().lower()
        or str(applicant.get("agent_email") or "").strip().lower()
    )
    owner_cal = (
        (cfg.owner_calendar_id if cfg and cfg.owner_calendar_id else "")
        or str(agent_sec.get("owner_calendar_id") or "").strip()
        or (owner_email if (agent_email and owner_email and agent_email != owner_email) else "")
    )
    return EmailIdentity(
        owner_email=owner_email,
        agent_email=agent_email,
        owner_calendar_id=owner_cal,
    )
