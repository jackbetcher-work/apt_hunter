"""Google Cloud Model Armor screening for incoming emails (prevents prompt injection & malicious URIs)."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, replace
from typing import Any

import requests

from .connectors.base import EmailConnector, EmailMessage
from .gcs_sync import fetch_gcp_access_token
from .store import Store

log = logging.getLogger("apt_hunter.model_armor")

MODEL_ARMOR_BLOCKED_LABEL = "MODEL_ARMOR_BLOCKED"
QUARANTINE_GMAIL_LABEL = "apt-hunter/quarantined"
_TEMPLATE_RE = re.compile(r"^projects/([^/]+)/locations/([^/]+)/templates/([^/]+)$")


@dataclass(frozen=True)
class ModelArmorVerdict:
    allowed: bool
    matched_filters: list[str]
    filter_match_state: str
    detail: str = ""


def parse_template_resource(template: str) -> tuple[str, str, str]:
    """Validate and split 'projects/{project}/locations/{location}/templates/{template_id}'."""
    m = _TEMPLATE_RE.fullmatch((template or "").strip())
    if not m:
        raise ValueError(
            "MODEL_ARMOR_TEMPLATE must match "
            "'projects/<project>/locations/<location>/templates/<template_id>'."
        )
    return m.group(1), m.group(2), m.group(3)


def _extract_matched_filters(sanitization_result: dict[str, Any]) -> list[str]:
    """Extract human-readable filter matches from Model Armor v1 sanitizationResult."""
    matched: list[str] = []
    filter_results = sanitization_result.get("filterResults")
    if isinstance(filter_results, dict):
        for key, wrapper in filter_results.items():
            if not isinstance(wrapper, dict):
                continue
            for sub_val in wrapper.values():
                if not isinstance(sub_val, dict):
                    continue
                if sub_val.get("matchState") == "MATCH_FOUND":
                    conf = sub_val.get("confidenceLevel")
                    matched.append(f"{key}:{conf}" if conf else str(key))
    # Fallback if top-level matched without granular filterResults entries.
    if not matched and sanitization_result.get("filterMatchState") == "MATCH_FOUND":
        matched.append("model_armor_policy_match")
    return matched


class ModelArmorClient:
    """Calls Google Cloud Model Armor v1 :sanitizeUserPrompt over REST."""

    def __init__(
        self,
        template: str,
        *,
        fail_closed: bool = True,
        timeout: int = 15,
    ) -> None:
        self.project, self.location, self.template_id = parse_template_resource(template)
        self.template = f"projects/{self.project}/locations/{self.location}/templates/{self.template_id}"
        self.endpoint = (
            f"https://modelarmor.{self.location}.rep.googleapis.com/v1/{self.template}:sanitizeUserPrompt"
        )
        self.fail_closed = fail_closed
        self.timeout = timeout

    def _get_token(self) -> str:
        env_tok = (os.environ.get("MODEL_ARMOR_ACCESS_TOKEN") or "").strip()
        if env_tok:
            return env_tok
        return fetch_gcp_access_token()

    def sanitize_user_prompt(self, text: str) -> ModelArmorVerdict:
        """Screen untrusted incoming email text through Model Armor."""
        snippet = (text or "")[:20000]
        if not snippet.strip():
            return ModelArmorVerdict(allowed=True, matched_filters=[], filter_match_state="NO_MATCH_FOUND")
        try:
            token = self._get_token()
            resp = requests.post(
                self.endpoint,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json={"userPromptData": {"text": snippet}},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            res = body.get("sanitizationResult") if isinstance(body, dict) else None
            if not isinstance(res, dict):
                raise ValueError(f"Unexpected Model Armor response shape: {body}")
            match_state = str(res.get("filterMatchState") or "NO_MATCH_FOUND")
            matched_filters = _extract_matched_filters(res)
            blocked = match_state == "MATCH_FOUND" or bool(matched_filters)
            return ModelArmorVerdict(
                allowed=not blocked,
                matched_filters=matched_filters,
                filter_match_state=match_state,
                detail=str(res.get("invocationResult") or ""),
            )
        except Exception as exc:
            log.warning("Model Armor request failed (%s); fail_closed=%s", exc, self.fail_closed)
            if self.fail_closed:
                return ModelArmorVerdict(
                    allowed=False,
                    matched_filters=["model_armor_unavailable"],
                    filter_match_state="ERROR",
                    detail=f"Fail-closed: {type(exc).__name__}: {exc}",
                )
            return ModelArmorVerdict(
                allowed=True,
                matched_filters=[],
                filter_match_state="ERROR_FAIL_OPEN",
                detail=f"{type(exc).__name__}: {exc}",
            )


class ArmoredEmailConnector(EmailConnector):
    """EmailConnector wrapper that screens every incoming email through Model Armor with SQLite caching."""

    def __init__(
        self,
        *,
        inner: EmailConnector,
        armor: ModelArmorClient,
        store: Store,
        agent_email: str = "",
    ) -> None:
        self.inner = inner
        self.armor = armor
        self.store = store
        self.mode = f"{inner.mode}+model_armor"
        self._agent_email = agent_email.strip().lower()

    def _effective_agent_email(self) -> str:
        return self._agent_email or self.inner.get_authenticated_email().strip().lower()

    def _quarantine_message(self, msg: EmailMessage, matched_filters: list[str]) -> EmailMessage:
        reasons = ", ".join(matched_filters) or "policy_match"
        stub = (
            f"[BLOCKED BY MODEL ARMOR: {reasons}. "
            "Incoming email content was quarantined to prevent malicious prompting.]"
        )
        new_labels = list(msg.labels or [])
        if MODEL_ARMOR_BLOCKED_LABEL not in new_labels:
            new_labels.append(MODEL_ARMOR_BLOCKED_LABEL)
        subj = msg.subject if msg.subject.startswith("[QUARANTINED]") else f"[QUARANTINED] {msg.subject}"
        return replace(msg, subject=subj, body=stub, snippet=stub, labels=new_labels)

    def _screen_message(self, msg: EmailMessage) -> EmailMessage:
        # Outgoing messages already sent by the bot do not need incoming prompt screening.
        if "SENT" in (msg.labels or []):
            return msg
        bot_email = self._effective_agent_email()
        if bot_email and msg.sender_email.strip().lower() == bot_email:
            return msg

        cached = self.store.get_email_security_scan(msg.id)
        if cached is not None:
            if cached["verdict"] == "blocked":
                return self._quarantine_message(msg, cached["matched_filters"])
            return msg

        payload_text = f"From: {msg.sender}\nSubject: {msg.subject}\n\n{msg.body}"
        verdict = self.armor.sanitize_user_prompt(payload_text)
        self.store.record_email_security_scan(
            external_id=msg.id,
            thread_id=msg.thread_id,
            sender=msg.sender,
            subject=msg.subject,
            verdict="allowed" if verdict.allowed else "blocked",
            matched_filters=verdict.matched_filters,
            detail=verdict.detail,
        )
        if not verdict.allowed:
            log.warning(
                "Model Armor BLOCKED incoming email id=%s from=%s filters=%s",
                msg.id,
                msg.sender_email,
                verdict.matched_filters,
            )
            self.inner.set_thread_labels(msg.thread_id, add_labels=[QUARANTINE_GMAIL_LABEL])
            return self._quarantine_message(msg, verdict.matched_filters)
        return msg

    def list_messages(self, query: str = "", max_results: int = 25) -> list[EmailMessage]:
        return [self._screen_message(m) for m in self.inner.list_messages(query=query, max_results=max_results)]

    def get_thread(self, thread_id: str) -> list[EmailMessage]:
        return [self._screen_message(m) for m in self.inner.get_thread(thread_id)]

    def create_draft(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        return self.inner.create_draft(
            to=to, subject=subject, body=body, thread_id=thread_id, in_reply_to=in_reply_to
        )

    def send_email(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        return self.inner.send_email(
            to=to, subject=subject, body=body, thread_id=thread_id, in_reply_to=in_reply_to
        )

    def get_authenticated_email(self) -> str:
        return self.inner.get_authenticated_email()

    def set_thread_labels(
        self,
        thread_id: str,
        *,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
    ) -> None:
        self.inner.set_thread_labels(thread_id, add_labels=add_labels, remove_labels=remove_labels)
