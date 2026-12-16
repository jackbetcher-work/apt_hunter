"""Personal Google OAuth2 (PKCE loopback) plus Gmail v1 and Calendar v3 REST connectors."""

from __future__ import annotations

import base64
import hashlib
import html
import http.server
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import webbrowser
from email.message import EmailMessage as MimeEmailMessage
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

from .base import CalendarConnector, CalendarEvent, EmailConnector, EmailMessage

AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"
GMAIL_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_BASE = "https://www.googleapis.com/calendar/v3"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
]


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


class GoogleOAuthClient:
    """Manages OAuth2 Desktop App credentials and automatic token refresh."""

    def __init__(self, credentials_path: Path, token_path: Path) -> None:
        self.credentials_path = credentials_path
        self.token_path = token_path

    def _load_client_info(self) -> dict[str, str]:
        if not self.credentials_path.is_file():
            raise FileNotFoundError(
                f"Google OAuth credentials not found at {self.credentials_path}. "
                "Download a Desktop App OAuth client JSON from your personal Google Cloud project."
            )
        raw = json.loads(self.credentials_path.read_text(encoding="utf-8"))
        section = raw.get("installed") or raw.get("web") or raw
        if "client_id" not in section or "client_secret" not in section:
            raise ValueError("credentials JSON must contain client_id and client_secret")
        return {
            "client_id": section["client_id"],
            "client_secret": section["client_secret"],
            "token_uri": section.get("token_uri", TOKEN_URI),
            "auth_uri": section.get("auth_uri", AUTH_URI),
        }

    def _save_token(self, token_data: dict[str, Any]) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(json.dumps(token_data, indent=2), encoding="utf-8")
        try:
            os.chmod(self.token_path, 0o600)
        except OSError:
            pass

    def authorize(self, *, manual: bool = False) -> dict[str, Any]:
        """Run interactive OAuth2 PKCE flow and persist token_path with mode 0600."""
        info = self._load_client_info()
        state = secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(64)
        challenge = _b64url(hashlib.sha256(verifier.encode("ascii")).digest())

        captured: dict[str, str] = {}
        done = threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                if "error" in params:
                    captured["error"] = params["error"][0]
                if "code" in params:
                    captured["code"] = params["code"][0]
                if "state" in params:
                    captured["state"] = params["state"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<html><body><h3>apt_hunter authorization received.</h3>"
                    b"<p>You can close this tab and return to your terminal.</p></body></html>"
                )
                done.set()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        if manual:
            redirect_uri = "http://127.0.0.1:8765/callback"
            params = {
                "client_id": info["client_id"],
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": " ".join(SCOPES),
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
            url = f"{info['auth_uri']}?{urllib.parse.urlencode(params)}"
            print("Open this URL in your browser and sign in with your DEDICATED AGENT Google account:\n")
            print(f"  {url}\n")
            print("After granting access, your browser will redirect to 127.0.0.1:8765 (which will fail to load).")
            pasted = input("Paste the full redirected URL here: ").strip()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(pasted).query)
            if "error" in qs:
                raise RuntimeError(f"OAuth error: {qs['error'][0]}")
            if qs.get("state", [""])[0] != state:
                raise RuntimeError("OAuth state mismatch; aborting.")
            code = qs.get("code", [""])[0]
        else:
            server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
            port = server.server_address[1]
            redirect_uri = f"http://127.0.0.1:{port}/callback"
            params = {
                "client_id": info["client_id"],
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": " ".join(SCOPES),
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
            url = f"{info['auth_uri']}?{urllib.parse.urlencode(params)}"
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            print("Opening browser for DEDICATED AGENT Google account authorization.")
            print(f"If it does not open, visit:\n  {url}\n")
            print("(On a remote workstation without localhost forwarding, re-run with `--manual`.)")
            try:
                webbrowser.open(url)
            except Exception:
                pass
            if not done.wait(timeout=300):
                server.server_close()
                raise TimeoutError("Timed out waiting for OAuth callback (300s). Try `--manual`.")
            server.server_close()
            if "error" in captured:
                raise RuntimeError(f"OAuth error: {captured['error']}")
            if captured.get("state") != state:
                raise RuntimeError("OAuth state mismatch; aborting.")
            code = captured.get("code", "")

        if not code:
            raise RuntimeError("No authorization code received.")

        resp = requests.post(
            info["token_uri"],
            data={
                "code": code,
                "client_id": info["client_id"],
                "client_secret": info["client_secret"],
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": verifier,
            },
            timeout=20,
        )
        resp.raise_for_status()
        tok = resp.json()
        tok["expires_at"] = time.time() + int(tok.get("expires_in", 3600)) - 60
        self._save_token(tok)
        return tok

    def get_access_token(self) -> str:
        if not self.token_path.is_file():
            raise RuntimeError(
                f"Not authorized yet ({self.token_path} missing). Run `./apt-hunter auth` first."
            )
        tok = json.loads(self.token_path.read_text(encoding="utf-8"))
        if tok.get("access_token") and time.time() < float(tok.get("expires_at", 0)):
            return str(tok["access_token"])
        refresh_token = tok.get("refresh_token")
        if not refresh_token:
            raise RuntimeError("Stored OAuth token expired and has no refresh_token. Run `./apt-hunter auth`.")
        info = self._load_client_info()
        resp = requests.post(
            info["token_uri"],
            data={
                "client_id": info["client_id"],
                "client_secret": info["client_secret"],
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=20,
        )
        resp.raise_for_status()
        refreshed = resp.json()
        tok["access_token"] = refreshed["access_token"]
        tok["expires_at"] = time.time() + int(refreshed.get("expires_in", 3600)) - 60
        if "scope" in refreshed:
            tok["scope"] = refreshed["scope"]
        self._save_token(tok)
        return str(tok["access_token"])

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        token = self.get_access_token()
        headers = dict(kwargs.pop("headers", {}) or {})
        headers["Authorization"] = f"Bearer {token}"
        resp = requests.request(method, url, headers=headers, timeout=20, **kwargs)
        resp.raise_for_status()
        if resp.status_code == 204 or not resp.content:
            return {}
        return resp.json()


def _extract_gmail_body(payload: dict[str, Any]) -> str:
    mime = payload.get("mimeType", "")
    data = (payload.get("body") or {}).get("data")
    if data and mime == "text/plain":
        return _b64url_decode(data).decode("utf-8", errors="replace")
    plain_parts: list[str] = []
    html_parts: list[str] = []
    for part in payload.get("parts") or []:
        pm = part.get("mimeType", "")
        if pm == "text/plain":
            text = _extract_gmail_body(part)
            if text:
                plain_parts.append(text)
        elif pm == "text/html":
            pdata = (part.get("body") or {}).get("data")
            if pdata:
                raw = _b64url_decode(pdata).decode("utf-8", errors="replace")
                html_parts.append(html.unescape(re.sub(r"<[^>]+>", " ", raw)))
        else:
            nested = _extract_gmail_body(part)
            if nested:
                plain_parts.append(nested)
    if plain_parts:
        return "\n".join(plain_parts)
    if html_parts:
        return re.sub(r"\s+", " ", " ".join(html_parts)).strip()
    if data:
        raw = _b64url_decode(data).decode("utf-8", errors="replace")
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()
    return ""


def _parse_gmail_message(raw: dict[str, Any]) -> EmailMessage:
    payload = raw.get("payload") or {}
    headers = {h["name"].lower(): h["value"] for h in payload.get("headers") or [] if "name" in h}
    sender = headers.get("from", "")
    _, sender_email = parseaddr(sender)
    raw_date = headers.get("date", "")
    date_iso = raw_date
    try:
        date_iso = parsedate_to_datetime(raw_date).isoformat()
    except Exception:
        pass
    return EmailMessage(
        id=raw["id"],
        thread_id=raw.get("threadId", ""),
        sender=sender,
        sender_email=sender_email.lower(),
        to=headers.get("to", ""),
        subject=headers.get("subject", ""),
        date_iso=date_iso,
        body=_extract_gmail_body(payload),
        snippet=html.unescape(raw.get("snippet", "")),
        message_id_header=headers.get("message-id", ""),
        labels=list(raw.get("labelIds") or []),
    )


def _encode_mime(*, to: str, subject: str, body: str, in_reply_to: str = "") -> str:
    msg = MimeEmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = in_reply_to
    msg.set_content(body)
    return _b64url(msg.as_bytes())


class GoogleGmailConnector(EmailConnector):
    mode = "google_oauth"

    def __init__(self, oauth: GoogleOAuthClient) -> None:
        self.oauth = oauth
        self._cached_email: str | None = None

    def get_authenticated_email(self) -> str:
        if self._cached_email is None:
            data = self.oauth.request("GET", f"{GMAIL_BASE}/profile")
            self._cached_email = str(data.get("emailAddress") or "").strip().lower()
        return self._cached_email

    def list_messages(self, query: str = "", max_results: int = 25) -> list[EmailMessage]:
        params: dict[str, Any] = {"maxResults": max_results}
        if query:
            params["q"] = query
        listing = self.oauth.request("GET", f"{GMAIL_BASE}/messages", params=params)
        results: list[EmailMessage] = []
        for item in listing.get("messages") or []:
            full = self.oauth.request("GET", f"{GMAIL_BASE}/messages/{item['id']}", params={"format": "full"})
            results.append(_parse_gmail_message(full))
        return results

    def get_thread(self, thread_id: str) -> list[EmailMessage]:
        data = self.oauth.request("GET", f"{GMAIL_BASE}/threads/{thread_id}", params={"format": "full"})
        return [_parse_gmail_message(m) for m in data.get("messages") or []]

    def create_draft(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        message_obj: dict[str, Any] = {"raw": _encode_mime(to=to, subject=subject, body=body, in_reply_to=in_reply_to)}
        if thread_id:
            message_obj["threadId"] = thread_id
        return self.oauth.request("POST", f"{GMAIL_BASE}/drafts", json={"message": message_obj})

    def send_email(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"raw": _encode_mime(to=to, subject=subject, body=body, in_reply_to=in_reply_to)}
        if thread_id:
            payload["threadId"] = thread_id
        return self.oauth.request("POST", f"{GMAIL_BASE}/messages/send", json=payload)

    def ensure_label(self, label_name: str) -> str | None:
        """Return Gmail label ID for label_name (creating it if missing); returns None if scope lacks modify."""
        try:
            data = self.oauth.request("GET", f"{GMAIL_BASE}/labels")
            for lbl in data.get("labels") or []:
                if str(lbl.get("name", "")).lower() == label_name.lower():
                    return str(lbl["id"])
            created = self.oauth.request(
                "POST",
                f"{GMAIL_BASE}/labels",
                json={
                    "name": label_name,
                    "labelListVisibility": "labelShow",
                    "messageListVisibility": "show",
                },
            )
            return str(created.get("id") or "") or None
        except Exception:
            return None

    def set_thread_labels(
        self,
        thread_id: str,
        *,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
    ) -> None:
        """Apply or remove named Gmail labels on a thread (best-effort)."""
        if not thread_id:
            return
        add_ids = [lid for name in (add_labels or []) if (lid := self.ensure_label(name))]
        rem_ids = [lid for name in (remove_labels or []) if (lid := self.ensure_label(name))]
        if not add_ids and not rem_ids:
            return
        try:
            self.oauth.request(
                "POST",
                f"{GMAIL_BASE}/threads/{thread_id}/modify",
                json={"addLabelIds": add_ids, "removeLabelIds": rem_ids},
            )
        except Exception:
            pass


class GoogleCalendarConnector(CalendarConnector):
    mode = "google_oauth"

    def __init__(
        self,
        oauth: GoogleOAuthClient,
        calendar_id: str = "primary",
        extra_freebusy_calendar_ids: list[str] | None = None,
    ) -> None:
        self.oauth = oauth
        self.calendar_id = calendar_id
        self.extra_freebusy_calendar_ids = [
            cid.strip() for cid in (extra_freebusy_calendar_ids or []) if cid and cid.strip() and cid.strip() != calendar_id
        ]

    def _list_freebusy_blocks(
        self, start_iso: str, end_iso: str, timezone_name: str
    ) -> list[CalendarEvent]:
        """Fetch opaque busy blocks from shared read-only calendars (e.g. owner's personal calendar)."""
        if not self.extra_freebusy_calendar_ids:
            return []
        try:
            data = self.oauth.request(
                "POST",
                f"{CALENDAR_BASE}/freeBusy",
                json={
                    "timeMin": start_iso,
                    "timeMax": end_iso,
                    "timeZone": timezone_name,
                    "items": [{"id": cid} for cid in self.extra_freebusy_calendar_ids],
                },
            )
        except Exception:
            return []
        blocks: list[CalendarEvent] = []
        calendars = data.get("calendars") or {}
        for cid, info in calendars.items():
            for idx, busy in enumerate(info.get("busy") or []):
                bs = str(busy.get("start") or "")
                be = str(busy.get("end") or "")
                if bs and be:
                    blocks.append(
                        CalendarEvent(
                            id=f"freebusy:{cid}:{idx}",
                            summary=f"Busy ({cid})",
                            start_iso=bs,
                            end_iso=be,
                            all_day=False,
                            transparent=False,
                        )
                    )
        return blocks

    def list_events(
        self, start_iso: str, end_iso: str, timezone_name: str = "America/New_York"
    ) -> list[CalendarEvent]:
        cid = urllib.parse.quote(self.calendar_id, safe="")
        data = self.oauth.request(
            "GET",
            f"{CALENDAR_BASE}/calendars/{cid}/events",
            params={
                "timeMin": start_iso,
                "timeMax": end_iso,
                "singleEvents": "true",
                "orderBy": "startTime",
                "timeZone": timezone_name,
            },
        )
        events: list[CalendarEvent] = []
        for item in data.get("items") or []:
            if item.get("status") == "cancelled":
                continue
            start_obj = item.get("start") or {}
            end_obj = item.get("end") or {}
            all_day = "date" in start_obj and "dateTime" not in start_obj
            events.append(
                CalendarEvent(
                    id=item["id"],
                    summary=item.get("summary", "(No title)"),
                    start_iso=start_obj.get("dateTime") or f"{start_obj['date']}T00:00:00Z",
                    end_iso=end_obj.get("dateTime") or f"{end_obj['date']}T00:00:00Z",
                    location=item.get("location", ""),
                    description=item.get("description", ""),
                    all_day=all_day,
                    transparent=item.get("transparency") == "transparent",
                )
            )
        events.extend(self._list_freebusy_blocks(start_iso, end_iso, timezone_name))
        events.sort(key=lambda e: e.start_iso)
        return events

    def create_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        location: str = "",
        description: str = "",
        attendees: list[str] | None = None,
        timezone_name: str = "America/New_York",
    ) -> CalendarEvent:
        cid = urllib.parse.quote(self.calendar_id, safe="")
        body: dict[str, Any] = {
            "summary": summary,
            "start": {"dateTime": start_iso, "timeZone": timezone_name},
            "end": {"dateTime": end_iso, "timeZone": timezone_name},
            "location": location,
            "description": description,
        }
        if attendees:
            body["attendees"] = [{"email": addr} for addr in attendees if addr]
        item = self.oauth.request("POST", f"{CALENDAR_BASE}/calendars/{cid}/events", json=body)
        return CalendarEvent(
            id=item["id"],
            summary=item.get("summary", summary),
            start_iso=(item.get("start") or {}).get("dateTime", start_iso),
            end_iso=(item.get("end") or {}).get("dateTime", end_iso),
            location=item.get("location", location),
            description=item.get("description", description),
        )
