"""Abstract interfaces and shared dataclasses for email and calendar connectors."""

from __future__ import annotations

import abc
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class EmailMessage:
    id: str
    thread_id: str
    sender: str
    sender_email: str
    to: str
    subject: str
    date_iso: str
    body: str
    snippet: str = ""
    message_id_header: str = ""
    labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalendarEvent:
    id: str
    summary: str
    start_iso: str
    end_iso: str
    location: str = ""
    description: str = ""
    all_day: bool = False
    transparent: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TimeSlot:
    start_iso: str
    end_iso: str
    label: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EmailConnector(abc.ABC):
    mode: str = "base"

    @abc.abstractmethod
    def list_messages(self, query: str = "", max_results: int = 25) -> list[EmailMessage]:
        raise NotImplementedError

    @abc.abstractmethod
    def get_thread(self, thread_id: str) -> list[EmailMessage]:
        raise NotImplementedError

    @abc.abstractmethod
    def create_draft(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def send_email(
        self,
        *,
        to: str,
        subject: str,
        body: str,
        thread_id: str = "",
        in_reply_to: str = "",
    ) -> dict[str, Any]:
        raise NotImplementedError

    def get_authenticated_email(self) -> str:
        """Return the authenticated mailbox email address if known."""
        return ""

    def set_thread_labels(
        self,
        thread_id: str,
        *,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
    ) -> None:
        """Optional hook to apply/remove mailbox labels on a thread."""
        return None


class CalendarConnector(abc.ABC):
    mode: str = "base"

    @abc.abstractmethod
    def list_events(self, start_iso: str, end_iso: str, timezone_name: str = "America/New_York") -> list[CalendarEvent]:
        raise NotImplementedError

    @abc.abstractmethod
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
        raise NotImplementedError


def _ics_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _to_ics_utc(iso_str: str) -> str:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_ics(
    ics_dir: Path,
    *,
    summary: str,
    start_iso: str,
    end_iso: str,
    location: str = "",
    description: str = "",
    filename_prefix: str = "viewing",
) -> Path:
    """Write a standards-compliant .ics invite file for quick calendar import."""
    ics_dir.mkdir(parents=True, exist_ok=True)
    uid = f"{uuid.uuid4()}@apt-hunter.local"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_start = _to_ics_utc(start_iso)
    safe_end = _to_ics_utc(end_iso)
    slug = "".join(ch if ch.isalnum() else "_" for ch in filename_prefix).strip("_")[:40] or "viewing"
    out_path = ics_dir / f"{slug}_{safe_start}.ics"
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//apt_hunter//NYC Apartment Search//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{stamp}",
        f"DTSTART:{safe_start}",
        f"DTEND:{safe_end}",
        f"SUMMARY:{_ics_escape(summary)}",
    ]
    if location:
        lines.append(f"LOCATION:{_ics_escape(location)}")
    if description:
        lines.append(f"DESCRIPTION:{_ics_escape(description)}")
    lines.extend(["END:VEVENT", "END:VCALENDAR", ""])
    out_path.write_text("\r\n".join(lines), encoding="utf-8")
    return out_path
