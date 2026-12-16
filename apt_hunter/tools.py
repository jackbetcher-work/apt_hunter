"""Tool handlers, tour-slot scheduling, PII checks, and scoped specialist registries."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .config import resolve_identity
from .connectors.base import CalendarConnector, EmailConnector, TimeSlot
from .ingest import check_building, classify_email, parse_alert_email
from .llm import GeminiLLM
from .memory import MemoryBank
from .model_armor import MODEL_ARMOR_BLOCKED_LABEL
from .react_agent import ToolRegistry, ToolSpec
from .review_gate import send_apartment_review_email
from .store import Store

ALERT_GMAIL_QUERY = (
    "(from:streeteasy.com OR from:zillow.com OR from:renthop.com OR from:leasebreak.com "
    "OR from:listingsproject.com OR from:hotpads.com OR from:apartments.com "
    "OR from:craigslist.org OR from:trulia.com OR subject:viewing OR subject:apartment OR subject:showing) "
    "-in:sent -from:me newer_than:14d"
)

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Possible SSN (XXX-XX-XXXX)", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("Possible unformatted SSN", re.compile(r"\b(?:ssn|social security)\s*[:#-]?\s*\d{9}\b", re.IGNORECASE)),
    ("Possible payment card number", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("Possible bank routing/account number", re.compile(r"\b(?:routing|account)\s*(?:number|no\.?|#)\s*[:\-]?\s*\d{6,17}\b", re.IGNORECASE)),
]


def scan_pii(text: str) -> list[str]:
    warnings: list[str] = []
    for label, pattern in PII_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0)
            digits = re.sub(r"\D", "", snippet)
            if label == "Possible payment card number" and len(digits) < 13:
                continue
            if label not in warnings:
                warnings.append(label)
            break
    return warnings


def _parse_hhmm(value: str) -> tuple[int, int]:
    parts = value.strip().split(":")
    return int(parts[0]), int(parts[1])


def _parse_iso(iso_str: str, tz: ZoneInfo) -> datetime:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _format_slot_label(start: datetime, end: datetime) -> str:
    tz_abbr = start.tzname() or ""
    s_time = start.strftime("%I:%M %p").lstrip("0")
    e_time = end.strftime("%I:%M %p").lstrip("0")
    return f"{start.strftime('%a, %b %d')} at {s_time} - {e_time} {tz_abbr}".strip()


def find_open_tour_slots(
    cal_conn: CalendarConnector,
    constraints: dict[str, Any],
    store: Store,
    *,
    limit: int = 6,
    now: datetime | None = None,
) -> list[TimeSlot]:
    """Compute conflict-free viewing slots honoring preferred windows and transit buffers."""
    tz_name = str(constraints.get("timezone") or "America/New_York")
    tz = ZoneInfo(tz_name)
    windows = constraints.get("viewing_windows") or {}
    duration = int(windows.get("duration_minutes") or 30)
    buffer_min = int(windows.get("transit_buffer_minutes") or 30)
    lookahead = int(windows.get("lookahead_days") or 7)
    max_per_day = int(windows.get("max_viewings_per_day") or 4)
    weekday_wins = windows.get("weekdays") or [{"start": "17:30", "end": "19:30"}]
    weekend_wins = windows.get("weekends") or [{"start": "10:00", "end": "17:00"}]

    current = now.astimezone(tz) if now else datetime.now(tz)
    earliest_allowed = current + timedelta(hours=2)
    range_start = datetime(current.year, current.month, current.day, 0, 0, tzinfo=tz)
    range_end = range_start + timedelta(days=lookahead + 1)

    events = cal_conn.list_events(range_start.isoformat(), range_end.isoformat(), timezone_name=tz_name)
    busy: list[tuple[datetime, datetime]] = []
    for ev in events:
        if ev.all_day or ev.transparent:
            continue
        ev_s = _parse_iso(ev.start_iso, tz) - timedelta(minutes=buffer_min)
        ev_e = _parse_iso(ev.end_iso, tz) + timedelta(minutes=buffer_min)
        busy.append((ev_s, ev_e))

    scheduled_by_day: dict[str, int] = {}
    for v in store.list_viewings(status="scheduled"):
        vs = _parse_iso(v["start_iso"], tz)
        ve = _parse_iso(v["end_iso"], tz)
        day_key = vs.strftime("%Y-%m-%d")
        scheduled_by_day[day_key] = scheduled_by_day.get(day_key, 0) + 1
        busy.append((vs - timedelta(minutes=buffer_min), ve + timedelta(minutes=buffer_min)))

    slots: list[TimeSlot] = []
    step = timedelta(minutes=30)
    dur_td = timedelta(minutes=duration)

    for day_offset in range(lookahead):
        day = (range_start + timedelta(days=day_offset)).date()
        day_key = day.strftime("%Y-%m-%d")
        if scheduled_by_day.get(day_key, 0) >= max_per_day:
            continue
        day_windows = weekend_wins if day.weekday() >= 5 else weekday_wins
        for win in day_windows:
            sh, sm = _parse_hhmm(win["start"])
            eh, em = _parse_hhmm(win["end"])
            cursor = datetime(day.year, day.month, day.day, sh, sm, tzinfo=tz)
            win_end = datetime(day.year, day.month, day.day, eh, em, tzinfo=tz)
            while cursor + dur_td <= win_end:
                cand_end = cursor + dur_td
                if cursor >= earliest_allowed:
                    conflict = any(cursor < be and cand_end > bs for bs, be in busy)
                    if not conflict:
                        slots.append(
                            TimeSlot(
                                start_iso=cursor.isoformat(),
                                end_iso=cand_end.isoformat(),
                                label=_format_slot_label(cursor, cand_end),
                            )
                        )
                        if len(slots) >= limit:
                            return slots
                        cursor += timedelta(minutes=duration + buffer_min)
                        continue
                cursor += step
    return slots


def ingest_inbox_alerts(
    email_conn: EmailConnector,
    store: Store,
    *,
    max_results: int = 25,
    query: str = "",
    include_processed: bool = False,
    owner_email: str = "",
    agent_email: str = "",
) -> dict[str, Any]:
    """Scan inbox oldest-first, parse & deduplicate listing alerts, and surface broker replies."""
    effective_query = query or ALERT_GMAIL_QUERY
    messages = email_conn.list_messages(query=effective_query, max_results=max_results)
    messages.sort(key=lambda m: m.date_iso)

    owner_low = owner_email.strip().lower()
    agent_low = (agent_email or email_conn.get_authenticated_email() or "").strip().lower()
    unseen = [
        m for m in messages
        if (include_processed or not store.is_email_processed(m.id))
        and "SENT" not in (m.labels or [])
        and not (agent_low and m.sender_email.strip().lower() == agent_low)
    ]
    created_count = 0
    updated_count = 0
    touched_ids: list[int] = []
    broker_replies: list[dict[str, Any]] = []
    other_count = 0
    blocked_count = 0

    # Quarantine any incoming emails flagged by Model Armor before parsing or classification.
    safe_unseen = []
    for msg in unseen:
        if MODEL_ARMOR_BLOCKED_LABEL in (msg.labels or []):
            store.mark_email_processed(msg.id, msg.thread_id, msg.sender, msg.subject, "blocked_malicious")
            blocked_count += 1
            continue
        safe_unseen.append(msg)

    classified = [
        (
            m,
            "owner_command"
            if (owner_low and m.sender_email.strip().lower() == owner_low and classify_email(m) != "user_review_reply")
            else classify_email(m),
        )
        for m in safe_unseen
    ]

    # Pass 1: ingest alerts first so replies in the same batch match newly created listings.
    for msg, kind in classified:
        if kind != "alert":
            continue
        parsed_list = parse_alert_email(msg)
        for item in parsed_list:
            listing, created = store.upsert_listing(item)
            touched_ids.append(listing["id"])
            if created:
                created_count += 1
            else:
                updated_count += 1
        store.mark_email_processed(msg.id, msg.thread_id, msg.sender, msg.subject, kind)

    # Pass 2: match broker replies and record their thread metadata (leave review replies & owner commands for Stage 0).
    for msg, kind in classified:
        if kind in ("alert", "user_review_reply", "owner_command"):
            continue
        if kind == "broker_reply":
            matched = store.find_listing_by_broker_or_address(
                broker_email=msg.sender_email,
                text=f"{msg.subject}\n{msg.body}",
            )
            if matched:
                updates: dict[str, Any] = {
                    "broker_thread_id": msg.thread_id,
                    "broker_last_message_id": msg.message_id_header,
                }
                if not matched.get("broker_email"):
                    updates["broker_email"] = msg.sender_email
                store.update_listing_fields(matched["id"], **updates)
            broker_replies.append(
                {
                    "email_id": msg.id,
                    "thread_id": msg.thread_id,
                    "message_id_header": msg.message_id_header,
                    "sender": msg.sender,
                    "sender_email": msg.sender_email,
                    "subject": msg.subject,
                    "date_iso": msg.date_iso,
                    "snippet": msg.snippet,
                    "body_preview": msg.body[:800],
                    "matched_listing_id": matched["id"] if matched else None,
                    "matched_listing_title": matched["title"] if matched else "",
                }
            )
        else:
            other_count += 1
        store.mark_email_processed(msg.id, msg.thread_id, msg.sender, msg.subject, kind)

    return {
        "emails_fetched": len(messages),
        "emails_scanned": len(unseen),
        "listings_created": created_count,
        "listings_updated": updated_count,
        "touched_listing_ids": sorted(set(touched_ids)),
        "broker_replies": broker_replies,
        "blocked_malicious": blocked_count,
        "other_emails_skipped": other_count,
    }


def _compact_listing(item: dict[str, Any], *, reviewed_ids: set[int] | None = None) -> dict[str, Any]:
    return {
        "id": item["id"],
        "title": item["title"],
        "address": item["address"],
        "unit": item["unit"],
        "neighborhood": item["neighborhood"],
        "borough": item["borough"],
        "rent": item["rent"],
        "no_fee": item["no_fee"],
        "beds": item["beds"],
        "baths": item["baths"],
        "score": item["score"],
        "score_tier": item["score_tier"],
        "score_warnings": item["score_warnings"],
        "status": item["status"],
        "visitation_status": item.get("visitation_status", "unknown"),
        "visitation_slots": item.get("visitation_slots", []),
        "in_review_queue": item["id"] in reviewed_ids if reviewed_ids is not None else False,
        "sources": item["sources"],
        "broker_name": item["broker_name"],
        "broker_email": item["broker_email"],
        "broker_phone": item["broker_phone"],
        "has_building_report": item["building_report"] is not None,
        "price_changes": len(item["price_history"]),
    }


SEARCHER_TOOLS: frozenset[str] = frozenset({
    "ingest_alert_emails",
    "list_listings",
    "get_listing",
    "score_listing",
    "check_nyc_building",
    "update_listing_status",
    "inspect_memories",
    "compact_memories",
    "add_learning",
})

SCHEDULER_TOOLS: frozenset[str] = frozenset({
    "list_listings",
    "get_listing",
    "score_listing",
    "search_emails",
    "get_email_thread",
    "find_tour_slots",
    "update_listing_status",
    "send_clarification_email",
    "queue_apartment_for_review",
    "get_application_readiness",
    "inspect_memories",
    "compact_memories",
    "add_learning",
})


def build_tool_registry(
    *,
    store: Store,
    memory: MemoryBank,
    email_conn: EmailConnector,
    cal_conn: CalendarConnector,
    llm: GeminiLLM,
    agent_email: str | None = None,
    nyc_app_token: str | None = None,
    allowed_tools: frozenset[str] | set[str] | None = None,
) -> ToolRegistry:
    """Register tools (optionally filtered to a specialist agent's allowed tool set)."""
    reg = ToolRegistry()

    def _identity() -> tuple[str, str]:
        ident = resolve_identity(None, memory.load_profile())
        resolved_agent = (agent_email or ident.agent_email or email_conn.get_authenticated_email() or "").strip().lower()
        return ident.owner_email, resolved_agent

    def _add(spec: ToolSpec) -> None:
        if allowed_tools is None or spec.name in allowed_tools:
            reg.register(spec)

    def _ingest_handler(a: dict[str, Any]) -> dict[str, Any]:
        owner_em, agent_em = _identity()
        return ingest_inbox_alerts(
            email_conn,
            store,
            max_results=int(a.get("max_results", 25)),
            query=str(a.get("query", "")),
            include_processed=bool(a.get("include_processed", False)),
            owner_email=owner_em,
            agent_email=agent_em,
        )

    _add(
        ToolSpec(
            name="ingest_alert_emails",
            description="Scan the inbox for new saved-search listing alerts (deduplicating into SQLite) and return any new broker replies.",
            parameters={
                "type": "object",
                "properties": {
                    "max_results": {"type": "integer", "default": 25},
                    "query": {"type": "string", "description": "Optional Gmail search query override"},
                    "include_processed": {"type": "boolean", "default": False},
                },
            },
            handler=_ingest_handler,
        )
    )

    _add(
        ToolSpec(
            name="search_emails",
            description="Search inbox messages (read-only) by keyword or Gmail query.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
            handler=lambda a: {
                "messages": [
                    {
                        "id": m.id,
                        "thread_id": m.thread_id,
                        "sender": m.sender,
                        "sender_email": m.sender_email,
                        "subject": m.subject,
                        "date_iso": m.date_iso,
                        "snippet": m.snippet,
                        "body_preview": m.body[:600],
                    }
                    for m in email_conn.list_messages(
                        query=str(a.get("query", "")), max_results=int(a.get("max_results", 10))
                    )
                ]
            },
        )
    )

    _add(
        ToolSpec(
            name="get_email_thread",
            description="Read all messages in a broker email thread by thread_id (read-only).",
            parameters={
                "type": "object",
                "properties": {"thread_id": {"type": "string"}},
                "required": ["thread_id"],
            },
            handler=lambda a: {
                "messages": [m.to_dict() for m in email_conn.get_thread(str(a["thread_id"]))]
            },
        )
    )

    _add(
        ToolSpec(
            name="list_listings",
            description="List tracked apartments sorted by score descending.",
            parameters={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "description": "Optional filter: new, contacted, viewing_scheduled, toured, applied, rejected"},
                    "min_score": {"type": "integer"},
                    "limit": {"type": "integer", "default": 30},
                },
            },
            handler=lambda a: (
                lambda rev_ids: {
                    "listings": [
                        _compact_listing(x, reviewed_ids=rev_ids)
                        for x in store.list_listings(
                            status=a.get("status"),
                            min_score=a.get("min_score"),
                            limit=int(a.get("limit", 30)),
                        )
                    ]
                }
            )(store.reviewed_listing_ids()),
        )
    )

    _add(
        ToolSpec(
            name="get_listing",
            description="Fetch full details, price history, URLs, raw text, and NYC building report for one listing.",
            parameters={
                "type": "object",
                "properties": {"listing_id": {"type": "integer"}},
                "required": ["listing_id"],
            },
            handler=lambda a: store.get_listing(int(a["listing_id"])) or {"error": "Listing not found"},
        )
    )

    def _score_handler(a: dict[str, Any]) -> dict[str, Any]:
        lid = int(a["listing_id"])
        item = store.get_listing(lid)
        if not item:
            return {"error": f"Listing {lid} not found"}
        res = memory.score_listing(item, building_report=item.get("building_report"))
        store.update_listing_fields(
            lid,
            score=res.score,
            score_tier=res.tier,
            score_reasons=res.reasons,
            score_warnings=res.warnings,
        )
        return {
            "listing_id": lid,
            "title": item["title"],
            "score": res.score,
            "tier": res.tier,
            "hard_fail": res.hard_fail,
            "reasons": res.reasons,
            "warnings": res.warnings,
        }

    _add(
        ToolSpec(
            name="score_listing",
            description="Score a listing (0-100) against memory/constraints.yaml, learned feedback signals, and any saved NYC Open Data building report.",
            parameters={
                "type": "object",
                "properties": {"listing_id": {"type": "integer"}},
                "required": ["listing_id"],
            },
            handler=_score_handler,
        )
    )

    def _building_handler(a: dict[str, Any]) -> dict[str, Any]:
        lid = a.get("listing_id")
        if lid is not None:
            item = store.get_listing(int(lid))
            if not item:
                return {"error": f"Listing {lid} not found"}
            address = item.get("address", "")
            borough = item.get("borough", "")
        else:
            address = str(a.get("address", ""))
            borough = str(a.get("borough", ""))
        report = check_building(address, borough, app_token=nyc_app_token)
        if lid is not None:
            store.update_listing_fields(int(lid), building_report=report)
            if report.get("status") == "ok":
                item = store.get_listing(int(lid))
                if item:
                    res = memory.score_listing(item, building_report=report)
                    store.update_listing_fields(
                        int(lid),
                        score=res.score,
                        score_tier=res.tier,
                        score_reasons=res.reasons,
                        score_warnings=res.warnings,
                    )
                    report["updated_score"] = res.score
                    report["updated_tier"] = res.tier
        return report

    _add(
        ToolSpec(
            name="check_nyc_building",
            description="Query free NYC Open Data (HPD violations, HPD bedbug reports, 12-month 311 complaints) for a listing or address.",
            parameters={
                "type": "object",
                "properties": {
                    "listing_id": {"type": "integer"},
                    "address": {"type": "string"},
                    "borough": {"type": "string"},
                },
            },
            handler=_building_handler,
        )
    )

    _add(
        ToolSpec(
            name="find_tour_slots",
            description="Find open apartment viewing slots honoring preferred viewing_windows, calendar events, scheduled viewings, and transit buffer.",
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 6}},
            },
            handler=lambda a: {
                "slots": [
                    s.to_dict()
                    for s in find_open_tour_slots(
                        cal_conn, memory.load_constraints(), store, limit=int(a.get("limit", 6))
                    )
                ]
            },
        )
    )

    def _update_listing_handler(a: dict[str, Any]) -> dict[str, Any]:
        lid = int(a["listing_id"])
        if not store.get_listing(lid):
            return {"error": "Listing not found"}
        updates: dict[str, Any] = {}
        for key in ("status", "notes", "available_date"):
            if key in a and a[key] is not None:
                updates[key] = str(a[key])
        if "visitation_status" in a and a["visitation_status"] is not None:
            vs = str(a["visitation_status"]).strip().lower()
            valid_vs = {"unknown", "clarification_sent", "available", "unavailable"}
            if vs not in valid_vs:
                return {"error": f"Invalid visitation_status '{vs}'. Must be one of: {', '.join(sorted(valid_vs))}"}
            updates["visitation_status"] = vs
        if "visitation_slots" in a and a["visitation_slots"] is not None:
            raw_slots = a["visitation_slots"]
            updates["visitation_slots"] = [str(s) for s in raw_slots] if isinstance(raw_slots, list) else [str(raw_slots)]
        for num_key in ("rent", "sqft"):
            if num_key in a and a[num_key] is not None:
                updates[num_key] = int(a[num_key])
        for flt_key in ("beds", "baths"):
            if flt_key in a and a[flt_key] is not None:
                updates[flt_key] = float(a[flt_key])
        if "no_fee" in a and a["no_fee"] is not None:
            updates["no_fee"] = bool(a["no_fee"])
        updated = store.update_listing_fields(lid, **updates)
        return _compact_listing(updated) if updated else {"error": "Listing not found"}

    _add(
        ToolSpec(
            name="update_listing_status",
            description=(
                "Update a listing's pipeline status, notes, visitation availability "
                "(visitation_status, visitation_slots), or clarified unit specs (rent, beds, baths, sqft, no_fee, available_date)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "listing_id": {"type": "integer"},
                    "status": {"type": "string", "description": "new, contacted, viewing_scheduled, toured, applied, rejected, archived"},
                    "notes": {"type": "string"},
                    "visitation_status": {"type": "string", "description": "unknown, clarification_sent, available, or unavailable"},
                    "visitation_slots": {"type": "array", "items": {"type": "string"}, "description": "Confirmed tour times overlapping user's available hours"},
                    "rent": {"type": "integer"},
                    "beds": {"type": "number"},
                    "baths": {"type": "number"},
                    "sqft": {"type": "integer"},
                    "no_fee": {"type": "boolean"},
                    "available_date": {"type": "string"},
                },
                "required": ["listing_id"],
            },
            handler=_update_listing_handler,
        )
    )

    def _send_clarification_email_handler(a: dict[str, Any]) -> dict[str, Any]:
        to_addr = str(a.get("to") or "").strip()
        subject = str(a.get("subject") or "").strip()
        body = str(a.get("body") or "").strip()
        raw_questions = a.get("questions")
        questions = [str(q).strip() for q in raw_questions if str(q).strip()] if isinstance(raw_questions, list) else []
        if not to_addr or not subject or not body:
            return {"sent": False, "error": "send_clarification_email requires non-empty to, subject, and body"}
        owner_em, agent_em = _identity()
        if to_addr.lower() in {addr for addr in (owner_em, agent_em) if addr}:
            return {
                "sent": False,
                "error": (
                    f"Blocked: '{to_addr}' is the owner or bot email, not a broker. "
                    "Use `queue_apartment_for_review` to email the owner."
                ),
            }
        if not questions:
            return {
                "sent": False,
                "error": (
                    "send_clarification_email requires a non-empty `questions` list specifying the clarifying "
                    "information needed (e.g. open viewing dates/times, bathroom count, gross vs net rent)."
                ),
            }
        pii_warnings = scan_pii(f"{subject}\n{body}")
        if pii_warnings:
            return {
                "sent": False,
                "error": "Blocked: potential PII detected in clarification email. Remove sensitive info before sending.",
                "pii_warnings": pii_warnings,
            }

        listing_id = int(a["listing_id"]) if a.get("listing_id") is not None else None
        thread_id = str(a.get("thread_id") or "").strip()
        in_reply_to = str(a.get("in_reply_to") or "").strip()
        is_reply = bool(thread_id) or bool(in_reply_to)

        if is_reply and store.has_sent_clarification_reply(thread_id, in_reply_to):
            return {
                "sent": False,
                "skipped": True,
                "reason": "Already sent a clarification reply on this thread/message.",
            }
        if listing_id is not None and not is_reply:
            if store.has_outbound_email_for_listing(listing_id, kind="clarification"):
                return {
                    "sent": False,
                    "skipped": True,
                    "reason": f"Listing #{listing_id} already has a sent clarification email.",
                }

        send_result = email_conn.send_email(
            to=to_addr,
            subject=subject,
            body=body,
            thread_id=thread_id,
            in_reply_to=in_reply_to,
        )
        audit = store.record_outbound_email(
            kind="clarification",
            listing_id=listing_id,
            recipient=to_addr,
            subject=subject,
            payload={
                "to": to_addr,
                "subject": subject,
                "body": body,
                "questions": questions,
                "thread_id": thread_id,
                "in_reply_to": in_reply_to,
            },
            rationale=str(a.get("rationale") or "").strip(),
            execution_result=send_result,
        )
        if listing_id is not None:
            item = store.get_listing(listing_id)
            if item:
                field_updates: dict[str, Any] = {}
                if item.get("status") == "new":
                    field_updates["status"] = "contacted"
                if item.get("visitation_status", "unknown") == "unknown":
                    field_updates["visitation_status"] = "clarification_sent"
                sent_tid = str(send_result.get("thread_id") or send_result.get("threadId") or "")
                if sent_tid and not item.get("broker_thread_id"):
                    field_updates["broker_thread_id"] = sent_tid
                if field_updates:
                    store.update_listing_fields(listing_id, **field_updates)
        return {
            "sent": True,
            "audit_id": audit["id"],
            "to": to_addr,
            "subject": subject,
            "questions": questions,
            "result": send_result,
        }

    _add(
        ToolSpec(
            name="send_clarification_email",
            description=(
                "Send an email DIRECTLY to a broker/agent strictly to gather clarifying information, "
                "such as open viewing dates/times during the user's available hours, bathroom count, "
                "gross vs. net effective rent, broker fee, or unconfirmed must-haves. Blocked automatically if PII is detected. "
                "Do NOT use this to book/commit to a tour (use queue_apartment_for_review so the user approves via email)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "listing_id": {"type": ["integer", "null"]},
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific clarifying questions being asked (required, non-empty)",
                    },
                    "thread_id": {"type": "string"},
                    "in_reply_to": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["to", "subject", "body", "questions"],
            },
            handler=_send_clarification_email_handler,
        )
    )

    def _queue_apartment_review_handler(a: dict[str, Any]) -> dict[str, Any]:
        lid = int(a["listing_id"])
        listing = store.get_listing(lid)
        if not listing:
            return {"sent": False, "error": f"Listing #{lid} not found"}
        constraints = memory.load_constraints()
        top_n = int(a.get("top_n") or (constraints.get("scoring") or {}).get("top_candidates") or 5)
        return send_apartment_review_email(
            store=store,
            memory=memory,
            email_conn=email_conn,
            listing=listing,
            top_n=top_n,
        )

    _add(
        ToolSpec(
            name="queue_apartment_for_review",
            description=(
                "Send an individual review email for a single verified, ready apartment (criteria met + "
                "confirmed visitation availability during user's open hours) into the user's inbox queue. "
                "Bounded by top_n sliding-window backpressure: stops once N apartments are awaiting user email review."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "listing_id": {"type": "integer"},
                    "top_n": {"type": "integer", "description": "Optional inbox review queue capacity N"},
                },
                "required": ["listing_id"],
            },
            handler=_queue_apartment_review_handler,
        )
    )

    _add(
        ToolSpec(
            name="inspect_memories",
            description=(
                "Inspect the current sanitized memory bank (memory/learnings.md entries and "
                "memory/feedback_signals.yaml structured likes/dislikes) on demand."
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _a: (
                lambda entries, signals: {
                    "entry_count": len(entries),
                    "entries": entries,
                    "signals": signals,
                }
            )(memory.list_learning_entries(), memory.load_feedback_signals()),
        )
    )

    def _compact_memories_handler(a: dict[str, Any]) -> dict[str, Any]:
        max_entries = int(a.get("max_entries", 100))
        use_semantic = bool(a.get("semantic", True))
        if use_semantic:
            res = memory.semantic_compact_memories(llm=llm, max_entries=max_entries)
            if res.get("mode") == "semantic":
                store.reset_memory_ingestions_since_compact(compacted_entry_count=res["after_entries"])
        else:
            det = memory.compact_memories(max_entries=max_entries)
            res = {**det, "mode": "deterministic", "fallback_reason": "disabled", "merges": []}
        return {
            **res,
            "entries": memory.list_learning_entries(),
        }

    _add(
        ToolSpec(
            name="compact_memories",
            description=(
                "Run on-demand sanitization, Gemini-powered semantic deduplication and contradiction "
                "reconciliation (falling back cleanly to deterministic token compaction if offline), "
                "and compaction on memory storage (memory/learnings.md and memory/feedback_signals.yaml), "
                "returning compaction counts, mode, merge notes, and the compacted memory snapshot."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "max_entries": {
                        "type": "integer",
                        "default": 100,
                        "description": "Maximum number of compacted memory entries to retain",
                    },
                    "semantic": {
                        "type": "boolean",
                        "default": True,
                        "description": "Use Gemini semantic compaction when available (falls back to deterministic compaction automatically).",
                    },
                },
            },
            handler=_compact_memories_handler,
        )
    )

    _add(
        ToolSpec(
            name="add_learning",
            description="Sanitize, deduplicate, and append a durable user preference note to memory/learnings.md.",
            parameters={
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
            },
            handler=lambda a: memory.append_learning(str(a["note"]), source="agent"),
        )
    )

    _add(
        ToolSpec(
            name="get_application_readiness",
            description="Check which non-sensitive NYC application packet documents are ready vs missing in memory/profile.yaml.",
            parameters={"type": "object", "properties": {}},
            handler=lambda a: {
                "documents": memory.load_profile().get("application_documents", []),
            },
        )
    )

    return reg


def build_searcher_tool_registry(
    *,
    store: Store,
    memory: MemoryBank,
    email_conn: EmailConnector,
    cal_conn: CalendarConnector,
    llm: GeminiLLM,
    agent_email: str | None = None,
    nyc_app_token: str | None = None,
) -> ToolRegistry:
    """Scoped tool registry for CandidateSearcherAgent (discovery, scoring, building checks, memory)."""
    return build_tool_registry(
        store=store,
        memory=memory,
        email_conn=email_conn,
        cal_conn=cal_conn,
        llm=llm,
        agent_email=agent_email,
        nyc_app_token=nyc_app_token,
        allowed_tools=SEARCHER_TOOLS,
    )


def build_scheduler_tool_registry(
    *,
    store: Store,
    memory: MemoryBank,
    email_conn: EmailConnector,
    cal_conn: CalendarConnector,
    llm: GeminiLLM,
    agent_email: str | None = None,
    nyc_app_token: str | None = None,
) -> ToolRegistry:
    """Scoped tool registry for SchedulerAgent (verification, broker outreach, tour slots, inbox review queue)."""
    return build_tool_registry(
        store=store,
        memory=memory,
        email_conn=email_conn,
        cal_conn=cal_conn,
        llm=llm,
        agent_email=agent_email,
        nyc_app_token=nyc_app_token,
        allowed_tools=SCHEDULER_TOOLS,
    )
