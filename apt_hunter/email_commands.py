"""Standalone email command handler (strictly owner-authenticated, Gemini-parsed)."""

from __future__ import annotations

import json
import re
from typing import Any

from .config import resolve_identity
from .connectors.base import EmailConnector, EmailMessage
from .ingest import check_building, parse_listing_text, safe_fetch_listing_url
from .llm import GeminiLLM
from .memory import MemoryBank
from .model_armor import MODEL_ARMOR_BLOCKED_LABEL
from .review_gate import REVIEW_EMAIL_MARKER, strip_email_quotes
from .store import Store

COMMAND_REPLY_PREFIX = "[apt_hunter reply]"
COMMAND_SUBJECT_PREFIXES = ("[apt_hunter]", "apt-hunter:", "apt_hunter:")

COMMAND_PARSER_SYSTEM_PROMPT = (
    "You parse a standalone email sent by the authorized owner of apt_hunter into a structured command.\n\n"
    "SUPPORTED COMMANDS:\n"
    "1. `status`: owner wants a status dashboard (queue state, pause state, counts, criteria).\n"
    "2. `pause`: owner wants to pause automated apartment searching and broker outreach.\n"
    "3. `resume`: owner wants to resume automated searching after a pause.\n"
    "4. `add_listing`: owner forwarded or pasted an apartment URL or listing details to add, vet, and score.\n"
    "5. `update_criteria`: owner wants to change search constraints (budget, beds/baths, neighborhoods, "
    "excluded neighborhoods, move-in dates, no-fee preference, or review queue size top_candidates).\n"
    "6. `remember`: owner is telling the agent a preference, like, dislike, or rule to remember.\n"
    "7. `compact_memories`: owner wants to inspect and compact stored memories.\n"
    "8. `list_viewings`: owner asks about upcoming scheduled viewings.\n"
    "9. `list_top`: owner asks to see the top ranked apartments currently tracked.\n"
    "10. `help`: owner asks what commands are supported or sent an unclear request.\n\n"
    "Respond with a single JSON object matching:\n"
    "{\n"
    '  "command": "status|pause|resume|add_listing|update_criteria|remember|compact_memories|list_viewings|list_top|help",\n'
    '  "listing_url": "<URL if add_listing, else empty string>",\n'
    '  "listing_text": "<listing text if add_listing, else empty string>",\n'
    '  "criteria_patch": {\n'
    '    "min_monthly": null,\n'
    '    "max_monthly": null,\n'
    '    "stretch_percent": null,\n'
    '    "no_fee_only": null,\n'
    '    "min_beds": null,\n'
    '    "max_beds": null,\n'
    '    "min_baths": null,\n'
    '    "add_neighborhoods": [],\n'
    '    "remove_neighborhoods": [],\n'
    '    "exclude_neighborhoods": [],\n'
    '    "earliest_move_in": null,\n'
    '    "latest_move_in": null,\n'
    '    "top_candidates": null\n'
    "  },\n"
    '  "memories": [\n'
    '    {"polarity": "like|dislike|neutral", "note": "<concise preference note>"}\n'
    "  ],\n"
    '  "liked_traits": [],\n'
    '  "disliked_traits": [],\n'
    '  "preferred_neighborhoods": [],\n'
    '  "avoided_neighborhoods": [],\n'
    '  "limit": 5\n'
    "}\n"
    "Only populate fields relevant to the chosen command."
)

URL_RE = re.compile(r"https?://[^\s<>)\"']+", re.IGNORECASE)


def _is_standalone_command_email(
    msg: EmailMessage,
    *,
    owner_email: str,
    agent_email: str,
    dedicated_agent_inbox: bool,
    review_thread_ids: set[str],
) -> bool:
    """Strictly authenticate owner_email and exclude review threads, sent mail, and bot self-replies."""
    if not owner_email or msg.sender_email.strip().lower() != owner_email:
        return False
    if "SENT" in (msg.labels or []) or MODEL_ARMOR_BLOCKED_LABEL in (msg.labels or []):
        return False
    if dedicated_agent_inbox and agent_email and msg.sender_email.strip().lower() == agent_email:
        return False
    if msg.thread_id and msg.thread_id in review_thread_ids:
        return False
    subj_low = msg.subject.strip().lower()
    if "[apt_hunter] review" in subj_low:
        return False
    body_l = (msg.body or "").lstrip()
    if body_l.startswith(COMMAND_REPLY_PREFIX) or body_l.startswith("[apt_hunter confirmation]"):
        return False
    if REVIEW_EMAIL_MARKER in (msg.body or "") and not strip_email_quotes(msg.body):
        return False
    if dedicated_agent_inbox:
        return True
    return any(p in subj_low for p in COMMAND_SUBJECT_PREFIXES)


def _apply_criteria_patch(memory: MemoryBank, patch: dict[str, Any]) -> list[str]:
    """Validate and apply a structured patch to memory/constraints.yaml. Returns human-readable change list."""
    if not isinstance(patch, dict):
        return []
    c = memory.load_constraints()
    budget = c.setdefault("budget", {})
    size = c.setdefault("size", {})
    location = c.setdefault("location", {})
    timing = c.setdefault("timing", {})
    scoring = c.setdefault("scoring", {})
    changes: list[str] = []

    if patch.get("min_monthly") is not None:
        val = int(patch["min_monthly"])
        if val >= 0:
            budget["min_monthly"] = val
            changes.append(f"budget.min_monthly -> ${val:,}")
    if patch.get("max_monthly") is not None:
        val = int(patch["max_monthly"])
        if val > 0:
            budget["max_monthly"] = val
            changes.append(f"budget.max_monthly -> ${val:,}")
    if patch.get("stretch_percent") is not None:
        val = int(patch["stretch_percent"])
        if 0 <= val <= 50:
            budget["stretch_percent"] = val
            changes.append(f"budget.stretch_percent -> {val}%")
    if patch.get("no_fee_only") is not None:
        val = bool(patch["no_fee_only"])
        budget["no_fee_only"] = val
        changes.append(f"budget.no_fee_only -> {val}")

    if patch.get("min_beds") is not None:
        val = int(patch["min_beds"])
        if val >= 0:
            size["min_beds"] = val
            changes.append(f"size.min_beds -> {val}")
    if patch.get("max_beds") is not None:
        val = int(patch["max_beds"])
        if val >= 0:
            size["max_beds"] = val
            changes.append(f"size.max_beds -> {val}")
    if patch.get("min_baths") is not None:
        val = float(patch["min_baths"])
        if val >= 0:
            size["min_baths"] = val
            changes.append(f"size.min_baths -> {val:g}")

    hoods: list[str] = list(location.get("neighborhoods") or [])
    excluded: list[str] = list(location.get("excluded_neighborhoods") or [])
    for h in patch.get("add_neighborhoods") or []:
        h_clean = str(h).strip()
        if h_clean and h_clean.lower() not in {x.lower() for x in hoods}:
            hoods.append(h_clean)
            excluded = [x for x in excluded if x.lower() != h_clean.lower()]
            changes.append(f"added neighborhood '{h_clean}'")
    for h in patch.get("remove_neighborhoods") or []:
        h_low = str(h).strip().lower()
        before = len(hoods)
        hoods = [x for x in hoods if x.lower() != h_low]
        if len(hoods) < before:
            changes.append(f"removed neighborhood '{h}'")
    for h in patch.get("exclude_neighborhoods") or []:
        h_clean = str(h).strip()
        if h_clean and h_clean.lower() not in {x.lower() for x in excluded}:
            excluded.append(h_clean)
            hoods = [x for x in hoods if x.lower() != h_clean.lower()]
            changes.append(f"excluded neighborhood '{h_clean}'")
    location["neighborhoods"] = hoods
    location["excluded_neighborhoods"] = excluded

    if patch.get("earliest_move_in"):
        val = str(patch["earliest_move_in"]).strip()
        timing["earliest_move_in"] = val
        changes.append(f"timing.earliest_move_in -> {val}")
    if patch.get("latest_move_in"):
        val = str(patch["latest_move_in"]).strip()
        timing["latest_move_in"] = val
        changes.append(f"timing.latest_move_in -> {val}")
    if patch.get("top_candidates") is not None:
        val = int(patch["top_candidates"])
        if 1 <= val <= 20:
            scoring["top_candidates"] = val
            changes.append(f"scoring.top_candidates -> {val}")

    if changes:
        memory.save_constraints(c)
    return changes


def _rescore_active_listings(store: Store, memory: MemoryBank) -> int:
    count = 0
    for item in store.list_listings(limit=200):
        if item.get("status") in ("rejected", "archived"):
            continue
        sr = memory.score_listing(item, building_report=item.get("building_report"))
        store.update_listing_fields(
            item["id"],
            score=sr.score,
            score_tier=sr.tier,
            score_reasons=sr.reasons,
            score_warnings=sr.warnings,
        )
        count += 1
    return count


def _execute_command(
    parsed: dict[str, Any],
    *,
    raw_text: str,
    store: Store,
    memory: MemoryBank,
    llm: GeminiLLM | None = None,
    nyc_app_token: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Execute a validated owner command and return (reply_body, detail_dict)."""
    cmd = str(parsed.get("command") or "help").strip().lower()
    constraints = memory.load_constraints()
    top_n = int((constraints.get("scoring") or {}).get("top_candidates") or 5)

    if cmd == "pause":
        store.set_manually_paused(True)
        return (
            f"{COMMAND_REPLY_PREFIX} Search PAUSED.\n\n"
            "Automated candidate discovery and broker outreach are now paused. "
            "Email 'resume' whenever you want me to start again.",
            {"command": "pause", "paused": True},
        )

    if cmd == "resume":
        store.set_manually_paused(False)
        return (
            f"{COMMAND_REPLY_PREFIX} Search RESUMED.\n\n"
            "Automated searching and scheduling are active again on this tick.",
            {"command": "resume", "paused": False},
        )

    if cmd == "status":
        counts = store.summary_counts()
        awaiting = store.list_review_items(status="awaiting_review", limit=20)
        budget = constraints.get("budget") or {}
        hoods = ", ".join((constraints.get("location") or {}).get("neighborhoods") or []) or "any"
        state_str = "PAUSED (manual)" if store.is_manually_paused() else (
            f"PAUSED (inbox review queue full: {len(awaiting)}/{top_n})" if len(awaiting) >= top_n else "ACTIVE"
        )
        lines = [
            f"{COMMAND_REPLY_PREFIX} apt_hunter Status: {state_str}",
            "",
            f"- Inbox review queue: {len(awaiting)}/{top_n} awaiting your reply",
            f"- Tracked listings:   {counts['listings']}",
            f"- Scheduled viewings: {counts['viewings']}",
            f"- Clarifications:     {counts['clarifications_sent']} sent",
            f"- Model Armor blocks: {counts.get('emails_blocked_model_armor', 0)} quarantined",
            f"- Stored memories:    {len(memory.list_learning_entries())} note(s)",
            f"- Budget cap:         ${budget.get('max_monthly', '?')}/mo (stretch {budget.get('stretch_percent', 0)}%)",
            f"- Neighborhoods:      {hoods}",
        ]
        if awaiting:
            lines.append("")
            lines.append("Apartments currently awaiting your review reply:")
            for it in awaiting:
                lines.append(f"  - Listing #{it['listing_id']}: {it['subject']}")
        return "\n".join(lines), {"command": "status", "counts": counts}

    if cmd == "add_listing":
        url = str(parsed.get("listing_url") or "").strip()
        text = str(parsed.get("listing_text") or "").strip() or raw_text
        if not url:
            m_url = URL_RE.search(text)
            if m_url:
                url = m_url.group(0).rstrip(".,;)")
        fetch_note = ""
        if url and len(text.replace(url, "").strip()) < 40:
            fetched, err = safe_fetch_listing_url(url)
            if fetched:
                text = f"{text}\n{fetched}".strip()
            elif err:
                fetch_note = f"\nNote: {err}"

        parsed_listing = parse_listing_text(text, url=url, source="owner_email")
        listing, created = store.upsert_listing(parsed_listing)
        report = listing.get("building_report")
        if listing.get("address"):
            report = check_building(listing["address"], listing.get("borough", ""), app_token=nyc_app_token)
            store.update_listing_fields(listing["id"], building_report=report)
        sr = memory.score_listing(listing, building_report=report)
        listing = store.update_listing_fields(
            listing["id"],
            score=sr.score,
            score_tier=sr.tier,
            score_reasons=sr.reasons,
            score_warnings=sr.warnings,
        ) or listing
        verb = "Added" if created else "Updated"
        rent_str = f"${listing['rent']:,}/mo" if listing.get("rent") else "rent unspecified"
        lines = [
            f"{COMMAND_REPLY_PREFIX} {verb} Listing #{listing['id']}: {listing.get('title') or listing.get('address')}",
            f"- Location: {listing.get('neighborhood') or '-'}, {listing.get('borough') or 'NYC'}",
            f"- Rent/Size: {rent_str} | beds={listing.get('beds')} | baths={listing.get('baths')}",
            f"- Match Score: {sr.score} ({sr.tier})",
        ]
        if sr.reasons:
            lines.append("- Highlights: " + "; ".join(sr.reasons[:5]))
        if sr.warnings:
            lines.append("- Watchouts: " + "; ".join(sr.warnings[:5]))
        if isinstance(report, dict) and report.get("status") == "ok":
            hpd = report.get("hpd_violations") or {}
            bb = report.get("hpd_bedbugs") or {}
            c311 = report.get("nyc_311") or {}
            lines.append(
                f"- NYC Open Data: {hpd.get('total_open', 0)} open HPD ({hpd.get('open_class_c', 0)} Class C), "
                f"{bb.get('recent_infested_units', 0)} bedbug infested, {c311.get('total_12m', 0)} 311 (12m)"
            )
        if fetch_note:
            lines.append(fetch_note.strip())
        lines.append("\nIf this listing qualifies, the Scheduler agent will verify details and tour times.")
        return "\n".join(lines), {"command": "add_listing", "listing_id": listing["id"], "score": sr.score}

    if cmd == "update_criteria":
        changes = _apply_criteria_patch(memory, parsed.get("criteria_patch") or {})
        if not changes:
            return (
                f"{COMMAND_REPLY_PREFIX} No criteria changes were detected in your email.\n"
                "Try e.g. 'Bump max rent to $5,800', 'Add Gramercy', 'Exclude SoHo', or 'Set review queue size to 3'.",
                {"command": "update_criteria", "changes": []},
            )
        rescored = _rescore_active_listings(store, memory)
        lines = [
            f"{COMMAND_REPLY_PREFIX} Updated search criteria:",
            *[f"  - {ch}" for ch in changes],
            "",
            f"Re-scored {rescored} active listing(s) with your updated criteria.",
        ]
        return "\n".join(lines), {"command": "update_criteria", "changes": changes, "rescored": rescored}

    if cmd == "remember":
        notes: list[str] = []
        for entry in parsed.get("memories") or []:
            if isinstance(entry, dict) and str(entry.get("note") or "").strip():
                pol = str(entry.get("polarity") or "neutral").strip().lower()
                prefix = {"like": "[LIKE] ", "dislike": "[DISLIKE] "}.get(pol, "")
                notes.append(f"{prefix}{str(entry['note']).strip()}")
            elif isinstance(entry, str) and entry.strip():
                notes.append(entry.strip())
        if not notes and raw_text.strip():
            notes.append(raw_text.strip())
        ingest_res = memory.ingest_memories(
            notes,
            source="owner_email",
            liked_traits=parsed.get("liked_traits") or [],
            disliked_traits=parsed.get("disliked_traits") or [],
            preferred_neighborhoods=parsed.get("preferred_neighborhoods") or [],
            avoided_neighborhoods=parsed.get("avoided_neighborhoods") or [],
        )
        total_entries = ingest_res["total_entries"]
        compacted_removed = int(ingest_res["compacted_removed"])
        signals = ingest_res["signals"]
        semantic_compaction: dict[str, Any] | None = None
        had_feedback = bool(
            ingest_res["staged_notes"] > 0
            or any(
                parsed.get(k)
                for k in ("liked_traits", "disliked_traits", "preferred_neighborhoods", "avoided_neighborhoods")
            )
        )
        if had_feedback:
            auto_res = memory.maybe_auto_semantic_compact(
                store=store,
                llm=llm,
                ingestions_delta=1,
            )
            if auto_res["triggered"]:
                semantic_compaction = auto_res
                comp = auto_res.get("compaction") or {}
                total_entries = int(comp.get("after_entries", total_entries))
                compacted_removed += int(comp.get("removed_entries") or 0)
                if isinstance(comp.get("signals"), dict):
                    signals = comp["signals"]

        rescored = _rescore_active_listings(store, memory)
        lines = [
            f"{COMMAND_REPLY_PREFIX} Saved and compacted your preferences into memory:",
            *[f"  + {n}" for n in ingest_res["added_notes"]],
            "",
            f"Total memories: {total_entries} ({compacted_removed} compacted/deduplicated). "
            f"Re-scored {rescored} active listing(s).",
        ]
        if semantic_compaction and (semantic_compaction.get("compaction") or {}).get("mode") == "semantic":
            sem_comp = semantic_compaction["compaction"]
            lines.append(
                f"Auto Gemini semantic compaction ran ({semantic_compaction['trigger_reason']}: "
                f"{sem_comp['before_entries']} -> {sem_comp['after_entries']} entries)."
            )
            for merge_note in (sem_comp.get("merges") or [])[:5]:
                lines.append(f"  - {merge_note}")
        return "\n".join(lines), {
            "command": "remember",
            **ingest_res,
            "total_entries": total_entries,
            "compacted_removed": compacted_removed,
            "signals": signals,
            "semantic_compaction": semantic_compaction,
            "rescored": rescored,
        }

    if cmd == "compact_memories":
        before_signals = memory.load_feedback_signals()
        comp = memory.semantic_compact_memories(llm=llm)
        if comp.get("mode") == "semantic":
            store.reset_memory_ingestions_since_compact(compacted_entry_count=comp["after_entries"])
        entries = memory.list_learning_entries()
        signals = comp["signals"]
        rescored = _rescore_active_listings(store, memory) if signals != before_signals else 0
        mode_label = "Gemini semantic" if comp.get("mode") == "semantic" else "deterministic"
        lines = [
            f"{COMMAND_REPLY_PREFIX} Memory Bank Compacted & Inspected ({mode_label}):",
            f"- Entries: {comp['before_entries']} -> {comp['after_entries']} ({comp['removed_entries']} removed/compacted)",
            f"- Liked traits: {', '.join(signals.get('liked_traits') or []) or 'none'}",
            f"- Disliked traits: {', '.join(signals.get('disliked_traits') or []) or 'none'}",
            f"- Preferred neighborhoods: {', '.join(signals.get('preferred_neighborhoods') or []) or 'none'}",
            f"- Avoided neighborhoods: {', '.join(signals.get('avoided_neighborhoods') or []) or 'none'}",
        ]
        if rescored:
            lines.append(f"- Re-scored {rescored} active listing(s) with updated preference signals")
        merges = comp.get("merges") or []
        if merges:
            lines.append("")
            lines.append("Semantic merges & resolutions:")
            lines.extend(f"  - {m}" for m in merges[:10])
        if entries:
            lines.append("")
            lines.append("Stored memories:")
            lines.extend(f"  {e}" for e in entries[-20:])
        return "\n".join(lines), {"command": "compact_memories", **comp, "rescored": rescored}

    if cmd == "list_viewings":
        rows = store.list_viewings(status="scheduled")
        if not rows:
            return f"{COMMAND_REPLY_PREFIX} No upcoming apartment viewings scheduled yet.", {"command": "list_viewings", "count": 0}
        lines = [f"{COMMAND_REPLY_PREFIX} Upcoming Scheduled Viewings ({len(rows)}):", ""]
        for v in rows:
            lines.append(
                f"  - {v['start_iso']} -> {v['end_iso']} | Listing #{v['listing_id'] or '-'} | "
                f"{v['location']} | Broker: {v['broker_name'] or '-'} <{v['broker_email'] or '-'}>"
            )
        return "\n".join(lines), {"command": "list_viewings", "count": len(rows)}

    if cmd == "list_top":
        limit = max(1, min(20, int(parsed.get("limit") or 5)))
        rows = [
            r for r in store.list_listings(limit=50)
            if r.get("status") not in ("rejected", "archived") and r.get("score_tier") != "pass"
        ][:limit]
        if not rows:
            return f"{COMMAND_REPLY_PREFIX} No active qualifying listings tracked yet.", {"command": "list_top", "count": 0}
        lines = [f"{COMMAND_REPLY_PREFIX} Top {len(rows)} Active Apartment Candidates:", ""]
        for idx, r in enumerate(rows, 1):
            rent = f"${r['rent']:,}/mo" if r.get("rent") else "?"
            lines.append(
                f"  {idx}. #{r['id']} {r.get('title') or r.get('address')} ({r.get('neighborhood') or '-'}) | "
                f"{rent} | score {r.get('score')} | visit={r.get('visitation_status')} | status={r.get('status')}"
            )
        return "\n".join(lines), {"command": "list_top", "count": len(rows)}

    help_text = (
        f"{COMMAND_REPLY_PREFIX} Here is what you can email me anytime:\n\n"
        "- 'status' -> Current queue capacity, pause state, counts, and active criteria\n"
        "- 'pause' / 'resume' -> Pause or resume automated searching and broker outreach\n"
        "- Paste/forward any listing URL or text -> Add, run NYC Open Data building checks, and score it\n"
        "- 'Bump max rent to $5,800' / 'Add Gramercy' / 'Set queue size to 3' -> Update search criteria\n"
        "- 'Remember I prefer exposed brick and hate ground floor' -> Save & compact preference memory\n"
        "- 'compact memories' -> Inspect and compact stored memories\n"
        "- 'viewings' / 'top 5' -> List scheduled viewings or top tracked apartments\n"
    )
    return help_text, {"command": "help"}


def process_standalone_email_commands(
    *,
    store: Store,
    memory: MemoryBank,
    email_conn: EmailConnector,
    llm: GeminiLLM,
    agent_email: str | None = None,
    nyc_app_token: str | None = None,
) -> dict[str, Any]:
    """Scan inbox for standalone owner-authenticated emails, execute commands via Gemini, and reply."""
    profile = memory.load_profile()
    ident = resolve_identity(None, profile)
    owner_email = ident.owner_email
    if not owner_email:
        return {"commands_processed": 0, "results": []}

    configured_agent = (
        agent_email or ident.agent_email or email_conn.get_authenticated_email() or ""
    ).strip().lower()
    dedicated_agent_inbox = bool(configured_agent and configured_agent != owner_email)

    review_thread_ids = {
        str(it.get("email_thread_id") or "")
        for it in store.list_review_items(limit=200)
        if it.get("email_thread_id")
    }

    query = f"from:{owner_email} -in:sent newer_than:7d"
    messages = email_conn.list_messages(query=query, max_results=20)
    messages.sort(key=lambda m: m.date_iso)

    results: list[dict[str, Any]] = []
    for msg in messages:
        if store.is_email_processed(msg.id):
            continue
        if MODEL_ARMOR_BLOCKED_LABEL in (msg.labels or []):
            store.mark_email_processed(msg.id, msg.thread_id, msg.sender, msg.subject, "blocked_malicious")
            continue
        if not _is_standalone_command_email(
            msg,
            owner_email=owner_email,
            agent_email=configured_agent,
            dedicated_agent_inbox=dedicated_agent_inbox,
            review_thread_ids=review_thread_ids,
        ):
            continue

        stripped_body = strip_email_quotes(msg.body)
        combined_text = f"Subject: {msg.subject}\n\n{stripped_body}".strip()
        if not stripped_body and not msg.subject.strip():
            continue

        parsed = llm.generate_json(
            system_prompt=COMMAND_PARSER_SYSTEM_PROMPT,
            user_prompt=(
                f"CURRENT CONSTRAINTS:\n{json.dumps(memory.load_constraints(), ensure_ascii=False)}\n\n"
                f"OWNER EMAIL:\n{combined_text}\n"
            ),
            temperature=0.1,
        )
        reply_body, detail = _execute_command(
            parsed,
            raw_text=stripped_body or msg.subject,
            store=store,
            memory=memory,
            llm=llm,
            nyc_app_token=nyc_app_token,
        )
        reply_subject = msg.subject if msg.subject.lower().startswith("re:") else f"Re: {msg.subject or 'apt_hunter'}"
        email_conn.send_email(
            to=owner_email,
            subject=reply_subject,
            body=reply_body,
            thread_id=msg.thread_id,
            in_reply_to=msg.message_id_header,
        )
        store.mark_email_processed(msg.id, msg.thread_id, msg.sender, msg.subject, "owner_command")
        results.append({"email_id": msg.id, "subject": msg.subject, **detail})

    return {
        "commands_processed": len(results),
        "manually_paused": store.is_manually_paused(),
        "dedicated_agent_inbox": dedicated_agent_inbox,
        "results": results,
    }
