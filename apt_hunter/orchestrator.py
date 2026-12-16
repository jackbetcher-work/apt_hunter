"""Multi-agent orchestration: Inbox Review Gate -> CandidateSearcherAgent -> SchedulerAgent."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .connectors.base import CalendarConnector, EmailConnector
from .email_commands import process_standalone_email_commands
from .llm import GeminiLLM
from .memory import MemoryBank
from .react_agent import ReActAgent, RunResult
from .review_gate import process_inbox_review_replies
from .store import Store
from .tools import build_scheduler_tool_registry, build_searcher_tool_registry

CANDIDATE_SEARCHER_PROMPT = (
    "You are the Candidate Searcher agent for apt_hunter, a careful NYC apartment-discovery specialist.\n\n"
    "YOUR RESPONSIBILITY:\n"
    "Discover, score, vet, and rank apartment candidates that fit the user's criteria and learned memories, "
    "then hand off the ranked shortlist to the Scheduler agent for detail verification and broker communication.\n\n"
    "OPERATING RULES:\n"
    "1. Work step-by-step using a ReAct loop (Thought -> Action -> Observation).\n"
    "2. You do NOT email brokers, schedule tours, or send apartment review emails. Your job is purely "
    "discovery, scoring, building-health vetting, and memory hygiene.\n"
    "3. Start by calling `ingest_alert_emails` to pull new saved-search alerts and surface any broker replies "
    "(which will be handed off to the Scheduler agent).\n"
    "4. Call `inspect_memories` or `compact_memories` if the memory bank looks noisy, stale, or needs on-demand "
    "compaction before evaluating listings.\n"
    "5. Call `list_listings` and run `score_listing` on any unscored listings against constraints and learned "
    "feedback signals.\n"
    "6. For qualifying unreviewed candidates (non-pass, score >= threshold) with a known address that lack a "
    "building report, call `check_nyc_building` to vet HPD violations, bedbugs, and 311 complaints.\n"
    "7. Skip listings with `score_tier == 'pass'` (hard-fail criteria). Never invent listing data or tool outputs.\n"
    "8. Finish with a concise ranked summary of the qualifying candidates to hand off to the Scheduler agent, "
    "highlighting any missing details (e.g. bathroom count, fee, or unconfirmed visitation availability)."
)

SCHEDULER_PROMPT = (
    "You are the Scheduler & Communications agent for apt_hunter, a careful NYC apartment-verification "
    "and tour-scheduling specialist.\n\n"
    "YOUR RESPONSIBILITY:\n"
    "Take the ranked apartment candidates and broker replies handed off by the Candidate Searcher agent, "
    "verify missing details with brokers, confirm visitation availability during the user's open hours, "
    "and send 1 review email per ready apartment into the user's inbox queue (up to the N-slot backpressure cap).\n\n"
    "INBOX REVIEW QUEUE & BACKPRESSURE:\n"
    "- Each ready apartment (criteria verified + confirmed visitation availability overlapping the user's open "
    "hours) gets its own email thread via `queue_apartment_for_review`.\n"
    "- Once N unreviewed apartment emails sit in the user's inbox queue, STOP execution immediately. The user "
    "will reply directly to individual apartment emails to approve booking, pass, or share likes/dislikes.\n\n"
    "OPERATING RULES:\n"
    "1. Work step-by-step using a ReAct loop (Thought -> Action -> Observation).\n"
    "2. Always call `find_tour_slots` first so every open window avoids calendar conflicts and respects the "
    "configured NYC transit buffer.\n"
    "3. Review any broker replies handed off from the Searcher (use `get_email_thread` if you need full context): "
    "record clarified specs (beds, baths, rent, no_fee) and confirmed overlapping tour times "
    "(`visitation_status='available'`, `visitation_slots=[...]`) via `update_listing_status`, and call "
    "`score_listing` if unit specs changed.\n"
    "4. EMAIL POLICY & MAILBOX SEPARATION:\n"
    "   - You operate from the dedicated bot mailbox (`agent.email`), NOT the owner's personal inbox.\n"
    "   - Use `send_clarification_email` DIRECTLY to a broker whenever a qualifying candidate needs clarifying "
    "information, such as open viewing dates/times during the user's available hours, how many bathrooms or "
    "bedrooms it has, gross vs. net effective rent, broker fee, or unconfirmed must-haves. Never include the "
    "owner's personal email address in broker clarification emails; brokers should reply to the bot mailbox.\n"
    "   - NEVER confirm/book a tour with a broker directly here, and NEVER send a clarification email to the "
    "owner; once a listing's details and open tour times are verified, call `queue_apartment_for_review` so "
    "the owner approves or passes via email reply.\n"
    "5. Keep broker clarification emails warm, concise (under 150 words), include non-sensitive readiness "
    "highlights from the profile, share 2 to 3 concrete open viewing windows, and never add bot signatures "
    "or em-dashes.\n"
    "6. Never include SSNs, bank account/routing numbers, passwords, or raw sensitive documents in any email. "
    "Never volunteer the user's maximum budget.\n"
    "7. Use `inspect_memories` or `compact_memories` whenever you need to check or compact learned preferences.\n"
    "8. Never invent listing data, broker addresses, or tool outputs."
)


@dataclass
class SearchHandoff:
    top_n: int
    slots_available: int
    candidates: list[dict[str, Any]] = field(default_factory=list)
    broker_replies: list[dict[str, Any]] = field(default_factory=list)
    search_summary: str = ""


@dataclass
class OrchestrationResult:
    status: str
    final_answer: str
    commands_result: dict[str, Any] = field(default_factory=dict)
    inbox_review_result: dict[str, Any] = field(default_factory=dict)
    search_run: RunResult | None = None
    schedule_run: RunResult | None = None
    handoff: SearchHandoff | None = None


def _extract_broker_replies(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    replies: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for step in steps:
        if step.get("action") != "ingest_alert_emails":
            continue
        obs = step.get("observation")
        if not isinstance(obs, dict):
            continue
        for rep in obs.get("broker_replies") or []:
            if not isinstance(rep, dict):
                continue
            eid = str(rep.get("email_id") or "")
            if eid and eid in seen_ids:
                continue
            if eid:
                seen_ids.add(eid)
            replies.append(rep)
    return replies


def _compact_handoff_listing(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "title": item["title"],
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
        "broker_name": item["broker_name"],
        "broker_email": item["broker_email"],
    }


def _build_searcher_goal(top_n: int, slots_available: int) -> str:
    return (
        f"Discover, score, and vet NYC apartment candidates to help fill {slots_available} open slot(s) "
        f"in the user's top-{top_n} inbox review queue:\n"
        "(1) Ingest new saved-search alert emails (and surface any broker replies).\n"
        "(2) Inspect or compact stored memories if needed.\n"
        "(3) Score all unscored listings against the memory bank.\n"
        "(4) Run NYC Open Data building checks on qualifying candidates (non-pass, score >= threshold) lacking a report.\n"
        "(5) Summarize the ranked qualifying candidates and any missing specs to hand off to the Scheduler agent."
    )


def _build_scheduler_goal(handoff: SearchHandoff) -> str:
    cand_json = json.dumps(handoff.candidates, ensure_ascii=False, indent=2) if handoff.candidates else "[]"
    replies_json = json.dumps(handoff.broker_replies, ensure_ascii=False, indent=2) if handoff.broker_replies else "[]"
    return (
        f"Verify details, handle broker communication, and queue up to {handoff.slots_available} newly ready "
        f"apartment(s) into the user's inbox review queue (total cap {handoff.top_n}):\n\n"
        f"SEARCHER SUMMARY:\n{handoff.search_summary or '(none)'}\n\n"
        f"QUALIFYING CANDIDATES FROM SEARCHER ({len(handoff.candidates)}):\n{cand_json}\n\n"
        f"NEW BROKER REPLIES FROM INBOX ({len(handoff.broker_replies)}):\n{replies_json}\n\n"
        "INSTRUCTIONS:\n"
        "(1) Call `find_tour_slots` to get my open viewing windows.\n"
        "(2) Process any broker replies above: record clarified unit specs and confirmed overlapping tour times "
        "(`visitation_status='available'`, `visitation_slots=[...]`) via `update_listing_status`, and re-score if specs changed.\n"
        "(3) For each verified candidate with confirmed visitation availability during my open hours, call "
        "`queue_apartment_for_review` to place an individual review email in my inbox (stops automatically once "
        f"{handoff.top_n} unreviewed emails are in the inbox).\n"
        "(4) For qualifying candidates missing required specs (such as bathroom count, gross vs. net rent, or fee) "
        "or lacking confirmed visitation availability, send a concise clarification email directly via "
        "`send_clarification_email`.\n"
        "(5) Finish with a crisp summary of apartments queued for inbox review and clarifications sent."
    )


class CandidateSearcherAgent:
    """Specialized ReAct agent for alert ingestion, scoring, building vetting, and memory hygiene."""

    def __init__(
        self,
        *,
        llm: GeminiLLM,
        memory: MemoryBank,
        store: Store,
        email_conn: EmailConnector,
        cal_conn: CalendarConnector,
        agent_email: str | None = None,
        nyc_app_token: str | None = None,
        max_steps: int = 10,
    ) -> None:
        self.store = store
        self.memory = memory
        tools = build_searcher_tool_registry(
            store=store,
            memory=memory,
            email_conn=email_conn,
            cal_conn=cal_conn,
            llm=llm,
            agent_email=agent_email,
            nyc_app_token=nyc_app_token,
        )
        self.agent = ReActAgent(
            llm=llm,
            tools=tools,
            memory=memory,
            store=store,
            max_steps=max_steps,
            role_name="candidate_searcher",
            role_prompt=CANDIDATE_SEARCHER_PROMPT,
        )

    def run(
        self,
        *,
        top_n: int,
        slots_available: int,
        max_steps: int | None = None,
        on_step: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> tuple[RunResult, SearchHandoff]:
        goal = _build_searcher_goal(top_n, slots_available)
        run_res = self.agent.run(goal, max_steps=max_steps, on_step=on_step)

        constraints = self.memory.load_constraints()
        min_score = int((constraints.get("scoring") or {}).get("auto_queue_threshold") or 70)
        reviewed_ids = self.store.reviewed_listing_ids()
        all_listings = self.store.list_listings(limit=100)
        qualifying = [
            _compact_handoff_listing(item)
            for item in all_listings
            if item["id"] not in reviewed_ids
            and item.get("status") not in ("rejected", "archived", "toured", "applied", "viewing_scheduled")
            and item.get("score_tier") != "pass"
            and (item.get("score") is None or int(item["score"]) >= min_score)
        ]
        handoff = SearchHandoff(
            top_n=top_n,
            slots_available=slots_available,
            candidates=qualifying,
            broker_replies=_extract_broker_replies(run_res.steps),
            search_summary=run_res.final_answer,
        )
        return run_res, handoff


class SchedulerAgent:
    """Specialized ReAct agent for detail verification, broker outreach, and filling the inbox review queue."""

    def __init__(
        self,
        *,
        llm: GeminiLLM,
        memory: MemoryBank,
        store: Store,
        email_conn: EmailConnector,
        cal_conn: CalendarConnector,
        agent_email: str | None = None,
        nyc_app_token: str | None = None,
        max_steps: int = 12,
    ) -> None:
        tools = build_scheduler_tool_registry(
            store=store,
            memory=memory,
            email_conn=email_conn,
            cal_conn=cal_conn,
            llm=llm,
            agent_email=agent_email,
            nyc_app_token=nyc_app_token,
        )
        self.agent = ReActAgent(
            llm=llm,
            tools=tools,
            memory=memory,
            store=store,
            max_steps=max_steps,
            role_name="scheduler",
            role_prompt=SCHEDULER_PROMPT,
        )

    def run(
        self,
        handoff: SearchHandoff,
        *,
        max_steps: int | None = None,
        backpressure: bool = True,
        on_step: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        goal = _build_scheduler_goal(handoff)
        return self.agent.run(
            goal,
            max_steps=max_steps,
            top_n=handoff.top_n,
            backpressure=backpressure,
            on_step=on_step,
        )


class ApartmentOrchestrator:
    """Coordinates Inbox Review Reply Processing -> CandidateSearcherAgent -> SchedulerAgent."""

    def __init__(
        self,
        *,
        llm: GeminiLLM,
        memory: MemoryBank,
        store: Store,
        email_conn: EmailConnector,
        cal_conn: CalendarConnector,
        ics_dir: Path,
        agent_email: str | None = None,
        nyc_app_token: str | None = None,
        search_max_steps: int = 10,
        schedule_max_steps: int = 12,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.store = store
        self.email_conn = email_conn
        self.cal_conn = cal_conn
        self.ics_dir = ics_dir
        self.agent_email = agent_email
        self.nyc_app_token = nyc_app_token
        self.searcher = CandidateSearcherAgent(
            llm=llm,
            memory=memory,
            store=store,
            email_conn=email_conn,
            cal_conn=cal_conn,
            agent_email=agent_email,
            nyc_app_token=nyc_app_token,
            max_steps=search_max_steps,
        )
        self.scheduler = SchedulerAgent(
            llm=llm,
            memory=memory,
            store=store,
            email_conn=email_conn,
            cal_conn=cal_conn,
            agent_email=agent_email,
            nyc_app_token=nyc_app_token,
            max_steps=schedule_max_steps,
        )

    def run(
        self,
        *,
        top_n: int | None = None,
        max_steps: int | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_step: Callable[[str, int, dict[str, Any]], None] | None = None,
    ) -> OrchestrationResult:
        # Stage 0A: Process standalone owner email commands first (pause/resume, criteria updates, add listing, status, etc.).
        commands_res = process_standalone_email_commands(
            store=self.store,
            memory=self.memory,
            email_conn=self.email_conn,
            llm=self.llm,
            agent_email=self.agent_email,
            nyc_app_token=self.nyc_app_token,
        )
        if commands_res.get("commands_processed", 0) > 0 and on_stage:
            on_stage(f"[orchestrator] Processed {commands_res['commands_processed']} standalone email command(s).")

        # Re-read constraints in case an `update_criteria` command just changed `top_candidates`.
        constraints = self.memory.load_constraints()
        effective_top_n = (
            top_n if top_n is not None else int((constraints.get("scoring") or {}).get("top_candidates") or 5)
        )

        # Stage 0B: Process user replies to any awaiting apartment review emails in Gmail,
        # extract memories, execute approved tour bookings, and enforce N-slot backpressure.
        review_res = process_inbox_review_replies(
            store=self.store,
            memory=self.memory,
            email_conn=self.email_conn,
            cal_conn=self.cal_conn,
            llm=self.llm,
            ics_dir=self.ics_dir,
            top_n=effective_top_n,
            agent_email=self.agent_email,
        )

        # Stage 0C: Respect manual pause command before launching specialist agents.
        if self.store.is_manually_paused():
            note = "Paused by owner email command. Send 'resume' to restart automated searching."
            return OrchestrationResult(
                status="paused_by_user",
                final_answer=note,
                commands_result=commands_res,
                inbox_review_result=review_res,
            )

        if review_res.get("paused"):
            note = str(review_res.get("note") or "Paused: inbox review queue full.")
            run_id = self.store.create_run(
                goal=f"Orchestrated top-{effective_top_n} inbox tick (backpressure hold)",
                llm_backend=f"{self.llm.name} [orchestrator]",
            )
            step_rec = {
                "step": 1,
                "thought": "Inbox review queue is full and awaiting user replies; holding backpressure.",
                "action": "process_inbox_review_replies",
                "action_input": {},
                "observation": review_res,
            }
            self.store.finish_run(run_id, [step_rec], note, status="awaiting_user_review")
            if on_step:
                on_step("orchestrator", 1, step_rec)
            return OrchestrationResult(
                status="awaiting_user_review",
                final_answer=note,
                commands_result=commands_res,
                inbox_review_result=review_res,
            )

        if review_res.get("replies_processed", 0) > 0 and on_stage:
            on_stage(f"[orchestrator] {review_res.get('note')}")

        slots_available = int(review_res.get("slots_available") or effective_top_n)

        # Stage 1: CandidateSearcherAgent discovers, scores, and vets apartments.
        if on_stage:
            on_stage(
                f"[candidate_searcher] Searching candidates for {slots_available} open inbox slot(s) "
                f"(cap {effective_top_n})..."
            )
        search_limit = max_steps if max_steps is not None else self.searcher.agent.max_steps
        search_run, handoff = self.searcher.run(
            top_n=effective_top_n,
            slots_available=slots_available,
            max_steps=search_limit,
            on_step=(lambda n, r: on_step("candidate_searcher", n, r)) if on_step else None,
        )

        # Stage 2: SchedulerAgent verifies details, sends clarifications, and queues ready apartments to inbox.
        if on_stage:
            on_stage(
                f"[scheduler] Received {len(handoff.candidates)} candidate(s) and "
                f"{len(handoff.broker_replies)} broker reply/replies; verifying and queueing to inbox..."
            )
        schedule_limit = max_steps if max_steps is not None else self.scheduler.agent.max_steps
        schedule_run = self.scheduler.run(
            handoff,
            max_steps=schedule_limit,
            backpressure=True,
            on_step=(lambda n, r: on_step("scheduler", n, r)) if on_step else None,
        )

        return OrchestrationResult(
            status=schedule_run.status,
            final_answer=schedule_run.final_answer,
            commands_result=commands_res,
            inbox_review_result=review_res,
            search_run=search_run,
            schedule_run=schedule_run,
            handoff=handoff,
        )
