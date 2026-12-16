"""Central ReAct (Reason + Act) loop and tool registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from .llm import GeminiLLM, ReActDecision
from .memory import MemoryBank
from .store import Store


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {spec.name}")
        self._tools[spec.name] = spec

    @property
    def names(self) -> list[str]:
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def describe_for_prompt(self) -> str:
        lines: list[str] = []
        for spec in self._tools.values():
            lines.append(
                f"- {spec.name}: {spec.description}\n"
                f"  Parameters JSON schema: {json.dumps(spec.parameters, ensure_ascii=False)}"
            )
        return "\n".join(lines)

    def execute(self, name: str, args: dict[str, Any]) -> Any:
        spec = self._tools.get(name)
        if spec is None:
            return {"error": f"Unknown tool '{name}'. Available tools: {', '.join(self.names)}"}
        try:
            return spec.handler(args or {})
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}


def _truncate_observation(obs: Any, max_chars: int = 8000) -> Any:
    encoded = json.dumps(obs, ensure_ascii=False, default=str)
    if len(encoded) <= max_chars:
        return obs
    return {
        "truncated": True,
        "preview": encoded[:max_chars],
        "note": f"Observation exceeded {max_chars} chars and was truncated.",
    }


@dataclass
class RunResult:
    run_id: int
    goal: str
    llm_backend: str
    steps: list[dict[str, Any]]
    final_answer: str
    status: str


DEFAULT_ROLE_PROMPT = (
    "You are apt_hunter, a careful, concise NYC apartment-search logistics agent.\n\n"
    "PRIMARY MISSION:\n"
    "Fill the user's inbox review queue (up to N unreviewed apartment emails) with apartments that fit "
    "their criteria and have confirmed visitation availability during their open hours.\n\n"
    "OPERATING RULES:\n"
    "1. Work step-by-step using a ReAct loop (Thought -> Action -> Observation).\n"
    "2. Use `send_clarification_email` directly when gathering missing unit details or open tour times.\n"
    "3. Use `queue_apartment_for_review` to send 1 review email per ready apartment into the user's inbox.\n"
    "4. Never include SSNs, bank numbers, passwords, or raw documents in any email. Never volunteer max budget.\n"
    "5. Use `inspect_memories` or `compact_memories` when checking or compacting learned preferences.\n"
    "6. Never invent listing data, broker addresses, or tool outputs."
)

_MEMORY_REFRESH_TOOLS: frozenset[str] = frozenset({
    "compact_memories",
    "add_learning",
})


class ReActAgent:
    """Explicit Thought -> Action -> Observation loop backed by MemoryBank and Store."""

    def __init__(
        self,
        *,
        llm: GeminiLLM,
        tools: ToolRegistry,
        memory: MemoryBank,
        store: Store,
        max_steps: int = 12,
        role_name: str = "agent",
        role_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.store = store
        self.max_steps = max_steps
        self.role_name = role_name
        self.role_prompt = role_prompt or DEFAULT_ROLE_PROMPT

    def build_system_prompt(self) -> str:
        constraints = self.memory.load_constraints()
        tz_name = str(constraints.get("timezone") or "America/New_York")
        now_local = datetime.now(ZoneInfo(tz_name)).strftime("%A, %Y-%m-%d %H:%M %Z")
        return (
            f"{self.role_prompt.strip()}\n"
            f"Current local time: {now_local} ({tz_name}).\n\n"
            "AVAILABLE TOOLS:\n"
            f"{self.tools.describe_for_prompt()}\n\n"
            f"{self.memory.render_prompt_context()}"
        )

    def run(
        self,
        goal: str,
        *,
        max_steps: int | None = None,
        top_n: int | None = None,
        backpressure: bool = False,
        on_step: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> RunResult:
        limit = max_steps or self.max_steps
        constraints = self.memory.load_constraints()
        scoring_cfg = constraints.get("scoring") or {}
        effective_top_n = (
            top_n
            if top_n is not None
            else (int(scoring_cfg.get("top_candidates") or 5) if backpressure else None)
        )
        min_score = int(scoring_cfg.get("auto_queue_threshold") or 70)

        backend_label = (
            f"{self.llm.name} [{self.role_name}]" if self.role_name and self.role_name != "agent" else self.llm.name
        )
        run_id = self.store.create_run(goal=goal, llm_backend=backend_label)
        history: list[dict[str, Any]] = []
        seen_calls: dict[str, int] = {}
        final_answer = ""
        status = "completed"

        def _flush_ready_into_inbox_queue(step_num: int, ready_candidates: list[dict[str, Any]]) -> tuple[str, str]:
            assert effective_top_n is not None
            queued_ids: list[int] = []
            last_note = ""
            for cand in ready_candidates:
                if self.store.count_awaiting_review_items() >= effective_top_n:
                    break
                obs = _truncate_observation(
                    self.tools.execute(
                        "queue_apartment_for_review",
                        {"listing_id": int(cand["id"]), "top_n": effective_top_n},
                    )
                )
                rec = {
                    "step": step_num,
                    "thought": (
                        f"Backpressure enforcement: queueing ready apartment #{cand['id']} into user's inbox "
                        f"review queue (capacity {effective_top_n})."
                    ),
                    "action": "queue_apartment_for_review",
                    "action_input": {"listing_id": int(cand["id"]), "top_n": effective_top_n},
                    "observation": obs,
                }
                history.append(rec)
                if on_step:
                    on_step(step_num, rec)
                if isinstance(obs, dict):
                    if obs.get("sent"):
                        queued_ids.append(int(cand["id"]))
                    last_note = str(obs.get("note") or last_note)
            awaiting_now = self.store.count_awaiting_review_items()
            ans = last_note or (
                f"Inbox review queue full ({awaiting_now}/{effective_top_n}). "
                f"Queued {len(queued_ids)} apartment review email(s); paused by backpressure until you reply."
            )
            return "awaiting_user_review", ans

        try:
            system_prompt = self.build_system_prompt()

            for step_num in range(1, limit + 1):
                # Enforce sliding-window inbox queue backpressure if already at capacity.
                if backpressure and effective_top_n and self.store.count_awaiting_review_items() >= effective_top_n:
                    status = "awaiting_user_review"
                    final_answer = (
                        f"Inbox review queue full ({self.store.count_awaiting_review_items()}/{effective_top_n}). "
                        "Paused by backpressure until you reply to at least one apartment review email."
                    )
                    break

                decision: ReActDecision = self.llm.decide(
                    system_prompt=system_prompt,
                    goal=goal,
                    history=history,
                )

                # If ready unreviewed apartments can fill the remaining inbox queue slots right now,
                # prevent extra broker outreach and flush ready apartments into the user's inbox queue!
                if (
                    backpressure
                    and effective_top_n
                    and self.tools.has("queue_apartment_for_review")
                    and decision.action not in ("queue_apartment_for_review", "check_nyc_building", "get_listing")
                ):
                    awaiting_now = self.store.count_awaiting_review_items()
                    slots_left = max(0, effective_top_n - awaiting_now)
                    if slots_left > 0:
                        ready_now = self.store.list_unreviewed_ready_candidates(
                            min_score=min_score, limit=slots_left
                        )
                        if len(ready_now) >= slots_left:
                            status, final_answer = _flush_ready_into_inbox_queue(step_num, ready_now)
                            break

                if decision.final_answer and not decision.action:
                    final_answer = decision.final_answer
                    record = {
                        "step": step_num,
                        "thought": decision.thought,
                        "action": None,
                        "action_input": {},
                        "observation": None,
                        "final_answer": final_answer,
                    }
                    history.append(record)
                    if on_step:
                        on_step(step_num, record)
                    break

                if not decision.action:
                    final_answer = decision.final_answer or decision.thought or "Stopped with no further action."
                    status = "completed"
                    break

                call_sig = f"{decision.action}:{json.dumps(decision.action_input, sort_keys=True, default=str)}"
                seen_calls[call_sig] = seen_calls.get(call_sig, 0) + 1
                if seen_calls[call_sig] > 2:
                    observation: Any = {
                        "error": (
                            f"Repeated identical call to '{decision.action}' blocked to prevent loops. "
                            "Choose a different action or return final_answer."
                        )
                    }
                else:
                    raw_obs = self.tools.execute(decision.action, decision.action_input)
                    observation = _truncate_observation(raw_obs)

                record = {
                    "step": step_num,
                    "thought": decision.thought,
                    "action": decision.action,
                    "action_input": decision.action_input,
                    "observation": observation,
                }
                history.append(record)
                if on_step:
                    on_step(step_num, record)

                if decision.action in _MEMORY_REFRESH_TOOLS:
                    system_prompt = self.build_system_prompt()

                if (
                    backpressure
                    and decision.action == "queue_apartment_for_review"
                    and isinstance(observation, dict)
                    and observation.get("backpressure_triggered")
                ):
                    status = "awaiting_user_review"
                    final_answer = str(
                        observation.get("note")
                        or "Inbox review queue full. Paused by backpressure until you reply to an apartment review email."
                    )
                    break
            else:
                status = "max_steps_reached"
                counts = self.store.summary_counts()
                final_answer = (
                    f"Reached max step limit ({limit}). "
                    f"Current state: {counts['listings']} listing(s), "
                    f"{counts['awaiting_review_items']} awaiting review email(s)."
                )
        except Exception as exc:
            status = "failed"
            final_answer = f"Agent run failed: {exc}"
            self.store.finish_run(run_id, history, final_answer, status=status)
            raise

        self.store.finish_run(run_id, history, final_answer, status=status)
        return RunResult(
            run_id=run_id,
            goal=goal,
            llm_backend=backend_label,
            steps=history,
            final_answer=final_answer,
            status=status,
        )
