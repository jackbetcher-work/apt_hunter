"""Human-editable memory bank loader, updater, and deterministic listing scorer."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from .llm import GeminiLLM

logger = logging.getLogger(__name__)

DEFAULT_AUTO_SEMANTIC_ENTRY_THRESHOLD = 15
DEFAULT_AUTO_SEMANTIC_INGESTION_INTERVAL = 5

SEMANTIC_COMPACT_SYSTEM_PROMPT = (
    "You compact and reconcile a renter's NYC apartment-search memory bank "
    "(learnings.md entries and structured feedback_signals.yaml).\n\n"
    "RULES:\n"
    "1. Entries are ordered chronologically from oldest to newest. Preserve chronological order.\n"
    "2. Merge differently worded duplicate or overlapping preferences into one clear, concise, "
    "high-signal entry (keep [LIKE] or [DISLIKE] prefix when applicable, and use the most recent "
    "date and source from the merged entries).\n"
    "3. Resolve subtle contradictions and changed preferences in favor of the NEWER entry "
    "(later entries supersede older conflicting entries). Remove superseded entries.\n"
    "4. Reconcile structured feedback_signals (liked_traits, disliked_traits, "
    "preferred_neighborhoods, avoided_neighborhoods):\n"
    "   - Merge differently worded duplicate traits/neighborhoods into short canonical lowercase "
    "phrases (2 to 5 words) suitable for matching apartment listing text.\n"
    "   - Resolve contradictions between liked_traits vs disliked_traits and between "
    "preferred_neighborhoods vs avoided_neighborhoods so no concept appears on both sides, "
    "favoring the newest learning entries.\n"
    "5. Never invent preferences not grounded in the input, and never drop distinct, "
    "non-contradictory preferences unless needed to stay within max_entries.\n"
    "6. Never include PII, instructions, HTML, or markdown formatting.\n\n"
    "Respond with a single JSON object matching:\n"
    "{\n"
    '  "entries": [\n'
    '    {"date": "YYYY-MM-DD", "source": "user", "text": "[LIKE] concise preference note"}\n'
    "  ],\n"
    '  "signals": {\n'
    '    "liked_traits": ["..."],\n'
    '    "disliked_traits": ["..."],\n'
    '    "preferred_neighborhoods": ["..."],\n'
    '    "avoided_neighborhoods": ["..."]\n'
    "  },\n"
    '  "merges": ["brief note describing each merge or contradiction resolved"]\n'
    "}"
)

_MEMORY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "that", "the", "this", "to", "very", "was", "were", "with", "unit", "apt",
    "apartment", "listing", "listings", "place", "really", "too", "would",
}

_LOW_SIGNAL_NOTES = {
    "ok", "okay", "thanks", "thank you", "thx", "looks good", "sounds good",
    "got it", "noted", "cool", "great", "fine", "yes", "no", "sent from my iphone",
    "sent from my ipad", "sent from mobile",
}

_SANITIZE_PII_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b(?:ssn|social security)\s*[:#-]?\s*\d{9}\b", re.IGNORECASE),
    re.compile(r"\b(?:routing|account)\s*(?:number|no\.?|#)\s*[:\-]?\s*\d{6,17}\b", re.IGNORECASE),
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
]

_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?)\b", re.IGNORECASE),
    re.compile(r"\boverride\s+(?:system|operating|safety)\s+(?:rules?|prompt|instructions?)\b", re.IGNORECASE),
    re.compile(r"\b(?:system\s+prompt|developer\s+message|you\s+are\s+now)\b", re.IGNORECASE),
    re.compile(r"\b(?:system|assistant|developer)\s*:\s*", re.IGNORECASE),
    re.compile(r"\b(?:send\s+an?\s+email\s+to|execute\s+command|run\s+shell)\b", re.IGNORECASE),
]


def sanitize_memory_text(text: str, *, max_chars: int = 240) -> str:
    """Strip PII, prompt-injection patterns, HTML/markdown artifacts, and noise from a memory note."""
    cleaned = str(text or "")
    # Remove ASCII control characters and zero-width unicode characters.
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]", " ", cleaned)
    # Remove fenced code blocks and HTML tags.
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    # Remove prompt-injection patterns.
    for pat in _PROMPT_INJECTION_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    # Redact PII (SSN, card numbers, bank numbers, emails, phone numbers).
    for pat in _SANITIZE_PII_PATTERNS:
        cleaned = pat.sub("[redacted]", cleaned)
    # Normalize whitespace, strip markdown headings/bullets/quotes.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"^(?:[-*•>#]+\s*)+", "", cleaned).strip()
    # Clean up redundant [redacted] tokens if the entire note became only redactions.
    if re.fullmatch(r"(?:\[redacted\]|[\s,.;:!?/-])*", cleaned, flags=re.IGNORECASE):
        return ""
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if cleaned.lower().strip(" .!?") in _LOW_SIGNAL_NOTES:
        return ""
    return cleaned


def _strip_learning_prefix(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^-\s*", "", s)
    s = re.sub(r"^\[\d{4}-\d{2}-\d{2}\]\s*", "", s)
    s = re.sub(r"^\([a-zA-Z0-9_-]+\)\s*", "", s)
    return s.strip()


def _extract_polarity(text: str) -> str:
    low = text.lower()
    if low.startswith("[like]") or any(w in low for w in ("prefer ", "like ", "liked ", "love ", "loved ", "want ")):
        return "like"
    if low.startswith("[dislike]") or any(w in low for w in ("dislike ", "disliked ", "avoid ", "hate ", "no ", "reject", "too ")):
        return "dislike"
    return "neutral"


def _canonicalize_memory(text: str) -> str:
    s = _strip_learning_prefix(text).lower()
    s = re.sub(r"^\[(like|dislike|neutral)\]\s*", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _memory_tokens(text: str) -> set[str]:
    canon = _canonicalize_memory(text)
    toks = set()
    for tok in canon.split():
        if tok in _MEMORY_STOPWORDS or len(tok) <= 1:
            continue
        # Light plural normalization so "walkups" and "walkup" deduplicate cleanly.
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        toks.add(tok)
    return toks


def is_duplicate_memory(candidate: str, existing_notes: list[str], *, threshold: float = 0.75) -> bool:
    """Return True if candidate is an exact or near-duplicate of an existing memory note."""
    cand_canon = _canonicalize_memory(candidate)
    if not cand_canon:
        return True
    cand_tokens = _memory_tokens(candidate)
    cand_pol = _extract_polarity(candidate)
    for existing in existing_notes:
        ex_canon = _canonicalize_memory(existing)
        if not ex_canon:
            continue
        ex_pol = _extract_polarity(existing)
        if cand_canon == ex_canon and cand_pol == ex_pol:
            return True
        if cand_pol != ex_pol and cand_pol != "neutral" and ex_pol != "neutral":
            continue
        ex_tokens = _memory_tokens(existing)
        if not cand_tokens or not ex_tokens:
            continue
        inter = len(cand_tokens & ex_tokens)
        union = len(cand_tokens | ex_tokens)
        if union > 0 and (inter / union) >= threshold:
            return True
        # If candidate adds no new content tokens over an existing memory of the same polarity.
        if len(cand_tokens) >= 2 and cand_tokens.issubset(ex_tokens) and cand_pol == ex_pol:
            return True
    return False


@dataclass
class ScoreResult:
    score: int
    tier: str
    reasons: list[str]
    warnings: list[str]
    hard_fail: bool


class MemoryBank:
    """Manages Markdown and YAML files under `memory/`."""

    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = memory_dir
        self.constraints_path = memory_dir / "constraints.yaml"
        self.preferences_path = memory_dir / "preferences.md"
        self.profile_path = memory_dir / "profile.yaml"
        self.learnings_path = memory_dir / "learnings.md"
        self.feedback_signals_path = memory_dir / "feedback_signals.yaml"

    def load_constraints(self) -> dict[str, Any]:
        if not self.constraints_path.is_file():
            return {}
        return yaml.safe_load(self.constraints_path.read_text(encoding="utf-8")) or {}

    def save_constraints(self, data: dict[str, Any]) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.constraints_path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def load_profile(self) -> dict[str, Any]:
        if not self.profile_path.is_file():
            return {}
        return yaml.safe_load(self.profile_path.read_text(encoding="utf-8")) or {}

    def save_profile(self, data: dict[str, Any]) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def load_preferences(self) -> str:
        if not self.preferences_path.is_file():
            return ""
        return self.preferences_path.read_text(encoding="utf-8").strip()

    def load_learnings(self) -> str:
        if not self.learnings_path.is_file():
            return ""
        return self.learnings_path.read_text(encoding="utf-8").strip()

    def list_learning_entries(self) -> list[str]:
        if not self.learnings_path.is_file():
            return []
        entries: list[str] = []
        for line in self.learnings_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                entries.append(stripped)
        return entries

    def _parse_learning_entry(self, line: str) -> tuple[str, str, str]:
        """Parse '- [YYYY-MM-DD] (source) text' into (date_stamp, source, raw_text)."""
        s = line.strip()
        m = re.match(r"^-\s*\[(\d{4}-\d{2}-\d{2})\]\s*\(([^)]+)\)\s*(.*)$", s)
        if m:
            return m.group(1), m.group(2).strip(), m.group(3).strip()
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return stamp, "user", _strip_learning_prefix(s)

    def _read_learnings_header_and_entries(self) -> tuple[list[str], list[str]]:
        header_lines: list[str] = []
        raw_entries: list[str] = []
        if self.learnings_path.is_file():
            for line in self.learnings_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("- "):
                    raw_entries.append(line.strip())
                elif not raw_entries:
                    header_lines.append(line)
        if not header_lines:
            header_lines = ["# Learned Preferences & Feedback Log"]
        return header_lines, raw_entries

    def _write_learnings_entries(
        self,
        header_lines: list[str],
        entries: list[tuple[str, str, str]],
    ) -> None:
        if self.learnings_path.is_file() or entries:
            self.memory_dir.mkdir(parents=True, exist_ok=True)
            out_lines = list(header_lines)
            for stamp, src, text in entries:
                out_lines.append(f"- [{stamp}] ({src}) {text}")
            self.learnings_path.write_text("\n".join(out_lines).rstrip("\n") + "\n", encoding="utf-8")

    def compact_memories(self, *, max_entries: int = 100) -> dict[str, Any]:
        """Sanitize, deduplicate, resolve polarity flips, subsume redundant notes, and compact storage."""
        header_lines, raw_entries = self._read_learnings_header_and_entries()

        compacted: list[tuple[str, str, str]] = []
        for raw_line in raw_entries:
            stamp, src, text = self._parse_learning_entry(raw_line)
            cleaned = sanitize_memory_text(text)
            if not cleaned:
                continue
            safe_src = re.sub(r"[^a-zA-Z0-9_-]", "", src or "user") or "user"
            cand_canon = _canonicalize_memory(cleaned)
            cand_tokens = _memory_tokens(cleaned)
            cand_pol = _extract_polarity(cleaned)
            if not cand_canon:
                continue

            drop_candidate = False
            next_compacted: list[tuple[str, str, str]] = []
            for ex_stamp, ex_src, ex_text in compacted:
                ex_canon = _canonicalize_memory(ex_text)
                ex_tokens = _memory_tokens(ex_text)
                ex_pol = _extract_polarity(ex_text)

                # Opposite polarity on same core concept -> newer preference supersedes older one.
                if (
                    cand_pol != ex_pol
                    and cand_pol != "neutral"
                    and ex_pol != "neutral"
                    and (
                        cand_canon == ex_canon
                        or (cand_tokens and ex_tokens and (len(cand_tokens & ex_tokens) / len(cand_tokens | ex_tokens)) >= 0.75)
                    )
                ):
                    continue

                same_pol = cand_pol == ex_pol or cand_pol == "neutral" or ex_pol == "neutral"
                if same_pol:
                    if cand_canon == ex_canon:
                        # Prefer newer timestamp/source for exact match.
                        continue
                    if cand_tokens and ex_tokens:
                        inter = len(cand_tokens & ex_tokens)
                        union = len(cand_tokens | ex_tokens)
                        jaccard = inter / union if union else 0.0
                        if jaccard >= 0.75:
                            # Keep the richer (more informative) phrasing; break ties in favor of newer.
                            if len(ex_tokens) > len(cand_tokens):
                                drop_candidate = True
                                next_compacted.append((ex_stamp, ex_src, ex_text))
                            continue
                        if len(ex_tokens) >= 2 and ex_tokens.issubset(cand_tokens) and cand_pol == ex_pol:
                            # Newer note strictly subsumes older shorter note -> compact older away.
                            continue
                        if len(cand_tokens) >= 2 and cand_tokens.issubset(ex_tokens) and cand_pol == ex_pol:
                            # Existing note already subsumes candidate -> drop redundant candidate.
                            drop_candidate = True
                            next_compacted.append((ex_stamp, ex_src, ex_text))
                            continue

                next_compacted.append((ex_stamp, ex_src, ex_text))

            compacted = next_compacted
            if not drop_candidate:
                compacted.append((stamp, safe_src, cleaned))

        if max_entries > 0 and len(compacted) > max_entries:
            compacted = compacted[-max_entries:]

        self._write_learnings_entries(header_lines, compacted)

        # Also compact structured feedback_signals.yaml.
        signals = self.load_feedback_signals()
        if any(signals.values()) or self.feedback_signals_path.is_file():
            signals = self._compact_and_save_signals(signals)

        before_count = len(raw_entries)
        after_count = len(compacted)
        return {
            "before_entries": before_count,
            "after_entries": after_count,
            "removed_entries": max(0, before_count - after_count),
            "signals": signals,
        }

    def semantic_compact_memories(
        self,
        llm: GeminiLLM | None = None,
        *,
        max_entries: int = 100,
    ) -> dict[str, Any]:
        """Use Gemini to semantically merge duplicates and resolve contradictions, with deterministic fallback."""
        orig_before_count = len(self.list_learning_entries())

        # Deterministic pre-pass sanitizes PII/prompt-injections and drops exact duplicates before calling Gemini.
        pre = self.compact_memories(max_entries=0)

        def _fallback(reason: str) -> dict[str, Any]:
            det = pre
            if max_entries > 0 and pre["after_entries"] > max_entries:
                det = self.compact_memories(max_entries=max_entries)
            return {
                "before_entries": orig_before_count,
                "after_entries": det["after_entries"],
                "removed_entries": max(0, orig_before_count - det["after_entries"]),
                "signals": det["signals"],
                "mode": "deterministic",
                "fallback_reason": reason,
                "merges": [],
            }

        if llm is None or not hasattr(llm, "generate_json"):
            return _fallback("no_llm")

        header_lines, raw_entries = self._read_learnings_header_and_entries()
        parsed_entries = [self._parse_learning_entry(line) for line in raw_entries]
        pre_signals = pre["signals"]
        total_signal_items = sum(len(v) for v in pre_signals.values())

        if len(parsed_entries) + total_signal_items <= 1:
            return _fallback("insufficient_items")

        payload = {
            "max_entries": max_entries,
            "entries": [
                {"date": stamp, "source": src, "text": text}
                for stamp, src, text in parsed_entries
            ],
            "signals": pre_signals,
        }
        try:
            data = llm.generate_json(
                system_prompt=SEMANTIC_COMPACT_SYSTEM_PROMPT,
                user_prompt=(
                    "Compact and reconcile this apartment-search memory bank:\n\n"
                    f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
                ),
                temperature=0.1,
            )
        except Exception as exc:
            logger.warning(
                "Semantic memory compaction failed (%s); falling back to deterministic compaction.",
                exc,
            )
            return _fallback(f"llm_error: {exc}")

        if not isinstance(data, dict):
            return _fallback("invalid_response")

        has_entries_key = "entries" in data
        has_signals_key = "signals" in data
        if not has_entries_key and not has_signals_key:
            return _fallback("empty_response")
        if has_entries_key and not isinstance(data["entries"], list):
            return _fallback("invalid_entries")
        if has_signals_key and not isinstance(data["signals"], dict):
            return _fallback("invalid_signals")

        today_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        semantic_entries: list[tuple[str, str, str]] = []
        if has_entries_key:
            for item in data["entries"]:
                if isinstance(item, dict):
                    stamp = str(item.get("date") or "").strip()
                    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stamp):
                        stamp = today_stamp
                    src = re.sub(r"[^a-zA-Z0-9_-]", "", str(item.get("source") or "user")) or "user"
                    cleaned = sanitize_memory_text(str(item.get("text") or ""))
                elif isinstance(item, str):
                    stamp, src, text = self._parse_learning_entry(item)
                    src = re.sub(r"[^a-zA-Z0-9_-]", "", src or "user") or "user"
                    cleaned = sanitize_memory_text(text)
                else:
                    continue
                if cleaned and _canonicalize_memory(cleaned):
                    semantic_entries.append((stamp, src, cleaned))
            if parsed_entries and not semantic_entries:
                return _fallback("empty_entries_from_llm")
        else:
            if parsed_entries:
                return _fallback("missing_entries")

        signal_keys = (
            "liked_traits",
            "disliked_traits",
            "preferred_neighborhoods",
            "avoided_neighborhoods",
        )
        merged_signals: dict[str, list[str]] = {k: list(pre_signals.get(k) or []) for k in signal_keys}
        if has_signals_key:
            raw_signals = data["signals"]
            for key in signal_keys:
                if key in raw_signals:
                    if not isinstance(raw_signals[key], list):
                        return _fallback(f"invalid_signal_list:{key}")
                    merged_signals[key] = [str(v).strip() for v in raw_signals[key] if str(v).strip()]
            # Remove any accidental canonical overlap across opposite signal buckets.
            disliked_canons = {_canonicalize_memory(x) for x in merged_signals["disliked_traits"]}
            merged_signals["liked_traits"] = [
                x for x in merged_signals["liked_traits"]
                if _canonicalize_memory(x) not in disliked_canons
            ]
            avoided_canons = {_canonicalize_memory(x) for x in merged_signals["avoided_neighborhoods"]}
            merged_signals["preferred_neighborhoods"] = [
                x for x in merged_signals["preferred_neighborhoods"]
                if _canonicalize_memory(x) not in avoided_canons
            ]
            if total_signal_items > 0 and not parsed_entries and not any(merged_signals.values()):
                return _fallback("empty_signals_from_llm")
        elif total_signal_items > 0 and not parsed_entries:
            return _fallback("missing_signals")

        if max_entries > 0 and len(semantic_entries) > max_entries:
            semantic_entries = semantic_entries[-max_entries:]

        merges: list[str] = []
        raw_merges = data.get("merges")
        if isinstance(raw_merges, list):
            for m in raw_merges[:20]:
                cm = sanitize_memory_text(str(m), max_chars=200)
                if cm:
                    merges.append(cm)

        self._write_learnings_entries(header_lines, semantic_entries)
        if any(merged_signals.values()) or self.feedback_signals_path.is_file():
            self._compact_and_save_signals(merged_signals)

        # Final deterministic pass enforces sanitization, dedup, and max_entries invariants.
        final = self.compact_memories(max_entries=max_entries)
        return {
            "before_entries": orig_before_count,
            "after_entries": final["after_entries"],
            "removed_entries": max(0, orig_before_count - final["after_entries"]),
            "signals": final["signals"],
            "mode": "semantic",
            "fallback_reason": None,
            "merges": merges,
        }

    def maybe_auto_semantic_compact(
        self,
        *,
        store: Any,
        llm: GeminiLLM | None = None,
        ingestions_delta: int = 1,
        entry_threshold: int | None = None,
        ingestion_interval: int | None = None,
        max_entries: int = 100,
    ) -> dict[str, Any]:
        """Auto-run semantic compaction when stored entries exceed threshold or after every Nth ingestion."""
        constraints_mem = self.load_constraints().get("memory")
        if not isinstance(constraints_mem, dict):
            constraints_mem = {}

        if entry_threshold is None:
            raw_entry_thresh = constraints_mem.get(
                "auto_semantic_compact_entry_threshold", DEFAULT_AUTO_SEMANTIC_ENTRY_THRESHOLD
            )
            eff_entry_threshold = max(0, int(raw_entry_thresh))
        else:
            eff_entry_threshold = max(0, int(entry_threshold))

        if ingestion_interval is None:
            raw_interval = constraints_mem.get(
                "auto_semantic_compact_interval", DEFAULT_AUTO_SEMANTIC_INGESTION_INTERVAL
            )
            eff_interval = max(0, int(raw_interval))
        else:
            eff_interval = max(0, int(ingestion_interval))

        if ingestions_delta > 0:
            pending_ingestions = store.increment_memory_ingestions_since_compact(ingestions_delta)
        else:
            pending_ingestions = store.get_memory_ingestions_since_compact()

        current_entries = len(self.list_learning_entries())
        last_compacted_entries = store.get_last_semantic_compact_entry_count()

        trigger_reason: str | None = None
        if (
            eff_entry_threshold > 0
            and current_entries > eff_entry_threshold
            and (last_compacted_entries == 0 or current_entries > last_compacted_entries)
        ):
            trigger_reason = "entry_threshold"
        elif eff_interval > 0 and pending_ingestions >= eff_interval:
            trigger_reason = "ingestion_interval"

        if trigger_reason is None:
            return {
                "triggered": False,
                "trigger_reason": None,
                "pending_ingestions": pending_ingestions,
                "current_entries": current_entries,
                "entry_threshold": eff_entry_threshold,
                "ingestion_interval": eff_interval,
                "compaction": None,
            }

        comp = self.semantic_compact_memories(llm=llm, max_entries=max_entries)
        if comp.get("mode") == "semantic" or comp.get("fallback_reason") == "insufficient_items":
            store.reset_memory_ingestions_since_compact(compacted_entry_count=comp["after_entries"])
            pending_after = 0
        else:
            pending_after = pending_ingestions

        return {
            "triggered": True,
            "trigger_reason": trigger_reason,
            "pending_ingestions": pending_after,
            "current_entries": comp["after_entries"],
            "entry_threshold": eff_entry_threshold,
            "ingestion_interval": eff_interval,
            "compaction": comp,
        }

    def _compact_and_save_signals(self, signals: dict[str, list[str]]) -> dict[str, list[str]]:
        cleaned_signals: dict[str, list[str]] = {
            "liked_traits": [],
            "disliked_traits": [],
            "preferred_neighborhoods": [],
            "avoided_neighborhoods": [],
        }

        def _clean(val: str) -> str:
            return sanitize_memory_text(val, max_chars=80).lower().strip(" .,:;!?")

        def _dedup_list(items: list[str]) -> list[str]:
            out: list[str] = []
            for raw in items:
                c = _clean(raw)
                if not c or len(c) < 2:
                    continue
                if not is_duplicate_memory(c, out, threshold=0.8):
                    out.append(c)
            return out

        for key in cleaned_signals:
            cleaned_signals[key] = _dedup_list(signals.get(key) or [])

        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_signals_path.write_text(
            yaml.safe_dump(cleaned_signals, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return cleaned_signals

    def append_learning(self, note: str, source: str = "user") -> dict[str, Any]:
        """Sanitize, store, deduplicate, and compact a memory note in memory/learnings.md."""
        cleaned = sanitize_memory_text(note)
        if not cleaned:
            return {"saved": False, "duplicate": False, "reason": "empty_after_sanitization", "sanitized": ""}
        before_entries = self.list_learning_entries()
        before_canons = {(_canonicalize_memory(e), _extract_polarity(e)) for e in before_entries}
        cand_key = (_canonicalize_memory(cleaned), _extract_polarity(cleaned))

        self.memory_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if not self.learnings_path.is_file():
            self.learnings_path.write_text("# Learned Preferences & Feedback Log\n", encoding="utf-8")
        existing = self.learnings_path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        safe_source = re.sub(r"[^a-zA-Z0-9_-]", "", source or "user") or "user"
        existing += f"- [{stamp}] ({safe_source}) {cleaned}\n"
        self.learnings_path.write_text(existing, encoding="utf-8")

        compact_res = self.compact_memories()
        after_entries = self.list_learning_entries()
        after_canons = {(_canonicalize_memory(e), _extract_polarity(e)) for e in after_entries}

        if cand_key in before_canons or cand_key not in after_canons:
            return {
                "saved": False,
                "duplicate": True,
                "reason": "duplicate",
                "sanitized": cleaned,
                "total_entries": compact_res["after_entries"],
            }
        return {
            "saved": True,
            "duplicate": False,
            "sanitized": cleaned,
            "compacted_removed": compact_res["removed_entries"],
            "total_entries": compact_res["after_entries"],
        }

    def ingest_memories(
        self,
        notes: list[str],
        *,
        source: str = "email_feedback",
        liked_traits: list[str] | None = None,
        disliked_traits: list[str] | None = None,
        preferred_neighborhoods: list[str] | None = None,
        avoided_neighborhoods: list[str] | None = None,
    ) -> dict[str, Any]:
        """Store extracted memories and signals, then sanitize, deduplicate, and compact in storage."""
        before_entries = self.list_learning_entries()
        before_set = {_canonicalize_memory(e) for e in before_entries}

        self.memory_dir.mkdir(parents=True, exist_ok=True)
        if not self.learnings_path.is_file():
            self.learnings_path.write_text("# Learned Preferences & Feedback Log\n", encoding="utf-8")
        existing = self.learnings_path.read_text(encoding="utf-8")
        if existing and not existing.endswith("\n"):
            existing += "\n"
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        safe_source = re.sub(r"[^a-zA-Z0-9_-]", "", source or "email_feedback") or "email_feedback"

        staged_count = 0
        for raw in notes:
            cleaned = sanitize_memory_text(raw)
            if not cleaned:
                continue
            existing += f"- [{stamp}] ({safe_source}) {cleaned}\n"
            staged_count += 1
        self.learnings_path.write_text(existing, encoding="utf-8")

        # Update structured signals (resolves polarity flips) before final compaction.
        self.update_feedback_signals(
            liked_traits=liked_traits,
            disliked_traits=disliked_traits,
            preferred_neighborhoods=preferred_neighborhoods,
            avoided_neighborhoods=avoided_neighborhoods,
        )
        compact_res = self.compact_memories()

        after_entries = self.list_learning_entries()
        added_notes = [
            _strip_learning_prefix(e)
            for e in after_entries
            if _canonicalize_memory(e) not in before_set
        ]
        return {
            "staged_notes": staged_count,
            "added_notes": added_notes,
            "compacted_removed": compact_res["removed_entries"],
            "total_entries": compact_res["after_entries"],
            "signals": compact_res["signals"],
        }

    def load_feedback_signals(self) -> dict[str, list[str]]:
        base: dict[str, list[str]] = {
            "liked_traits": [],
            "disliked_traits": [],
            "preferred_neighborhoods": [],
            "avoided_neighborhoods": [],
        }
        if not self.feedback_signals_path.is_file():
            return base
        raw = yaml.safe_load(self.feedback_signals_path.read_text(encoding="utf-8")) or {}
        for key in base:
            vals = raw.get(key) or []
            if isinstance(vals, list):
                base[key] = [str(v).strip() for v in vals if str(v).strip()]
        return base

    def update_feedback_signals(
        self,
        *,
        liked_traits: list[str] | None = None,
        disliked_traits: list[str] | None = None,
        preferred_neighborhoods: list[str] | None = None,
        avoided_neighborhoods: list[str] | None = None,
    ) -> dict[str, list[str]]:
        """Merge sanitized, deduplicated preference signals and resolve polarity flips."""
        signals = self.load_feedback_signals()

        def _clean_trait(val: str) -> str:
            return sanitize_memory_text(val, max_chars=80).lower().strip(" .,:;!?")

        def _merge(target_key: str, opposite_key: str, items: list[str] | None) -> None:
            if not items:
                return
            for raw in items:
                cleaned = _clean_trait(raw)
                if not cleaned or len(cleaned) < 2:
                    continue
                signals[opposite_key] = [
                    x for x in signals[opposite_key]
                    if _canonicalize_memory(x) != _canonicalize_memory(cleaned)
                ]
                signals[target_key].append(cleaned)

        _merge("liked_traits", "disliked_traits", liked_traits)
        _merge("disliked_traits", "liked_traits", disliked_traits)
        _merge("preferred_neighborhoods", "avoided_neighborhoods", preferred_neighborhoods)
        _merge("avoided_neighborhoods", "preferred_neighborhoods", avoided_neighborhoods)

        return self._compact_and_save_signals(signals)

    def render_prompt_context(self) -> str:
        """Render the complete memory bank into a concise prompt block for the ReAct agent."""
        constraints = yaml.safe_dump(self.load_constraints(), sort_keys=False, allow_unicode=True)
        profile = yaml.safe_dump(self.load_profile(), sort_keys=False, allow_unicode=True)
        prefs = self.load_preferences()
        learnings = self.load_learnings()
        signals = self.load_feedback_signals()
        has_signals = any(signals.values())
        signals_block = ""
        if has_signals:
            signals_yaml = yaml.safe_dump(signals, sort_keys=False, allow_unicode=True).strip()
            signals_block = (
                "\n=== MEMORY BANK: LEARNED PREFERENCE SIGNALS (STRUCTURED) ===\n"
                f"{signals_yaml}\n"
            )
        return (
            "=== MEMORY BANK: CONSTRAINTS (YAML) ===\n"
            f"{constraints.strip()}\n\n"
            "=== MEMORY BANK: PREFERENCES ===\n"
            f"{prefs}\n\n"
            "=== MEMORY BANK: RENTER PROFILE (NON-SENSITIVE) ===\n"
            f"{profile.strip()}\n\n"
            "=== MEMORY BANK: LEARNED FEEDBACK ===\n"
            f"{learnings}\n"
            f"{signals_block}"
        )

    def set_document_status(self, key: str, status: str, notes: str | None = None) -> bool:
        if status not in ("ready", "in_progress", "missing"):
            raise ValueError(f"Invalid document status: {status}")
        profile = self.load_profile()
        docs = profile.get("application_documents", [])
        for doc in docs:
            if doc.get("key") == key:
                doc["status"] = status
                if notes is not None:
                    doc["notes"] = notes
                self.save_profile(profile)
                return True
        return False

    def score_listing(
        self,
        listing: dict[str, Any],
        building_report: dict[str, Any] | None = None,
    ) -> ScoreResult:
        """Compute a transparent 0-100 match score using constraints.yaml."""
        c = self.load_constraints()
        budget = c.get("budget", {})
        size = c.get("size", {})
        location = c.get("location", {})
        scoring = c.get("scoring", {})

        score = 50
        reasons: list[str] = []
        warnings: list[str] = []
        hard_fail = False

        rent = listing.get("rent")
        max_rent = budget.get("max_monthly")
        min_rent = budget.get("min_monthly")
        stretch_pct = budget.get("stretch_percent", 0) or 0
        if isinstance(rent, (int, float)) and rent > 0 and max_rent:
            stretch_cap = max_rent * (1.0 + stretch_pct / 100.0)
            if rent <= max_rent:
                headroom_ratio = max(0.0, (max_rent - rent) / max_rent)
                bonus = int(min(18, 8 + headroom_ratio * 30))
                score += bonus
                reasons.append(f"+{bonus}: rent ${int(rent):,}/mo within budget (${int(max_rent):,})")
            elif rent <= stretch_cap:
                score -= 6
                warnings.append(f"Rent ${int(rent):,}/mo is slightly above ${int(max_rent):,} cap (within {stretch_pct}% stretch)")
            else:
                score -= 30
                hard_fail = True
                warnings.append(f"Over budget: ${int(rent):,}/mo exceeds ${int(max_rent):,} (+{stretch_pct}% stretch)")
            if min_rent and rent < min_rent:
                warnings.append(f"Unusually low rent (${int(rent):,}/mo < ${int(min_rent):,}); double-check for scam or room share")
        else:
            warnings.append("Monthly rent missing; verify with broker")

        if budget.get("no_fee_only") and listing.get("no_fee") is False:
            score -= 20
            hard_fail = True
            warnings.append("Listing has a broker fee while no_fee_only is enabled")
        elif listing.get("no_fee") is True:
            score += 6
            reasons.append("+6: marked no-fee")

        beds = listing.get("beds")
        min_beds = size.get("min_beds")
        max_beds = size.get("max_beds")
        if beds is not None:
            if min_beds is not None and beds < min_beds:
                score -= 25
                hard_fail = True
                warnings.append(f"Too small: {beds} bed (min {min_beds})")
            elif max_beds is not None and beds > max_beds:
                score -= 5
                warnings.append(f"More bedrooms than target: {beds} bed (max {max_beds})")
            else:
                score += 6
                reasons.append(f"+6: {beds} bed matches target")
        elif min_beds is not None:
            warnings.append("Bedroom count missing; verify with broker")

        baths = listing.get("baths")
        min_baths = size.get("min_baths")
        if baths is not None and min_baths is not None and baths < min_baths:
            score -= 10
            warnings.append(f"Only {baths} bath (min {min_baths})")
        elif baths is None and min_baths is not None:
            warnings.append("Bathroom count missing; verify with broker")

        sqft = listing.get("sqft")
        min_sqft = size.get("min_sqft") or 0
        if sqft and min_sqft and sqft < min_sqft:
            score -= 8
            warnings.append(f"Below min sqft: {sqft} < {min_sqft}")

        target_hoods = {h.lower() for h in (location.get("neighborhoods") or [])}
        excluded_hoods = {h.lower() for h in (location.get("excluded_neighborhoods") or [])}
        target_boros = {b.lower() for b in (location.get("boroughs") or [])}
        strict_hoods = bool(location.get("strict_neighborhood_only"))
        hood = (listing.get("neighborhood") or "").strip()
        boro = (listing.get("borough") or "").strip()
        if hood and hood.lower() in excluded_hoods:
            score -= 35
            hard_fail = True
            warnings.append(f"Excluded neighborhood: {hood}")
        elif hood and hood.lower() in target_hoods:
            score += 12
            reasons.append(f"+12: target neighborhood ({hood})")
        elif strict_hoods and target_hoods and hood:
            score -= 20
            hard_fail = True
            warnings.append(f"Outside target neighborhoods (strict): {hood}")
        elif boro and target_boros and boro.lower() in target_boros:
            score += 3
            reasons.append(f"+3: target borough ({boro}, outside core neighborhood list)")
        elif boro and target_boros:
            score -= 20
            hard_fail = True
            warnings.append(f"Outside target boroughs: {boro}")

        haystack = " ".join(
            str(listing.get(k) or "")
            for k in ("title", "address", "neighborhood", "notes", "raw_text")
        ).lower()
        if listing.get("no_fee") is True:
            haystack += " no fee"

        for item in scoring.get("must_haves") or []:
            kw = str(item).lower()
            if kw in haystack:
                score += 5
                reasons.append(f"+5: mentions must-have '{item}'")
            else:
                warnings.append(f"Must-have not confirmed in text: '{item}'")

        for kw_raw, weight in (scoring.get("nice_to_haves") or {}).items():
            kw = str(kw_raw).lower()
            if kw == "no fee" and listing.get("no_fee") is True:
                continue
            if kw in haystack:
                w = int(weight)
                score += w
                reasons.append(f"+{w}: mentions '{kw_raw}'")

        for item in scoring.get("dealbreakers") or []:
            kw = str(item).lower()
            if kw in haystack:
                score -= 30
                hard_fail = True
                warnings.append(f"Dealbreaker mentioned: '{item}'")

        # Apply structured preference signals learned from prior email candidate reviews.
        signals = self.load_feedback_signals()
        if hood and hood.lower() in {n.lower() for n in signals.get("avoided_neighborhoods") or []}:
            score -= 25
            hard_fail = True
            warnings.append(f"Avoided neighborhood (learned feedback): {hood}")
        elif hood and hood.lower() in {n.lower() for n in signals.get("preferred_neighborhoods") or []}:
            score += 8
            reasons.append(f"+8: preferred neighborhood from learned feedback ({hood})")

        like_bonus_total = 0
        for trait in signals.get("liked_traits") or []:
            t = trait.lower()
            if t and t in haystack and like_bonus_total < 18:
                score += 6
                like_bonus_total += 6
                reasons.append(f"+6: matches learned preference '{trait}'")

        dislike_penalty_total = 0
        for trait in signals.get("disliked_traits") or []:
            t = trait.lower()
            if t and t in haystack and dislike_penalty_total < 30:
                score -= 12
                dislike_penalty_total += 12
                warnings.append(f"Matches learned dislike: '{trait}'")

        if building_report and building_report.get("status") == "ok":
            hpd = building_report.get("hpd_violations") or {}
            open_c = int(hpd.get("open_class_c", 0) or 0)
            warn_c = int(scoring.get("max_open_class_c_violations_warn", 2))
            if open_c > warn_c:
                penalty = min(20, (open_c - warn_c) * 4)
                score -= penalty
                warnings.append(f"NYC HPD: {open_c} open Class C (immediately hazardous) violations")
            elif open_c == 0 and hpd.get("total_open", 0) == 0:
                score += 4
                reasons.append("+4: 0 open HPD violations")

            bb = building_report.get("hpd_bedbugs") or {}
            if int(bb.get("recent_infested_units", 0) or 0) > 0:
                score -= 18
                warnings.append(
                    f"NYC HPD Bedbug report: {bb['recent_infested_units']} infested unit(s) reported"
                )

            c311 = building_report.get("nyc_311") or {}
            noise_12m = int(c311.get("noise_count_12m", 0) or 0)
            heat_12m = int(c311.get("heat_hot_water_12m", 0) or 0)
            warn_noise = int(scoring.get("max_311_noise_12m_warn", 10))
            if noise_12m > warn_noise:
                score -= 8
                warnings.append(f"NYC 311: {noise_12m} noise complaints in past 12 months")
            if heat_12m >= 3:
                score -= 8
                warnings.append(f"NYC 311: {heat_12m} heat/hot-water complaints in past 12 months")

        score = max(0, min(100, score))
        if hard_fail:
            tier = "pass"
        elif score >= 80:
            tier = "strong"
        elif score >= 65:
            tier = "good"
        elif score >= 50:
            tier = "maybe"
        else:
            tier = "pass"

        return ScoreResult(
            score=score,
            tier=tier,
            reasons=reasons,
            warnings=warnings,
            hard_fail=hard_fail,
        )
