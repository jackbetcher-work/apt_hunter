"""SQLite persistence for listings, emails, viewings, inbox review queue, and ReAct traces."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT NOT NULL UNIQUE,
    address TEXT NOT NULL DEFAULT '',
    unit TEXT NOT NULL DEFAULT '',
    neighborhood TEXT NOT NULL DEFAULT '',
    borough TEXT NOT NULL DEFAULT '',
    rent INTEGER,
    no_fee INTEGER,
    beds REAL,
    baths REAL,
    sqft INTEGER,
    available_date TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    broker_name TEXT NOT NULL DEFAULT '',
    broker_email TEXT NOT NULL DEFAULT '',
    broker_phone TEXT NOT NULL DEFAULT '',
    broker_thread_id TEXT NOT NULL DEFAULT '',
    broker_last_message_id TEXT NOT NULL DEFAULT '',
    sources_json TEXT NOT NULL DEFAULT '[]',
    urls_json TEXT NOT NULL DEFAULT '[]',
    price_history_json TEXT NOT NULL DEFAULT '[]',
    raw_text TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    score INTEGER,
    score_tier TEXT NOT NULL DEFAULT '',
    score_reasons_json TEXT NOT NULL DEFAULT '[]',
    score_warnings_json TEXT NOT NULL DEFAULT '[]',
    building_report_json TEXT,
    visitation_status TEXT NOT NULL DEFAULT 'unknown',
    visitation_slots_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processed_emails (
    external_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL DEFAULT '',
    sender TEXT NOT NULL DEFAULT '',
    subject TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'unknown',
    processed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS viewings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER REFERENCES listings(id) ON DELETE SET NULL,
    start_iso TEXT NOT NULL,
    end_iso TEXT NOT NULL,
    location TEXT NOT NULL DEFAULT '',
    broker_name TEXT NOT NULL DEFAULT '',
    broker_email TEXT NOT NULL DEFAULT '',
    broker_phone TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    external_event_id TEXT NOT NULL DEFAULT '',
    ics_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'scheduled',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outbound_emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL, -- 'clarification' | 'booking_confirmation' | 'review_notification'
    listing_id INTEGER REFERENCES listings(id) ON DELETE SET NULL,
    recipient TEXT NOT NULL,
    subject TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    execution_result_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    email_message_id TEXT NOT NULL DEFAULT '',
    email_thread_id TEXT NOT NULL DEFAULT '',
    subject TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'awaiting_review', -- 'awaiting_review' | 'reviewed' | 'cancelled'
    user_action TEXT NOT NULL DEFAULT '', -- 'book' | 'reject' | 'feedback_only'
    reply_email_id TEXT NOT NULL DEFAULT '',
    feedback_summary TEXT NOT NULL DEFAULT '',
    memories_added_json TEXT NOT NULL DEFAULT '[]',
    booking_result_json TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT NOT NULL,
    llm_backend TEXT NOT NULL,
    steps_json TEXT NOT NULL DEFAULT '[]',
    final_answer TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS service_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS email_security_scans (
    external_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL DEFAULT '',
    sender TEXT NOT NULL DEFAULT '',
    subject TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL, -- 'allowed' | 'blocked'
    matched_filters_json TEXT NOT NULL DEFAULT '[]',
    detail TEXT NOT NULL DEFAULT '',
    scanned_at TEXT NOT NULL
);
"""


def _row_to_listing(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["no_fee"] = None if d["no_fee"] is None else bool(d["no_fee"])
    d["sources"] = json.loads(d.pop("sources_json") or "[]")
    d["urls"] = json.loads(d.pop("urls_json") or "[]")
    d["price_history"] = json.loads(d.pop("price_history_json") or "[]")
    d["score_reasons"] = json.loads(d.pop("score_reasons_json") or "[]")
    d["score_warnings"] = json.loads(d.pop("score_warnings_json") or "[]")
    raw_report = d.pop("building_report_json")
    d["building_report"] = json.loads(raw_report) if raw_report else None
    d["visitation_slots"] = json.loads(d.pop("visitation_slots_json", "[]") or "[]")
    return d


def _row_to_outbound(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["payload"] = json.loads(d.pop("payload_json") or "{}")
    raw_res = d.pop("execution_result_json")
    d["execution_result"] = json.loads(raw_res) if raw_res else None
    return d


def _row_to_review_item(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["memories_added"] = json.loads(d.pop("memories_added_json") or "[]")
    raw_book = d.pop("booking_result_json")
    d["booking_result"] = json.loads(raw_book) if raw_book else None
    return d


class Store:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(listings)").fetchall()}
            if "visitation_status" not in cols:
                conn.execute("ALTER TABLE listings ADD COLUMN visitation_status TEXT NOT NULL DEFAULT 'unknown'")
            if "visitation_slots_json" not in cols:
                conn.execute("ALTER TABLE listings ADD COLUMN visitation_slots_json TEXT NOT NULL DEFAULT '[]'")
            if "broker_thread_id" not in cols:
                conn.execute("ALTER TABLE listings ADD COLUMN broker_thread_id TEXT NOT NULL DEFAULT ''")
            if "broker_last_message_id" not in cols:
                conn.execute("ALTER TABLE listings ADD COLUMN broker_last_message_id TEXT NOT NULL DEFAULT ''")

    def checkpoint(self) -> None:
        """Flush SQLite WAL frames into the main database file before GCS upload."""
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    # --- Listings ---

    def upsert_listing(self, data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Insert or merge a listing by dedup_key. Returns (listing, created)."""
        now = utc_now()
        dedup_key = data["dedup_key"]
        source = data.get("source")
        url = data.get("url")
        with self._connect() as conn:
            existing_row = conn.execute(
                "SELECT * FROM listings WHERE dedup_key = ?", (dedup_key,)
            ).fetchone()
            if existing_row is None:
                sources = [source] if source else list(data.get("sources") or [])
                urls = [url] if url else list(data.get("urls") or [])
                price_hist = []
                if data.get("rent"):
                    price_hist.append({"date": now, "rent": int(data["rent"]), "source": source or "manual"})
                no_fee_val = None if data.get("no_fee") is None else int(bool(data["no_fee"]))
                cur = conn.execute(
                    """
                    INSERT INTO listings (
                        dedup_key, address, unit, neighborhood, borough, rent, no_fee,
                        beds, baths, sqft, available_date, title, broker_name, broker_email,
                        broker_phone, sources_json, urls_json, price_history_json, raw_text,
                        notes, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dedup_key,
                        data.get("address", ""),
                        data.get("unit", ""),
                        data.get("neighborhood", ""),
                        data.get("borough", ""),
                        data.get("rent"),
                        no_fee_val,
                        data.get("beds"),
                        data.get("baths"),
                        data.get("sqft"),
                        data.get("available_date", ""),
                        data.get("title", ""),
                        data.get("broker_name", ""),
                        data.get("broker_email", ""),
                        data.get("broker_phone", ""),
                        json.dumps(sorted(set(sources))),
                        json.dumps(list(dict.fromkeys(urls))),
                        json.dumps(price_hist),
                        data.get("raw_text", ""),
                        data.get("notes", ""),
                        data.get("status", "new"),
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM listings WHERE id = ?", (cur.lastrowid,)).fetchone()
                return _row_to_listing(row), True

            existing = _row_to_listing(existing_row)
            sources = sorted(set(existing["sources"] + ([source] if source else []) + list(data.get("sources") or [])))
            urls = list(dict.fromkeys(existing["urls"] + ([url] if url else []) + list(data.get("urls") or [])))
            price_hist = list(existing["price_history"])
            new_rent = data.get("rent")
            rent = existing["rent"]
            if new_rent is not None:
                if rent is None or int(new_rent) != int(rent):
                    price_hist.append({"date": now, "rent": int(new_rent), "source": source or "update"})
                rent = int(new_rent)

            def pick(field: str) -> Any:
                val = data.get(field)
                return val if val not in (None, "") else existing[field]

            no_fee = existing["no_fee"] if data.get("no_fee") is None else bool(data["no_fee"])
            raw_text = existing["raw_text"]
            incoming_raw = (data.get("raw_text") or "").strip()
            if incoming_raw and incoming_raw not in raw_text:
                raw_text = (raw_text + "\n---\n" + incoming_raw).strip() if raw_text else incoming_raw

            conn.execute(
                """
                UPDATE listings SET
                    address = ?, unit = ?, neighborhood = ?, borough = ?, rent = ?, no_fee = ?,
                    beds = ?, baths = ?, sqft = ?, available_date = ?, title = ?,
                    broker_name = ?, broker_email = ?, broker_phone = ?,
                    sources_json = ?, urls_json = ?, price_history_json = ?, raw_text = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    pick("address"),
                    pick("unit"),
                    pick("neighborhood"),
                    pick("borough"),
                    rent,
                    None if no_fee is None else int(no_fee),
                    pick("beds"),
                    pick("baths"),
                    pick("sqft"),
                    pick("available_date"),
                    pick("title"),
                    pick("broker_name"),
                    pick("broker_email"),
                    pick("broker_phone"),
                    json.dumps(sources),
                    json.dumps(urls),
                    json.dumps(price_hist),
                    raw_text,
                    now,
                    existing["id"],
                ),
            )
            row = conn.execute("SELECT * FROM listings WHERE id = ?", (existing["id"],)).fetchone()
            return _row_to_listing(row), False

    def get_listing(self, listing_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM listings WHERE id = ?", (listing_id,)).fetchone()
            return _row_to_listing(row) if row else None

    def find_listing_by_broker_or_address(self, broker_email: str = "", text: str = "") -> dict[str, Any] | None:
        with self._connect() as conn:
            if broker_email:
                row = conn.execute(
                    "SELECT * FROM listings WHERE lower(broker_email) = lower(?) ORDER BY updated_at DESC LIMIT 1",
                    (broker_email.strip(),),
                ).fetchone()
                if row:
                    return _row_to_listing(row)
            if text:
                lowered = text.lower()
                rows = conn.execute("SELECT * FROM listings ORDER BY updated_at DESC").fetchall()
                for row in rows:
                    addr = (row["address"] or "").lower()
                    if addr and len(addr) >= 5 and addr in lowered:
                        return _row_to_listing(row)
        return None

    def list_listings(
        self,
        *,
        status: str | None = None,
        min_score: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if min_score is not None:
            clauses.append("score >= ?")
            params.append(min_score)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM listings {where} ORDER BY COALESCE(score, -1) DESC, updated_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [_row_to_listing(r) for r in conn.execute(sql, params).fetchall()]

    def update_listing_fields(self, listing_id: int, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status", "notes", "score", "score_tier", "broker_name", "broker_email",
            "broker_phone", "broker_thread_id", "broker_last_message_id",
            "rent", "beds", "baths", "sqft", "available_date",
            "neighborhood", "borough", "no_fee", "visitation_status",
        }
        sets: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k == "score_reasons":
                sets.append("score_reasons_json = ?")
                params.append(json.dumps(v))
            elif k == "score_warnings":
                sets.append("score_warnings_json = ?")
                params.append(json.dumps(v))
            elif k == "building_report":
                sets.append("building_report_json = ?")
                params.append(json.dumps(v))
            elif k == "visitation_slots":
                sets.append("visitation_slots_json = ?")
                params.append(json.dumps(v))
            elif k in allowed:
                if k == "no_fee" and v is not None:
                    v = int(bool(v))
                sets.append(f"{k} = ?")
                params.append(v)
        if not sets:
            return self.get_listing(listing_id)
        sets.append("updated_at = ?")
        params.append(utc_now())
        params.append(listing_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE listings SET {', '.join(sets)} WHERE id = ?", params)
        return self.get_listing(listing_id)

    # --- Processed emails ---

    def is_email_processed(self, external_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_emails WHERE external_id = ?", (external_id,)
            ).fetchone()
            return row is not None

    def mark_email_processed(
        self, external_id: str, thread_id: str, sender: str, subject: str, kind: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO processed_emails
                    (external_id, thread_id, sender, subject, kind, processed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (external_id, thread_id, sender, subject, kind, utc_now()),
            )

    # --- Viewings ---

    def add_viewing(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO viewings (
                    listing_id, start_iso, end_iso, location, broker_name, broker_email,
                    broker_phone, notes, external_event_id, ics_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data.get("listing_id"),
                    data["start_iso"],
                    data["end_iso"],
                    data.get("location", ""),
                    data.get("broker_name", ""),
                    data.get("broker_email", ""),
                    data.get("broker_phone", ""),
                    data.get("notes", ""),
                    data.get("external_event_id", ""),
                    data.get("ics_path", ""),
                    data.get("status", "scheduled"),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM viewings WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_viewings(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM viewings WHERE status = ? ORDER BY start_iso ASC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM viewings ORDER BY start_iso ASC").fetchall()
            return [dict(r) for r in rows]

    # --- Outbound email audit log ---

    def has_outbound_email_for_listing(self, listing_id: int, *, kind: str | None = None) -> bool:
        with self._connect() as conn:
            if kind:
                row = conn.execute(
                    "SELECT 1 FROM outbound_emails WHERE kind = ? AND listing_id = ? LIMIT 1",
                    (kind, listing_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM outbound_emails WHERE listing_id = ? LIMIT 1",
                    (listing_id,),
                ).fetchone()
            return row is not None

    def has_sent_clarification_reply(self, thread_id: str, in_reply_to: str) -> bool:
        if not thread_id and not in_reply_to:
            return False
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM outbound_emails WHERE kind = 'clarification'"
            ).fetchall()
            for r in rows:
                payload = json.loads(r["payload_json"])
                if in_reply_to and payload.get("in_reply_to") == in_reply_to:
                    return True
                if thread_id and not in_reply_to and payload.get("thread_id") == thread_id:
                    return True
            return False

    def record_outbound_email(
        self,
        *,
        kind: str,
        listing_id: int | None,
        recipient: str,
        subject: str,
        payload: dict[str, Any],
        rationale: str = "",
        execution_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO outbound_emails (
                    kind, listing_id, recipient, subject, payload_json, rationale,
                    execution_result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    listing_id,
                    recipient,
                    subject,
                    json.dumps(payload),
                    rationale,
                    json.dumps(execution_result) if execution_result is not None else None,
                    utc_now(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM outbound_emails WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return _row_to_outbound(row)

    # --- Per-apartment inbox review queue (sliding-window N-slot backpressure) ---

    def create_review_item(
        self,
        *,
        listing_id: int,
        email_message_id: str,
        email_thread_id: str,
        subject: str,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_items (
                    listing_id, email_message_id, email_thread_id, subject, status, created_at
                ) VALUES (?, ?, ?, ?, 'awaiting_review', ?)
                """,
                (int(listing_id), email_message_id, email_thread_id, subject, utc_now()),
            )
            row = conn.execute(
                "SELECT * FROM review_items WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return _row_to_review_item(row)

    def list_review_items(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM review_items WHERE status = ? ORDER BY id ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_items ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [_row_to_review_item(r) for r in rows]

    def count_awaiting_review_items(self) -> int:
        with self._connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM review_items WHERE status = 'awaiting_review'"
                ).fetchone()[0]
            )

    def complete_review_item(
        self,
        item_id: int,
        *,
        user_action: str,
        reply_email_id: str = "",
        feedback_summary: str = "",
        memories_added: list[str] | None = None,
        booking_result: dict[str, Any] | None = None,
        status: str = "reviewed",
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE review_items SET
                    status = ?, user_action = ?, reply_email_id = ?, feedback_summary = ?,
                    memories_added_json = ?, booking_result_json = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    user_action,
                    reply_email_id,
                    feedback_summary,
                    json.dumps(memories_added or []),
                    json.dumps(booking_result) if booking_result is not None else None,
                    utc_now(),
                    item_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM review_items WHERE id = ?", (item_id,)
            ).fetchone()
            return _row_to_review_item(row) if row else None

    def reviewed_listing_ids(self) -> set[int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT listing_id FROM review_items WHERE status IN ('awaiting_review', 'reviewed')"
            ).fetchall()
            return {int(r["listing_id"]) for r in rows}

    def list_unreviewed_ready_candidates(
        self, *, min_score: int = 70, limit: int = 10
    ) -> list[dict[str, Any]]:
        reviewed = self.reviewed_listing_ids()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM listings
                WHERE visitation_status = 'available'
                  AND COALESCE(score, -1) >= ?
                  AND score_tier != 'pass'
                  AND status NOT IN ('rejected', 'archived', 'toured', 'applied', 'viewing_scheduled')
                ORDER BY COALESCE(score, -1) DESC, updated_at DESC
                """,
                (min_score,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = _row_to_listing(r)
            if item["id"] not in reviewed:
                results.append(item)
                if len(results) >= limit:
                    break
        return results

    # --- Agent runs ---

    def create_run(self, goal: str, llm_backend: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO agent_runs (goal, llm_backend, created_at) VALUES (?, ?, ?)",
                (goal, llm_backend, utc_now()),
            )
            return int(cur.lastrowid)

    def finish_run(
        self, run_id: int, steps: list[dict[str, Any]], final_answer: str, status: str = "completed"
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE agent_runs SET
                    steps_json = ?, final_answer = ?, status = ?, finished_at = ?
                WHERE id = ?
                """,
                (json.dumps(steps), final_answer, status, utc_now(), run_id),
            )

    def get_run(self, run_id: int | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if run_id is None:
                row = conn.execute("SELECT * FROM agent_runs ORDER BY id DESC LIMIT 1").fetchone()
            else:
                row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["steps"] = json.loads(d.pop("steps_json") or "[]")
            return d

    def list_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, goal, llm_backend, status, created_at, finished_at FROM agent_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Service settings (e.g. manual pause/resume over email) ---

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM service_settings WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO service_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, utc_now()),
            )

    def is_manually_paused(self) -> bool:
        return self.get_setting("manually_paused", "false").lower() == "true"

    def set_manually_paused(self, paused: bool) -> None:
        self.set_setting("manually_paused", "true" if paused else "false")

    def get_memory_ingestions_since_compact(self) -> int:
        raw = self.get_setting("memory_ingestions_since_semantic_compact", "0")
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    def increment_memory_ingestions_since_compact(self, delta: int = 1) -> int:
        next_val = self.get_memory_ingestions_since_compact() + max(0, int(delta))
        self.set_setting("memory_ingestions_since_semantic_compact", str(next_val))
        return next_val

    def reset_memory_ingestions_since_compact(self, *, compacted_entry_count: int | None = None) -> None:
        self.set_setting("memory_ingestions_since_semantic_compact", "0")
        if compacted_entry_count is not None:
            self.set_setting("last_semantic_compact_entry_count", str(max(0, int(compacted_entry_count))))

    def get_last_semantic_compact_entry_count(self) -> int:
        raw = self.get_setting("last_semantic_compact_entry_count", "0")
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    # --- Email security scans (Model Armor cache & audit log) ---

    def get_email_security_scan(self, external_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM email_security_scans WHERE external_id = ?", (external_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["matched_filters"] = json.loads(d.pop("matched_filters_json") or "[]")
            return d

    def record_email_security_scan(
        self,
        *,
        external_id: str,
        thread_id: str,
        sender: str,
        subject: str,
        verdict: str,
        matched_filters: list[str],
        detail: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO email_security_scans (
                    external_id, thread_id, sender, subject, verdict,
                    matched_filters_json, detail, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    external_id,
                    thread_id,
                    sender,
                    subject,
                    verdict,
                    json.dumps(matched_filters),
                    detail,
                    utc_now(),
                ),
            )

    def summary_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            return {
                "listings": conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0],
                "awaiting_review_items": conn.execute(
                    "SELECT COUNT(*) FROM review_items WHERE status = 'awaiting_review'"
                ).fetchone()[0],
                "reviewed_items": conn.execute(
                    "SELECT COUNT(*) FROM review_items WHERE status = 'reviewed'"
                ).fetchone()[0],
                "clarifications_sent": conn.execute(
                    "SELECT COUNT(*) FROM outbound_emails WHERE kind = 'clarification'"
                ).fetchone()[0],
                "bookings_sent": conn.execute(
                    "SELECT COUNT(*) FROM outbound_emails WHERE kind = 'booking_confirmation'"
                ).fetchone()[0],
                "emails_blocked_model_armor": conn.execute(
                    "SELECT COUNT(*) FROM email_security_scans WHERE verdict = 'blocked'"
                ).fetchone()[0],
                "viewings": conn.execute(
                    "SELECT COUNT(*) FROM viewings WHERE status = 'scheduled'"
                ).fetchone()[0],
                "runs": conn.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0],
            }
