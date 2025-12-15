import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FREE_ANALYSES_PER_MONTH = 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _month_window_utc(now: datetime | None = None) -> tuple[datetime, datetime]:
    now = now or _utc_now()
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return start, end


def _to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat()


def _db_path() -> Path:
    env = os.getenv("BILLING_DB_PATH")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "billing.db"


def _connect() -> sqlite3.Connection:
    db_path = _db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                session_id TEXT PRIMARY KEY,
                plan TEXT NOT NULL DEFAULT 'free',
                stripe_customer_id TEXT,
                plan_renewal_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_session_created ON analyses(session_id, created_at)")


def ensure_profile(session_id: str) -> dict[str, Any]:
    now = _to_iso(_utc_now())
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO profiles(session_id, plan, created_at, updated_at)
            VALUES (?, 'free', ?, ?)
            """,
            (session_id, now, now),
        )
        row = conn.execute("SELECT * FROM profiles WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else {"session_id": session_id, "plan": "free"}


def get_profile(session_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else None


def get_profile_by_customer_id(customer_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM profiles WHERE stripe_customer_id = ?", (customer_id,)
        ).fetchone()
        return dict(row) if row else None


def update_profile(
    session_id: str,
    *,
    plan: str | None = None,
    stripe_customer_id: str | None = None,
    plan_renewal_at: datetime | None = None,
    clear_plan_renewal_at: bool = False,
) -> dict[str, Any]:
    ensure_profile(session_id)
    now = _to_iso(_utc_now())
    with _connect() as conn:
        existing = conn.execute("SELECT * FROM profiles WHERE session_id = ?", (session_id,)).fetchone()
        if not existing:
            raise RuntimeError("Profile not found after ensure")

        new_plan = plan or existing["plan"]
        new_customer = stripe_customer_id if stripe_customer_id is not None else existing["stripe_customer_id"]

        if clear_plan_renewal_at:
            new_renewal = None
        elif plan_renewal_at is not None:
            new_renewal = _to_iso(plan_renewal_at)
        else:
            new_renewal = existing["plan_renewal_at"]

        conn.execute(
            """
            UPDATE profiles
            SET plan = ?, stripe_customer_id = ?, plan_renewal_at = ?, updated_at = ?
            WHERE session_id = ?
            """,
            (new_plan, new_customer, new_renewal, now, session_id),
        )
        row = conn.execute("SELECT * FROM profiles WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else {"session_id": session_id, "plan": new_plan}


def record_analysis(session_id: str, at: datetime | None = None) -> None:
    at = at or _utc_now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO analyses(session_id, created_at) VALUES (?, ?)",
            (session_id, _to_iso(at)),
        )


def count_analyses_this_month(session_id: str, now: datetime | None = None) -> int:
    start, end = _month_window_utc(now)
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM analyses
            WHERE session_id = ?
              AND created_at >= ?
              AND created_at < ?
            """,
            (session_id, _to_iso(start), _to_iso(end)),
        ).fetchone()
        return int(row["n"]) if row else 0


@dataclass(frozen=True)
class QuotaStatus:
    session_id: str
    plan: str
    used_this_month: int
    free_limit: int

    @property
    def remaining_free(self) -> int:
        if self.plan != "free":
            return 0
        return max(0, self.free_limit - self.used_this_month)

    @property
    def can_analyze(self) -> bool:
        if self.plan != "free":
            return True
        return self.used_this_month < self.free_limit


def get_quota_status(session_id: str, now: datetime | None = None) -> QuotaStatus:
    profile = ensure_profile(session_id)
    used = count_analyses_this_month(session_id, now=now)
    return QuotaStatus(
        session_id=session_id,
        plan=(profile.get("plan") or "free"),
        used_this_month=used,
        free_limit=FREE_ANALYSES_PER_MONTH,
    )
