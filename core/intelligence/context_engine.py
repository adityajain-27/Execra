"""
core/intelligence/context_engine.py

The Session Context Engine — Execra's working memory.

Tracks the current task, step progress, and error history for each
active session. All state is persisted to SQLite so sessions survive
server restarts.

This module depends on:
    - core/models.py (SessionContext, ErrorRecord)
    - core/database.py (get_db_connection, init_db)

Usage::

    engine = ContextEngine()

    # Start a new session
    ctx = await engine.create_session(domain="digital")

    # Update progress
    await engine.update_step(ctx.session_id, step=2, description="Fix null check")

    # Log an error
    await engine.log_error(ctx.session_id, ErrorRecord(step=2, error="TypeError"))

    # Read full context
    ctx = await engine.get_context(ctx.session_id)

    # Reset when done
    await engine.reset_session(ctx.session_id)
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

import aiosqlite

from core.database import get_db_connection
from core.models import ErrorRecord, SessionContext

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword sets for heuristic task-type detection
# ---------------------------------------------------------------------------

_TASK_KEYWORDS: dict[str, list[str]] = {
    "code_debugging": [
        "def ", "import ", "class ", "return ", "print(", "error",
        "exception", "traceback", "syntax", "indent", "variable",
        "function", "module", "package", "debug", "breakpoint",
    ],
    "code_review": [
        "pull request", "diff", "merge", "commit", "review",
        "approve", "changes requested", "lgtm",
    ],
    "web_browsing": [
        "http", "https", "www.", ".com", ".org", "browser",
        "search", "google", "url", "link", "bookmark",
    ],
    "writing": [
        "document", "paragraph", "essay", "report", "draft",
        "edit", "proofread", "spell", "grammar", "word",
    ],
    "cooking": [
        "recipe", "ingredient", "stir", "bake", "cook", "oven",
        "chop", "slice", "boil", "simmer", "preheat", "tablespoon",
    ],
    "assembly": [
        "screw", "bolt", "nut", "washer", "drill", "hammer",
        "wrench", "assemble", "attach", "tighten", "fasten",
    ],
}


class ContextEngine:
    """
    Manages session lifecycle and state persistence for Execra.

    Each session tracks a task, step progress, error history, and
    the execution domain. All data is persisted to SQLite via
    ``core.database``.

    Args:
        db_path: SQLite database file path. Defaults to the path
                 configured in ``core.database.DEFAULT_DB_PATH``.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path = db_path

    def _conn_kwargs(self) -> dict:
        """Build keyword arguments for get_db_connection()."""
        if self._db_path is not None:
            return {"db_path": self._db_path}
        return {}

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def create_session(
        self,
        domain: str = "digital",
        task_type: str = "unknown",
    ) -> SessionContext:
        """
        Create a new session and persist it to the database.

        Args:
            domain: Execution domain — ``"digital"``, ``"physical"``,
                    or ``"hybrid"``.
            task_type: Initial task classification. Can be refined later
                       by ``detect_task_type()``.

        Returns:
            A fully populated ``SessionContext`` for the new session.
        """
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        ctx = SessionContext(
            session_id=session_id,
            task_type=task_type,
            current_step=0,
            total_steps=1,
            step_description="Session started — awaiting first perception frame.",
            error_history=[],
            domain=domain,
            started_at=now,
        )

        async with get_db_connection(**self._conn_kwargs()) as db:
            await db.execute(
                """
                INSERT INTO session_context
                    (session_id, task_type, current_step, total_steps,
                     step_description, domain, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ctx.session_id,
                    ctx.task_type,
                    ctx.current_step,
                    ctx.total_steps,
                    ctx.step_description,
                    ctx.domain,
                    ctx.started_at.isoformat(),
                ),
            )
            await db.commit()

        logger.info("Session created: %s (domain=%s)", session_id, domain)
        return ctx

    async def update_step(
        self,
        session_id: str,
        step: int,
        description: str,
        total_steps: Optional[int] = None,
    ) -> None:
        """
        Update the current step for a session.

        Args:
            session_id: UUID of the session to update.
            step: New current step index.
            description: Human-readable description of the new step.
            total_steps: Optionally update the total step count.
        """
        async with get_db_connection(**self._conn_kwargs()) as db:
            if total_steps is not None:
                await db.execute(
                    """
                    UPDATE session_context
                    SET current_step = ?, step_description = ?, total_steps = ?
                    WHERE session_id = ?
                    """,
                    (step, description, total_steps, session_id),
                )
            else:
                await db.execute(
                    """
                    UPDATE session_context
                    SET current_step = ?, step_description = ?
                    WHERE session_id = ?
                    """,
                    (step, description, session_id),
                )
            await db.commit()

        logger.debug("Session %s → step %d: %s", session_id, step, description)

    async def log_error(
        self, session_id: str, error: ErrorRecord
    ) -> None:
        """
        Append an error record to the session's error history.

        Args:
            session_id: UUID of the session.
            error: An ``ErrorRecord`` instance to persist.
        """
        now = datetime.now(timezone.utc)

        async with get_db_connection(**self._conn_kwargs()) as db:
            await db.execute(
                """
                INSERT INTO error_history
                    (session_id, step, error, resolved, logged_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    error.step,
                    error.error,
                    int(error.resolved),
                    now.isoformat(),
                ),
            )
            await db.commit()

        logger.debug(
            "Error logged for session %s at step %d: %s",
            session_id, error.step, error.error,
        )

    async def get_context(
        self, session_id: str
    ) -> Optional[SessionContext]:
        """
        Read the full session context from the database.

        Args:
            session_id: UUID of the session to retrieve.

        Returns:
            A ``SessionContext`` populated from the database, including
            all error history records. Returns ``None`` if the session
            does not exist.
        """
        async with get_db_connection(**self._conn_kwargs()) as db:
            # Fetch main session row
            cursor = await db.execute(
                "SELECT * FROM session_context WHERE session_id = ?",
                (session_id,),
            )
            row = await cursor.fetchone()

            if row is None:
                return None

            # Fetch associated error history
            err_cursor = await db.execute(
                "SELECT step, error, resolved FROM error_history WHERE session_id = ? ORDER BY id",
                (session_id,),
            )
            err_rows = await err_cursor.fetchall()

        errors = [
            ErrorRecord(
                step=er["step"],
                error=er["error"],
                resolved=bool(er["resolved"]),
            )
            for er in err_rows
        ]

        return SessionContext(
            session_id=row["session_id"],
            task_type=row["task_type"],
            current_step=row["current_step"],
            total_steps=row["total_steps"],
            step_description=row["step_description"],
            error_history=errors,
            domain=row["domain"],
            started_at=datetime.fromisoformat(row["started_at"]),
        )

    async def reset_session(self, session_id: str) -> None:
        """
        Delete a session and all its associated data from the database.

        Removes the session row from ``session_context``, all related
        rows from ``error_history``, and all related rows from
        ``action_log``.

        Args:
            session_id: UUID of the session to delete.
        """
        async with get_db_connection(**self._conn_kwargs()) as db:
            await db.execute(
                "DELETE FROM error_history WHERE session_id = ?",
                (session_id,),
            )
            await db.execute(
                "DELETE FROM action_log WHERE session_id = ?",
                (session_id,),
            )
            await db.execute(
                "DELETE FROM session_context WHERE session_id = ?",
                (session_id,),
            )
            await db.commit()

        logger.info("Session reset: %s", session_id)

    # ------------------------------------------------------------------
    # Heuristic task-type detection
    # ------------------------------------------------------------------

    @staticmethod
    def detect_task_type(
        screen_text: str,
        detected_objects: Optional[list[str]] = None,
    ) -> str:
        """
        Guess the task type from OCR text and/or detected objects.

        Uses simple keyword matching against known task categories.
        Returns the category with the most keyword hits. Falls back
        to ``"general"`` when no keywords match.

        Args:
            screen_text: Raw text extracted via OCR from the current
                         screen or camera frame.
            detected_objects: Optional list of object labels from
                              YOLOv8 detection (e.g. ``["screwdriver"]``).

        Returns:
            A task-type string such as ``"code_debugging"``,
            ``"cooking"``, or ``"general"``.
        """
        text_lower = screen_text.lower()
        objects_lower = [o.lower() for o in (detected_objects or [])]
        combined = text_lower + " " + " ".join(objects_lower)

        scores: dict[str, int] = {}
        for task_type, keywords in _TASK_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in combined)
            if score > 0:
                scores[task_type] = score

        if not scores:
            return "general"

        return max(scores, key=scores.get)
