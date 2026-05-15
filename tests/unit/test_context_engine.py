"""
tests/unit/test_context_engine.py

Unit tests for core/intelligence/context_engine.py.

All tests use a real temporary SQLite file (via pytest tmp_path) so that
init_db() and get_db_connection() share the same database state.

Covers:
- Session creation and UUID generation.
- Step updates (with and without total_steps).
- Error logging and retrieval.
- Full context retrieval with error history.
- Session reset (cascading delete).
- Heuristic task-type detection.
"""

import pytest
import pytest_asyncio

from core.database import init_db
from core.intelligence.context_engine import ContextEngine
from core.models import ErrorRecord


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def engine(tmp_path):
    """Create a ContextEngine backed by a temporary SQLite database."""
    db_file = str(tmp_path / "test_context.db")
    await init_db(db_path=db_file)
    return ContextEngine(db_path=db_file)


# ---------------------------------------------------------------------------
# create_session
# ---------------------------------------------------------------------------

class TestCreateSession:
    @pytest.mark.asyncio
    async def test_returns_session_context(self, engine):
        ctx = await engine.create_session(domain="digital")
        assert ctx.session_id is not None
        assert ctx.domain == "digital"

    @pytest.mark.asyncio
    async def test_default_values(self, engine):
        ctx = await engine.create_session()
        assert ctx.current_step == 0
        assert ctx.total_steps == 1
        assert ctx.task_type == "unknown"
        assert ctx.error_history == []

    @pytest.mark.asyncio
    async def test_unique_session_ids(self, engine):
        ctx1 = await engine.create_session()
        ctx2 = await engine.create_session()
        assert ctx1.session_id != ctx2.session_id

    @pytest.mark.asyncio
    async def test_custom_task_type(self, engine):
        ctx = await engine.create_session(task_type="cooking", domain="physical")
        assert ctx.task_type == "cooking"
        assert ctx.domain == "physical"

    @pytest.mark.asyncio
    async def test_persists_to_database(self, engine):
        ctx = await engine.create_session(domain="digital")
        retrieved = await engine.get_context(ctx.session_id)
        assert retrieved is not None
        assert retrieved.session_id == ctx.session_id


# ---------------------------------------------------------------------------
# update_step
# ---------------------------------------------------------------------------

class TestUpdateStep:
    @pytest.mark.asyncio
    async def test_updates_step_and_description(self, engine):
        ctx = await engine.create_session()
        await engine.update_step(ctx.session_id, step=3, description="Fix the bug")
        updated = await engine.get_context(ctx.session_id)
        assert updated.current_step == 3
        assert updated.step_description == "Fix the bug"

    @pytest.mark.asyncio
    async def test_updates_total_steps(self, engine):
        ctx = await engine.create_session()
        await engine.update_step(
            ctx.session_id, step=1, description="Step 1", total_steps=10
        )
        updated = await engine.get_context(ctx.session_id)
        assert updated.total_steps == 10

    @pytest.mark.asyncio
    async def test_preserves_total_steps_when_not_passed(self, engine):
        ctx = await engine.create_session()
        original_total = ctx.total_steps
        await engine.update_step(ctx.session_id, step=1, description="Step 1")
        updated = await engine.get_context(ctx.session_id)
        assert updated.total_steps == original_total


# ---------------------------------------------------------------------------
# log_error
# ---------------------------------------------------------------------------

class TestLogError:
    @pytest.mark.asyncio
    async def test_logs_error_to_session(self, engine):
        ctx = await engine.create_session()
        err = ErrorRecord(step=2, error="NullPointerException", resolved=False)
        await engine.log_error(ctx.session_id, err)
        updated = await engine.get_context(ctx.session_id)
        assert len(updated.error_history) == 1
        assert updated.error_history[0].error == "NullPointerException"

    @pytest.mark.asyncio
    async def test_multiple_errors(self, engine):
        ctx = await engine.create_session()
        await engine.log_error(
            ctx.session_id, ErrorRecord(step=1, error="Error A")
        )
        await engine.log_error(
            ctx.session_id, ErrorRecord(step=2, error="Error B")
        )
        updated = await engine.get_context(ctx.session_id)
        assert len(updated.error_history) == 2

    @pytest.mark.asyncio
    async def test_error_resolved_flag(self, engine):
        ctx = await engine.create_session()
        err = ErrorRecord(step=1, error="Fixed bug", resolved=True)
        await engine.log_error(ctx.session_id, err)
        updated = await engine.get_context(ctx.session_id)
        assert updated.error_history[0].resolved is True


# ---------------------------------------------------------------------------
# get_context
# ---------------------------------------------------------------------------

class TestGetContext:
    @pytest.mark.asyncio
    async def test_returns_none_for_missing_session(self, engine):
        result = await engine.get_context("nonexistent-uuid")
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_full_context_with_errors(self, engine):
        ctx = await engine.create_session(domain="physical", task_type="cooking")
        await engine.update_step(ctx.session_id, step=2, description="Chop onions")
        await engine.log_error(
            ctx.session_id, ErrorRecord(step=1, error="Knife too dull")
        )
        result = await engine.get_context(ctx.session_id)
        assert result.domain == "physical"
        assert result.task_type == "cooking"
        assert result.current_step == 2
        assert result.step_description == "Chop onions"
        assert len(result.error_history) == 1


# ---------------------------------------------------------------------------
# reset_session
# ---------------------------------------------------------------------------

class TestResetSession:
    @pytest.mark.asyncio
    async def test_deletes_session(self, engine):
        ctx = await engine.create_session()
        await engine.reset_session(ctx.session_id)
        result = await engine.get_context(ctx.session_id)
        assert result is None

    @pytest.mark.asyncio
    async def test_deletes_associated_errors(self, engine):
        ctx = await engine.create_session()
        await engine.log_error(
            ctx.session_id, ErrorRecord(step=1, error="bug")
        )
        await engine.reset_session(ctx.session_id)
        result = await engine.get_context(ctx.session_id)
        assert result is None

    @pytest.mark.asyncio
    async def test_does_not_affect_other_sessions(self, engine):
        ctx1 = await engine.create_session()
        ctx2 = await engine.create_session()
        await engine.reset_session(ctx1.session_id)
        result = await engine.get_context(ctx2.session_id)
        assert result is not None


# ---------------------------------------------------------------------------
# detect_task_type (static, no DB needed)
# ---------------------------------------------------------------------------

class TestDetectTaskType:
    def test_code_debugging(self):
        text = "def main():\n    import os\n    print(x)"
        result = ContextEngine.detect_task_type(text)
        assert result == "code_debugging"

    def test_cooking(self):
        text = "Preheat the oven to 350. Chop the onion and stir the sauce."
        result = ContextEngine.detect_task_type(text)
        assert result == "cooking"

    def test_assembly(self):
        text = "Use the wrench to tighten the bolt. Attach the bracket."
        result = ContextEngine.detect_task_type(text)
        assert result == "assembly"

    def test_web_browsing(self):
        text = "https://www.google.com search results"
        result = ContextEngine.detect_task_type(text)
        assert result == "web_browsing"

    def test_writing(self):
        text = "Edit the paragraph for grammar and spelling errors in the document."
        result = ContextEngine.detect_task_type(text)
        assert result == "writing"

    def test_general_fallback(self):
        text = "Just some random unrelated content here."
        result = ContextEngine.detect_task_type(text)
        assert result == "general"

    def test_with_detected_objects(self):
        text = ""
        objects = ["screwdriver", "bolt", "wrench"]
        result = ContextEngine.detect_task_type(text, detected_objects=objects)
        assert result == "assembly"

    def test_combined_text_and_objects(self):
        text = "def foo(): pass"
        objects = ["keyboard", "monitor"]
        result = ContextEngine.detect_task_type(text, detected_objects=objects)
        assert result == "code_debugging"

    def test_empty_input_returns_general(self):
        result = ContextEngine.detect_task_type("", detected_objects=[])
        assert result == "general"

    def test_code_review(self):
        text = "pull request changes requested, please review the diff and approve"
        result = ContextEngine.detect_task_type(text)
        assert result == "code_review"
