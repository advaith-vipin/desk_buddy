"""Tests for the multi-agent reminder/task system (Multi_Agent branch)."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.agents import (
    Intent,
    IntentAgent,
    MatchAgent,
    ReminderOrchestrator,
    NOT_A_COMMAND,
)
from desk_buddy.db.handler import ReminderHandler
from desk_buddy.db.reminders import RemindersDB


def _handler_with_temp_db():
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    path = f.name
    f.close()
    db = RemindersDB(path)
    handler = ReminderHandler()
    handler.db = db
    mock_llm = Mock()
    mock_llm.is_available.return_value = True
    mock_llm.generate_json = Mock()
    handler.llm = mock_llm
    return handler, mock_llm, path


class TestIntentAgent:
    """Agent 1 finds the intent: create it, remove/delete it, update it."""

    def test_create_intent(self):
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("remind me to call mom at 3 pm")
            assert intent.action == "create"
            assert intent.kind == "reminder"
            assert "call mom" in (intent.title or "")
            assert intent.due_at is not None
        finally:
            os.unlink(path)

    def test_create_task_intent(self):
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("add a task to buy milk")
            assert intent.action == "create"
            assert intent.kind == "task"
            assert intent.title == "buy milk"
        finally:
            os.unlink(path)

    def test_delete_intent(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.generate_json.return_value = {
                "action": "delete", "target": "call mom", "changes": {},
            }
            intent = IntentAgent(handler).extract("delete the reminder about mom")
            assert intent.action == "modify"
            assert intent.mod_action == "delete"
            assert intent.target == "call mom"
        finally:
            os.unlink(path)

    def test_update_intent(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.generate_json.return_value = {
                "action": "update", "target": "dentist",
                "changes": {"due_at": "2024-01-15T16:00:00"},
            }
            intent = IntentAgent(handler).extract("move my dentist reminder to 4 pm")
            assert intent.action == "modify"
            assert intent.mod_action == "update"
            assert intent.changes["due_at"] == "2024-01-15T16:00:00"
        finally:
            os.unlink(path)

    def test_list_intent(self):
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("what are my reminders?")
            assert intent.action == "list"
        finally:
            os.unlink(path)

    def test_non_command_is_unknown(self):
        """Agent 1 must not claim chit-chat — agents only run for reminder/task."""
        handler, _, path = _handler_with_temp_db()
        try:
            assert IntentAgent(handler).extract("tell me a joke").action == "unknown"
        finally:
            os.unlink(path)

    def test_extractor_llm_down_gives_unresolved_modify(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.is_available.return_value = False
            intent = IntentAgent(handler).extract("delete the reminder about mom")
            assert intent.action == "modify"
            assert intent.mod_action is None  # Agent 2 keyword-matches instead
        finally:
            os.unlink(path)


class TestOrchestrator:
    """Agent 1 + Agent 2 end to end through ReminderHandler.handle_command."""

    def test_unknown_returns_chat_sentinel(self):
        """Exact string main.py uses to reroute non-commands to chat."""
        handler, _, path = _handler_with_temp_db()
        try:
            assert handler.handle_command("tell me a joke") == NOT_A_COMMAND
            assert NOT_A_COMMAND == "I'm not sure what you want me to do with that reminder."
        finally:
            os.unlink(path)

    def test_no_match_acts_accordingly(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "existing reminder")
            llm.generate_json.side_effect = [
                {"action": "delete", "target": "nonexistent", "changes": {}},
                {"match_id": None, "confidence": "high"},
            ]
            response = handler.handle_command("delete the nonexistent reminder")
            assert "couldn't find" in response.lower()
            assert "list" in response.lower()
        finally:
            os.unlink(path)

    def test_empty_db_acts_accordingly(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.generate_json.return_value = {
                "action": "delete", "target": "mom", "changes": {},
            }
            response = handler.handle_command("delete the reminder about mom")
            assert "don't have any pending" in response.lower()
        finally:
            os.unlink(path)

    def test_full_modify_flow_uses_both_agents(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            reminder = handler.db.create("task", "buy milk")
            llm.generate_json.side_effect = [
                {"action": "complete", "target": "buy milk", "changes": {}},
                {"match_id": reminder.id, "confidence": "high"},
            ]
            response = handler.handle_command("mark buy milk as done")
            assert "done" in response.lower() or "complete" in response.lower()
            # Agent 1 extracts; Agent 2 skips its LLM match on an exact
            # single-item match (fast path), so 1-2 calls depending on path.
            assert llm.generate_json.call_count in (1, 2)
            assert handler.db.get(reminder.id).status == 'done'
        finally:
            os.unlink(path)

    def test_orchestrator_classes_wired(self):
        handler, _, path = _handler_with_temp_db()
        try:
            assert isinstance(handler._agents, ReminderOrchestrator)
            assert isinstance(handler._agents.intent_agent, IntentAgent)
            assert isinstance(handler._agents.match_agent, MatchAgent)
        finally:
            os.unlink(path)
