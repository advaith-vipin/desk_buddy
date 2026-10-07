"""Regression tests: DB persistence across launches + recognition of commands.

Covers the reported bugs:
1. Reminders must live in ONE database anchored at the project root, no
   matter which working directory the app is launched from.
2. Questions *about* reminders must not be executed as commands
   (e.g. "when you add a reminder for tomorrow" created a garbage row).
"""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.utils.config import Config, PROJECT_ROOT, resolve_path
from desk_buddy.db.agents import IntentAgent, NOT_A_COMMAND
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


class TestDatabasePersistence:
    """The same DB file must be used on every start, from any cwd."""

    def test_default_db_path_is_absolute_under_project_root(self):
        db = RemindersDB()
        assert os.path.isabs(db.db_path)
        assert db.db_path == str(PROJECT_ROOT / "data" / "deskbuddy.db")

    def test_db_path_survives_working_directory_change(self, monkeypatch):
        monkeypatch.chdir("/tmp")
        db = RemindersDB()
        assert db.db_path == str(PROJECT_ROOT / "data" / "deskbuddy.db")

    def test_resolve_path_anchors_relative(self):
        assert resolve_path("./data/deskbuddy.db") == str(PROJECT_ROOT / "data" / "deskbuddy.db")
        assert resolve_path("data/deskbuddy.db") == str(PROJECT_ROOT / "data" / "deskbuddy.db")

    def test_resolve_path_keeps_absolute(self):
        assert resolve_path("/tmp/custom.db") == "/tmp/custom.db"

    def test_config_loads_from_project_root_despite_cwd(self, monkeypatch):
        monkeypatch.chdir("/tmp")
        cfg = Config()
        cfg.load()  # no explicit path, as the app does at startup
        assert cfg.get("database", "path") == "./data/deskbuddy.db"

    def test_reminders_survive_reopen(self):
        f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        path = f.name
        f.close()
        try:
            db1 = RemindersDB(path)
            created = db1.create("reminder", "call mom", "2026-10-07T15:00:00")
            assert created is not None
            del db1  # simulate shutdown
            db2 = RemindersDB(path)  # simulate restart
            pending = db2.list_pending()
            assert len(pending) == 1
            assert pending[0].title == "call mom"
        finally:
            os.unlink(path)


class TestCommandRecognition:
    """Questions about reminders are answered, never executed as commands."""

    def test_question_about_adding_is_not_create(self):
        handler, _, path = _handler_with_temp_db()
        try:
            assert IntentAgent(handler).extract(
                "when you add a reminder for tomorrow?").action == "unknown"
            assert handler.handle_command(
                "when you add a reminder for tomorrow?") == NOT_A_COMMAND
        finally:
            os.unlink(path)

    def test_statement_about_adding_is_not_create(self):
        """Voice transcripts carry no '?', so the start-anchor must catch it."""
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("when you add a reminder for tomorrow")
            assert intent.action == "unknown"
            # And nothing was written to the database.
            assert handler.db.count_pending() == 0
        finally:
            os.unlink(path)

    def test_question_about_deleting_is_not_delete(self):
        handler, _, path = _handler_with_temp_db()
        try:
            assert handler.handle_command("did you delete my reminder?") == NOT_A_COMMAND
        finally:
            os.unlink(path)

    def test_polite_create_still_works(self):
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("can you remind me to call mom at 3 pm")
            assert intent.action == "create"
            assert intent.kind == "reminder"
        finally:
            os.unlink(path)

    def test_filler_lead_create_still_works(self):
        handler, _, path = _handler_with_temp_db()
        try:
            intent = IntentAgent(handler).extract("hey, add a task to buy milk")
            assert intent.action == "create"
            assert intent.title == "buy milk"
        finally:
            os.unlink(path)

    def test_bare_verb_question_still_counts(self):
        """'Snooze it?' starts with the verb, so it stays a command."""
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.generate_json.return_value = {
                "action": "update", "target": "it", "changes": {},
            }
            intent = IntentAgent(handler).extract("snooze it?")
            assert intent.action == "modify"
            assert intent.mod_action == "update"
        finally:
            os.unlink(path)

    def test_real_commands_unaffected(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.generate_json.return_value = {
                "action": "delete", "target": "mom", "changes": {},
            }
            assert IntentAgent(handler).extract("remind me to call mom").action == "create"
            assert IntentAgent(handler).extract("delete the reminder about mom").action == "modify"
            assert IntentAgent(handler).extract("what are my reminders?").action == "list"
        finally:
            os.unlink(path)
