"""Ask-for-a-name flow + title word filtering (Multi_Agent)."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.agents import clean_title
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


class TestCleanTitle:
    def test_politeness_stripped(self):
        assert clean_title("please buy milk thanks") == "buy milk"

    def test_noise_nouns_dropped(self):
        assert clean_title("dentist reminder") == "dentist"
        assert clean_title("buy milk task") == "buy milk"

    def test_articles_and_fillers_stripped(self):
        assert clean_title("um, the dentist") == "dentist"

    def test_answer_style_stripped(self):
        assert clean_title("it is about calling mom") == "calling mom"

    def test_real_titles_kept(self):
        assert clean_title("call mom") == "call mom"
        assert clean_title("pay the electricity bill") == "pay the electricity bill"

    def test_meaningless_gives_empty(self):
        for raw in ["", "it", "that", "please", "reminder", "the task", "um"]:
            assert clean_title(raw) == "", raw


class TestAskForName:
    def test_bare_remind_me_asks(self):
        handler, _, path = _handler_with_temp_db()
        try:
            response = handler.handle_command("remind me")
            assert "?" in response
            assert handler.has_pending_title()
            assert handler.db.count_pending() == 0  # nothing stored yet
        finally:
            os.unlink(path)

    def test_time_but_no_name_asks_with_time(self):
        handler, _, path = _handler_with_temp_db()
        try:
            response = handler.handle_command("remind me at 3 pm")
            assert "?" in response
            pending = handler._pending_title
            assert pending is not None
            assert pending["due_at"] is not None
            from datetime import datetime
            assert datetime.fromisoformat(pending["due_at"]).hour == 15
        finally:
            os.unlink(path)

    def test_answer_with_name_creates(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.handle_command("add a task")
            assert handler.has_pending_title()
            response = handler.provide_title("buy oat milk")
            assert "oat milk" in response.lower()
            assert not handler.has_pending_title()
            pending = handler.db.list_pending()
            assert len(pending) == 1 and pending[0].title == "buy oat milk"
        finally:
            os.unlink(path)

    def test_answer_keeps_time(self):
        handler, _, path = _handler_with_temp_db()
        try:
            ask = handler.handle_command("remind me at 3 pm")
            assert "3" in ask  # the ask mentions the time
            response = handler.provide_title("yeah, call mom please")
            assert "call mom" in response.lower()
            item = handler.db.list_pending()[0]
            assert item.title == "call mom"
            from datetime import datetime
            assert datetime.fromisoformat(item.due_at).hour == 15
        finally:
            os.unlink(path)

    def test_junk_answer_asks_again(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.handle_command("remind me")
            response = handler.provide_title("please")
            assert "call it" in response.lower()
            assert handler.has_pending_title()  # still waiting
            assert handler.db.count_pending() == 0
        finally:
            os.unlink(path)

    def test_cancel(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.handle_command("remind me")
            assert handler.is_title_cancel("never mind")
            response = handler.cancel_pending_title()
            assert "forget" in response.lower() or "dropped" in response.lower()
            assert not handler.has_pending_title()
        finally:
            os.unlink(path)

    def test_filtered_titles_in_flow(self):
        handler, _, path = _handler_with_temp_db()
        try:
            ask = handler.handle_command("remind me to buy milk please")
            assert "buy milk" in ask.lower()
            response = handler.provide_title("buy milk please")
            assert "buy milk" in response.lower()
            ask = handler.handle_command("remind me about the dentist reminder")
            assert "dentist" in ask.lower()
            response = handler.provide_title("the dentist reminder")
            assert "dentist" in response.lower()
            titles = [r.title for r in handler.db.list_pending()]
            assert "buy milk" in titles and "dentist" in titles
        finally:
            os.unlink(path)
