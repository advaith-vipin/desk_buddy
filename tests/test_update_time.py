"""Agent 2 identifies reminders by date/time + updates land (Multi_Agent)."""
import os
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.agents import _fallback_due, parse_time_reference, resolve_by_time
from desk_buddy.db.handler import ReminderHandler
from desk_buddy.db.reminders import RemindersDB


def _today_at(hour, minute=0):
    return datetime.now().replace(hour=hour, minute=minute, second=0, microsecond=0).isoformat()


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


class TestTimeReferences:
    def test_parse_clock_time(self):
        ref = parse_time_reference("my 3pm reminder")
        assert ref["hour"] == 15 and ref["minute"] == 0

    def test_parse_clock_time_minutes(self):
        ref = parse_time_reference("move it to 3:30 pm")
        assert (ref["hour"], ref["minute"]) == (15, 30)

    def test_parse_24h_time(self):
        ref = parse_time_reference("the 15:00 meeting")
        assert (ref["hour"], ref["minute"]) == (15, 0)

    def test_parse_tomorrow(self):
        ref = parse_time_reference("my reminder for tomorrow")
        assert ref["date"] == "tomorrow"

    def test_parse_weekday(self):
        ref = parse_time_reference("friday")
        assert ref["weekday"] == 4

    def test_parse_combined(self):
        ref = parse_time_reference("tomorrow at 3pm")
        assert ref["date"] == "tomorrow" and ref["hour"] == 15

    def test_no_reference(self):
        assert parse_time_reference("call mom") is None
        assert parse_time_reference("buy milk") is None


class TestIdentifyByTime:
    def test_update_by_time_no_llm_match_needed(self):
        """Agent 2 resolves '3pm' straight from the DB: 1 LLM call total."""
        handler, llm, path = _handler_with_temp_db()
        try:
            item = handler.db.create("reminder", "dentist", _today_at(15))
            llm.generate_json.side_effect = [
                {"action": "update", "target": "3pm",
                 "changes": {"due_at": _today_at(16)}},
            ]
            response = handler.handle_command("move my 3pm reminder to 4 pm")
            assert "updated" in response.lower() or "moved" in response.lower()
            assert llm.generate_json.call_count == 1
            assert handler.db.get(item.id).due_at == _today_at(16)
        finally:
            os.unlink(path)

    def test_delete_by_date(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            tomorrow = (datetime.now() + timedelta(days=1)).replace(
                hour=9, minute=0, second=0, microsecond=0).isoformat()
            item = handler.db.create("reminder", "pay bill", tomorrow)
            llm.generate_json.side_effect = [
                {"action": "delete", "target": "tomorrow", "changes": {}},
            ]
            response = handler.handle_command("delete my reminder for tomorrow")
            assert "deleted" in response.lower()
            assert handler.db.get(item.id) is None
        finally:
            os.unlink(path)

    def test_ambiguous_time_asks_which(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "dentist", _today_at(15))
            handler.db.create("reminder", "call mom", _today_at(15))
            llm.generate_json.side_effect = [
                {"action": "delete", "target": "3pm", "changes": {}},
            ]
            response = handler.handle_command("delete my 3pm reminder")
            assert "mean" in response.lower()
        finally:
            os.unlink(path)

    def test_time_miss_falls_through_to_matcher(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            item = handler.db.create("reminder", "dentist", _today_at(15))
            llm.generate_json.side_effect = [
                {"action": "delete", "target": "9pm", "changes": {}},
                {"match_id": item.id, "confidence": "high"},
            ]
            response = handler.handle_command("delete my 9pm reminder")
            assert "deleted" in response.lower()
            assert llm.generate_json.call_count == 2
        finally:
            os.unlink(path)


class TestUpdateWithoutLLM:
    """Updates still land when the extractor LLM is down."""

    def test_fallback_move_to_time(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.is_available.return_value = False
            item = handler.db.create("reminder", "dentist", _today_at(14))
            response = handler.handle_command("move my dentist reminder to 4 pm")
            assert "updated" in response.lower() or "moved" in response.lower()
            updated = handler.db.get(item.id)
            due = datetime.fromisoformat(updated.due_at)
            assert (due.hour, due.minute) == (16, 0)
        finally:
            os.unlink(path)

    def test_fallback_rename(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.is_available.return_value = False
            item = handler.db.create("task", "buy milk")
            response = handler.handle_command("rename buy milk to buy oat milk")
            assert "oat milk" in response.lower()
            assert handler.db.get(item.id).title == "buy oat milk"
        finally:
            os.unlink(path)


class TestListByTime:
    def test_whats_due_tomorrow(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "today thing", _today_at(15))
            tomorrow = (datetime.now() + timedelta(days=1)).replace(
                hour=9, minute=0, second=0, microsecond=0).isoformat()
            handler.db.create("reminder", "tomorrow thing", tomorrow)
            response = handler.handle_command("what's due tomorrow?")
            assert "tomorrow thing" in response.lower()
            assert "today thing" not in response.lower()
        finally:
            os.unlink(path)

    def test_nothing_due(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "today thing", _today_at(15))
            response = handler.handle_command("what's due tomorrow?")
            assert "nothing due" in response.lower()
        finally:
            os.unlink(path)

    def test_when_is_my_time_reference(self):
        handler, _, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "dentist", _today_at(15))
            response = handler.handle_command("when is my 3pm reminder")
            assert "dentist" in response.lower()
            assert "coming up" in response.lower()
        finally:
            os.unlink(path)


class TestPastDatesRollForward:
    """'Yesterday'-or-earlier dates roll to the upcoming matching date."""

    _WEEKDAY_NAMES = ['monday', 'tuesday', 'wednesday', 'thursday',
                      'friday', 'saturday', 'sunday']

    def test_yesterday_rolls_to_same_weekday_next_week(self):
        handler, _, path = _handler_with_temp_db()
        try:
            title, due, _ = handler._parse_create_command("call mom yesterday", "reminder")
            assert title == "call mom"
            got = datetime.fromisoformat(due)
            assert got.date() == date.today() + timedelta(days=6)
            assert (got.hour, got.minute) == (9, 0)
            assert got > datetime.now()
        finally:
            os.unlink(path)

    def test_yesterday_at_time_keeps_time(self):
        handler, _, path = _handler_with_temp_db()
        try:
            title, due, _ = handler._parse_create_command("call mom yesterday at 5pm", "reminder")
            assert title == "call mom"
            got = datetime.fromisoformat(due)
            assert got.date() == date.today() + timedelta(days=6)
            assert (got.hour, got.minute) == (17, 0)
        finally:
            os.unlink(path)

    def test_last_weekday_rolls_forward(self):
        handler, _, path = _handler_with_temp_db()
        try:
            title, due, _ = handler._parse_create_command("pay rent last friday", "reminder")
            assert title == "pay rent"
            got = datetime.fromisoformat(due)
            assert got.weekday() == 4  # Friday
            assert (got.hour, got.minute) == (9, 0)
            assert got > datetime.now()
        finally:
            os.unlink(path)

    def test_passed_weekday_rolls_to_next_week(self):
        handler, _, path = _handler_with_temp_db()
        try:
            idx = (date.today().weekday() - 1) % 7  # already passed this week
            title, due, _ = handler._parse_create_command(
                f"dentist {self._WEEKDAY_NAMES[idx]}", "reminder")
            assert title == "dentist"
            got = datetime.fromisoformat(due)
            assert got.weekday() == idx
            assert got > datetime.now()
        finally:
            os.unlink(path)

    def test_recent_past_month_day_rolls_plus_7(self):
        handler, _, path = _handler_with_temp_db()
        try:
            day = date.today() - timedelta(days=3)
            expr = f"{day.strftime('%B')} {day.day}"
            title, due, _ = handler._parse_create_command(f"pay bill {expr}", "reminder")
            assert title == "pay bill"
            got = datetime.fromisoformat(due)
            assert got.date() == day + timedelta(days=7)
            assert got > datetime.now()
        finally:
            os.unlink(path)

    def test_old_past_month_day_rolls_next_year(self):
        handler, _, path = _handler_with_temp_db()
        try:
            day = date.today() - timedelta(days=40)
            expr = f"{day.strftime('%B')} {day.day}"
            _, due, _ = handler._parse_create_command(f"pay bill {expr}", "reminder")
            got = datetime.fromisoformat(due)
            assert (got.year, got.month, got.day) == (day.year + 1, day.month, day.day)
            assert got > datetime.now()
        finally:
            os.unlink(path)

    def test_update_to_yesterday_lands_future(self):
        handler, llm, path = _handler_with_temp_db()
        try:
            llm.is_available.return_value = False
            item = handler.db.create("reminder", "dentist", _today_at(15))
            response = handler.handle_command("move dentist to yesterday")
            assert "moved to" in response.lower()
            got = datetime.fromisoformat(handler.db.get(item.id).due_at)
            assert got > datetime.now()
            assert got.weekday() == (date.today().weekday() - 1) % 7
        finally:
            os.unlink(path)

    def test_fallback_due_never_returns_past(self):
        now = datetime.now()
        for expr in ("yesterday", "yesterday at 5pm", "last friday",
                     "friday at 4pm", "october 5", "september 1"):
            got = datetime.fromisoformat(_fallback_due(expr))
            assert got > now, expr

    def test_parse_yesterday_reference(self):
        ref = parse_time_reference("yesterday at 5pm")
        assert ref["date"] == "yesterday" and ref["hour"] == 17

    def test_move_to_topic_stays_chat(self):
        from desk_buddy.db.agents import NOT_A_COMMAND
        handler, _, path = _handler_with_temp_db()
        try:
            handler.db.create("reminder", "dentist", _today_at(15))
            assert handler.handle_command("move on to the next topic") == NOT_A_COMMAND
            assert handler.db.count_pending() == 1
        finally:
            os.unlink(path)
