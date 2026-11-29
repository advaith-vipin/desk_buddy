"""Agent 2 identifies reminders by date/time + updates land (Multi_Agent)."""
import os
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.agents import _fallback_due, parse_time_reference, resolve_by_time
from desk_buddy.db.handler import ReminderHandler
from desk_buddy.db.reminders import RemindersDB


# Fixed test date to avoid flakiness
TEST_DATE = datetime(2026, 11, 26, 12, 0, 0)


def _today_at(hour, minute=0):
    return TEST_DATE.replace(hour=hour, minute=minute, second=0, microsecond=0).isoformat()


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
                {"match_id": item.id, "confidence": "high"},
            ]
            response = handler.handle_command("move my 3pm reminder to 4 pm")
            assert "updated" in response.lower() or "moved" in response.lower()
            assert llm.generate_json.call_count == 1
            # Check that the time is 16:00:00 (4pm) regardless of date
            due_at = handler.db.get(item.id).due_at
            assert due_at.endswith("T16:00:00"), f"Expected time 16:00:00, got {due_at}"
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


class TestUpdateNameTimeDate:
    """Name, time and date updates land — with or without 'to' (LLM down)."""

    def _fresh(self):
        f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        path = f.name
        f.close()
        db = RemindersDB(path)
        h = ReminderHandler()
        h.db = db
        mock_llm = Mock()
        mock_llm.is_available.return_value = False
        h.llm = mock_llm
        h.db.create('reminder', 'call mom', _today_at(15))
        h.db.create('reminder', 'dentist appointment', _today_at(14))
        h.db.create('task', 'buy milk')
        return h, path

    def _titles(self, h):
        return {r.title: r for r in h.db.list_pending()}

    def test_move_without_to_lands(self):
        h, p = self._fresh()
        try:
            assert "moved to" in h.handle_command("move dentist friday").lower()
            got = self._titles(h)["dentist appointment"]
            assert got.due_at is not None and datetime.fromisoformat(got.due_at).weekday() == 4
        finally:
            os.unlink(p)

    def test_rename_without_to_lands(self):
        h, p = self._fresh()
        try:
            assert "oat milk" in h.handle_command("rename buy milk buy oat milk").lower()
            assert "buy oat milk" in self._titles(h)
        finally:
            os.unlink(p)

    def test_named_item_asks_then_date_answer_lands(self):
        h, p = self._fresh()
        try:
            ask = h.handle_command("move dentist appointment")
            assert "when" in ask.lower() or "what" in ask.lower()
            assert h.has_pending_update_value()
            assert "moved to" in h.answer_update_value("friday").lower()
            assert not h.has_pending_update_value()
            got = self._titles(h)["dentist appointment"]
            assert datetime.fromisoformat(got.due_at).weekday() == 4
        finally:
            os.unlink(p)

    def test_snooze_named_item_then_duration_lands(self):
        h, p = self._fresh()
        try:
            h.handle_command("snooze buy milk")
            assert h.has_pending_update_value()
            before = datetime.now()
            assert "moved to" in h.answer_update_value("for 10 minutes").lower()
            got = self._titles(h)["buy milk"]
            delta = (datetime.fromisoformat(got.due_at) - before).total_seconds()
            assert 9 * 60 <= delta <= 11 * 60
        finally:
            os.unlink(p)

    def test_repeat_value_lands_without_rename(self):
        h, p = self._fresh()
        try:
            h.handle_command("move buy milk")
            assert "daily" in h.answer_update_value("make it daily").lower()
            got = self._titles(h)["buy milk"]
            assert got.repeat == "daily"
        finally:
            os.unlink(p)

    def test_value_cancel_keeps_item(self):
        h, p = self._fresh()
        try:
            h.handle_command("move dentist appointment")
            assert "forget" in h.answer_update_value("never mind").lower()
            assert h.db.count_pending() == 3
        finally:
            os.unlink(p)

    def test_clarify_pick_lands(self):
        h, p = self._fresh()
        try:
            h.db.create('reminder', 'call dad', _today_at(16))
            ask = h.handle_command("delete call")
            assert "mean" in ask.lower()
            assert h.has_pending_clarify()
            assert "delet" in h.answer_clarify("dad").lower()
            assert not h.has_pending_clarify()
            assert "call dad" not in self._titles(h)
            assert "call mom" in self._titles(h)
        finally:
            os.unlink(p)

    def test_clarify_ordinal_and_all(self):
        h, p = self._fresh()
        try:
            h.db.create('reminder', 'call dad', _today_at(16))
            h.handle_command("delete call")
            assert "delet" in h.answer_clarify("both").lower()
            assert "call mom" not in self._titles(h)
            assert "call dad" not in self._titles(h)
        finally:
            os.unlink(p)
        h, p = self._fresh()
        try:
            ask = h.handle_command("move it to friday")
            assert "mean" in ask.lower()
            assert "moved to" in h.answer_clarify("the first one").lower()
        finally:
            os.unlink(p)

    def test_clarify_then_value_chain(self):
        h, p = self._fresh()
        try:
            h.handle_command("snooze that")
            assert h.has_pending_clarify()
            mid = h.answer_clarify("buy milk")
            assert h.has_pending_update_value(), mid
            assert "moved to" in h.answer_update_value("for 10 minutes").lower()
            assert not h.has_pending_update_value()
        finally:
            os.unlink(p)

    def test_full_voice_turns_update_and_delete(self):
        from desk_buddy.main import DeskBuddy
        h, p = self._fresh()
        try:
            b = DeskBuddy.__new__(DeskBuddy)
            b.handler = h
            b.db = h.db
            b._history = []
            b._awaiting_clarification = False
            b._clarification_context = None
            b.llm = Mock()
            b.llm.is_available.return_value = False
            b.search = Mock()
            ask = b._process_text("move dentist appointment").lower()
            assert "when" in ask or "what" in ask or "time" in ask or "name" in ask
            assert "moved to" in b._process_text("friday").lower()
            assert "delet" in b._process_text("delete buy milk").lower()
            assert "buy milk" not in self._titles(h)
        finally:
            os.unlink(p)
