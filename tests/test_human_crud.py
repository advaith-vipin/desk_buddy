"""Human CRUD battery: phrasings a real person would say (Multi_Agent).

Covers past failures found by human-style testing:
- polite '?' requests ("can you remind me to call mom?")
- noun-less updates ("move dentist to 4pm", "reschedule dentist to Friday")
- 'clear finished' + pronoun targets with the LLM down (fallback path)
- '?' punctuation breaking keyword overlap ("mom?" vs "mom")
- chat must NOT be hijacked ("move on", "did you delete my reminder?")
"""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.handler import ReminderHandler
from desk_buddy.db.reminders import RemindersDB


def _handler(llm_available=False, side_effect=None):
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    path = f.name
    f.close()
    db = RemindersDB(path)
    handler = ReminderHandler()
    handler.db = db
    mock_llm = Mock()
    mock_llm.is_available.return_value = llm_available
    mock_llm.generate_json = Mock(side_effect=side_effect)
    handler.llm = mock_llm
    return handler, path


def _seed(handler):
    handler.db.create('reminder', 'call mom')
    handler.db.create('reminder', 'dentist appointment')
    handler.db.create('task', 'buy milk')


class TestHumanClassification:
    def test_polite_create_question_form(self):
        h, p = _handler()
        try:
            assert h._is_create_command("can you remind me to call mom?")
        finally:
            os.unlink(p)

    def test_polite_delete_question_form(self):
        h, p = _handler()
        try:
            assert h._is_update_delete_command("can you delete my reminder about mom?")
        finally:
            os.unlink(p)

    def test_polite_move_question_form(self):
        h, p = _handler()
        try:
            assert h._is_update_delete_command(
                "could you move my dentist appointment to 4pm?")
        finally:
            os.unlink(p)

    def test_noun_less_move_to_time(self):
        h, p = _handler()
        try:
            assert h._is_update_delete_command("move dentist to 4pm")
            assert h._is_update_delete_command("change 3pm to 4pm")
        finally:
            os.unlink(p)

    def test_reschedule_postpone_verbs(self):
        h, p = _handler()
        try:
            assert h._is_update_delete_command("reschedule dentist to Friday")
            assert h._is_update_delete_command("delay dentist to Friday")
            assert h._is_update_delete_command("push it back an hour")
        finally:
            os.unlink(p)

    def test_chat_not_hijacked(self):
        h, p = _handler()
        try:
            for text in ("move on", "change the subject", "update me on the news",
                         "well done", "that task was hard",
                         "when you add a reminder for tomorrow",
                         "did you delete my reminder?"):
                assert not h._is_create_command(text.lower())
                assert not h._is_list_command(text.lower())
                assert not h._is_update_delete_command(text)
        finally:
            os.unlink(p)


class TestHumanFallbackExecution:
    """LLM down: everything must still land via keyword fallback."""

    def test_polite_delete_with_question_mark(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("can you delete my reminder about mom?")
            assert "deleted" in resp.lower()
            assert h.db.count_pending() == 2
        finally:
            os.unlink(p)

    def test_noun_less_move_lands(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("move dentist to 4pm")
            assert "moved to" in resp.lower()
        finally:
            os.unlink(p)

    def test_reschedule_lands(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("reschedule dentist to Friday")
            assert "moved to" in resp.lower()
            assert "friday" in resp.lower()
        finally:
            os.unlink(p)

    def test_clear_finished_without_llm(self):
        h, p = _handler()
        try:
            _seed(h)
            done = [r for r in h.db.list_pending() if r.title == "buy milk"][0]
            h.db.update(done.id, status="done")
            resp = h.handle_command("clear finished")
            assert "cleared 1" in resp.lower()
            assert h.db.count_pending() == 2
        finally:
            os.unlink(p)

    def test_clear_finished_nothing_done(self):
        h, p = _handler()
        try:
            _seed(h)
            assert "nothing finished" in h.handle_command("clear finished").lower()
        finally:
            os.unlink(p)

    def test_pronoun_single_item(self):
        h, p = _handler()
        try:
            h.db.create('task', 'only thing')
            assert "deleted" in h.handle_command("cancel that").lower()
            assert h.db.count_pending() == 0
        finally:
            os.unlink(p)

    def test_pronoun_multi_item_asks(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("cancel that").lower()
            # Ambiguous pronoun must ask, never guess-delete.
            assert ("couldn't find" in resp or "which one" in resp
                    or "do you mean" in resp or "list" in resp)
            assert h.db.count_pending() == 3
        finally:
            os.unlink(p)

    def test_bare_snooze_asks_for_details(self):
        h, p = _handler()
        try:
            h.db.create('task', 'buy milk')
            resp = h.handle_command("snooze it")
            assert "when" in resp.lower() or "what" in resp.lower()
            assert h.db.count_pending() == 1  # nothing faked
        finally:
            os.unlink(p)

    def test_shorten_prompt_forbids_example_year(self):
        assert "never copy the 2024 year" in ReminderHandler.SHORTEN_PROMPT


class TestUpdateNameAndDate:
    """LLM down: name and date updates must land via fallback."""

    def test_rename_lands(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("change call mom to call dad")
            assert "call dad" in resp.lower()
            titles = [r.title for r in h.db.list_pending()]
            assert "call dad" in titles
        finally:
            os.unlink(p)

    def test_rename_without_noun_is_command(self):
        h, p = _handler()
        try:
            assert h._is_update_delete_command("change call mom to call dad")
            assert h._is_update_delete_command("rename buy milk to oat milk")
        finally:
            os.unlink(p)

    def test_update_date_lands(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("move dentist to friday")
            assert "moved to" in resp.lower()
            assert "friday" in resp.lower()
        finally:
            os.unlink(p)

    def test_combined_name_and_date(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("change call mom to call dad tomorrow at 5pm")
            assert "call dad" in resp.lower()
            assert "moved to" in resp.lower()
            titles = [r.title for r in h.db.list_pending()]
            assert "call dad" in titles
        finally:
            os.unlink(p)

    def test_snooze_pronoun_multi_item_clarifies(self):
        h, p = _handler()
        try:
            _seed(h)
            resp = h.handle_command("snooze it for 10 minutes").lower()
            assert "which one" in resp or "do you mean" in resp
            assert h.db.count_pending() == 3  # nothing snoozed by guess
        finally:
            os.unlink(p)
