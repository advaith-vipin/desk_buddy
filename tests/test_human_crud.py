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


class TestTriggerWords:
    """More ways to say the same thing (LLM down: fallback must land)."""

    def _fresh(self):
        h, p = _handler()
        h.db.create('reminder', 'call mom', '2026-10-12T15:00:00')
        h.db.create('reminder', 'dentist appointment', '2026-10-13T14:00:00')
        h.db.create('task', 'buy milk')
        return h, p

    def test_create_synonyms_ask_for_name(self):
        for cmd in ("ping me to call mom", "notify me to pay rent",
                    "alert me to stretch", "nudge me to drink water",
                    "don't forget to buy milk", "remember to stretch",
                    "note to self fix the bike", "set an alert to stretch",
                    "add a memo to review PRs", "add a chore to take out trash"):
            h, p = _handler()
            try:
                h.handle_command(cmd)
                assert h.has_pending_title(), cmd
            finally:
                os.unlink(p)

    def test_create_synonym_heads_dont_leak_into_title(self):
        h, p = _handler()
        try:
            assert h._parse_create_command("ping me to call mom", "reminder")[0] == "call mom"
            assert h._parse_create_command("don't forget to buy milk", "task")[0] == "buy milk"
            assert h._parse_create_command("remember to stretch", "reminder")[0] == "stretch"
            title, due, _ = h._parse_create_command("notify me to pay rent tomorrow at 9am", "reminder")
            assert title == "pay rent"
            assert due is not None and "T09:00" in due
        finally:
            os.unlink(p)

    def test_remind_me_again_is_snooze_not_create(self):
        h, p = _handler()
        try:
            assert not h._is_create_command("remind me again in 10 minutes")
            assert h._is_update_delete_command("remind me again in 10 minutes")
        finally:
            os.unlink(p)

    def test_list_synonyms(self):
        h, p = self._fresh()
        try:
            assert "call mom" in h.handle_command("recap my reminders").lower()
            assert h._is_list_command("what is my agenda today")
            assert h._is_list_command("anything overdue?")
            assert h._is_list_command("give me the rundown of my day")
        finally:
            os.unlink(p)

    def test_update_synonyms_land(self):
        for cmd, expect in (
            ("retitle call mom to call dad", "call dad"),
            ("prepone dentist to friday", "friday"),
            ("push dentist back an hour", "moved to"),
            ("bring dentist forward half an hour", "moved to"),
            ("defer buy milk to tomorrow", "moved to"),
        ):
            h, p = self._fresh()
            try:
                assert expect in h.handle_command(cmd).lower(), cmd
            finally:
                os.unlink(p)

    def test_named_target_beats_time_reference(self):
        from datetime import date as _date
        h, p = self._fresh()
        try:
            h.handle_command("defer buy milk to tomorrow")
            got = {r.title: r.due_at for r in h.db.list_pending()}
            tomorrow = _date.fromordinal(_date.today().toordinal() + 1).isoformat()
            assert got["buy milk"].startswith(tomorrow), got
            assert got["call mom"] == "2026-10-12T15:00:00"  # untouched
        finally:
            os.unlink(p)

    def test_delete_synonyms_land(self):
        for cmd in ("scratch the dentist reminder", "drop the dentist reminder",
                    "forget the dentist reminder", "take dentist off my list"):
            h, p = self._fresh()
            try:
                assert "delet" in h.handle_command(cmd).lower(), cmd
                assert "dentist appointment" not in [r.title for r in h.db.list_pending()]
            finally:
                os.unlink(p)

    def test_complete_synonyms_land(self):
        for cmd in ("tick buy milk off", "cross buy milk off my list",
                    "check off buy milk", "wrap up buy milk"):
            h, p = self._fresh()
            try:
                resp = h.handle_command(cmd).lower()
                assert "done" in resp or "complete" in resp, (cmd, resp)
            finally:
                os.unlink(p)

    def test_dont_forget_means_keep(self):
        from desk_buddy.db.agents import NOT_A_COMMAND
        h, p = self._fresh()
        try:
            assert h.handle_command("don't forget the dentist reminder") == NOT_A_COMMAND
            assert h.db.count_pending() == 3
        finally:
            os.unlink(p)

    def test_new_triggers_dont_hijack_chat(self):
        from desk_buddy.db.agents import NOT_A_COMMAND
        h, p = self._fresh()
        try:
            for text in ("spoiler alert",
                         "that ticks me off",
                         "the rundown on the news", "my schedule is packed",
                         "remember when we went to goa",
                         "change the subject", "move on"):
                assert not h._is_create_command(text.lower()), text
                assert not h._is_list_command(text.lower()), text
                assert not h._is_update_delete_command(text), text
                assert h.handle_command(text) == NOT_A_COMMAND, text
            # Command-shaped but targetless ("wrap up the meeting",
            # "drop it ..."): no title match, so must fall through to
            # chat, never guess-delete.
            for text in ("wrap up the meeting", "drop it like it's hot"):
                assert h.handle_command(text) == NOT_A_COMMAND, text
            assert h.db.count_pending() == 3
        finally:
            os.unlink(p)
