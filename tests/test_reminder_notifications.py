"""Persistent notification behavior for due reminders."""

from datetime import datetime, timedelta

from desk_buddy.db.reminders import RemindersDB
from desk_buddy.scheduler.reminder_scheduler import ReminderScheduler


def _db(tmp_path):
    return RemindersDB(str(tmp_path / "reminders.db"))


def test_description_and_active_occurrence_survive_database_restart(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=2)).isoformat()
    reminder = db.create(
        "reminder", "Take medicine", due_at, description="take the evening dose"
    )

    occurrence = db.claim_due_occurrence(reminder)
    restarted = RemindersDB(str(tmp_path / "reminders.db"))

    assert occurrence.description == "take the evening dose"
    restored = restarted.list_active_notifications()
    assert len(restored) == 1
    assert restored[0].notification_key == occurrence.notification_key
    assert restored[0].title == "Take medicine"
    assert restored[0].description == "take the evening dose"


def test_existing_voice_title_step_can_capture_optional_description(tmp_path):
    from desk_buddy.db.handler import ReminderHandler

    db = _db(tmp_path)
    handler = ReminderHandler.__new__(ReminderHandler)
    handler.db = db
    handler._pending_title = {
        "kind": "reminder", "due_at": None, "repeat": "none",
        "suggested_title": None,
    }

    handler.provide_title("Take medicine, description: evening dose")

    reminder = db.list_pending()[0]
    assert reminder.title == "Take medicine"
    assert reminder.description == "evening dose"


def test_scheduler_claims_one_occurrence_and_advances_recurrence_once(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(minutes=1)).isoformat()
    reminder = db.create("reminder", "Water plants", due_at, repeat="daily")
    fired = []
    scheduler = ReminderScheduler(db=db, on_reminder_due=fired.append)

    scheduler._check_due()
    advanced = db.get(reminder.id)
    scheduler._check_due()

    assert len(fired) == 1
    assert fired[0].notification_key == f"{reminder.id}:{due_at}"
    assert advanced.due_at == (datetime.fromisoformat(due_at) + timedelta(days=1)).isoformat()
    assert db.get(reminder.id).due_at == advanced.due_at


def test_scheduler_does_not_fire_before_the_scheduled_time(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() + timedelta(minutes=1)).isoformat()
    reminder = db.create("reminder", "Not yet", due_at)
    fired = []
    scheduler = ReminderScheduler(db=db, on_reminder_due=fired.append)

    scheduler._check_due()

    assert fired == []
    assert db.get(reminder.id).status == "pending"


def test_multiple_due_reminders_get_independent_occurrences(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(minutes=1)).isoformat()
    first = db.create("reminder", "First", due_at)
    second = db.create("reminder", "Second", due_at)
    fired = []
    scheduler = ReminderScheduler(db=db, on_reminder_due=fired.append)

    scheduler._check_due()

    assert {item.id for item in fired} == {first.id, second.id}
    assert len(db.list_active_notifications()) == 2


def test_dismiss_handles_only_occurrence_and_does_not_delete_reminder(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=1)).isoformat()
    reminder = db.create("reminder", "Pay rent", due_at)
    occurrence = db.claim_due_occurrence(reminder)

    assert db.dismiss_notification(occurrence.notification_key)
    assert db.get(reminder.id) is not None
    assert db.list_active_notifications() == []
    assert db.claim_due_occurrence(reminder) is None


def test_snooze_is_persisted_and_does_not_move_original_schedule(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=1)).isoformat()
    reminder = db.create("reminder", "Call the dentist", due_at, repeat="weekly")
    occurrence = db.claim_due_occurrence(reminder)
    start = datetime.now()

    assert db.snooze_notification(occurrence.notification_key, 5)
    assert db.get(reminder.id).due_at == due_at
    assert db.list_active_notifications() == []
    with db._get_connection() as conn:
        snooze_until = datetime.fromisoformat(conn.execute(
            "SELECT snooze_until FROM reminder_notifications WHERE occurrence_key = ?",
            (occurrence.notification_key,),
        ).fetchone()[0])
    assert start + timedelta(minutes=4, seconds=59) < snooze_until
    assert snooze_until < start + timedelta(minutes=5, seconds=2)

    snoozed = RemindersDB(str(tmp_path / "reminders.db"))
    due_again = snoozed.get_due_snoozes(
        before=(start + timedelta(minutes=5, seconds=2)).isoformat()
    )

    assert len(due_again) == 1
    assert due_again[0].is_snooze
    assert due_again[0].snooze_count == 1
    assert due_again[0].due_at == due_at
    assert snoozed.get(reminder.id).due_at == due_at


def test_scheduler_dispatches_snooze_again_after_five_minutes(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=1)).isoformat()
    reminder = db.create("reminder", "Feed the cat", due_at)
    occurrence = db.claim_due_occurrence(reminder)
    db.snooze_notification(occurrence.notification_key, 5)
    fired = []
    scheduler = ReminderScheduler(db=db, on_reminder_due=fired.append)

    scheduler._check_due(before=(datetime.now() + timedelta(minutes=5, seconds=2)).isoformat())

    assert len(fired) == 1
    assert fired[0].is_snooze
    assert fired[0].title == "Feed the cat"


def test_ten_minute_snooze_uses_requested_delay_without_rescheduling(tmp_path):
    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=1)).isoformat()
    reminder = db.create("reminder", "Review notes", due_at, repeat="weekly")
    occurrence = db.claim_due_occurrence(reminder)
    start = datetime.now()

    assert db.snooze_notification(occurrence.notification_key, 10)
    with db._get_connection() as conn:
        snooze_until = datetime.fromisoformat(conn.execute(
            "SELECT snooze_until FROM reminder_notifications WHERE occurrence_key = ?",
            (occurrence.notification_key,),
        ).fetchone()[0])

    assert start + timedelta(minutes=9, seconds=59) < snooze_until
    assert snooze_until < start + timedelta(minutes=10, seconds=2)
    assert db.get(reminder.id).due_at == due_at


def test_notification_speech_includes_description_and_scheduled_time():
    from types import SimpleNamespace

    from desk_buddy.main import announce_reminder_text

    reminder = SimpleNamespace(
        title="Take medicine",
        description="take the evening dose",
        due_at="2026-12-16T20:30:00",
        one_time=0,
    )
    speech = announce_reminder_text(reminder).lower()

    assert "it's time" in speech
    assert "take medicine" in speech
    assert "evening dose" in speech
    assert "8:30 p m" in speech


def test_popup_datetime_formatting_is_clear_and_localized():
    from desk_buddy_gui import DeskBuddyGUI

    assert DeskBuddyGUI._format_reminder_datetime("2026-12-16T20:30:00") == (
        "8:30 PM", "December 16, 2026"
    )


def test_gui_routes_scheduler_event_to_notification_window(monkeypatch):
    import json

    from desk_buddy_gui import DeskBuddyGUI

    gui = DeskBuddyGUI.__new__(DeskBuddyGUI)
    shown = []
    monkeypatch.setattr(gui, "_show_reminder_notification", shown.append)

    gui._handle_buddy_event("reminder_due", json.dumps({"notification_key": "1:time"}))

    assert shown == [{"notification_key": "1:time"}]


def test_gui_dismiss_and_snooze_buttons_update_only_the_occurrence(tmp_path):
    from desk_buddy_gui import DeskBuddyGUI

    class Popup:
        destroyed = False

        def destroy(self):
            self.destroyed = True

    db = _db(tmp_path)
    due_at = (datetime.now() - timedelta(seconds=1)).isoformat()
    dismissed = db.create("reminder", "Dismiss me", due_at)
    snoozed = db.create("reminder", "Snooze me", due_at)
    dismissed_occurrence = db.claim_due_occurrence(dismissed)
    snoozed_occurrence = db.claim_due_occurrence(snoozed)
    gui = DeskBuddyGUI.__new__(DeskBuddyGUI)
    gui._reminder_db = db
    dismissed_popup, snoozed_popup = Popup(), Popup()
    gui._reminder_windows = {
        dismissed_occurrence.notification_key: dismissed_popup,
        snoozed_occurrence.notification_key: snoozed_popup,
    }

    gui._dismiss_reminder(dismissed_occurrence.notification_key)
    gui._snooze_reminder(snoozed_occurrence.notification_key)

    assert dismissed_popup.destroyed and snoozed_popup.destroyed
    assert db.get(dismissed.id) is not None and db.get(snoozed.id) is not None
    assert db.list_active_notifications() == []
    with db._get_connection() as conn:
        states = dict(conn.execute(
            "SELECT occurrence_key, state FROM reminder_notifications"
        ).fetchall())
    assert states[dismissed_occurrence.notification_key] == "dismissed"
    assert states[snoozed_occurrence.notification_key] == "snoozed"
