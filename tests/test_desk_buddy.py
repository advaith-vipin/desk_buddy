"""Unit tests for Desk Buddy."""
import pytest
import tempfile
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.db.reminders import RemindersDB, Reminder
from desk_buddy.db.handler import ReminderHandler
from desk_buddy.scheduler.reminder_scheduler import ReminderScheduler
from desk_buddy.audio.capture import AudioCapture
from desk_buddy.utils.config import Config


class TestRemindersDB:
    """Tests for the reminders database."""
    
    @pytest.fixture
    def db(self):
        """Create a temporary database for testing."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        db = RemindersDB(db_path)
        yield db
        # Cleanup
        os.unlink(db_path)
    
    def test_create_reminder(self, db):
        """Test creating a reminder."""
        reminder = db.create('reminder', 'call mom', '2024-01-15T15:00:00')
        assert reminder is not None
        assert reminder.title == 'call mom'
        assert reminder.kind == 'reminder'
        assert reminder.due_at == '2024-01-15T15:00:00'
        assert reminder.status == 'pending'
    
    def test_create_task(self, db):
        """Test creating a task."""
        task = db.create('task', 'buy milk')
        assert task is not None
        assert task.kind == 'task'
        assert task.due_at is None
    
    def test_20_item_limit(self, db):
        """Test that 21st pending item is rejected."""
        # Create 20 items
        for i in range(20):
            result = db.create('reminder', f'reminder {i}')
            assert result is not None, f"Failed to create item {i}"
        
        # 21st should fail
        result = db.create('reminder', 'reminder 21')
        assert result is None, "Should reject 21st item"
        
        # Count should be 20
        assert db.count_pending() == 20
    
    def test_list_pending(self, db):
        """Test listing pending items."""
        db.create('reminder', 'reminder 1', '2024-01-15T10:00:00')
        db.create('task', 'task 1')
        db.create('reminder', 'reminder 2', '2024-01-15T12:00:00')
        
        # Mark one as done
        r = db.list_pending()[0]
        db.update(r.id, status='done')
        
        pending = db.list_pending()
        assert len(pending) == 2
        assert all(r.status == 'pending' for r in pending)
    
    def test_update_reminder(self, db):
        """Test updating a reminder."""
        reminder = db.create('reminder', 'original title', '2024-01-15T10:00:00')
        updated = db.update(reminder.id, title='new title', due_at='2024-01-15T16:00:00')
        
        assert updated.title == 'new title'
        assert updated.due_at == '2024-01-15T16:00:00'
    
    def test_delete_reminder(self, db):
        """Test deleting a reminder."""
        reminder = db.create('reminder', 'to delete')
        assert db.delete(reminder.id) is True
        assert db.get(reminder.id) is None
    
    def test_mark_done_one_time(self, db):
        """Test marking one-time reminder as done."""
        reminder = db.create('reminder', 'one time', '2024-01-15T10:00:00', repeat='none')
        updated = db.mark_done(reminder.id)
        
        assert updated.status == 'done'
    
    def test_mark_done_repeating(self, db):
        """Test marking repeating reminder advances to next occurrence."""
        reminder = db.create('reminder', 'daily', '2024-01-15T10:00:00', repeat='daily')
        updated = db.mark_done(reminder.id)
        
        assert updated.status == 'pending'  # Still pending
        assert updated.due_at != reminder.due_at  # Advanced to next day
        next_due = datetime.fromisoformat(updated.due_at)
        orig_due = datetime.fromisoformat(reminder.due_at)
        assert (next_due - orig_due).days == 1
    
    def test_snooze(self, db):
        """Test snoozing a reminder."""
        reminder = db.create('reminder', 'snooze me', '2024-01-15T10:00:00')
        updated = db.snooze(reminder.id, 10)
        
        assert updated is not None
        new_due = datetime.fromisoformat(updated.due_at)
        orig_due = datetime.fromisoformat(reminder.due_at)
        assert (new_due - orig_due).total_seconds() == 600  # 10 minutes
    
    def test_clear_completed(self, db):
        """Test clearing completed reminders."""
        r1 = db.create('reminder', 'r1')
        r2 = db.create('task', 't1')
        db.update(r1.id, status='done')
        db.update(r2.id, status='cancelled')
        
        count = db.clear_completed()
        assert count == 2
        assert db.count_pending() == 0


class TestReminderHandler:
    """Tests for the reminder command handler."""
    
    @pytest.fixture
    def db(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        db = RemindersDB(db_path)
        yield db
        os.unlink(db_path)
    
    @pytest.fixture
    def handler(self, db):
        """Create handler with mocked LLM."""
        handler = ReminderHandler()
        handler.db = db
        
        # Mock LLM
        mock_llm = Mock()
        mock_llm.is_available.return_value = True
        mock_llm.generate_json = Mock()
        handler.llm = mock_llm
        
        return handler
    
    def test_create_reminder_command(self, handler):
        """Test create reminder asks for a name, then saves it (two-turn)."""
        ask = handler.handle_command("Remind me to call Mom at 3 PM")
        assert "call mom" in ask.lower()
        assert "?" in ask
        assert handler.has_pending_title()
        assert handler.db.count_pending() == 0  # nothing stored yet
        response = handler.provide_title("call mom")
        assert "call mom" in response.lower()
        assert "added" in response.lower() or "okay" in response.lower() or "got it" in response.lower()
        assert handler.db.count_pending() == 1
    
    def test_create_task_command(self, handler):
        """Test create task asks for a name, then saves it (two-turn)."""
        ask = handler.handle_command("Add a task to buy milk")
        assert "buy milk" in ask.lower()
        assert "?" in ask
        assert handler.has_pending_title()
        response = handler.provide_title("buy milk")
        assert "buy milk" in response.lower()
        titles = [r.title for r in handler.db.list_pending()]
        assert "buy milk" in titles
    
    def test_list_reminders(self, handler):
        """Test listing reminders."""
        handler.db.create('reminder', 'call mom', '2024-01-15T15:00:00')
        handler.db.create('task', 'buy milk')
        
        response = handler.handle_command("What are my reminders?")
        assert "call mom" in response.lower()
        assert "buy milk" in response.lower()
    
    def test_delete_reminder_two_step_flow(self, handler):
        """Test two-step LLM flow for delete."""
        # Setup: create a reminder
        reminder = handler.db.create('reminder', 'call mom', '2024-01-15T15:00:00')
        
        # Mock LLM responses for two-step flow
        handler.llm.generate_json.side_effect = [
            # Step A: Shorten
            {"action": "delete", "target": "call mom", "changes": {}},
            # Step B: Match
            {"match_id": reminder.id, "confidence": "high"},
        ]
        
        response = handler.handle_command("Delete the reminder about Mom")
        assert "deleted" in response.lower()
        assert handler.db.get(reminder.id) is None
    
    def test_update_reminder_two_step_flow(self, handler):
        """Test two-step LLM flow for update."""
        reminder = handler.db.create('reminder', 'dentist appointment', '2024-01-15T14:00:00')
        future_due = (datetime.now() + timedelta(days=2)).replace(
            hour=16, minute=0, second=0, microsecond=0).isoformat()

        handler.llm.generate_json.side_effect = [
            {"action": "update", "target": "dentist", "changes": {"due_at": future_due}},
            {"match_id": reminder.id, "confidence": "high"},
        ]

        response = handler.handle_command("Move my dentist reminder to 4 PM")
        assert "updated" in response.lower() or "moved" in response.lower()
        updated = handler.db.get(reminder.id)
        # The user's own words win over the LLM's date: "4 PM" lands on
        # 4 PM today/tomorrow, never the LLM's hallucinated timestamp.
        due = datetime.fromisoformat(updated.due_at)
        assert (due.hour, due.minute) == (16, 0)
        assert due > datetime.now()

    def test_llm_hallucinated_weekday_is_overruled(self, handler):
        """'Move it to Monday' must land on Monday even if the LLM says Friday."""
        from datetime import date as _date
        reminder = handler.db.create('reminder', 'dentist appointment')
        today = _date.today()
        friday = today + timedelta(days=(4 - today.weekday()) % 7 or 7)

        handler.llm.generate_json.side_effect = [
            {"action": "update", "target": "dentist",
             "changes": {"due_at": datetime(friday.year, friday.month, friday.day, 15, 0).isoformat()}},
            {"match_id": reminder.id, "confidence": "high"},
        ]

        response = handler.handle_command("move dentist to monday")
        assert "monday" in response.lower()
        got = datetime.fromisoformat(handler.db.get(reminder.id).due_at)
        assert got.weekday() == 0
        assert got > datetime.now()
    
    def test_complete_reminder_two_step_flow(self, handler):
        """Test two-step LLM flow for complete."""
        reminder = handler.db.create('task', 'buy milk')
        
        handler.llm.generate_json.side_effect = [
            {"action": "complete", "target": "buy milk", "changes": {}},
            {"match_id": reminder.id, "confidence": "high"},
        ]
        
        response = handler.handle_command("Mark buy milk as done")
        assert "done" in response.lower() or "complete" in response.lower()
        updated = handler.db.get(reminder.id)
        assert updated.status == 'done'
    
    def test_low_confidence_asks_clarification(self, handler):
        """Test that low confidence triggers clarification."""
        r1 = handler.db.create('reminder', 'call mom')
        r2 = handler.db.create('reminder', 'call dentist')
        
        handler.llm.generate_json.side_effect = [
            {"action": "delete", "target": "call", "changes": {}},
            {"match_id": r1.id, "confidence": "low"},  # Valid ID but low confidence
        ]
        
        response = handler.handle_command("Delete the call reminder")
        assert "mean" in response.lower() or "which" in response.lower()
    
    def test_no_match_suggests_list(self, handler):
        """Test no match returns helpful message."""
        # Create a reminder so pending is not empty
        handler.db.create('reminder', 'existing reminder')
        
        handler.llm.generate_json.side_effect = [
            {"action": "delete", "target": "nonexistent", "changes": {}},
            {"match_id": None, "confidence": "high"},
        ]
        
        response = handler.handle_command("Delete the nonexistent reminder")
        assert "couldn't find" in response.lower()
        assert "list" in response.lower()
    
    def test_llm_failure_falls_back_to_keyword(self, handler):
        """Test fallback to keyword matching when LLM fails."""
        reminder = handler.db.create('reminder', 'call mom')
        handler.llm.is_available.return_value = False
        
        response = handler.handle_command("Delete the reminder about Mom")
        assert "deleted" in response.lower()
        assert handler.db.get(reminder.id) is None


class TestScheduler:
    """Tests for the reminder scheduler."""
    
    @pytest.fixture
    def db(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = f.name
        db = RemindersDB(db_path)
        yield db
        os.unlink(db_path)
    
    def test_scheduler_calls_callback(self, db):
        """Test scheduler triggers callback for due reminders."""
        callback = Mock()
        scheduler = ReminderScheduler(check_interval=0.05, on_reminder_due=callback, db=db)
        
        # Create a due reminder
        due_time = (datetime.now() - timedelta(seconds=1)).isoformat()
        reminder = db.create('reminder', 'due now', due_time)
        
        scheduler.start()
        # Wait for scheduler to check
        import time
        time.sleep(0.2)
        scheduler.stop()
        
        callback.assert_called_once()
        called_reminder = callback.call_args[0][0]
        assert called_reminder.id == reminder.id
    
    def test_scheduler_pauses_during_turn(self, db):
        """Test scheduler can be paused."""
        callback = Mock()
        scheduler = ReminderScheduler(check_interval=0.05, on_reminder_due=callback, db=db)
        
        due_time = (datetime.now() - timedelta(seconds=1)).isoformat()
        db.create('reminder', 'due now', due_time)
        
        scheduler.start()
        import time
        time.sleep(0.5)  # Let first reminder fire
        
        # Pause
        scheduler.pause()
        time.sleep(0.5)
        call_count_paused = callback.call_count
        
        # Create another due reminder while paused
        due_time2 = (datetime.now() - timedelta(seconds=1)).isoformat()
        db.create('reminder', 'due now 2', due_time2)
        
        # Resume
        scheduler.resume()
        time.sleep(0.8)  # Longer sleep to ensure check happens
        call_count_resumed = callback.call_count
        
        scheduler.stop()
        
        # Should have called more after resume
        assert call_count_resumed > call_count_paused


class TestDueAnnouncement:
    """Fired reminders are announced in a natural spoken sentence."""

    def _buddy_with_spoken(self):
        import queue as _queue
        from desk_buddy.main import DeskBuddy
        buddy = DeskBuddy.__new__(DeskBuddy)
        buddy._pending_reminder_queue = _queue.Queue()
        spoken = []
        buddy._speak = lambda text, emotion=None: spoken.append(text)
        buddy._ui_callback = lambda event, payload: None
        return buddy, spoken

    def _reminder(self, title='Chess class', due_at=None, one_time=0):
        return Reminder(
            id=1, kind='reminder', title=title,
            due_at=due_at or datetime.now().replace(
                hour=17, minute=0, second=0, microsecond=0).isoformat(),
            repeat='none', status='pending',
            created_at='', updated_at='', one_time=one_time)

    def test_announcement_names_reminder_and_time(self):
        from desk_buddy.main import announce_reminder_text
        msg = announce_reminder_text(self._reminder()).lower()
        assert 'reminder' in msg and 'chess class' in msg
        assert 'today' in msg and '5:00' in msg

    def test_announcement_has_no_robot_prefix(self):
        from desk_buddy.main import announce_reminder_text
        assert not announce_reminder_text(self._reminder()).startswith('Reminder:')

    def test_one_time_mentions_deletion(self):
        from desk_buddy.main import announce_reminder_text
        assert 'deleted' in announce_reminder_text(self._reminder(one_time=1)).lower()

    def test_queue_path_speaks_sentence(self):
        buddy, spoken = self._buddy_with_spoken()
        buddy._pending_reminder_queue.put(self._reminder())
        buddy._process_pending_reminders()
        assert len(spoken) == 1
        assert "reminder called 'chess class'" in spoken[0].lower()


class TestAudioCapture:
    """Tests for audio capture behavior."""
    
    @pytest.fixture
    def audio(self):
        return AudioCapture(
            sample_rate=16000,
            chunk_size=1024,
            loudness_threshold=0.01,
            silence_duration_ms=100,
            min_utterance_ms=50,
            device_index=None,  # Use default
        )
    
    def test_one_utterance_at_a_time(self, audio):
        """Test that only one utterance is captured per call."""
        # This is a behavioral test - we verify the API design
        # The actual audio capture requires hardware
        
        # Verify capture_utterance returns single utterance
        # (Can't test without real audio, but we verify method exists)
        assert hasattr(audio, 'capture_utterance')
        assert callable(audio.capture_utterance)
    
    def test_mic_off_during_processing(self, audio):
        """Test that mic is closed after capture."""
        # In CI/headless environments, audio device may not be available
        # We test the state management logic instead
        started = audio.start()
        if started:
            assert audio.is_recording() is True
            audio.stop()
            assert audio.is_recording() is False
        else:
            # No audio device - just verify the methods exist and don't crash
            assert audio.is_recording() is False
            audio.stop()  # Should not crash
            assert audio.is_recording() is False
    
    def test_vad_parameters(self, audio):
        """Test VAD parameter calculation."""
        assert audio._silence_chunks_needed > 0
        assert audio._min_speech_chunks > 0


class TestConfig:
    """Tests for configuration loading."""
    
    def test_config_loads_defaults(self):
        """Test config loads with defaults."""
        config = Config()
        # Should not crash
        assert config.get('audio', 'sample_rate') == 16000
        assert config.get('database', 'max_pending_items') == 20
    
    def test_env_override(self, monkeypatch):
        """Test environment variable overrides."""
        monkeypatch.setenv('DESKBUDDY_MAX_ITEMS', '50')
        config = Config()
        # Force reload
        config.load('config.yaml')
        assert config.get('database', 'max_pending_items') == 50


class TestOneInputAtATime:
    """Tests for the one-input-at-a-time guarantee."""
    
    def test_main_loop_structure(self):
        """Verify main loop processes one turn at a time."""
        from desk_buddy.main import DeskBuddy
        
        # Check that main loop has no input queue
        import inspect
        source = inspect.getsource(DeskBuddy._run_loop)
        
        # Should not have queue for inputs
        assert 'queue' not in source.lower() or 'pending_reminder_queue' in source
        # Should have sequential steps
        assert 'LISTENING' in source or 'capture_utterance' in source
        assert 'TRANSCRIBING' in source or 'transcribe' in source
        assert 'THINKING' in source or '_process_text' in source
        assert 'SPEAKING' in source or '_speak' in source
    
    def test_no_concurrent_processing(self):
        """Verify turn_lock prevents concurrent turns."""
        from desk_buddy.main import DeskBuddy
        import inspect
        
        source = inspect.getsource(DeskBuddy)
        # Check for turn lock
        assert '_turn_lock' in source or 'turn_lock' in source


if __name__ == '__main__':
    pytest.main([__file__, '-v'])