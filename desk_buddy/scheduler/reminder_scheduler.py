"""Background scheduler for due reminders."""
import threading
import time
import queue
from typing import Optional, Callable
from desk_buddy.db.reminders import get_db, Reminder, RemindersDB
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import logger


class ReminderScheduler:
    """Background thread that checks for due reminders."""
    
    def __init__(
        self,
        check_interval: Optional[float] = None,
        on_reminder_due: Optional[Callable[[Reminder], None]] = None,
        db: Optional[RemindersDB] = None,
    ):
        self.check_interval = check_interval or config.get('scheduler', 'check_interval_sec', 1.0)
        self.on_reminder_due = on_reminder_due
        self._db = db
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.Lock()
        self._last_check = 0.0
    
    def _get_db(self) -> RemindersDB:
        """Get the database instance to use."""
        return self._db if self._db is not None else get_db()
    
    def start(self) -> None:
        """Start the scheduler thread."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            
            self._stop_event.clear()
            self._pause_event.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="ReminderScheduler")
            self._thread.start()
            logger.info("Reminder scheduler started")
    
    def stop(self) -> None:
        """Stop the scheduler thread."""
        self._stop_event.set()
        self._pause_event.set()  # Unpause if paused
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("Reminder scheduler stopped")
    
    def pause(self) -> None:
        """Pause the scheduler (during active turn)."""
        self._pause_event.set()
    
    def resume(self) -> None:
        """Resume the scheduler."""
        self._pause_event.clear()
    
    def is_paused(self) -> bool:
        """Check if scheduler is paused."""
        return self._pause_event.is_set()
    
    def _run(self) -> None:
        """Main scheduler loop."""
        while not self._stop_event.is_set():
            # Wait if paused
            if self._pause_event.is_set():
                self._pause_event.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                continue
            
            # Check for due reminders
            try:
                self._check_due()
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
            
            # Sleep until next check
            time.sleep(self.check_interval)
    
    def _check_due(self) -> None:
        """Check for due reminders and trigger callback."""
        db = self._get_db()
        due_reminders = db.get_due_reminders()
        
        for reminder in due_reminders:
            if self.on_reminder_due:
                try:
                    self.on_reminder_due(reminder)
                except Exception as e:
                    logger.error(f"Error in reminder callback: {e}")
            
            # One-time reminders are deleted after they fire instead of
            # lingering as done.
            if getattr(reminder, 'one_time', 0):
                db.delete(reminder.id)
                logger.info(f"Reminder fired and deleted (one-time): {reminder.title} (id={reminder.id})")
            else:
                # Update the reminder (mark done or advance repeating)
                db.mark_done(reminder.id)
                logger.info(f"Reminder fired: {reminder.title} (id={reminder.id})")


# Global scheduler instance
_scheduler_instance: Optional[ReminderScheduler] = None
_scheduler_lock = threading.Lock()


def get_scheduler(on_reminder_due: Optional[Callable[[Reminder], None]] = None, db: Optional[RemindersDB] = None) -> ReminderScheduler:
    """Get or create the global scheduler instance."""
    global _scheduler_instance
    with _scheduler_lock:
        if _scheduler_instance is None:
            _scheduler_instance = ReminderScheduler(on_reminder_due=on_reminder_due, db=db)
        elif on_reminder_due is not None:
            _scheduler_instance.on_reminder_due = on_reminder_due
            if db is not None:
                _scheduler_instance._db = db
    return _scheduler_instance


def start_scheduler(on_reminder_due: Optional[Callable[[Reminder], None]] = None) -> None:
    """Start the global scheduler."""
    get_scheduler(on_reminder_due).start()


def stop_scheduler() -> None:
    """Stop the global scheduler."""
    global _scheduler_instance
    with _scheduler_lock:
        if _scheduler_instance:
            _scheduler_instance.stop()
            _scheduler_instance = None