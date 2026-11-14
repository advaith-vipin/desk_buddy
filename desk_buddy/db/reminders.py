"""SQLite database for reminders and tasks."""
import sqlite3
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from desk_buddy.utils.config import config, resolve_path
from desk_buddy.utils.logging import logger


@dataclass
class Reminder:
    """Reminder/task data class."""
    id: int
    kind: str  # 'reminder' or 'task'
    title: str
    due_at: Optional[str]  # ISO 8601
    repeat: str  # 'none', 'daily', 'weekdays', 'weekly'
    status: str  # 'pending', 'done', 'cancelled'
    created_at: str
    updated_at: str
    one_time: int = 0  # 1 = delete after it fires, 0 = keep as done
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'id': self.id,
            'kind': self.kind,
            'title': self.title,
            'due_at': self.due_at,
            'repeat': self.repeat,
            'status': self.status,
            'created_at': self.created_at,
            'updated_at': self.updated_at,
            'one_time': self.one_time,
        }
    
    @classmethod
    def from_row(cls, row: sqlite3.Row) -> 'Reminder':
        keys = set(row.keys())
        return cls(
            id=row['id'],
            kind=row['kind'],
            title=row['title'],
            due_at=row['due_at'],
            repeat=row['repeat'],
            status=row['status'],
            created_at=row['created_at'],
            updated_at=row['updated_at'],
            one_time=int(row['one_time']) if 'one_time' in keys and row['one_time'] is not None else 0,
        )


class RemindersDB:
    """SQLite database for reminders and tasks."""
    
    def __init__(self, db_path: Optional[str] = None):
        # Anchored at the project root so restarts from any working
        # directory reuse the same database instead of starting empty.
        raw = db_path or config.get('database', 'path', './data/deskbuddy.db')
        self.db_path = resolve_path(raw) or raw
        self.max_pending = config.get('database', 'max_pending_items', 20)
        self._lock = threading.RLock()
        self._init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self) -> None:
        """Initialize database schema."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        with self._get_connection() as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL CHECK(kind IN ('reminder', 'task')),
                    title TEXT NOT NULL,
                    due_at TEXT,  -- ISO 8601, nullable
                    repeat TEXT NOT NULL DEFAULT 'none' CHECK(repeat IN ('none', 'daily', 'weekdays', 'weekly')),
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'done', 'cancelled')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    one_time INTEGER NOT NULL DEFAULT 0
                )
            ''')
            # Migration for DBs created before the one_time column existed.
            try:
                conn.execute('SELECT one_time FROM reminders LIMIT 1')
            except Exception:
                conn.execute('ALTER TABLE reminders ADD COLUMN one_time INTEGER NOT NULL DEFAULT 0')
            
            # Index for faster queries
            conn.execute('CREATE INDEX IF NOT EXISTS idx_reminders_status ON reminders(status)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_reminders_due_at ON reminders(due_at)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_reminders_kind ON reminders(kind)')
            conn.commit()
        
        logger.debug("Database initialized")
    
    def _now_iso(self) -> str:
        """Get current time as ISO 8601 string."""
        return datetime.now().isoformat()
    
    def count_pending(self) -> int:
        """Count pending reminders and tasks."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM reminders WHERE status = 'pending'"
                )
                return cursor.fetchone()[0]
    
    def can_add(self) -> Tuple[bool, str]:
        """Check if we can add a new pending item."""
        count = self.count_pending()
        if count >= self.max_pending:
            return False, f"You already have {self.max_pending} reminders. Want me to delete one first?"
        return True, ""
    
    def create(
        self,
        kind: str,
        title: str,
        due_at: Optional[str] = None,
        repeat: str = 'none',
        one_time: int = 0,
    ) -> Optional[Reminder]:
        """Create a new reminder or task."""
        can_add, msg = self.can_add()
        if not can_add:
            logger.warning(msg)
            return None
        
        now = self._now_iso()
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    '''INSERT INTO reminders (kind, title, due_at, repeat, status, created_at, updated_at, one_time)
                       VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)''',
                    (kind, title, due_at, repeat, now, now, int(bool(one_time)))
                )
                conn.commit()
                reminder_id = cursor.lastrowid
        
        return self.get(reminder_id)
    
    def get(self, reminder_id: int) -> Optional[Reminder]:
        """Get a reminder by ID."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,))
                row = cursor.fetchone()
                if row:
                    return Reminder.from_row(row)
        return None
    
    def list_pending(self, kind: Optional[str] = None) -> List[Reminder]:
        """List all pending reminders/tasks."""
        with self._lock:
            with self._get_connection() as conn:
                if kind:
                    cursor = conn.execute(
                        "SELECT * FROM reminders WHERE status = 'pending' AND kind = ? ORDER BY due_at, created_at",
                        (kind,)
                    )
                else:
                    cursor = conn.execute(
                        "SELECT * FROM reminders WHERE status = 'pending' ORDER BY due_at, created_at"
                    )
                return [Reminder.from_row(row) for row in cursor.fetchall()]
    
    def list_all(self, status: Optional[str] = None, kind: Optional[str] = None) -> List[Reminder]:
        """List reminders with optional filters."""
        with self._lock:
            with self._get_connection() as conn:
                query = "SELECT * FROM reminders WHERE 1=1"
                params = []
                
                if status:
                    query += " AND status = ?"
                    params.append(status)
                if kind:
                    query += " AND kind = ?"
                    params.append(kind)
                
                query += " ORDER BY due_at, created_at"
                cursor = conn.execute(query, params)
                return [Reminder.from_row(row) for row in cursor.fetchall()]
    
    def update(
        self,
        reminder_id: int,
        title: Optional[str] = None,
        due_at: Optional[str] = None,
        repeat: Optional[str] = None,
        status: Optional[str] = None,
        one_time: Optional[int] = None,
    ) -> Optional[Reminder]:
        """Update a reminder."""
        with self._lock:
            with self._get_connection() as conn:
                # Build update query dynamically
                updates = []
                params = []
                
                if title is not None:
                    updates.append("title = ?")
                    params.append(title)
                if due_at is not None:
                    updates.append("due_at = ?")
                    params.append(due_at)
                if repeat is not None:
                    updates.append("repeat = ?")
                    params.append(repeat)
                if status is not None:
                    updates.append("status = ?")
                    params.append(status)
                if one_time is not None:
                    updates.append("one_time = ?")
                    params.append(int(bool(one_time)))
                
                if not updates:
                    return self.get(reminder_id)
                
                updates.append("updated_at = ?")
                params.append(self._now_iso())
                params.append(reminder_id)
                
                query = f"UPDATE reminders SET {', '.join(updates)} WHERE id = ?"
                cursor = conn.execute(query, params)
                conn.commit()
                
                if cursor.rowcount == 0:
                    return None
        
        return self.get(reminder_id)
    
    def delete(self, reminder_id: int) -> bool:
        """Delete a reminder."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
                conn.commit()
                return cursor.rowcount > 0
    
    def clear_completed(self, kind: Optional[str] = None) -> int:
        """Clear completed (done/cancelled) reminders."""
        with self._lock:
            with self._get_connection() as conn:
                if kind:
                    cursor = conn.execute(
                        "DELETE FROM reminders WHERE status IN ('done', 'cancelled') AND kind = ?",
                        (kind,)
                    )
                else:
                    cursor = conn.execute(
                        "DELETE FROM reminders WHERE status IN ('done', 'cancelled')"
                    )
                conn.commit()
                return cursor.rowcount

    def delete_all_pending(self, kind: Optional[str] = None) -> int:
        """Delete every pending reminder/task, optionally filtered by kind.

        Used for "remove all reminders" / "delete all tasks" commands.
        Returns the number of rows deleted.
        """
        with self._lock:
            with self._get_connection() as conn:
                if kind:
                    cursor = conn.execute(
                        "DELETE FROM reminders WHERE status = 'pending' AND kind = ?",
                        (kind,)
                    )
                else:
                    cursor = conn.execute(
                        "DELETE FROM reminders WHERE status = 'pending'"
                    )
                conn.commit()
                return cursor.rowcount
    
    def get_due_reminders(self, before: Optional[str] = None) -> List[Reminder]:
        """Get pending reminders that are due."""
        if before is None:
            before = self._now_iso()
        
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    '''SELECT * FROM reminders 
                       WHERE status = 'pending' 
                       AND kind = 'reminder' 
                       AND due_at IS NOT NULL 
                       AND due_at <= ?
                       ORDER BY due_at''',
                    (before,)
                )
                return [Reminder.from_row(row) for row in cursor.fetchall()]
    
    def advance_repeating(self, reminder: Reminder) -> Optional[Reminder]:
        """Advance a repeating reminder to its next occurrence."""
        if reminder.repeat == 'none':
            return None
        
        if not reminder.due_at:
            return None
        
        try:
            from dateutil.relativedelta import relativedelta
            due = datetime.fromisoformat(reminder.due_at)
            
            if reminder.repeat == 'daily':
                next_due = due + relativedelta(days=1)
            elif reminder.repeat == 'weekdays':
                next_due = due + relativedelta(days=1)
                # Skip weekends
                while next_due.weekday() >= 5:  # 5=Saturday, 6=Sunday
                    next_due += relativedelta(days=1)
            elif reminder.repeat == 'weekly':
                next_due = due + relativedelta(weeks=1)
            else:
                return None
            
            return self.update(reminder.id, due_at=next_due.isoformat())
        except Exception as e:
            logger.error(f"Failed to advance repeating reminder: {e}")
            return None
    
    def mark_done(self, reminder_id: int) -> Optional[Reminder]:
        """Mark a reminder as done."""
        reminder = self.get(reminder_id)
        if not reminder:
            return None
        
        if reminder.repeat != 'none':
            return self.advance_repeating(reminder)
        else:
            return self.update(reminder_id, status='done')
    
    def snooze(self, reminder_id: int, minutes: int) -> Optional[Reminder]:
        """Snooze a reminder by adding minutes to due_at."""
        reminder = self.get(reminder_id)
        if not reminder or not reminder.due_at:
            return None
        
        try:
            from dateutil.relativedelta import relativedelta
            due = datetime.fromisoformat(reminder.due_at)
            new_due = due + relativedelta(minutes=minutes)
            return self.update(reminder_id, due_at=new_due.isoformat())
        except Exception as e:
            logger.error(f"Failed to snooze reminder: {e}")
            return None


# Global DB instance
_db_instance: Optional[RemindersDB] = None
_db_lock = threading.Lock()


def get_db() -> RemindersDB:
    """Get or create the global database instance."""
    global _db_instance
    with _db_lock:
        if _db_instance is None:
            _db_instance = RemindersDB()
    return _db_instance