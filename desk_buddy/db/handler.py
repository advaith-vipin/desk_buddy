"""Reminder command handler with natural language processing."""
import random
import re
import json
from datetime import datetime, time as dt_time
from typing import Optional, List, Tuple, Dict, Any
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
from desk_buddy.db.reminders import get_db, Reminder
from desk_buddy.llm.engine import get_llm
from desk_buddy.utils.logging import logger
from desk_buddy.db.agents import (
    ReminderOrchestrator,
    NOT_A_COMMAND,
    _strip_lead,
    _BARE_COMMAND_VERBS,
    fallback_update_changes,
)


def _speakable_time(due_at: Optional[str]) -> Optional[str]:
    """Format an ISO timestamp the way a person would say it aloud."""
    if not due_at:
        return None
    try:
        dt = datetime.fromisoformat(due_at)
        return dt.strftime('%A at %-I:%M %p').replace('AM', 'A M').replace('PM', 'P M')
    except Exception:
        return due_at


class ReminderHandler:
    """Handles reminder/task commands with natural language parsing."""
    
    # System prompts for LLM (using {{ }} for literal braces in .format())
    SHORTEN_PROMPT = """You are a helper that extracts the action and target from a reminder command.
Return ONLY valid JSON with this exact structure:
{{
  "action": "delete" | "update" | "complete",
  "target": "short description of the item (max 5 words)",
  "changes": {{"title": "...", "due_at": "...", "repeat": "..."}}
}}

Rules:
- action: "delete" for delete/cancel/remove, "update" for move/rename/change/snooze, "complete" for mark done/finish
- target: brief identifier like "call mom", "dentist appointment", "buy milk"
- changes: only include fields that are changing; use ISO 8601 for due_at; repeat values: none/daily/weekdays/weekly

Examples:
"Delete the reminder about Mom" -> {{"action": "delete", "target": "call mom", "changes": {{}}}}
"Move my dentist reminder to 4 PM" -> {{"action": "update", "target": "dentist", "changes": {{"due_at": "2024-01-15T16:00:00"}}}}
"Rename buy milk to buy oat milk" -> {{"action": "update", "target": "buy milk", "changes": {{"title": "buy oat milk"}}}}
"Mark buy milk as done" -> {{"action": "complete", "target": "buy milk", "changes": {{}}}}
"Snooze that for 10 minutes" -> {{"action": "update", "target": "that", "changes": {{"due_at": "2024-01-15T10:10:00"}}}}
"Move my 3pm reminder to 4 PM" -> {{"action": "update", "target": "3pm", "changes": {{"due_at": "2024-01-15T16:00:00"}}}}
"Delete my reminder for tomorrow" -> {{"action": "delete", "target": "tomorrow", "changes": {{}}}}

Current time: {current_time}
User command: {command}
JSON:"""

    MATCH_PROMPT = """You are a helper that matches a target description to a list of reminders.
Return ONLY valid JSON with this exact structure:
{{
  "match_id": 123 | null,
  "confidence": "high" | "low"
}}

Rules:
- match_id: the ID of the best matching reminder, or null if no good match
- confidence: "high" if clearly one match, "low" if ambiguous or uncertain

Target: {target}
Pending reminders (id | title | due_at):
{items_list}

JSON:"""

    def __init__(self):
        self.db = get_db()
        self.llm = get_llm()
        # Half-built reminder waiting for a name (see Agent 2 _do_create).
        self._pending_title: Optional[Dict[str, Any]] = None
        # Multi-agent pipeline. The agents hold this handler and read
        # .db / .llm lazily per call, so test doubles still work.
        self._agents = ReminderOrchestrator(self)

    @staticmethod
    def _speakable_time(due_at):
        """Speakable-time helper exposed for the agents (see module func)."""
        return _speakable_time(due_at)

    def handle_command(self, text: str) -> str:
        """Main entry point: Agent 1 extracts intent, Agent 2 matches & acts."""
        return self._agents.run(text.strip().lower())

    # --- Pending title: user gave no name, we asked, they answer next turn --
    _TITLE_CANCEL_WORDS = (
        'cancel', 'never mind', 'nevermind', 'forget it', 'forget about it',
        'abort', 'stop', 'actually no', 'no wait',
    )

    def set_pending_title(self, kind: str = 'task',
                          due_at: Optional[str] = None,
                          repeat: str = 'none') -> None:
        """Hold a half-built reminder until the user names it."""
        self._pending_title = {'kind': kind, 'due_at': due_at, 'repeat': repeat}

    def has_pending_title(self) -> bool:
        """Whether we are waiting on the user to name a reminder."""
        return self._pending_title is not None

    def clear_pending_title(self) -> None:
        """Drop the half-built reminder (user moved on to something else)."""
        self._pending_title = None

    def is_title_cancel(self, text: str) -> bool:
        """Check for 'never mind' style answers to the name question."""
        lowered = text.lower()
        return any(w in lowered for w in self._TITLE_CANCEL_WORDS)

    def cancel_pending_title(self) -> str:
        """Abort the half-built reminder."""
        self._pending_title = None
        return random.choice([
            "Okay, forget it.",
            "No problem, dropped it.",
        ])

    def provide_title(self, text: str) -> str:
        """Fill in the missing name from the user's answer and create it."""
        from desk_buddy.db.agents import Intent, clean_title
        title = clean_title(text.strip())
        if not title:
            # Still nothing name-like ("it", "please") — ask once more.
            return random.choice([
                "Hmm, I need a real name for it — what should I call it?",
                "Sorry, what should I call it?",
            ])
        pending = self._pending_title or {}
        self._pending_title = None
        intent = Intent(action='create', raw=text.strip().lower(),
                        kind=pending.get('kind', 'task'), title=title,
                        due_at=pending.get('due_at'), repeat=pending.get('repeat', 'none'))
        return self._agents.match_agent._do_create(intent)
    
    def _is_create_command(self, text: str) -> bool:
        # A question about reminders ("when you add a reminder...?") is not
        # an order to create one.
        if text.rstrip().endswith('?'):
            return False
        core = _strip_lead(text)
        create_heads = [
            r'(remind me to|add a reminder to|create a reminder)\b',
            r'(add a task to|create a task|task to)\b',
            r'(set a reminder)\b',
            r'remind me\b',
            r'set\b.*\breminder\b',
            r'add\b.*\breminder\b',
            r'(create|make|new)\b.*\breminder\b',
            r'add\b.*\btask\b',
            r'(create|make|new)\b.*\btask\b',
        ]
        return any(re.match(p, core) for p in create_heads)

    def _is_list_command(self, text: str) -> bool:
        # Normalize STT apostrophe loss: "whats" -> "what's".
        norm = re.sub(r"\bwhats\b", "what's", text)
        list_patterns = [
            r'\b(what are my reminders|list my reminders|show reminders)\b',
            r'\b(what\'s on my list|what is on my list|show my list)\b',
            r'\b(whats on my list)\b',
            r'\b(when is my|what time is my)\b.*\breminder\b',
            r'\b(any reminders|any tasks)\b',
            # Broader natural phrasings (require reminder/task/list noun).
            r'\b(show|list|display)\b.*\b(reminders?|tasks?|to-?dos?|list)\b',
            r'\bwhat\b.*\b(reminders?|tasks?|to-?dos?)\b',
            r'\b(do i have|have i got|any)\b.*\b(reminders?|tasks?|to-?dos?)\b',
            r'\b(when is my|what time is my)\b',
            r'\bwhat\'s on my\b',
            r'\bwhat is on my\b',
            # Due-date lookups: "what's due tomorrow?", "anything due friday?"
            # (anchored at a question word so "the bill is due..." stays chat).
            r'^(what\'?s|whats|what is|what|which|show|list|do i|have i got|is there|anything)\b.*\bdue\b',
        ]
        return any(re.search(p, norm) for p in list_patterns)
    
    def _is_update_delete_command(self, text: str) -> bool:
        stripped = text.strip()
        # "Did you delete my reminder?" is a question, not an order — unless
        # it starts with the command verb itself ("snooze it?").
        if stripped.endswith('?'):
            first = re.split(r'\s+', stripped, maxsplit=1)[0].lower().rstrip('?,.')
            if first not in _BARE_COMMAND_VERBS:
                return False
        core = _strip_lead(stripped)
        ud_patterns = [
            r'(delete|cancel|remove)\b.*\breminder\b',
            r'(move|change|rename|update)\b.*\breminder\b',
            r'(mark.*done|complete|finish)\b.*\b(reminder|task)\b',
            r'mark\s+.+\s+as\s+done',  # "mark buy milk as done"
            r'snooze\b',
            r'(clear|clean up)\b.*\b(finished|done|completed)\b',
            # Same verbs with explicit task noun.
            r'(delete|cancel|remove)\b.*\btask\b',
            r'(move|change|rename|update)\b.*\btask\b',
            # Bare action verbs (no noun): "delete mom", "cancel that", "snooze it",
            # "rename buy milk to oat milk". Move/change/update/mark need a
            # target word so chat ("move on", "change the subject") stays chat.
            r'(delete|cancel|remove|snooze|complete|finish|rename)\b',
            r'(move|change|update|mark)\b.*\b(reminder|task|it|that|this|them)\b',
            r'(mark|complete|finish|finished|completed)\b.*\bdone\b',
            r'(i |ive |i\'ve |just )?(finished|completed)\b',
        ]
        return any(re.match(p, core) for p in ud_patterns)
    
    # --- Create handling (kept for compatibility; agents own the logic) ---

    def _handle_create(self, text: str) -> str:
        """Handle reminder/task creation via the agent pipeline."""
        return self._agents.run(text)
    
    def _parse_create_command(
        self, text: str, kind: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Parse create command to extract title, due_at, and repeat."""
        # Strip command head (longest first; word-boundary so
        # "remind me to" doesn't eat "remind me tomorrow...").
        text = re.sub(
            r'^(please\s+)?(remind me|set a reminder|add a reminder to|add a reminder|'
            r'create a reminder|add a task to|add a task|add task|'
            r'create a task|create task|task to)\b\s*',
            '', text, flags=re.IGNORECASE,
        )
        # Strip leftover leading prepositions ("to call mom", "for 3pm ...").
        for _ in range(3):
            cleaned = re.sub(r'^(to|for|that|about|on)\b\s*', '', text, flags=re.IGNORECASE)
            if cleaned == text:
                break
            text = cleaned
        
        repeat = 'none'
        # Check for repeat patterns
        if re.search(r'\b(every day|daily)\b', text):
            repeat = 'daily'
            text = re.sub(r'\b(every day|daily)\b', '', text)
        elif re.search(r'\b(weekdays|monday through friday|mon-fri)\b', text):
            repeat = 'weekdays'
            text = re.sub(r'\b(weekdays|monday through friday|mon-fri)\b', '', text)
        elif re.search(r'\b(every week|weekly)\b', text):
            repeat = 'weekly'
            text = re.sub(r'\b(every week|weekly)\b', '', text)
        
        # Extract time/date
        due_at = None
        title = text.strip()
        
        # Try to extract time expressions
        time_patterns = [
            (r'\bat\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2}\s*(?:am|pm|a\.m\.|p\.m\.|))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2})', 'time'),
            (r'\b(\d{1,2}\s*(?:am|pm))\b', 'time'),
            (r'\b(tomorrow|today)\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\b(tomorrow|today)\b', 'day'),
            (r'\b(next\s+\w+day)\b', 'day'),  # next monday, etc.
            (r'\b(in\s+\d+\s+(?:minutes?|hours?|days?))\b', 'relative'),
        ]
        
        for pattern, ptype in time_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                time_str = match.group(1)
                # Remove the time expression from title
                title = text[:match.start()] + text[match.end():]
                title = re.sub(r'\s+', ' ', title).strip(' ,.')
                # Clean leading/trailing prepositions left behind
                # ("for to call mom" -> "call mom").
                for _ in range(3):
                    cleaned = re.sub(r'^(to|for|that|about|on|at)\b\s*', '', title, flags=re.IGNORECASE)
                    cleaned = re.sub(r'\s*\b(at|on|for|to)$', '', cleaned, flags=re.IGNORECASE).strip(' ,.')
                    if cleaned == title:
                        break
                    title = cleaned

                due_at = self._parse_time_expression(time_str, ptype)
                break

        # An empty title means no name was given ("remind me at 3pm") — report
        # it as missing so Agent 2 asks, instead of echoing the time back.
        return title.strip() or None, due_at, repeat
    
    def _parse_time_expression(self, expr: str, ptype: str) -> Optional[str]:
        """Parse time expression to ISO 8601."""
        now = datetime.now()
        expr = expr.lower().strip()
        
        try:
            if ptype == 'time':
                # Parse time today
                parsed_time = date_parser.parse(expr, fuzzy=True).time()
                due = datetime.combine(now.date(), parsed_time)
                if due <= now:
                    due += relativedelta(days=1)
                return due.isoformat()
            
            elif ptype == 'datetime':
                # "tomorrow at 3pm" format - handled by dateutil
                parsed = date_parser.parse(expr, fuzzy=True)
                if parsed <= now:
                    parsed += relativedelta(days=1)
                return parsed.isoformat()
            
            elif ptype == 'day':
                if 'tomorrow' in expr:
                    due = now + relativedelta(days=1)
                    due = due.replace(hour=9, minute=0, second=0, microsecond=0)
                    return due.isoformat()
                elif 'today' in expr:
                    due = now.replace(hour=9, minute=0, second=0, microsecond=0)
                    if due <= now:
                        due += relativedelta(days=1)
                    return due.isoformat()
                else:
                    # "next monday" etc.
                    parsed = date_parser.parse(expr, fuzzy=True)
                    if parsed <= now:
                        parsed += relativedelta(weeks=1)
                    return parsed.isoformat()
            
            elif ptype == 'relative':
                # "in 10 minutes", "in 2 hours"
                parsed = date_parser.parse(expr, fuzzy=True)
                return parsed.isoformat()
            
        except Exception as e:
            logger.warning(f"Failed to parse time '{expr}': {e}")
        
        return None
    
    # --- List handling (kept for compatibility; agents own the logic) ---

    def _handle_list(self, text: str) -> str:
        """Handle listing reminders via the agent pipeline."""
        return self._agents.run(text)
    
    # --- Update/Delete handling (kept for compatibility; agents own the logic) ---

    def _handle_update_delete(self, text: str) -> str:
        """Handle update/delete/complete via the agent pipeline."""
        return self._agents.run(text)
    
    def _shorten_request(self, text: str) -> Optional[Dict[str, Any]]:
        """Step A: Use LLM to extract action, target, and changes."""
        if not self.llm.is_available():
            return None
        
        current_time = datetime.now().isoformat()
        prompt = self.SHORTEN_PROMPT.format(current_time=current_time, command=text)
        
        result = self.llm.generate_json(prompt)
        if result and isinstance(result, dict):
            # Validate action
            if result.get('action') in ('delete', 'update', 'complete'):
                return result
        
        return None
    
    def _match_target(self, target: str, pending: List[Reminder]) -> Optional[Tuple[Optional[int], str]]:
        """Step B: Use LLM to match target to pending items."""
        if not self.llm.is_available():
            return None
        
        # Format items list
        items_list = "\n".join(f"{r.id} | {r.title} | {r.due_at or 'no due date'}" for r in pending)
        
        prompt = self.MATCH_PROMPT.format(target=target, items_list=items_list)
        
        result = self.llm.generate_json(prompt)
        if result and isinstance(result, dict):
            match_id = result.get('match_id')
            confidence = result.get('confidence', 'low')
            
            # Validate match_id exists in pending
            if match_id is not None:
                valid_ids = {r.id for r in pending}
                if match_id not in valid_ids:
                    match_id = None
            
            return (match_id, confidence)
        
        return None
    
    def _find_similar(self, target: str, pending: List[Reminder]) -> List[Reminder]:
        """Find reminders similar to target using keyword + sound-alike matching."""
        import difflib
        target_lower = target.lower()
        target_words = set(target_lower.split())
        scored = []
        
        for r in pending:
            title_lower = r.title.lower()
            title_words = set(title_lower.split())
            overlap = len(target_words & title_words)
            # difflib ratio catches garbled / similar-sounding STT errors
            ratio = difflib.SequenceMatcher(None, target_lower, title_lower).ratio()
            score = overlap * 2.0 + ratio
            if overlap > 0 or ratio >= 0.55:
                scored.append((score, r))
        
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored]
    
    def _fallback_keyword_match(self, text: str) -> str:
        """Fallback to simple keyword matching when LLM unavailable."""
        pending = self.db.list_pending()
        if not pending:
            return "You don't have any pending reminders or tasks."
        
        # Determine action from keywords
        action = None
        if any(w in text for w in ['delete', 'cancel', 'remove']):
            action = 'delete'
        elif any(w in text for w in ['done', 'complete', 'finish', 'mark']):
            action = 'complete'
        elif any(w in text for w in ['move', 'change', 'rename', 'update', 'snooze']):
            action = 'update'
        
        if not action:
            return "Hmm, what do you mean by that?"
        
        # Find best match by keyword overlap
        text_words = set(text.lower().split())
        best_match = None
        best_score = 0
        
        for r in pending:
            title_words = set(r.title.lower().split())
            score = len(text_words & title_words)
            if score > best_score:
                best_score = score
                best_match = r
        
        if best_match and best_score > 0:
            changes = fallback_update_changes(action, text)
            return self._apply_change(best_match, action, changes)
        
        return "I couldn't find that one. Want me to list your reminders?"
    
    def _apply_change(self, reminder: Reminder, action: str, changes: Dict[str, Any]) -> str:
        """Apply the change to the reminder."""
        if action == 'delete':
            self.db.delete(reminder.id)
            return random.choice([
                f"Done, I deleted '{reminder.title}'.",
                f"Gone! I deleted '{reminder.title}'.",
                f"Okay, '{reminder.title}' is deleted.",
            ])

        elif action == 'complete':
            updated = self.db.mark_done(reminder.id)
            if updated:
                if updated.repeat != 'none' and updated.due_at:
                    when = _speakable_time(updated.due_at)
                    return f"Nice work! I've marked '{reminder.title}' as done. Next one comes up {when}."
                return random.choice([
                    f"Done, I marked '{reminder.title}' as complete. Nice one!",
                    f"'{reminder.title}' — done! Off your plate.",
                    f"Marked '{reminder.title}' done. Feels good, right?",
                ])
            return "Hmm, something went wrong there."

        elif action == 'update':
            # Handle snooze
            if 'due_at' in changes and changes['due_at'] is not None:
                # If it's a relative snooze, the LLM should have computed absolute time
                pass

            updated = self.db.update(
                reminder.id,
                title=changes.get('title'),
                due_at=changes.get('due_at'),
                repeat=changes.get('repeat'),
            )

            if updated:
                detail = []
                if changes.get('title'):
                    detail.append(f"renamed to '{changes['title']}'")
                if changes.get('due_at'):
                    when = _speakable_time(changes['due_at'])
                    detail.append(f"moved to {when}")
                if changes.get('repeat'):
                    detail.append(f"repeating {changes['repeat']}")
                suffix = (", " + ", ".join(detail)) if detail else ""
                return f"Done, I updated '{reminder.title}'{suffix}."
            return "Hmm, something went wrong there."
        
        return "I'm not sure how to handle that."


# Global handler instance
_handler_instance: Optional[ReminderHandler] = None


def get_reminder_handler() -> ReminderHandler:
    """Get or create the global reminder handler."""
    global _handler_instance
    if _handler_instance is None:
        _handler_instance = ReminderHandler()
    return _handler_instance