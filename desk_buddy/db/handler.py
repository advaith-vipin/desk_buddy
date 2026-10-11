"""Reminder command handler with natural language processing."""
import random
import re
from datetime import datetime
from typing import Optional, List, Tuple, Dict, Any
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta
from desk_buddy.db.reminders import get_db, Reminder
from desk_buddy.llm.engine import get_llm
from desk_buddy.utils.logging import logger
from desk_buddy.db.agents import (
    ReminderOrchestrator,
    NOT_A_COMMAND,
    _WEEKDAYS,
    _strip_lead,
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
- due_at MUST be after Current time above: derive its date from Current time, never copy the 2024 year from the examples below.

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
        # Reminder waiting for a one-time yes/no answer (see provide_title).
        self._pending_one_time: Optional[Dict[str, Any]] = None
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

    # --- Pending title: every create asks for a name next turn ------------
    # Bare affirmations / confirmations of the guessed name ("yes", "yeah
    # that's it"). When the answer carries no name but confirms the guess,
    # the guess itself becomes the title.
    _TITLE_CONFIRM_PHRASES = (
        "that's it", "thats it", "that is it", "that's all", "thats all",
        "that is all", "that's right", "that's good", "that's perfect",
        "sounds good",
    )
    _TITLE_CONFIRM_AFFIRM = frozenset({
        'yes', 'yeah', 'yep', 'yup', 'sure', 'okay', 'ok', 'alright',
        'correct', 'right', 'exactly', 'perfect', 'good', 'great',
    })
    _TITLE_CONFIRM_FILLER = frozenset({
        'that', "that's", 'thats', 'that’s', 'it', 'is', "it's", 'its',
        'this', 'so', 'well', 'please', 'thanks', 'thank', 'you',
        'um', 'uh', 'uhm', 'er', 'ah', 'sounds',
    })

    @classmethod
    def _is_title_confirm(cls, raw: str) -> bool:
        """Whether ``raw`` only confirms the guessed name (no new name)."""
        lowered = re.sub(r'\s+', ' ', raw.strip().lower()).strip(' ,.')
        if not lowered:
            return False
        if lowered in cls._TITLE_CONFIRM_PHRASES:
            return True
        words = re.findall(r"[a-z']+", lowered)
        if not words:
            return False
        allowed = cls._TITLE_CONFIRM_AFFIRM | cls._TITLE_CONFIRM_FILLER
        if any(w in cls._TITLE_CONFIRM_AFFIRM for w in words) and all(w in allowed for w in words):
            return True
        return False

    def set_pending_title(self, kind: str = 'task',
                          due_at: Optional[str] = None,
                          repeat: str = 'none',
                          suggested_title: Optional[str] = None) -> None:
        """Hold a half-built reminder until the user names it."""
        self._pending_title = {'kind': kind, 'due_at': due_at,
                               'repeat': repeat,
                               'suggested_title': suggested_title}

    def has_pending_title(self) -> bool:
        """Whether we are waiting on the user to name a reminder."""
        return self._pending_title is not None

    def clear_pending_title(self) -> None:
        """Drop the half-built reminder (user moved on to something else)."""
        self._pending_title = None

    def is_title_cancel(self, text: str) -> bool:
        """Check for 'never mind' style answers to the name question.

        Matched as a whole utterance so names like "bus stop" or "cancel
        appointment" don't accidentally abort — only a bare abort does.
        """
        lowered = re.sub(r'\s+', ' ', text.strip().lower()).strip(' ,.')
        if not lowered:
            return False
        return bool(re.match(
            r'^(please\s+)?(cancel(\s+(that|it|this|everything))?|'
            r'never\s?mind|forget(\s+it|\s+about\s+it)?|'
            r'abort|stop|actually\s+no|no\s+wait)\s*[.,!]*$',
            lowered,
        ))

    def cancel_pending_title(self) -> str:
        """Abort the half-built reminder."""
        self._pending_title = None
        return random.choice([
            "Okay, forget it.",
            "No problem, dropped it.",
        ])

    # --- Pending one-time: every timed reminder asks if it is one-time -----
    _ONE_TIME_YES = frozenset({
        'yes', 'yeah', 'yep', 'yup', 'sure', 'yuppers', 'okay', 'ok',
        'please', 'do', 'definitely', 'absolutely', 'ofcourse',
        'course', 'right', 'correct', 'exactly', 'delete', 'remove',
        'onetime', 'once',
    })
    _ONE_TIME_NO = frozenset({
        'no', 'nope', 'nah', 'not', 'never', 'keep', 'dont',
        "don't", 'recurring', 'repeat', 'repeating',
    })

    def has_pending_one_time(self) -> bool:
        """Whether we are waiting on a one-time yes/no answer."""
        return self._pending_one_time is not None

    def clear_pending_one_time(self) -> None:
        """Drop the one-time question (user moved on; reminder is kept)."""
        self._pending_one_time = None

    def cancel_pending_one_time(self) -> str:
        """Abort the one-time question but keep the reminder."""
        self._pending_one_time = None
        return random.choice([
            "Okay, I'll keep it on your list.",
            "No problem, I'll keep it.",
        ])

    @staticmethod
    def _parse_one_time_answer(text: str) -> Optional[bool]:
        """Parse a yes/no answer: True=yes, False=no, None=unclear."""
        lowered = re.sub(r'\s+', ' ', text.strip().lower()).strip(' ,.?!')
        if not lowered:
            return None
        words = set(re.findall(r"[a-z']+", lowered))
        if not words:
            return None
        # Explicit "one time" / "one-time" phrasing wins over single words.
        if re.search(r'\bone[\s\-]*time\b', lowered):
            if words & {'not', 'no', "don't", 'dont', 'never', 'nope'}:
                return False
            return True
        has_yes = bool(words & ReminderHandler._ONE_TIME_YES)
        has_no = bool(words & ReminderHandler._ONE_TIME_NO)
        if has_yes and not has_no:
            return True
        if has_no and not has_yes:
            return False
        return None

    def answer_one_time(self, text: str) -> str:
        """Handle the user's yes/no to 'Is this a one-time reminder?'.

        Yes -> flag one_time=1 (scheduler deletes it after it fires).
        No  -> keep one_time=0 (it stays as done after it fires).
        """
        pending = self._pending_one_time or {}
        reminder_id = pending.get('id')
        title = pending.get('title', 'it')
        reminder = self.db.get(reminder_id) if reminder_id else None
        # Reminder already gone (deleted elsewhere) — just move on.
        if reminder is None:
            self._pending_one_time = None
            return "Okay."

        if self.is_title_cancel(text):
            self._pending_one_time = None
            return self.cancel_pending_one_time()

        answer = self._parse_one_time_answer(text)
        if answer is True:
            # One-time reminders never repeat — force repeat off.
            self.db.update(reminder_id, one_time=1, repeat='none')
            self._pending_one_time = None
            return random.choice([
                f"Got it, '{title}' is one-time — I'll delete it after it goes off.",
                f"Okay, I'll delete '{title}' after it reminds you.",
            ])
        if answer is False:
            self.db.update(reminder_id, one_time=0)
            self._pending_one_time = None
            return random.choice([
                f"Okay, I'll keep '{title}' on your list after it goes off.",
                f"Got it, '{title}' will stay on your list.",
            ])
        return "Just to confirm — is it a one-time reminder? Say yes or no."

    def provide_title(self, text: str) -> str:
        """Fill in the name from the user's answer and create it.

        Only the name reaches the DB: anything the user says after the name
        ("buy milk, that's it", "call mom oh and also...") is filtered out
        by :func:`clean_title`. A repeated time mention is stripped (the
        pending due time wins); when we have no due time yet, one found in
        the answer is kept as the due time instead of polluting the title.
        """
        from desk_buddy.db.agents import clean_title
        raw = text.strip()
        pending = self._pending_title or {}
        kind = pending.get('kind', 'task')
        due_at = pending.get('due_at')
        repeat = pending.get('repeat', 'none')
        suggested = (pending.get('suggested_title') or '').strip()

        # Pull a due time out of the answer when we don't have one yet, and
        # strip time mentions so they don't pollute the stored name.
        answer_text = raw
        found_due: Optional[str] = None
        found_span: Optional[tuple] = None
        for pattern, ptype in (
            (r'\byesterday\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\b((?:this|last|next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\b(tomorrow|today)\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\bat\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2}\s*(?:am|pm|a\.m\.|p\.m\.|))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2})', 'time'),
            (r'\b(\d{1,2}\s*(?:am|pm))\b', 'time'),
            (r'\b(yesterday)\b', 'day'),
            (r'\b((?:this|last|next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', 'day'),
            (r'\b(tomorrow|today)\b', 'day'),
            (r'\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b', 'date'),
            (r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?\b', 'date'),
            (r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b', 'date'),
            (r'\b(in\s+\d+\s+(?:minutes?|hours?|days?))\b', 'relative'),
        ):
            m = re.search(pattern, answer_text, re.IGNORECASE)
            if m:
                try:
                    found_due = self._parse_time_expression(
                        m.group(1) if ptype == 'time' else m.group(0), ptype)
                except Exception:
                    found_due = None
                found_span = (m.start(), m.end())
                break
        if found_span is not None:
            without_time = (answer_text[:found_span[0]] + ' ' + answer_text[found_span[1]:])
            without_time = re.sub(r'\s+', ' ', without_time).strip(' ,.')
            # Only drop the time words when something name-like remains;
            # otherwise keep the raw text so clean_title can still ask again.
            if clean_title(without_time):
                answer_text = without_time
                if not due_at and found_due:
                    due_at = found_due

        title = clean_title(answer_text)
        if not title:
            # "Yeah, that's it" / "yes" confirms the guessed name.
            if suggested and clean_title(suggested) and self._is_title_confirm(raw):
                title = clean_title(suggested)
            else:
                # Still nothing name-like ("it", "please") — ask once more.
                return random.choice([
                    "Hmm, I need a real name for it — what should I call it?",
                    "Sorry, what should I call it?",
                ])
        self._pending_title = None
        reminder = self.db.create(kind=kind, title=title,
                                  due_at=due_at, repeat=repeat)
        if reminder is None:
            return (f"You're maxed out at {self.db.max_pending} reminders. "
                    "Want me to clear one first?")
        opener = random.choice([
            "Got it",
            "Done",
            "Okay",
            "You're all set",
            "Consider it handled",
        ])
        if due_at:
            when = _speakable_time(due_at)
            response = f"{opener}! I've added that {kind}, '{title}', for {when}."
        else:
            response = f"{opener}! I've added that {kind}, '{title}'."
        if repeat != "none":
            response += f" It'll repeat {repeat}."
            return response
        # Timed reminders ask the one-time question next turn; the
        # scheduler deletes one-time reminders after they fire.
        if kind == 'reminder' and due_at:
            self._pending_one_time = {'id': reminder.id, 'title': title,
                                      'kind': kind}
            response += " Is this a one-time reminder?"
            return response
        return response
    
    def _is_create_command(self, text: str) -> bool:
        # Polite requests end with '?' ("can you remind me to call mom?") —
        # those ARE orders. Only list-like inquiries ("remind me what my
        # reminders are") and about-statements are excluded, via the guards
        # below and start-anchored heads (so "when you add a reminder..."
        # never matches).
        # A listing question ("remind me what my reminders are") is not a
        # create order even though it starts with "remind me".
        if re.search(r'\b(what are my|what my|list my|show (my|me)|tell me (my|what)|what (do i|have i)|do i have)\b', text):
            return False
        # "remind me again in 10 minutes" is a snooze, not a create.
        if re.search(r'\bremind me (later|again)\b.*\b(in|for|\d|minute|hour|day)\b', text):
            return False
        core = _strip_lead(text)
        create_heads = [
            r'(remind me to|add a reminder to|create a reminder)\b',
            r'(add a task to|create a task|task to)\b',
            r'(set a reminder)\b',
            r'remind me\b',
            r'(notify me|alert me|ping me|nudge me)\b',
            r'(don\'t|dont|do not) forget to\b',
            r'remember to\b',
            r'(note to self|set an alert)\b',
            r'set\b.*\b(reminder|alert|notification)\b',
            r'add\b.*\breminder\b',
            r'add\b.*\b(memo|note|chore|errand|notification)\b',
            r'(create|make|new)\b.*\breminder\b',
            r'(create|make|new)\b.*\b(memo|note|chore|errand|todo|to-?do)\b',
            r'add\b.*\btask\b',
            r'(create|make|new)\b.*\btask\b',
        ]
        return any(re.match(p, core, flags=re.IGNORECASE) for p in create_heads)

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
            r'\b(show|list|display|recap|review)\b.*\b(reminders?|tasks?|to-?dos?|list|agenda)\b',
            r'\bwhat\b.*\b(reminders?|tasks?|to-?dos?)\b',
            r'\b(do i have|have i got|any)\b.*\b(reminders?|tasks?|to-?dos?)\b',
            r'\b(rundown|recap|overview)\b.*\b(my|the)\b.*\b(day|list|tasks?|reminders?|agenda|schedule)\b',
            r'\bwhat\b.*\bmy\b.*\b(agenda|schedule|plans?)\b',
            r'\bmy\b.*\b(agenda)\b',            r'\boverdue\b',
            r'\b(when is my|what time is my)\b',
            r'\bwhat\'s on my\b',
            r'\bwhat is on my\b',
            # Access/see/check phrasings ("can you access my reminders?",
            # "do you know my tasks?", "check my list", "read my reminders").
            # These used to fall through to LLM chat, which hallucinates
            # "I don't have access" — they must hit the DB handler.
            r'\b(access|see|check|know|read|get|fetch|pull up|bring up|look at)\b.*\b(reminders?|tasks?|to-?dos?|list)\b',
            r'\b(tell me|give me|show me|remind me what)\b.*\b(reminders?|tasks?|to-?dos?|list|have|got)\b',
            r'\b(my|the)\b.*\b(reminders?|tasks?)\b.*\b(have|got|are|due)\b',
            r'\b(reminders?|tasks?)\b.*\b(do i|have i|do you have|can you see)\b',
            # Due-date lookups: "what's due tomorrow?", "anything due friday?"
            # (anchored at a question word so "the bill is due..." stays chat).
            r'^(what\'?s|whats|what is|what|which|show|list|do i|have i got|is there|anything|can you|do you|tell me)\b.*\bdue\b',
        ]
        return any(re.search(p, norm) for p in list_patterns)
    
    def _is_update_delete_command(self, text: str) -> bool:
        # Polite requests end with '?' ("can you delete my reminder?") and
        # those ARE orders. Past-tense inquiries ("did you delete my
        # reminder?") don't match any start-anchored pattern below, so no
        # special '?' guard is needed — except bare verbs ("snooze it?"),
        # which match the same as without '?'.
        stripped = text.strip()
        core = _strip_lead(stripped)
        ud_patterns = [
            r'(delete|cancel|remove)\b.*\breminder\b',
            r'(move|change|rename|update|retitle|relabel|defer|prepone)\b.*\breminder\b',
            r'(drop|discard|erase|scratch|forget)\b.*\breminder\b',
            r'(mark.*done|complete|finish)\b.*\b(reminder|task)\b',
            r'(tick|check|cross)\b.*\boff\b.*\b(reminder|task)\b',
            r'(wrap(ped)?\s+up|knock(ed)?\s+(out|off))\b.*\b(reminder|task)\b',
            r'mark\s+.+\s+as\s+done',  # "mark buy milk as done"
            r'snooze\b',
            r'remind me (later|again)\b',
            r'hold off\b',
            r'(clear|clean up)\b.*\b(finished|done|completed)\b',
            # Same verbs with explicit task noun.
            r'(delete|cancel|remove)\b.*\btask\b',
            r'(move|change|rename|update|retitle|relabel|defer|prepone)\b.*\btask\b',
            r'(drop|discard|erase|scratch|forget)\b.*\btask\b',
            # Bare action verbs (no noun): "delete mom", "cancel that", "snooze it",
            # "rename buy milk to oat milk", "reschedule dentist to Friday".
            # Move/change/update/mark need a target word so chat ("move on",
            # "change the subject") stays chat — except an explicit move to a
            # new time ("move dentist to 4pm"), which is unambiguous.
            r'(delete|cancel|remove|snooze|complete|finish|rename|reschedule|postpone|scratch|prepone|defer|retitle)\b',
            r'(tick|check|cross)\b.*\boff\b',
            r'(wrap(ped)?\s+up)\b',
            r'(move|change|update|mark|reschedule|postpone|push|shift|delay|drop|discard|erase)\b.*\b(reminder|task|it|that|this|them)\b',
            r'(move|change|update|reschedule|postpone|push|shift|delay)\b.*\bto\b.*(\d|am\b|pm\b|a\.m\.|p\.m\.|today|tomorrow|yesterday|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|morning|afternoon|evening|night)\b',
            # Name/date updates without a noun: "change call mom to call dad",
            # "rename X to Y", "move X to yesterday", "update the name/date
            # of X". The "to" (or name/date word) makes these unambiguous —
            # bare "change the subject" / "move on" still stays chat.
            r'(rename|change|update|move|retitle|relabel)\b.*\bto\b',
            r'(rename|change|update|retitle)\b.*\b(name|title)\b',
            r'(move|reschedule|postpone|push|shift|delay|defer|prepone)\b.*\b(date|time|due)\b',
            r'(reschedule|postpone|push|shift|delay|defer|prepone)\b.*\bto\b',
            r'push\b.*\bback\b',
            r'bring\b.*\bforward\b',
            r'(mark|complete|finish|finished|completed)\b.*\bdone\b',
            r'.*\boff my list\b',
            r'(i |ive |i\'ve |just )?(finished|completed)\b',
        ]
        return any(re.match(p, core, flags=re.IGNORECASE) for p in ud_patterns)
    
    def _parse_create_command(
        self, text: str, kind: str
    ) -> Tuple[Optional[str], Optional[str], str]:
        """Parse create command to extract title, due_at, and repeat."""
        # Strip command head (longest first; word-boundary so
        # "remind me to" doesn't eat "remind me tomorrow...").
        # Must cover every head _is_create_command accepts (make/new
        # variants included) or leftovers like "make a" leak into the title.
        text = re.sub(
            r"^(please\s+)?((remind|notify|alert|ping|nudge) me(\s+to)?|"
            r"(don't|dont|do not) forget(\s+to)?|remember to|"
            r"note to self|set an alert|set (a )?reminder|"
            r'add (a )?(reminder|memo|note|chore|errand|notification)(\s+to)?|'
            r'create a( new)? (reminder|task|memo|note|chore|errand)|'
            r'make a( new)? (reminder|task|memo|note|chore|errand)|'
            r'new (reminder|task|memo|note|chore|errand)|'
            r'create (reminder|task|memo|note|chore|errand)|'
            r'make (reminder|task|memo|note|chore|errand)|'
            r'add (a )?(task|todo|to-do)(\s+to)?|add task|'
            r'create a new task|'
            r'make a( new)? task|make task|new task|task to)\b\s*',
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
        
        # Try to extract time expressions (day-anchored first so
        # "tomorrow at 9am" doesn't match bare "at 9am" and leak
        # "tomorrow" into the title). Past dates ("yesterday",
        # "last Friday", a passed weekday) roll forward to the upcoming
        # matching date — never the past.
        time_patterns = [
            (r'\byesterday\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\b((?:this|last|next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\b(tomorrow|today)\s+at\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'datetime'),
            (r'\bat\s+(\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2}\s*(?:am|pm|a\.m\.|p\.m\.|))', 'time'),
            (r'\bat\s+(\d{1,2}:\d{2})', 'time'),
            (r'\b(\d{1,2}\s*(?:am|pm))\b', 'time'),
            (r'\b(yesterday)\b', 'day'),
            (r'\b((?:this|last|next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', 'day'),
            (r'\b(tomorrow|today)\b', 'day'),
            (r'\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b', 'date'),
            (r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?\b', 'date'),
            (r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b', 'date'),
            (r'\b(next\s+\w+day)\b', 'day'),  # next monday, etc.
            (r'\b(in\s+\d+\s+(?:minutes?|hours?|days?))\b', 'relative'),
        ]
        
        for pattern, ptype in time_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                # Only 'time' carries the clock in group 1; every other
                # pattern is a whole-match expression (the optional
                # this/last/next prefix may leave group 1 empty/partial).
                time_str = match.group(1) if ptype == 'time' else match.group(0)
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
                # Day-anchored times: dateutil ignores words like "tomorrow",
                # so pin the date ourselves and take only the clock from
                # dateutil. Past dates ("yesterday", a passed weekday) roll
                # forward to the upcoming matching date — never the past.
                parsed_time = date_parser.parse(expr, fuzzy=True).time()
                base = now.date()
                weekday_found = None
                for name, idx in _WEEKDAYS.items():
                    if re.search(r'\b' + name + r'\b', expr):
                        weekday_found = idx
                        break
                if 'tomorrow' in expr:
                    base = base.fromordinal(base.toordinal() + 1)
                elif 'yesterday' in expr:
                    base = base.fromordinal(base.toordinal() + 6)
                elif weekday_found is not None:
                    base = base.fromordinal(
                        base.toordinal() + (weekday_found - now.weekday()) % 7)
                due = datetime.combine(base, parsed_time)
                if due <= now:
                    due += relativedelta(
                        days=7 if (weekday_found is not None or 'yesterday' in expr) else 1)
                return due.isoformat()
            
            elif ptype == 'day':
                if 'yesterday' in expr:
                    day = now.date().fromordinal(now.date().toordinal() + 6)
                    return datetime(day.year, day.month, day.day, 9, 0).isoformat()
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
                    # Bare / this / last / next weekday: next upcoming
                    # matching date, never the past.
                    for name, idx in _WEEKDAYS.items():
                        if re.search(r'\b' + name + r'\b', expr):
                            due = (now + relativedelta(
                                days=(idx - now.weekday()) % 7)).replace(
                                    hour=9, minute=0, second=0, microsecond=0)
                            if due <= now:
                                due += relativedelta(days=7)
                            return due.isoformat()
                    # "next monday" etc.
                    parsed = date_parser.parse(expr, fuzzy=True)
                    if parsed <= now:
                        parsed += relativedelta(weeks=1)
                    return parsed.isoformat()
            
            elif ptype == 'date':
                # Explicit calendar date ("october 15", "15 oct", "12/25").
                default = now.replace(hour=9, minute=0, second=0, microsecond=0)
                parsed = date_parser.parse(expr, fuzzy=True, default=default)
                if parsed <= now:
                    if (now - parsed).days < 7:
                        # Said a day in the last week: they mean the
                        # upcoming matching date, i.e. +7 days.
                        parsed += relativedelta(days=7)
                    else:
                        try:
                            parsed = parsed.replace(year=parsed.year + 1)
                        except ValueError:
                            parsed += relativedelta(days=7)
                return parsed.isoformat()
            
            elif ptype == 'relative':
                # "in 10 minutes", "in 2 hours"
                parsed = date_parser.parse(expr, fuzzy=True)
                return parsed.isoformat()
            
        except Exception as e:
            logger.warning(f"Failed to parse time '{expr}': {e}")
        
        return None
    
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
        target_words = set(re.findall(r"[a-z']+", target_lower))
        scored = []

        for r in pending:
            title_lower = r.title.lower()
            title_words = set(re.findall(r"[a-z']+", title_lower))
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
        from desk_buddy.db.agents import NOT_A_COMMAND, is_pronoun_only_target, resolve_by_time
        pending = self.db.list_pending()
        if not pending:
            return "You don't have any pending reminders or tasks."

        # "clear finished" / "clean up completed" empties the done pile.
        if re.search(r'\b(clear|clean\s*up)\b.*\b(finished|done|completed)\b', text.lower()):
            count = self.db.clear_completed()
            if count:
                return random.choice([
                    f"Done, I cleared {count} finished item{'s' if count != 1 else ''}.",
                    f"Cleared {count} completed item{'s' if count != 1 else ''} off your list.",
                ])
            return "There's nothing finished to clear right now."

        # "don't forget the dentist reminder" means KEEP it, not delete it —
        # hand it to chat instead of the delete path below.
        if re.search(r"don'?t forget|dont forget|do not forget", text.lower()):
            return NOT_A_COMMAND

        # Determine action from keywords
        action = None
        if any(w in text for w in ['delete', 'cancel', 'remove', 'drop', 'discard', 'erase', 'scratch', 'forget']):
            action = 'delete'
        elif any(w in text for w in ['done', 'complete', 'finish', 'mark', 'tick', 'check', 'wrap', 'knock', 'cross']):
            action = 'complete'
        elif any(w in text for w in ['move', 'change', 'rename', 'update', 'snooze', 'reschedule', 'postpone', 'push', 'bring', 'shift', 'delay', 'retitle', 'relabel', 'defer', 'prepone', 'later', 'again', 'hold']):
            action = 'update'
        # "take that off my list" deletes; "tick it off (my list)" completes.
        if re.search(r'\boff my list\b', text.lower()):
            if any(w in text for w in ['tick', 'check', 'cross']):
                action = 'complete'
            else:
                action = 'delete'

        if not action:
            return "Hmm, what do you mean by that?"

        # For "change X to Y" / "move X to <date>", match on the OLD part
        # (before "to") so the new name doesn't vote for the wrong item.
        # Title words win over time words: "defer buy milk to tomorrow"
        # names buy milk even though another item is due tomorrow.
        match_text = text
        if action == 'update':
            parts = re.split(r'\bto\b', text, maxsplit=1)
            if len(parts) == 2 and parts[0].strip():
                match_text = parts[0]
        # Find best match by keyword overlap (punctuation-stripped so a
        # trailing '?' in "delete my reminder about mom?" still matches).
        text_words = set(re.findall(r"[a-z']+", match_text.lower()))
        best_match = None
        best_score = 0

        for r in pending:
            title_words = set(re.findall(r"[a-z']+", r.title.lower()))
            score = len(text_words & title_words)
            if score > best_score:
                best_score = score
                best_match = r

        if best_match and best_score > 0:
            # Genuinely ambiguous ("call" matches "call mom" + "call dad")?
            # A time reference can still break the tie ("move dentist to
            # Friday" with two dentists) — otherwise ask.
            rivals = [r for r in pending if r.id != best_match.id
                      and len(text_words & set(re.findall(r"[a-z']+", r.title.lower()))) >= best_score
                      and best_score > 0]
            if rivals:
                tstatus, tfound = resolve_by_time(text, [best_match] + rivals)
                if tstatus == 'unique':
                    changes = fallback_update_changes(action, text)
                    return self._apply_change(tfound, action, changes)
                options = " or ".join(f"'{m.title}'" for m in [best_match] + rivals[:2])
                return f"Do you mean {options}?"
            changes = fallback_update_changes(action, text)
            return self._apply_change(best_match, action, changes)

        # No title overlap — time-based identity ("my 3pm reminder",
        # "tomorrow's task"): exact and instant.
        status, found = resolve_by_time(text, pending)
        if status == 'unique':
            changes = fallback_update_changes(action, text)
            return self._apply_change(found, action, changes)
        if status == 'clarify':
            options = " or ".join(f"'{m.title}'" for m in found[:3])
            return f"Do you mean {options}?"

        # "that" / "it" / "my reminder" with exactly one pending item is
        # unambiguous — act on it instead of giving up.
        remainder = re.sub(
            r'\b(delete|cancel|cancels|remove|snooze|complete|finish|finished|mark|done|move|change|changes|rename|update|clear|reschedule|postpone|push|bring|shift|delay|retitle|relabel|defer|prepone|scratch|drop|drops|discard|erase|forget|tick|ticks|check|cross|wrap|knock|take|takes|get|gets|put|later|again|hold|remind|reminds|me|in|an|off|back|forward|pushes|list|lists|please|the|a|an|my|that|this|it|them|for|to|by)\b',
            ' ', text.lower(),
        )
        # A bare duration ("snooze it for 10 minutes", "remind me later in
        # an hour") leaves "10 minutes" / "an hour" behind — strip it so
        # pronoun targets still count as pronoun-only.
        remainder = re.sub(r'\b\d+\s*(minutes?|hours?|days?|moments?)\b', ' ', remainder)
        remainder = re.sub(r'\b(?:an?\s+)?(minutes?|hours?|days?|moments?)\b', ' ', remainder)
        remainder = re.sub(r'\b\d{1,2}(?::\d{2})?\s*(am|pm|a\.m\.|p\.m\.)\b', ' ', remainder)
        if is_pronoun_only_target(remainder) or not re.findall(r"[a-z']+", remainder):
            if len(pending) == 1:
                changes = fallback_update_changes(action, text)
                return self._apply_change(pending[0], action, changes)
            # No identifying words ("snooze it for 10 minutes", "remind me
            # again in 10 minutes") with several items — ask which one
            # instead of guessing or dead-ending.
            options = " or ".join(f"'{m.title}'" for m in pending[:3])
            return f"Which one do you mean — {options}?"

        # Broad "change X to Y" with no title overlap and no reminder/task
        # noun is probably chit-chat ("change the subject") — let main.py
        # route it to conversation instead of a dead-end "couldn't find".
        if not re.search(r'\b(remind|reminder|reminders|task|tasks|todo|to-?dos?)\b', text.lower()):
            return NOT_A_COMMAND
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
            # One-time reminders are deleted once done — no done pile buildup.
            if getattr(reminder, 'one_time', 0):
                self.db.delete(reminder.id)
                return random.choice([
                    f"Done, '{reminder.title}' is complete — and since it was one-time, I deleted it.",
                    f"'{reminder.title}' — done and deleted, since it was one-time.",
                ])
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
            if not changes:
                # E.g. bare "snooze it" with no duration and no LLM to infer
                # one — don't pretend something happened.
                return random.choice([
                    "I need a bit more than that — move it to when, or rename it to what?",
                    "What should I change it to — a new time or a new name?",
                ])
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