"""Multi-agent reminder/task system for Desk Buddy.

These agents run ONLY when an utterance was already classified as a
reminder/task command (see ``DeskBuddy._is_reminder_command`` in
``desk_buddy/main.py``). Everything else — chit-chat, questions, gibberish —
never reaches them; it goes to the conversational LLM path instead.

Pipeline::

    user text (reminder/task classification)
        │ Agent 1 — IntentAgent.extract()
        │   Figures out WHAT the user wants:
        │   create it / remove or delete it / update it /
        │   list them / mark it done, plus the details.
        ▼
    Intent(action, kind/title/due_at/repeat  OR  target/changes)
        │ Agent 2 — MatchAgent.execute()
        │   Matches the intent against the reminders/tasks DB
        │   and DOES what the user said. If nothing matches,
        │   it says so and offers the list instead.
        ▼
    spoken reply
"""

import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from desk_buddy.db.reminders import Reminder

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids a runtime cycle.
    from desk_buddy.db.handler import ReminderHandler


# Leading small-talk stripped before command detection, so "hey, remind me
# to..." still works but "when you add a reminder..." (a *question about*
# reminders, not an order) is never mistaken for a command.
_FILLER_LEAD = r'(?:hey|okay|ok|so|um|uh|uhm|er|ah|hi|hello|please|thanks|thank you|excuse me|desk buddy|buddy)[\s,]+'
_POLITE_LEAD = r'(?:can you|could you|will you|would you|please)[\s,]+'
_WANT_LEAD = r"(?:i want to|i need to|i'd like to|i would like to|let me|gonna)[\s,]+"


def _strip_lead(text: str) -> str:
    """Remove conversational lead-ins so the real first verb is exposed."""
    for _ in range(5):
        cleaned = re.sub(f'^(?:{_FILLER_LEAD}|{_POLITE_LEAD}|{_WANT_LEAD})+', '', text)
        if cleaned == text:
            break
        text = cleaned
    return text.strip()


# Verbs that can start an update/delete command on their own.
_BARE_COMMAND_VERBS = (
    'delete', 'cancel', 'remove', 'snooze', 'complete', 'finish',
    'mark', 'move', 'change', 'rename', 'update', 'clear',
)


# Exact sentinel the voice loop recognises: when the text turns out not to be
# a real reminder command after all, the loop sends it to chat instead.
NOT_A_COMMAND = "I'm not sure what you want me to do with that reminder."


# --- Date/time references ("my 3pm reminder", "tomorrow") -------------------
# Agent 2 uses these to identify reminders by WHEN, not just by title.

_WEEKDAYS = {
    'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3,
    'friday': 4, 'saturday': 5, 'sunday': 6,
}

# Dayparts mapped to (start_hour, end_hour); end is exclusive, may wrap.
_DAYPARTS = {
    'morning': (5, 12),
    'afternoon': (12, 17),
    'evening': (17, 22),
    'night': (22, 29),  # 22:00 -> 05:00
}

_TIME_RE = re.compile(r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b')
_TIME24_RE = re.compile(r'\b([01]?\d|2[0-3]):([0-5]\d)\b')

_TIME_WORDS = set(_WEEKDAYS) | set(_DAYPARTS) | {
    'today', 'tomorrow', 'tonight', 'am', 'pm', 'a.m.', 'p.m.',
    'at', 'on', 'for', 'my', 'the', 'a', 'an', 'that', 'this', 'it',
    'reminder', 'reminders', 'task', 'tasks',
}


def parse_time_reference(text: str) -> Optional[Dict]:
    """Find a date/time reference in text: {"date", "weekday", "hour",
    "minute", "daypart", "label"} or None when there is nothing to match on.

    Handles "3pm", "3:30 pm", "15:00", "tomorrow", "today", "tonight",
    weekday names, and dayparts — alone or combined ("tomorrow at 3pm").
    """
    lowered = text.lower()
    ref: Dict = {'date': None, 'weekday': None, 'hour': None,
                 'minute': None, 'daypart': None}

    if re.search(r'\btomorrow\b', lowered):
        ref['date'] = 'tomorrow'
    elif re.search(r'\btonight\b', lowered):
        ref['date'] = 'today'
        ref['daypart'] = 'evening'
    elif re.search(r'\btoday\b', lowered):
        ref['date'] = 'today'
    for name, idx in _WEEKDAYS.items():
        if re.search(r'\b' + name + r'\b', lowered):
            ref['weekday'] = idx
            ref['weekday_name'] = name
            break

    m = _TIME_RE.search(lowered)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2) or 0)
        meridiem = m.group(3)
        if hour > 12:  # "13pm" is a slip for 1pm; clamp into range.
            hour = hour % 12 or 12
        if 'p' in meridiem and hour != 12:
            hour += 12
        if 'a' in meridiem and hour == 12:
            hour = 0
        ref['hour'], ref['minute'] = hour, minute
    else:
        m24 = _TIME24_RE.search(lowered)
        if m24:
            ref['hour'], ref['minute'] = int(m24.group(1)), int(m24.group(2))

    for part in _DAYPARTS:
        if re.search(r'\b' + part + r'\b', lowered):
            ref['daypart'] = part
            break

    if all(ref[k] is None for k in ('date', 'weekday', 'hour', 'daypart')):
        return None

    bits = []
    if ref['weekday'] is not None:
        bits.append(ref['weekday_name'].capitalize())
    elif ref['date']:
        bits.append(ref['date'])
    if ref['daypart'] and ref['hour'] is None:
        bits.append(ref['daypart'])
    if ref['hour'] is not None:
        h, mi = ref['hour'], ref['minute']
        suffix = 'AM' if h < 12 else 'PM'
        h12 = h % 12 or 12
        bits.append(f"{h12}:{mi:02d} {suffix}" if mi else f"{h12} {suffix}")
    ref['label'] = ' '.join(bits).replace('AM', 'A M').replace('PM', 'P M')
    return ref


def items_matching_time(ref: Dict, items: List[Reminder]) -> List[Reminder]:
    """Pending items whose due time fits every part of the reference."""
    from datetime import date as _date
    today = _date.today()
    tomorrow = _date.fromordinal(today.toordinal() + 1)
    matched = []
    for item in items:
        if not item.due_at:
            continue
        try:
            due = datetime.fromisoformat(item.due_at)
        except ValueError:
            continue
        if ref['date'] == 'today' and due.date() != today:
            continue
        if ref['date'] == 'tomorrow' and due.date() != tomorrow:
            continue
        if ref['weekday'] is not None and due.weekday() != ref['weekday']:
            continue
        if ref['hour'] is not None and (due.hour, due.minute) != (ref['hour'], ref['minute']):
            continue
        if ref['daypart'] and ref['hour'] is None:
            start, end = _DAYPARTS[ref['daypart']]
            hour = due.hour
            if end <= 24:
                if not (start <= hour < end):
                    continue
            elif not (hour >= start or hour < end - 24):
                continue
        matched.append(item)
    return matched


def _non_time_words(text: str) -> set:
    return {w for w in re.findall(r'[a-z]+', text.lower()) if w not in _TIME_WORDS}


def resolve_by_time(target: str, pending: List[Reminder]
                    ) -> Tuple[str, object]:
    """Identify reminders by a date/time reference in ``target``.

    Returns ('none', None) when there is no usable reference or nothing
    fits, ('unique', reminder) for exactly one fit, ('clarify', [reminders])
    when several fit.
    """
    ref = parse_time_reference(target)
    if ref is None:
        return 'none', None
    candidates = items_matching_time(ref, pending)
    if not candidates:
        return 'none', None
    if len(candidates) == 1:
        return 'unique', candidates[0]
    # Several fit the time — let title words break the tie.
    words = _non_time_words(target)
    if words:
        scored = [(len(words & set(re.findall(r'[a-z]+', c.title.lower()))), c)
                  for c in candidates]
        best = max(s for s, _ in scored)
        winners = [c for s, c in scored if s == best and best > 0]
        if len(winners) == 1:
            return 'unique', winners[0]
    return 'clarify', candidates


def fallback_update_changes(action: Optional[str], raw: str) -> Dict:
    """Build ``changes`` without the LLM (Agent 2 fallback path).

    Understands "move X to 4pm / Friday", "rename X to Y",
    "snooze for 10 minutes" and "in 2 hours" so updates still land.
    """
    if action != 'update':
        return {}
    m = re.search(r'\bto\b\s*(.+)$', raw)
    if m:
        after = m.group(1).strip(' ,.')
        # A time/date after "to" is the new due time...
        due = _fallback_due(after)
        if due:
            return {'due_at': due}
        # ...otherwise it is the new title ("rename X to Y").
        title = re.sub(r'\b(reminder|task)\b', '', after).strip(' ,.')
        if title:
            return {'title': title}
        return {}
    m = re.search(r'\bfor\s+(\d+)\s*(minutes?|hours?)\b', raw)
    if m:
        return {'due_at': _shift_now(int(m.group(1)), m.group(2))}
    m = re.search(r'\bin\s+(\d+)\s*(minutes?|hours?)\b', raw)
    if m:
        return {'due_at': _shift_now(int(m.group(1)), m.group(2))}
    return {}


def _fallback_due(expr: str) -> Optional[str]:
    """Turn "4pm", "Friday", "tomorrow" into an ISO timestamp, or None."""
    from dateutil.relativedelta import relativedelta
    now = datetime.now()
    lowered = expr.lower()
    m = _TIME_RE.search(lowered) or _TIME24_RE.search(lowered)
    if m:
        ref = parse_time_reference(expr)
        if ref and ref['hour'] is not None:
            due = now.replace(hour=ref['hour'], minute=ref['minute'],
                              second=0, microsecond=0)
            if due <= now:
                due += relativedelta(days=1)
            return due.isoformat()
        return None
    if re.search(r'\btomorrow\b', lowered):
        day = now.date().fromordinal(now.date().toordinal() + 1)
        return datetime(day.year, day.month, day.day, 9, 0).isoformat()
    if re.search(r'\btoday\b', lowered):
        return now.replace(hour=9, minute=0, second=0, microsecond=0).isoformat()
    for name, idx in _WEEKDAYS.items():
        if re.search(r'\b' + name + r'\b', lowered):
            days_ahead = (idx - now.weekday()) % 7 or 7
            due = (now + relativedelta(days=days_ahead)).replace(
                hour=9, minute=0, second=0, microsecond=0)
            return due.isoformat()
    return None


def _shift_now(amount: int, unit: str) -> str:
    """Now plus N minutes/hours as ISO (for snooze-style fallbacks)."""
    from dateutil.relativedelta import relativedelta
    unit = unit.lower()
    delta = relativedelta(hours=amount) if unit.startswith('hour') else relativedelta(minutes=amount)
    return (datetime.now() + delta).isoformat()


# --- Title cleanup ("buy milk", not "please buy milk task") -----------------
# Words that are almost never part of a name. Stripped from the edges of a
# title, or dropped outright when they ride along with real words.

_TITLE_LEAD = (
    'please', 'hey', 'um', 'uh', 'uhm', 'er', 'ah', 'so', 'well', 'okay',
    'ok', 'like', 'just', 'actually', 'yeah', 'yes', 'yep', 'no',
    'a', 'an', 'the', 'to', 'for', 'about', 'on', 'of',
    'it is', "it's", 'that is', "that's",
)

_TITLE_TRAILING = (
    'please', 'thanks', 'thank you', 'okay', 'ok',
    'at', 'on', 'for', 'to', 'about', 'and',
)

# Redundant when they ride along with real words ("dentist reminder").
# If the whole title is one of these, there is no name at all.
_TITLE_NOISE_NOUNS = {
    'reminder', 'reminders', 'task', 'tasks', 'todo', 'todos',
    'to-do', 'note', 'notes', 'memo', 'alert',
}

# A title that is only this carries no information — ask for a real name.
_MEANINGLESS_TITLES = _TITLE_NOISE_NOUNS | {
    'it', 'that', 'this', 'there', 'something', 'anything', 'stuff',
    'thing', 'things', 'please', 'hey', 'um', 'uh', 'okay', 'ok',
}


def _strip_words(text: str, words, edge: str) -> str:
    """Repeatedly strip any of ``words`` off the start/end of ``text``."""
    words = sorted(words, key=len, reverse=True)  # longest first ("thank you")
    pattern = r'|'.join(re.escape(w) for w in words)
    for _ in range(5):
        if edge == 'lead':
            cleaned = re.sub(r'^(?:' + pattern + r')\b[\s,]*', '', text,
                             flags=re.IGNORECASE)
        else:
            cleaned = re.sub(r'[\s,]+(?:' + pattern + r')\b[\s.,!?]*$',
                             '', text, flags=re.IGNORECASE)
        if cleaned == text:
            break
        text = cleaned
    return text.strip(' ,.')


def clean_title(raw: Optional[str]) -> str:
    """Reduce a raw title to the name a person would actually call it.

    "please buy milk task thanks" -> "buy milk". Returns "" when nothing
    name-like is left, so the caller knows to ask for a name.
    """
    if not raw:
        return ''
    text = re.sub(r'\s+', ' ', raw).strip(' ,.')
    text = _strip_words(text, _TITLE_LEAD, 'lead')
    text = _strip_words(text, _TITLE_TRAILING, 'trail')
    tokens = text.split()
    kept = [t for t in tokens if t.lower().strip('.,!?') not in _TITLE_NOISE_NOUNS]
    text = ' '.join(kept).strip(' ,.')
    if not text or text.lower().strip('.,!?') in _MEANINGLESS_TITLES:
        return ''
    return text


@dataclass
class Intent:
    """What Agent 1 understood the user to want.

    Only the fields relevant to ``action`` are filled in:
    - ``create``: uses ``kind`` / ``title`` / ``due_at`` / ``repeat``.
    - ``modify`` (update / delete / complete): uses ``mod_action`` /
      ``target`` / ``changes``. When the extractor LLM is down,
      ``mod_action`` is None and Agent 2 falls back to keyword matching.
    - ``list``: optionally carries a ``target`` for "when is my X?" lookups.
    """

    action: str  # 'create' | 'list' | 'modify' | 'unknown'
    raw: str = ""
    kind: str = "task"
    title: Optional[str] = None
    due_at: Optional[str] = None
    repeat: str = "none"
    mod_action: Optional[str] = None  # 'delete' | 'update' | 'complete'
    target: str = ""
    changes: Dict = field(default_factory=dict)


class IntentAgent:
    """Agent 1 — finds the intent of the user's prompt.

    Fast regex fast-path for create/list phrasing, one LLM call to extract
    the action/target/changes for remove / delete / update / done phrasing.
    Never touches the database.
    """

    def __init__(self, handler: "ReminderHandler"):
        self._handler = handler

    def extract(self, text: str) -> Intent:
        """Turn raw (already lowercased) text into an :class:`Intent`."""
        h = self._handler
        if h._is_create_command(text):
            core = _strip_lead(text)
            kind = "reminder" if re.search(r"\b(remind|reminder)\b", core) else "task"
            title, due_at, repeat = h._parse_create_command(core, kind)
            # Drop words that are never part of a name ("please", "task",
            # "thanks"). Empty means: no name was given — Agent 2 will ask.
            return Intent(action="create", raw=text, kind=kind,
                          title=clean_title(title), due_at=due_at, repeat=repeat)
        if h._is_list_command(text):
            return Intent(action="list", raw=text)
        if h._is_update_delete_command(text):
            shortened = h._shorten_request(text)
            if not shortened or not shortened.get("action") or not shortened.get("target"):
                # Extractor LLM down or gave garbage — Agent 2 keyword-matches.
                return Intent(action="modify", raw=text)
            return Intent(
                action="modify",
                raw=text,
                mod_action=shortened.get("action"),
                target=str(shortened.get("target", "")).lower(),
                changes=shortened.get("changes", {}) or {},
            )
        return Intent(action="unknown", raw=text)


class MatchAgent:
    """Agent 2 — matches the intent against the DB and does what the user said.

    Create/list intents execute directly. Modify intents resolve ``target``
    against pending reminders/tasks (LLM match, keyword fallback) and then
    apply the change. Anything that cannot be matched gets an honest,
    human reply — never a silent failure.
    """

    def __init__(self, handler: "ReminderHandler"):
        self._handler = handler

    # -- entry point ------------------------------------------------------
    def execute(self, intent: Intent) -> str:
        """Carry out an :class:`Intent` and return the spoken reply."""
        if intent.action == "create":
            return self._do_create(intent)
        if intent.action == "list":
            return self._do_list(intent.raw)
        if intent.action == "modify":
            return self._do_modify(intent)
        return NOT_A_COMMAND

    # -- create -----------------------------------------------------------
    def _do_create(self, intent: Intent) -> str:
        h = self._handler
        if not intent.title:
            # No name given ("remind me", "remind me at 3pm") — remember the
            # half-built reminder and ask for a name on this turn.
            h.set_pending_title(kind=intent.kind, due_at=intent.due_at,
                                repeat=intent.repeat)
            if intent.due_at:
                when = h._speakable_time(intent.due_at)
                return random.choice([
                    f"Got the time, {when} — what's it for?",
                    f"Okay, for {when}. What should I call it?",
                ])
            return random.choice([
                "What should I call it?",
                "What would you like me to remind you about?",
                "Sure — what's the reminder about?",
            ])
        reminder = h.db.create(kind=intent.kind, title=intent.title,
                               due_at=intent.due_at, repeat=intent.repeat)
        if reminder is None:
            return (f"You're maxed out at {h.db.max_pending} reminders. "
                    "Want me to clear one first?")
        opener = random.choice([
            "Got it",
            "Done",
            "Okay",
            "You're all set",
            "Consider it handled",
        ])
        if intent.due_at:
            when = h._speakable_time(intent.due_at)
            response = f"{opener}! I've added that {intent.kind}, '{intent.title}', for {when}."
        else:
            response = f"{opener}! I've added that {intent.kind}, '{intent.title}'."
        if intent.repeat != "none":
            response += f" It'll repeat {intent.repeat}."
        return response

    # -- list -------------------------------------------------------------
    def _do_list(self, text: str) -> str:
        h = self._handler
        reminders = h.db.list_pending()
        if not reminders:
            return random.choice([
                "You're all clear, nothing pending!",
                "Nothing on your list right now. Enjoy the breather!",
                "No reminders or tasks waiting. Nice!",
            ])
        if "when is my" in text or "what time is my" in text:
            target = (text.replace("when is my", "")
                      .replace("what time is my", "")
                      .replace("reminder", "").strip())
            status, found = resolve_by_time(target, reminders)
            if status == 'unique':
                if found.due_at:
                    when = h._speakable_time(found.due_at)
                    return f"'{found.title}' is coming up {when}."
                return f"'{found.title}' doesn't have a due time yet."
            if status == 'clarify':
                options = " or ".join(f"'{m.title}'" for m in found[:3])
                return f"Do you mean {options}?"
            for r in reminders:
                if target.lower() in r.title.lower():
                    if r.due_at:
                        when = h._speakable_time(r.due_at)
                        return f"'{r.title}' is coming up {when}."
                    return f"'{r.title}' doesn't have a due time yet."
            return f"Hmm, I couldn't find anything matching '{target}'. Want me to list everything?"
        ref = parse_time_reference(text)
        if ref is not None:
            due = items_matching_time(ref, reminders)
            if not due:
                return f"Nothing due {ref['label']}."
            lines = [f"Here's what's due {ref['label']}:"]
            for r in due:
                when = h._speakable_time(r.due_at) if r.due_at else "no due time"
                lines.append(f"  {r.id}: {r.title} ({r.kind}, {when})")
            return "\n".join(lines)
        by_kind: Dict[str, List[Reminder]] = {}
        for r in reminders:
            by_kind.setdefault(r.kind, []).append(r)
        if len(reminders) == 1:
            r = reminders[0]
            due_str = f", coming up {h._speakable_time(r.due_at)}" if r.due_at else ""
            return f"You've just got one thing: '{r.title}'{due_str}."
        lines = [random.choice([
            "Here's what's on your plate:",
            "Here's everything you've got pending:",
            "Okay, here's your list:",
        ])]
        for kind, items in by_kind.items():
            lines.append(f"\n{kind.capitalize()}s:")
            for r in items:
                due_str = f" (due {h._speakable_time(r.due_at)})" if r.due_at else ""
                repeat_str = f" [{r.repeat}]" if r.repeat != "none" else ""
                lines.append(f"  {r.id}: {r.title}{due_str}{repeat_str}")
        return "\n".join(lines)

    # -- modify (update / delete / complete) -------------------------------
    def _do_modify(self, intent: Intent) -> str:
        h = self._handler
        if not intent.mod_action or not intent.target:
            return h._fallback_keyword_match(intent.raw)
        pending = h.db.list_pending()
        if not pending:
            return "You don't have any pending reminders or tasks."
        # First: identify by WHEN ("my 3pm reminder", "tomorrow's task").
        # This is instant and exact — no LLM call needed when it fits.
        status, found = resolve_by_time(intent.target, pending)
        if status == 'unique':
            return h._apply_change(found, intent.mod_action, intent.changes)
        if status == 'clarify':
            options = " or ".join(f"'{m.title}'" for m in found[:3])
            return f"Do you mean {options}?"
        match_result = h._match_target(intent.target, pending)
        if match_result is None:
            return h._fallback_keyword_match(intent.raw)
        match_id, confidence = match_result
        if match_id is None:
            return "I couldn't find that one. Want me to list your reminders?"
        if confidence == "low":
            matches = h._find_similar(intent.target, pending)
            if len(matches) >= 2:
                options = " or ".join(f"'{m.title}'" for m in matches[:3])
                return f"Do you mean {options}?"
            return "I'm not sure which one you mean. Want me to list your reminders?"
        reminder = h.db.get(match_id)
        if not reminder or reminder.status != "pending":
            return "I couldn't find that reminder."
        return h._apply_change(reminder, intent.mod_action, intent.changes)


class ReminderOrchestrator:
    """Runs the two agents in order. Reminder/task classifications only."""

    def __init__(self, handler: "ReminderHandler"):
        self.intent_agent = IntentAgent(handler)
        self.match_agent = MatchAgent(handler)

    def run(self, text: str) -> str:
        """Agent 1 extracts the intent, Agent 2 matches it and acts."""
        intent = self.intent_agent.extract(text)
        return self.match_agent.execute(intent)
