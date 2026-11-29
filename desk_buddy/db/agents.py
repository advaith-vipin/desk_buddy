"""Multi-agent reminder/task system for Desk Buddy.

These agents run ONLY when an utterance was already classified as a
reminder/task command (see ``DeskBuddy._is_reminder_command`` in
``desk_buddy/main.py``). Everything else — chit-chat, questions, gibberish —
never reaches them; it goes to the conversational LLM path instead.

Pipeline::

    user text (reminder/task classification)
        │ Agent 1 — IntentAgent.extract()
        │   Figures out WHAT the user wants:
        create it / remove or delete it / update it /
        list them / mark it done, plus the details.
        ▼
    Intent(action, kind/title/due_at/repeat  OR  target/changes)
        │ Agent 2 — MatchAgent.execute()
        │   Matches the intent against the reminders/tasks DB
        │   and DOES what the user said. If nothing matches,
        │   it says so and offers the list instead.
        ▼
    spoken reply
"""

import difflib
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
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
    'reschedule', 'postpone', 'scratch', 'prepone', 'defer',
    'retitle', 'relabel', 'drop', 'discard', 'erase',
    'tick', 'check', 'cross',
)


# Words that carry no identity on their own ("that", "my reminder"): when
# they are ALL the target names and exactly one item is pending, that item
# is the obvious referent.
_PRONOUN_TARGET_WORDS = frozenset({
    'it', 'that', 'this', 'them', 'those', 'they',
    'my', 'the', 'a', 'an', 'one',
    'reminder', 'reminders', 'task', 'tasks',
})


def is_pronoun_only_target(target: str) -> bool:
    """Whether ``target`` names nothing specific ("that", "my reminder")."""
    words = re.findall(r"[a-z']+", (target or '').lower())
    return bool(words) and all(w in _PRONOUN_TARGET_WORDS for w in words)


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
    'today', 'tomorrow', 'yesterday', 'tonight', 'am', 'pm', 'a.m.', 'p.m.',
    'at', 'on', 'for', 'my', 'the', 'a', 'an', 'that', 'this', 'it',
    'reminder', 'reminders', 'task', 'tasks',
}


def parse_time_reference(text: str) -> Optional[Dict]:
    """Find a date/time reference in text: {"date", "weekday", "hour",
    "minute", "daypart", "label"} or None when there is nothing to match on.

    Handles "3pm", "3:30 pm", "15:00", "tomorrow", "today", "tonight",
    "yesterday", weekday names, and dayparts — alone or combined
    ("tomorrow at 3pm", "yesterday at 5pm").
    """
    lowered = text.lower()
    ref: Dict = {'date': None, 'weekday': None, 'hour': None,
                 'minute': None, 'daypart': None}

    if re.search(r'\byesterday\b', lowered):
        ref['date'] = 'yesterday'
    elif re.search(r'\btomorrow\b', lowered):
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
    yesterday = _date.fromordinal(today.toordinal() - 1)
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
        if ref['date'] == 'yesterday' and due.date() != yesterday:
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

    Understands "move X to 4pm / Friday / tomorrow at 5pm",
    "rename X to Y" (including "change X to Y" and combined
    "change X to Y tomorrow at 5pm" for name+date in one go),
    "update the name/date of X to ...", "snooze for 10 minutes"
    and "in 2 hours" so updates still land.
    """
    if action != 'update':
        return {}
    
    lowered = raw.lower().strip()
    
    def _fuzzy_match(query: str, candidates: list, threshold: float = 0.72) -> bool:
        for cand in candidates:
            if difflib.SequenceMatcher(None, query, cand).ratio() >= threshold:
                return True
        return False
    
    # "do it again", "repeat that", "do that again", "try again",
    # "one more time", "again please" -> snooze the last reminder
    repeat_phrases = ['do it again', 'repeat that', 'do that again', 'try again', 'one more time', 'again please', 'do again', 'repeat it', 'try it again']
    if re.search(r'\b(do it again|repeat that|do that again|try again|one more time|again please)\b', lowered, re.IGNORECASE) or _fuzzy_match(lowered, repeat_phrases):
        return {'due_at': _shift_amount(10, 'minutes')}  # default 10 min snooze
    
    # "how about now", "what about now", "now then", "right now" -> set to now
    now_phrases = ['how about now', 'what about now', 'now then', 'right now', 'how bout now', 'what bout now']
    if re.search(r'\b(how about now|what about now|now then|right now)\b', lowered, re.IGNORECASE) or _fuzzy_match(lowered, now_phrases):
        from datetime import datetime
        return {'due_at': datetime.now().isoformat()}
    
    # "reschedule again", "remind me again", "remind me later" -> snooze
    reschedule_phrases = ['reschedule again', 'remind me again', 'remind me later', 'reschedule it', 'remind again']
    if re.search(r'\b(reschedule|remind me) (again|later)\b', lowered, re.IGNORECASE) or _fuzzy_match(lowered, reschedule_phrases):
        return {'due_at': _shift_amount(10, 'minutes')}

    m = re.search(r'\bto\b\s*(.+)$', raw)
    if m:
        after = m.group(1).strip(' ,.')
        # Combined name + date ("change call mom to call dad tomorrow
        # at 5pm"): pull the date out, whatever is left is the new name.
        due = _fallback_due(after)
        leftover = _strip_time_expression(after)
        title = re.sub(r'\b(reminder|task)\b', '', leftover).strip(' ,.')
        # Lazy import: clean_title lives in this module, no cycle.
        try:
            title = clean_title(title)
        except Exception:
            pass
        changes: Dict = {}
        if due:
            changes['due_at'] = due
        if title:
            # Pure date ("move X to Friday") leaves nothing name-like —
            # that is a date-only update, not a rename to "".
            changes['title'] = title
        if changes:
            return changes
        # Nothing usable after "to" — fall through to for/in patterns.
    m = re.search(r'\bfor\s+(\d+)\s*(minutes?|hours?|days?)\b', raw)
    if m:
        return {'due_at': _shift_amount(int(m.group(1)), m.group(2))}
    m = re.search(r'\bin\s+(\d+)\s*(minutes?|hours?|days?)\b', raw)
    if m:
        return {'due_at': _shift_amount(int(m.group(1)), m.group(2))}
    # "push it back an hour" / "bring it forward half an hour" — no digit.
    sign = -1 if re.search(r'\b(forward|prepone|earlier|advance)\b', raw.lower()) else 1
    if re.search(r'\bhalf\s+an?\s*hour\b', raw.lower()):
        return {'due_at': _shift_amount(sign * 30, 'minutes')}
    if re.search(r'\ban?\s+hour\b', raw.lower()):
        return {'due_at': _shift_amount(sign * 60, 'minutes')}
    return {}


def _strip_time_expression(text: str) -> str:
    """Remove the date/time part of ``text`` so a new name remains.

    "call dad tomorrow at 5pm" -> "call dad". Pure dates -> "".
    """
    cleaned = text
    for pattern in (
        r'\b(tomorrow|today)\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)',
        r'\byesterday\b',
        r'\blast\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
        r'\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?',
        r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)',
        r'\b\d{1,2}:\d{2}\b',
        r'\bnext\s+\w+day\b',
        r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
        r'\b(tomorrow|today|tonight)\b',
        r'\b(morning|afternoon|evening|night)\b',
        r'\bin\s+\d+\s+(?:minutes?|hours?|days?)\b',
        r'\bfor\s+\d+\s+(?:minutes?|hours?|days?)\b',
        r'\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b',
        r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?\b',
    ):
        cleaned = re.sub(pattern, ' ', cleaned, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', cleaned).strip(' ,.')


def _fallback_due(expr: str) -> Optional[str]:
    """Turn "4pm", "Friday at 4pm", "tomorrow", "Oct 15" into ISO, or None.

    Past dates never come back past: "yesterday" / "last Friday" roll to
    the same weekday next week, a passed weekday rolls to next week, and
    a recent-past month/day (within 7 days) rolls +7 days so it lands on
    the upcoming matching date instead of firing immediately.
    """
    from dateutil.relativedelta import relativedelta
    from dateutil import parser as date_parser
    now = datetime.now()
    lowered = expr.lower()

    # "last Friday" means the Friday in question — treat it as Friday and
    # let the roll-forward below land it upcoming.
    ref = parse_time_reference(re.sub(r'\blast\b', ' ', expr))
    if ref is not None:
        if ref['weekday'] is not None and ref['hour'] is not None:
            days_ahead = (ref['weekday'] - now.weekday()) % 7
            due = (now + relativedelta(days=days_ahead)).replace(
                hour=ref['hour'], minute=ref['minute'],
                second=0, microsecond=0)
            if due <= now:
                due += relativedelta(days=7)
            return due.isoformat()
        if ref['weekday'] is not None:
            days_ahead = (ref['weekday'] - now.weekday()) % 7 or 7
            return (now + relativedelta(days=days_ahead)).replace(
                hour=9, minute=0, second=0, microsecond=0).isoformat()
        if ref['date'] == 'yesterday':
            # Same weekday next week, keeping any given time of day.
            base = now.date().fromordinal(now.date().toordinal() + 6)
            if ref['hour'] is not None:
                return datetime(base.year, base.month, base.day,
                                ref['hour'], ref['minute']).isoformat()
            hour = {'morning': 9, 'afternoon': 14, 'evening': 19, 'night': 22}.get(
                ref['daypart'], 9)
            return datetime(base.year, base.month, base.day, hour, 0).isoformat()
        if ref['date'] in ('today', 'tomorrow') and ref['hour'] is not None:
            base = now.date() if ref['date'] == 'today' else now.date().fromordinal(
                now.date().toordinal() + 1)
            due = datetime(base.year, base.month, base.day,
                           ref['hour'], ref['minute'])
            if due <= now:
                due += relativedelta(days=1)
            return due.isoformat()
        if ref['hour'] is not None:
            due = now.replace(hour=ref['hour'], minute=ref['minute'],
                              second=0, microsecond=0)
            if due <= now:
                due += relativedelta(days=1)
            return due.isoformat()
        if ref['date'] is not None:
            if ref['date'] == 'tomorrow':
                day = now.date().fromordinal(now.date().toordinal() + 1)
            else:
                day = now.date()
                if ref['daypart'] in ('evening', 'night'):
                    due = now.replace(hour=19 if ref['daypart'] == 'evening' else 22,
                                      minute=0, second=0, microsecond=0)
                    if due > now:
                        return due.isoformat()
            hour = {'morning': 9, 'afternoon': 14, 'evening': 19, 'night': 22}.get(
                ref['daypart'], 9)
            return datetime(day.year, day.month, day.day, hour, 0).isoformat()

    # Relative ("in 2 hours", "for 10 minutes").
    m = re.search(r'\b(?:in|for)\s+(\d+)\s*(minutes?|hours?|days?)\b', lowered)
    if m:
        return _shift_amount(int(m.group(1)), m.group(2))

    # Explicit calendar dates ("october 15", "15 oct", "12/25").
    try:
        default = now.replace(hour=9, minute=0, second=0, microsecond=0)
        parsed = date_parser.parse(expr, fuzzy=True, default=default)
        # Guard: dateutil invents "today" for pure names ("call dad" ->
        # today 9am). Only accept when the text actually names a
        # month/day number.
        if re.search(r'\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|\d{1,2}(?:st|nd|rd|th)?\b.*\b\d|\b\d{1,2}[/-]\d{1,2})\b', lowered):
            if parsed <= now:
                if (now - parsed).days < 7:
                    # Said a day in the last week ("October 5" on the 11th):
                    # they mean the upcoming matching date, i.e. +7 days.
                    parsed += relativedelta(days=7)
                else:
                    # Older date without a year that passed -> next year.
                    try:
                        parsed = parsed.replace(year=parsed.year + 1)
                    except ValueError:
                        pass
            return parsed.isoformat()
    except Exception:
        pass
    return None


def _shift_amount(amount: int, unit: str) -> str:
    """Now plus N minutes/hours/days as ISO (for snooze-style fallbacks)."""
    from dateutil.relativedelta import relativedelta
    unit = unit.lower()
    if unit.startswith('hour'):
        delta = relativedelta(hours=amount)
    elif unit.startswith('day'):
        delta = relativedelta(days=amount)
    else:
        delta = relativedelta(minutes=amount)
    return (datetime.now() + delta).isoformat()


def _llm_due_agrees_with_raw(raw: str, due_iso: str) -> bool:
    """Whether an LLM-computed timestamp matches the date words in ``raw``.

    Catches hallucinated dates ("move it to Monday" -> a Friday
    timestamp): an explicit weekday, clock time, or today/tomorrow in the
    user's words must agree with the timestamp, otherwise it is rejected.
    """
    try:
        parsed = datetime.fromisoformat(due_iso)
    except Exception:
        return False
    lowered = raw.lower()
    for name, idx in _WEEKDAYS.items():
        if re.search(r'\b' + name + r'\b', lowered):
            if parsed.weekday() != idx:
                return False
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
        if (parsed.hour, parsed.minute) != (hour, minute):
            return False
    else:
        m24 = _TIME24_RE.search(lowered)
        if m24 and (parsed.hour, parsed.minute) != (
                int(m24.group(1)), int(m24.group(2))):
            return False
    if re.search(r'\btomorrow\b', lowered):
        if parsed.date() != (datetime.now().date() + timedelta(days=1)):
            return False
    elif re.search(r'\btoday\b', lowered):
        # "today at 5pm" said after 5pm rolls to tomorrow — allow both.
        today = datetime.now().date()
        if parsed.date() not in (today, today + timedelta(days=1)):
            return False
    return True


def sanitize_update_changes(raw: str, changes: Optional[Dict]) -> Dict:
    """Reconcile LLM-extracted update ``changes`` against the raw utterance.

    Small on-device models frequently hallucinate the wrong calendar date
    ("move it to Monday" -> a Friday timestamp). The deterministic parser
    (:func:`fallback_update_changes`) reads the date straight out of the
    user's words, so its ``due_at`` wins whenever it finds one. An LLM-only
    ``due_at`` is kept only when its weekday/clock agrees with what the
    user actually said; otherwise it is dropped and the caller asks for
    the new time instead of storing a random date. Same for the new name:
    the words after "to" win over a hallucinated rename.
    """
    base = dict(changes or {})
    det = fallback_update_changes('update', raw)
    if det.get('due_at'):
        base['due_at'] = det['due_at']
    elif base.get('due_at'):
        if not _llm_due_agrees_with_raw(raw, base['due_at']):
            base.pop('due_at', None)
    if det.get('title'):
        base['title'] = det['title']
    return base


def _shift_now(amount: int, unit: str) -> str:
    """Back-compat alias for :func:`_shift_amount`."""
    return _shift_amount(amount, unit)


def ensure_future_iso(due_at: Optional[str]) -> Optional[str]:
    """Roll a past ISO timestamp forward to its next occurrence.

    Returns the original string when it is already in the future, a
    rolled-forward ISO string when it is in the past (same weekday is
    preserved via +7-day steps; a time earlier today rolls to tomorrow;
    an old month/day without a year rolls to next year), or None when
    ``due_at`` is missing/unparseable — in which case the caller should
    ask the user to repeat the time/date.
    """
    if not due_at:
        return None
    try:
        parsed = datetime.fromisoformat(due_at)
    except Exception:
        return None
    now = datetime.now()
    if parsed > now:
        return due_at
    # Old month/day without a year that passed long ago -> next year.
    if (now - parsed).days >= 7:
        try:
            candidate = parsed.replace(year=parsed.year + 1)
        except ValueError:
            candidate = parsed
        if candidate > now:
            return candidate.isoformat()
        # Still past (e.g. Feb 29) — step a week at a time.
        while candidate <= now:
            from dateutil.relativedelta import relativedelta as _rd
            candidate += _rd(days=7)
        return candidate.isoformat()
    # Recent past: a time earlier today rolls to tomorrow, any other
    # weekday rolls a week at a time so the weekday is preserved
    # ("yesterday" -> same weekday next week, not tomorrow).
    from dateutil.relativedelta import relativedelta as _rd
    if parsed.date() == now.date():
        candidate = parsed + _rd(days=1)
    else:
        candidate = parsed
        while candidate <= now:
            candidate += _rd(days=7)
    return candidate.isoformat()


def infer_update_from_leftover(match_text: str, reminder: Reminder) -> Dict:
    """Salvage a rename and/or new date from text around the matched title.

    For commands without "to" ("move dentist friday", "rename dentist
    tooth doctor"): take what follows the old title — positional, so a
    new name sharing words with the old one ("buy milk" -> "buy oat
    milk") survives. A date in the remainder becomes ``due_at`` (past
    dates roll forward via :func:`_fallback_due`); otherwise the
    remainder becomes the new title. Returns {} when nothing usable
    remains.
    """
    lowered = match_text.lower()
    title_lower = reminder.title.lower()
    after = ""
    pos = lowered.find(title_lower)
    if pos != -1:
        after = match_text[pos + len(title_lower):]
    else:
        # Title words scattered — cut after the earliest title word.
        best = None
        for w in re.findall(r"[a-z']+", title_lower):
            q = lowered.find(w)
            if q != -1 and (best is None or q < best[0]):
                best = (q, w)
        if best is not None:
            after = match_text[best[0] + len(best[1]):]
    after = re.sub(r'^\s*to\b\s*', '', after.strip(' ,.')).strip()
    if not after:
        return {}
    changes: Dict = {}
    due = _fallback_due(after)
    if due:
        changes['due_at'] = due
    title = clean_title(_strip_time_expression(after))
    if title:
        changes['title'] = title
    return changes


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

# Leading answer scaffolding ("it's called X", "my reminder is X",
# "call it X") — stripped before anything else so only the name remains.
_ANSWER_LEAD_RES = [
    re.compile(r"^(?:yeah|yes|yep|yup|sure|okay|ok|alright|well|so|um|uh|uhm|er|ah|like|just|actually)[\s,]+", re.IGNORECASE),
    re.compile(r"^(?:it'?s|it\s+is|that'?s|that\s+is|this\s+is)\s+(?:called|named|about|for)\b[\s,]*", re.IGNORECASE),
    re.compile(r"^(?:my\s+(?:reminder|task)(?:'s)?(?:\s+name)?(?:\s+is)?|the\s+name(?:\s+is)?|call\s+it|name\s+it|reminder\s+is|task\s+is)\b[\s,]*", re.IGNORECASE),
    re.compile(r"^(?:it|its|that|this)\b[\s,]+", re.IGNORECASE),
]

# Trailing chatter after the name ("buy milk, that's it", "call mom please
# do X", "buy milk oh and also..."). Anything from the marker on is dropped
# so only the name reaches the DB. Bare "and" is NOT cut ("milk and eggs").
_TRAILING_CUT_RES = [
    re.compile(r"\bthat'?s\s+(it|all|about\s+it|everything)\b", re.IGNORECASE),
    re.compile(r"\bthat\s+is\s+(it|all)\b", re.IGNORECASE),
    re.compile(r"\b(thanks|thank\s+you)\b", re.IGNORECASE),
    re.compile(r"\bplease\b", re.IGNORECASE),
    re.compile(r"\bby\s+the\s+way\b", re.IGNORECASE),
    re.compile(r"\band\s+(also|then|can\s+you|could\s+you|will\s+you|would\s+you|please)\b", re.IGNORECASE),
    re.compile(r"\balso\s+(remind|add|can|could|please)\b", re.IGNORECASE),
    re.compile(r"\b(and\s+remind|and\s+add)\b", re.IGNORECASE),
    re.compile(r"\b(oh|anyway|actually|also)\b", re.IGNORECASE),
    re.compile(r"\bthen\b", re.IGNORECASE),
    re.compile(r"\b(yeah|yep|yes|okay|ok|alright|sure)\b", re.IGNORECASE),
]


def _strip_answer_lead(text: str) -> str:
    """Strip "it's called / my reminder is / call it" style prefixes."""
    for _ in range(5):
        changed = False
        for rx in _ANSWER_LEAD_RES:
            cleaned = rx.sub('', text).strip(' ,.')
            if cleaned != text:
                text = cleaned
                changed = True
                break
        if not changed:
            break
    return text.strip(' ,.')


def _truncate_trailing_chatter(text: str) -> str:
    """Keep only the name: cut anything after trailing-chatter markers.

    "buy milk, that's it" -> "buy milk". "call mom yeah do X" -> "call mom".
    Returns the original text when no marker (or only empty prefix) is found.
    """
    if not text:
        return text
    # First sentence only: "buy milk. remind me tomorrow" -> "buy milk".
    first = re.split(r'[.!?;]+', text)[0].strip()
    if first:
        text = first
    earliest = None
    for rx in _TRAILING_CUT_RES:
        m = rx.search(text)
        if m and m.start() > 0:
            if earliest is None or m.start() < earliest:
                earliest = m.start()
    if earliest is not None:
        prefix = text[:earliest].strip(' ,.')
        if prefix:
            return prefix
    return text

# Redundant when they ride along with real words ("dentist reminder").
# If the whole title is one of these, there is no name at all.
_TITLE_NOISE_NOUNS = {
    'reminder', 'reminders', 'task', 'tasks', 'todo', 'todos',
    'to-do', 'note', 'notes', 'memo', 'memos', 'chore', 'chores',
    'errand', 'errands', 'alert', 'alerts', 'notification',
    'notifications', 'ping',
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

    "please buy milk task thanks" -> "buy milk". Anything after the name
    ("buy milk, that's it", "call mom yeah do X") is cut so only the name
    reaches the DB. Returns "" when nothing name-like is left, so the
    caller knows to ask for a name.
    """
    if not raw:
        return ''
    text = re.sub(r'\s+', ' ', raw).strip(' ,.')
    # Answer-style prefixes first ("it's called X" -> "X").
    text = _strip_answer_lead(text)
    # Trailing chatter after the name ("X that's it" -> "X").
    text = _truncate_trailing_chatter(text)
    text = _strip_words(text, _TITLE_LEAD, 'lead')
    text = _strip_words(text, _TITLE_TRAILING, 'trail')
    # One more pass: cutting can expose new scaffolding ("yeah, it's X").
    text = _strip_answer_lead(text)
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
            kind = "reminder" if re.search(r"\b(remind|reminder|notify|alert|ping|nudge|memo|remember|forget)\b", core) else "task"
            title, due_at, repeat = h._parse_create_command(core, kind)
            # Drop words that are never part of a name ("please", "task",
            # "thanks"). Empty means: no name was given — Agent 2 will ask.
            return Intent(action="create", raw=text, kind=kind,
                          title=clean_title(title), due_at=due_at, repeat=repeat)
        # Modify before list: destructive orders ("remove the reminder I
        # have on Sunday") contain list-like words ("the ... reminder ...
        # have") but are deletes/updates, never lookups.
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
        if h._is_list_command(text):
            return Intent(action="list", raw=text)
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
        # Always ask for a name: the create command only stages a half-built
        # reminder (kind/due/repeat + guessed title). The next turn's answer
        # is filtered to just the name before anything reaches the DB.
        h.set_pending_title(kind=intent.kind, due_at=intent.due_at,
                            repeat=intent.repeat,
                            suggested_title=intent.title or None)
        if intent.title and intent.due_at:
            when = h._speakable_time(intent.due_at)
            return random.choice([
                f"I heard '{intent.title}' for {when} — what should I call it?",
                f"Got '{intent.title}' for {when}. What name should I save?",
            ])
        if intent.title:
            return random.choice([
                f"I heard '{intent.title}' — what should I call it?",
                f"Got '{intent.title}'. What name should I save for it?",
            ])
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
        # Wipe-the-list works with or without the LLM — check the raw
        # phrasing (and an LLM "delete all" target) before anything else.
        if h._is_delete_all_command(intent.raw):
            return h._do_delete_all(intent.raw)
        if not intent.mod_action or not intent.target:
            return h._fallback_keyword_match(intent.raw)
        if intent.mod_action == 'delete' and intent.target.strip() in (
                'all', 'everything', 'all reminders', 'all tasks',
                'all of them', 'them all', 'my reminders', 'my tasks'):
            return h._do_delete_all(intent.raw)
        if intent.mod_action == 'update':
            # Never trust an LLM-computed date over the user's own words:
            # the deterministic parse of the raw utterance wins, and a
            # contradicting LLM date is dropped (caller asks instead).
            intent.changes = sanitize_update_changes(
                intent.raw, intent.changes or {})
        pending = h.db.list_pending()
        if not pending:
            return "You don't have any pending reminders or tasks."
        # First: identify by WHEN ("my 3pm reminder", "tomorrow's task").
        # This is instant and exact — no LLM call needed when it fits.
        status, found = resolve_by_time(intent.target, pending)
        if status == 'unique':
            return h._apply_change(found, intent.mod_action, intent.changes)
        if status == 'clarify':
            return h.ask_clarify(found, intent.mod_action, intent.changes)
        # Second: instant keyword/sound-alike match. Skips the MATCH LLM call
        # (a full ~5-20s round-trip on Pi CPU) when the target clearly names
        # one pending item — the common case for "delete X" / "mark X done".
        similar = h._find_similar(intent.target, pending)
        if len(similar) == 1:
            return h._apply_change(similar[0], intent.mod_action, intent.changes)
        # 2+ similar: genuinely ambiguous — fall through to the LLM matcher
        # below, which decides between a confident pick and clarification.
        match_result = h._match_target(intent.target, pending)
        if match_result is None:
            return h._fallback_keyword_match(intent.raw)
        match_id, confidence = match_result
        if match_id is None:
            # "that" / "my reminder" with exactly one pending item is
            # unambiguous — act on it instead of giving up.
            if len(pending) == 1 and is_pronoun_only_target(intent.target):
                return h._apply_change(pending[0], intent.mod_action, intent.changes)
            return "I couldn't find that one. Want me to list your reminders?"
        if confidence == "low":
            matches = h._find_similar(intent.target, pending)
            if len(matches) >= 2:
                return h.ask_clarify(matches, intent.mod_action, intent.changes)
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
