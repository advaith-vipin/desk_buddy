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
from typing import Dict, List, Optional, TYPE_CHECKING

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
            return Intent(action="create", raw=text, kind=kind,
                          title=title, due_at=due_at, repeat=repeat)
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
            return "What would you like me to remind you about?"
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
            for r in reminders:
                if target.lower() in r.title.lower():
                    if r.due_at:
                        when = h._speakable_time(r.due_at)
                        return f"'{r.title}' is coming up {when}."
                    return f"'{r.title}' doesn't have a due time yet."
            return f"Hmm, I couldn't find anything matching '{target}'. Want me to list everything?"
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
