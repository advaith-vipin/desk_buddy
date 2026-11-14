"""Conversation Agent — talks to the user and handles reminders/tasks CRUD.

Responsibilities:
  * Chat / general conversation via the LLM (Ollama).
  * Reminder/task CRUD: create, read (list), update, delete, complete, snooze.
  * Clarification flows ("which one?", "one-time?", naming).
  * Web search via SearXNG when the user asks.

Runs in its own thread via the MultiAgentOrchestrator's mic loop. Uses the
shared singletons (db, handler, llm, tts) directly — does NOT create a
DeskBuddy or open its own audio — so the mic never double-opens or crashes.
"""

from __future__ import annotations

import threading
import time
import re
import difflib
import random
from typing import Optional, Callable, List, Tuple
from datetime import datetime, timedelta

from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger
from desk_buddy.db.handler import get_reminder_handler
from desk_buddy.db.reminders import get_db
from desk_buddy.llm.engine import get_llm
from desk_buddy.tts.engine import TTSEngine
from desk_buddy.tools.websearch import get_search
from desk_buddy.db.agents import (
    NOT_A_COMMAND,
    clean_title,
    parse_time_reference,
    items_matching_time,
    resolve_by_time,
    fallback_update_changes,
    sanitize_update_changes,
    infer_update_from_leftover,
    _WEEKDAYS,
    _DAYPARTS,
    _TIME_RE,
    _TIME24_RE,
    is_pronoun_only_target,
)


# ---------------------------------------------------------------------------
# Spoken-style "I didn't understand" replies (mirrors main.py _CONFUSED_PHRASES
# but kept local so this module never imports the heavy DeskBuddy class).
# ---------------------------------------------------------------------------
_CONFUSED_PHRASES = [
    "Sorry, what do you mean?",
    "Hmm, I didn't quite get that. What do you mean?",
    "I'm not sure I follow. What did you mean?",
    "That one went over my head. Could you say it another way?",
    "Sorry, that didn't quite make sense to me. What do you mean?",
]


def confused_response() -> str:
    """Pick a natural 'I didn't understand' reply."""
    return random.choice(_CONFUSED_PHRASES)


# ---------------------------------------------------------------------------
# Known command phrases for fast sound-alike repair (mirrors main.py).
# ---------------------------------------------------------------------------
_KNOWN_COMMAND_PHRASES = [
    "what are my reminders?",
    "what's on my list today?",
    "what is on my list?",
    "remind me to call mom",
    "add a task to buy milk",
    "delete the reminder",
    "mark it as done",
    "move my reminder",
    "what time is it?",
    "what is the date today?",
]


def _speakable_time(due_at: Optional[str]) -> str:
    if not due_at:
        return ""
    try:
        dt = datetime.fromisoformat(due_at)
    except Exception:
        return ""
    today = datetime.now().date()
    if dt.date() == today:
        day = "today"
    elif dt.date() == (today + timedelta(days=1)):
        day = "tomorrow"
    elif dt.date() == (today - timedelta(days=1)):
        day = "yesterday"
    else:
        day = dt.strftime("on %A")
    clock = dt.strftime("%-I:%M %p").replace("AM", "A M").replace("PM", "P M")
    return f"{day} at {clock}"


class ConversationAgent:
    """Conversation + reminders CRUD agent.

    Mirrors DeskBuddy._process_text / _chat_with_llm behavior but is decoupled
    from the audio capture loop. It receives a transcript (text + confidence)
    and returns a spoken response. All reminder CRUD (create/read/update/
    delete/complete/snooze) and general chat work through here.
    """

    def __init__(self, on_speak: Optional[Callable[[str], None]] = None):
        self.on_speak = on_speak

        # Lazy-imported heavy bits so construction is instant.
        self._db = None
        self._handler = None
        self._llm = None
        self._tts = None
        self._search = None
        self._initialized = False
        self._init_lock = threading.Lock()

        # Conversation state for clarification flows.
        self._awaiting_clarification = False
        self._clarification_context: Optional[dict] = None

        # History for context (compact).
        self._history: list[tuple[str, str]] = []

    # ---------------------------------------------------------------- init ---
    def _ensure(self) -> None:
        """Lazy-initialize shared singletons once."""
        with self._init_lock:
            if self._initialized:
                return
            self._db = get_db()
            self._handler = get_reminder_handler()
            self._llm = get_llm()
            self._tts = TTSEngine()
            self._search = get_search()
            try:
                self._llm.initialize()
            except Exception as e:
                logger.warning(f"ConversationAgent LLM init: {e}")
            try:
                self._tts.initialize()
            except Exception as e:
                logger.warning(f"ConversationAgent TTS init: {e}")
            self._initialized = True
            logger.info("ConversationAgent initialized (DB + LLM + TTS ready)")

    # ---------------------------------------------------------------- speak --
    def speak(self, text: str) -> None:
        """Speak text via TTS (non-blocking, runs in its own thread)."""
        if not text:
            return
        self._ensure()
        threading.Thread(target=self._tts.speak, args=(text,), daemon=True).start()

    # ---------------------------------------------------------------- input --
    def handle_text(self, text: str, confidence: float = 1.0) -> str:
        """Process a transcript and return a spoken response.

        Single entry point for anything the user says. Routes reminder/task
        commands to the CRUD handler and everything else to the conversational
        LLM.
        """
        self._ensure()
        handler = self._handler
        if handler is None:
            return "My conversation engine isn't ready yet."

        # Clarification / pending-flow states first.
        if self._awaiting_clarification and self._clarification_context:
            return self._handle_clarification(text)

        if handler.has_pending_clarify():
            if handler.is_title_cancel(text):
                return handler.cancel_pending_clarify()
            if self._is_reminder_command(text):
                handler.clear_pending_clarify()
            else:
                intent = self._classify_intent(text, confidence)
                if intent == 'question':
                    return self._chat(text, 'question')
                response = handler.answer_clarify(text)
                if handler.has_pending_clarify():
                    return response
                self._remember(text, response)
                return response

        if handler.has_pending_update_value():
            if handler.is_title_cancel(text):
                handler.clear_pending_update_value()
                return "Okay, forget it."
            if self._is_reminder_command(text):
                handler.clear_pending_update_value()
            else:
                intent = self._classify_intent(text, confidence)
                if intent == 'question':
                    return self._chat(text, 'question')
                response = handler.answer_update_value(text)
                if handler.has_pending_update_value():
                    return response
                self._remember(text, response)
                return response

        if handler.has_pending_one_time():
            if handler.is_title_cancel(text):
                return handler.cancel_pending_one_time()
            if self._is_reminder_command(text):
                handler.clear_pending_one_time()
            else:
                intent = self._classify_intent(text, confidence)
                if intent == 'question':
                    return self._chat(text, 'question')
                response = handler.answer_one_time(text)
                if handler.has_pending_one_time():
                    return response
                self._remember(text, response)
                return response

        if handler.has_pending_title():
            if handler.is_title_cancel(text):
                return handler.cancel_pending_title()
            if self._is_reminder_command(text):
                handler.clear_pending_title()
            else:
                intent = self._classify_intent(text, confidence)
                if intent == 'question':
                    return self._chat(text, 'question')
                response = handler.provide_title(text)
                self._remember(text, response)
                return response

        # Main classification.
        intent = self._classify_intent(text, confidence)

        if intent == 'reminder_task':
            response = handler.handle_command(text)
            if response == NOT_A_COMMAND:
                return self._chat(text, 'conversation')
            self._remember(text, response)
            return response

        if intent == 'nonsense':
            repaired = self._repair_garbled_text(text, confidence)
            if repaired and repaired.lower() != text.lower():
                return self.handle_text(repaired, confidence)
            return confused_response()

        # Anything mentioning reminders/tasks/due goes to the DB handler first.
        if re.search(r'\b(remind|reminder|task|todo|to-do|due)\b', text, re.IGNORECASE):
            try:
                hr = handler.handle_command(text)
            except Exception:
                hr = NOT_A_COMMAND
            if hr is not None and hr != NOT_A_COMMAND:
                self._remember(text, hr)
                return hr

        if self._is_search_command(text):
            response = self._search_and_answer(text)
            self._remember(text, response)
            return response

        return self._chat(text, intent)

    # ---------------------------------------------------------------- chat ---
    def _chat(self, text: str, intent: str = 'conversation') -> str:
        """General conversation via the LLM (Ollama)."""
        self._ensure()
        if not self._llm.is_available():
            return "My language model isn't available right now."

        now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
        task_list = "Not asked — do not mention tasks."

        # Only include the task list when the user is asking about reminders
        # or tasks. Otherwise the LLM shouldn't see them at all.
        task_related = bool(
            re.search(r'\b(remind|reminder|task|todo|to-do|due|list|what\'s on|show me)\b', text, re.IGNORECASE)
        )
        if task_related:
            try:
                pending = self._db.list_pending()
            except Exception:
                pending = []
            if pending:
                task_lines = []
                for r in pending[:10]:
                    line = f"- {r.title} ({r.kind})"
                    if r.due_at:
                        line += f" due {r.due_at}"
                    task_lines.append(line)
                if len(pending) > 10:
                    task_lines.append(f"(+{len(pending) - 10} more)")
                task_list = "\n".join(task_lines)
            else:
                task_list = "(none)"
        else:
            task_list = "Not asked — do not mention tasks."

        if self._history:
            history = "\n".join(
                f"User: {u}\nDesk Buddy: {a}" for u, a in self._history[-2:]
            )
        else:
            history = "(none)"

        system_prompt = (
            "You are Desk Buddy. Answer the user's question directly and "
            "straightforwardly. Give a clear, concise answer with no fluff, no "
            "throat-clearing, and no markdown formatting. Do not say 'Great "
            "question', 'Sure, I can help', or 'As an AI'. Just answer. "
            "Keep it to 1-3 short sentences. Everything is spoken aloud, so no "
            "lists, emojis, or symbols. Say times conversationally "
            "('half past three', not '15:30'). If you don't know, say so briefly. "
            "Only mention tasks/reminders when the user asks about them. "
            "When updating a reminder/task, only change the specific field the "
            "user names (time OR name OR repeat) — never reset or clear other "
            "fields. Updates persist until the user explicitly changes them again. "
            f"Now: {now}. Tasks: {task_list} History: {history} Type: {intent}."
        )

        try:
            response = self._llm.generate(
                [{"role": "user", "content": text}],
                system_prompt=system_prompt,
            )
        except Exception as e:
            logger.error(f"ConversationAgent chat failed: {e}")
            return confused_response()

        if response:
            response = response.strip()
            self._remember(text, response)
            return response
        return confused_response()

    def _handle_clarification(self, text: str) -> str:
        """Resolve a pending 'which one?' question."""
        context = self._clarification_context or {}
        self._awaiting_clarification = False
        self._clarification_context = None
        options = context.get('options', [])
        text_lower = text.lower()
        chosen = None
        for opt in options:
            if opt.lower() in text_lower:
                chosen = opt
                break
        if chosen:
            return f"Okay, working with '{chosen}'."
        return confused_response()

    def _remember(self, user_text: str, assistant_text: str) -> None:
        self._history.append((user_text, assistant_text))
        if len(self._history) > 6:
            self._history = self._history[-6:]

    # ------------------------------------------------------------------ intent
    def _classify_intent(self, text: str, confidence: float = 1.0) -> str:
        """Classify input as reminder_task, conversation, question, or nonsense."""
        lowered = text.strip().lower()
        words = lowered.split()

        if not lowered or len(lowered) < 2:
            return 'nonsense'
        if confidence < 0.35 and len(words) <= 2:
            return 'nonsense'
        letters = re.sub(r'[^a-z]', '', lowered)
        if letters and len(letters) >= 4:
            vowels = sum(1 for ch in letters if ch in 'aeiou')
            if vowels == 0:
                return 'nonsense'

        if self._is_reminder_command(text):
            return 'reminder_task'

        if lowered.endswith('?'):
            return 'question'
        question_starts = (
            'who ', 'what ', 'when ', 'where ', 'why ', 'how ',
            'is ', 'are ', 'can ', 'do ', 'does ', 'did ',
            'will ', 'would ', 'should ', 'tell me', 'explain',
        )
        if lowered.startswith(question_starts):
            return 'question'
        return 'conversation'

    def _repair_garbled_text(self, text: str, confidence: float = 1.0) -> Optional[str]:
        """Fast sound-alike repair for garbled STT output (no LLM call)."""
        lowered = text.strip().lower()
        if not lowered:
            return None
        candidates = list(_KNOWN_COMMAND_PHRASES)
        try:
            for item in self._db.list_pending():
                if item.title:
                    candidates.append(item.title.lower())
        except Exception:
            pass
        best: Optional[str] = None
        best_ratio = 0.0
        for cand in candidates:
            ratio = difflib.SequenceMatcher(None, lowered, cand).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best = cand
        if best and best_ratio >= 0.72 and best != lowered:
            return best
        return None

    def _is_reminder_command(self, text: str) -> bool:
        """Strict check: only true reminder/task phrasing."""
        lowered = text.lower()
        handler = self._handler
        try:
            if handler._is_create_command(lowered):
                return True
            if handler._is_list_command(lowered):
                return True
            if handler._is_update_delete_command(lowered):
                return True
        except Exception:
            pass
        strict = (
            'remind me', 'add a reminder', 'create a reminder', 'set a reminder',
            'add a task', 'create a task', 'add task', 'new task', 'new reminder',
            'notify me', 'alert me', 'ping me', 'nudge me',
            'dont forget', "don't forget", 'remember to', 'note to self',
            'set an alert', 'add a memo', 'add a note', 'my agenda', 'my schedule',
            'overdue', 'recap', 'rundown', 'scratch that', 'retitle', 'prepone',
            'tick it off', 'off my list', 'hold off', 'push back', 'bring forward',
            'what are my reminders', "what's on my list", 'whats on my list',
            'what is on my list', 'show my list',
            'when is my', 'what time is my',
            'snooze', 'clear finished', 'clear completed', 'clear all',
            'remove all', 'delete all', 'delete everything', 'remove everything',
            'clear everything', 'erase all', 'drop all',
            'show my reminders', 'list my reminders', 'list my tasks',
            'any reminders', 'any tasks',
            "what's due", 'whats due', 'what is due', 'due tomorrow',
            'due today', 'due tonight',
            'access my', 'see my reminders', 'check my', 'know my',
            'read my', 'tell me my', 'show me my',
        )
        if any(s in lowered for s in strict):
            return True
        if 'reminder' in lowered and any(
            w in lowered for w in ('delete', 'cancel', 'remove', 'move', 'change', 'rename', 'update', 'done', 'complete', 'finish', 'mark', 'snooze', 'reschedule', 'postpone', 'retitle', 'relabel', 'defer', 'prepone', 'drop', 'discard', 'erase', 'scratch', 'forget', 'tick', 'check', 'cross', 'wrap', 'knock', 'push', 'shift', 'delay')
        ):
            return True
        if 'task' in lowered and any(
            w in lowered for w in ('delete', 'cancel', 'remove', 'done', 'complete', 'finish', 'mark', 'snooze', 'reschedule', 'postpone', 'rename', 'change', 'update', 'move', 'retitle', 'relabel', 'defer', 'prepone', 'drop', 'discard', 'erase', 'scratch', 'forget', 'tick', 'check', 'cross', 'wrap', 'knock', 'push', 'shift', 'delay')
        ):
            return True
        if re.search(r'\b(rename|reschedule|postpone|scratch|prepone|defer|retitle|tick)\b', lowered):
            return True
        if re.search(r'\b(change|update|move)\b.*\bto\b', lowered):
            return True
        if re.search(r'\b(delete|remove|cancel|clear|erase|drop)\b.*\b(all|everything|entire)\b', lowered):
            return True
        return False

    def _is_search_command(self, text: str) -> bool:
        """Whether the user explicitly asked for a web search."""
        lowered = text.lower()
        if re.search(r'\b(remind|reminders?|tasks?|todo|to-?dos?)\b', lowered):
            return False
        if not any(w in lowered for w in ('search', 'look', 'google', 'find', 'check', 'say about')):
            return False
        trigger = (
            r'\bsearch the (?:web|internet) for\b'
            r'|\bsearch online for\b'
            r'|\bweb search for\b'
            r'|\bcheck (?:the (?:web|internet)|online)(?: for)?\b'
            r'|\blook (?:on the (?:web|internet)|online)\b'
            r'|\bfind (?:out|online|on the (?:web|internet))\b'
            r'|\bwhat does the (?:web|internet) say about\b'
            r'|\bsearch for\b'
            r'|\blook (?:it|that|this|them) up\b'
            r'|\blook\s*up\b'
            r'|\bweb search\b'
            r'|\bgoogle\b'
            r'|\bsearch\b'
        )
        return re.search(trigger, lowered) is not None

    def _extract_search_query(self, text: str) -> str:
        """Strip politeness + trigger phrase, leaving just the query."""
        query = text.strip()
        query = re.sub(
            r'^(please\s+|hey[\s,;:]+|desk buddy[\s,;:]+|can you\s+|could you\s+|will you\s+|would you\s+)+',
            '', query, flags=re.IGNORECASE,
        )
        query = re.sub(
            r'\bsearch the (?:web|internet) for\b|\bsearch online for\b|\bweb search for\b|\bcheck (?:the (?:web|internet)|online)(?: for)?\b|\blook (?:on the (?:web|internet)|online)\b|\bfind (?:out|online|on the (?:web|internet))\b|\bwhat does the (?:web|internet) say about\b|\bsearch for\b|\blook (?:it|that|this|them) up\b|\blook\s*up\b|\bweb search\b|\bgoogle\b|\bsearch\b',
            ' ', query, flags=re.IGNORECASE,
        )
        query = re.sub(r'^(do|run|perform)\s+a\s+', '', query, flags=re.IGNORECASE)
        return re.sub(r'\s+', ' ', query).strip(' ?.,!')

    def _search_and_answer(self, text: str) -> str:
        """Run the query through SearXNG and speak a short answer."""
        self._ensure()
        query = self._extract_search_query(text)
        if not query:
            return "What should I search for?"
        try:
            results = self._search.search(query)
        except Exception:
            results = None
        if not results:
            return "Sorry, I couldn't reach the search engine just now."
        if self._llm.is_available():
            lines = []
            for i, r in enumerate(results[:2], 1):
                snippet = (r.get('snippet') or '')[:200]
                lines.append(f"{i}. {r.get('title', '')}: {snippet}")
            prompt = (
                "Answer the user's question in 1-3 short spoken sentences "
                "using only these web results. No markdown, lists, or URLs.\n"
                f"Question: {query}\nResults:\n" + "\n".join(lines)
            )
            try:
                answer = self._llm.generate(
                    [{"role": "user", "content": prompt}], max_new_tokens=60)
            except Exception:
                answer = None
            if answer:
                return answer.strip()
        top = results[0]
        snippet = (top.get('snippet') or '')[:220]
        if top.get('title') and snippet:
            return f"{top['title']}: {snippet}"
        return top.get('title') or top.get('snippet') or "I found nothing useful."

    def stop(self) -> None:
        """Release resources."""
        self._initialized = False
