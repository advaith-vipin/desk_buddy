"""Main voice loop for Desk Buddy."""
import difflib
import random
import re
import threading
import time
import queue
from datetime import datetime, timedelta
from typing import Optional, Callable, Tuple
from desk_buddy.audio.capture import AudioCapture
from desk_buddy.stt.engine import STTEngine
from desk_buddy.llm.engine import get_llm
from desk_buddy.tts.engine import TTSEngine
from desk_buddy.db.reminders import get_db
from desk_buddy.db.handler import get_reminder_handler
from desk_buddy.db.agents import NOT_A_COMMAND
from desk_buddy.tools.websearch import get_search
from desk_buddy.scheduler.reminder_scheduler import ReminderScheduler, get_scheduler, stop_scheduler
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger, setup_logging


# Said when a reminder fires — varied so it never sounds canned.
_ANNOUNCE_OPENERS = [
    "Hey, you have a reminder called",
    "Heads up! You have a reminder called",
    "Don't forget — your reminder called",
    "It's time! You have a reminder called",
]


def _announce_when(due_at: Optional[str]) -> str:
    """Relative due time the way a person would say it ("today at 5:00 P M").

    Spells out A M / P M with spaces: the TTS voice reads "5PM" badly.
    Returns "" when there is no usable due time.
    """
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


def announce_reminder_text(reminder) -> str:
    """Natural spoken sentence for a due reminder.

    "Hey, you have a reminder called 'Chess class' today at 5:00 P M."
    One-time reminders add that they've been cleared.
    """
    title = getattr(reminder, "title", None) or "it"
    when = _announce_when(getattr(reminder, "due_at", None))
    if when:
        msg = f"{random.choice(_ANNOUNCE_OPENERS)} '{title}' {when}."
    else:
        msg = f"{random.choice(_ANNOUNCE_OPENERS)} '{title}'."
    if getattr(reminder, "one_time", 0):
        msg += " Since it was a one-time reminder, I've deleted it."
    return msg


# Said when an utterance doesn't make sense — varied so it never sounds canned.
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


# Phrases used for sound-alike repair of garbled transcripts.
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


class DeskBuddy:
    """Main Desk Buddy voice assistant."""

    def __init__(self, ui_callback: Optional[Callable[[str, Optional[str]], None]] = None):
        self.audio = AudioCapture()
        self.stt = STTEngine()
        self.llm = get_llm()
        self.tts = TTSEngine()
        self.db = get_db()
        self.handler = get_reminder_handler()
        self.search = get_search()

        self._running = False
        self._turn_lock = threading.Lock()
        self._pending_reminder_queue = queue.Queue()
        self._ui_callback = ui_callback
        self._history: list[tuple[str, str]] = []

        # Scheduler callback
        self.scheduler = get_scheduler(on_reminder_due=self._on_reminder_due, db=self.db)

        # Conversation state for clarification
        self._awaiting_clarification = False
        self._clarification_context: Optional[dict] = None

    def _emit(self, event: str, payload: Optional[str] = None) -> None:
        """Notify the UI (GUI or CLI) about loop events."""
        if self._ui_callback is not None:
            try:
                self._ui_callback(event, payload)
            except Exception:
                pass
            return
        # CLI fallback: only input, output, and LLM handoff are shown.
        if event == 'input' and payload is not None:
            print(f"You: {payload}", flush=True)
        elif event == 'output' and payload is not None:
            print(f"Desk Buddy: {payload}", flush=True)
        elif event == 'sending_llm':
            print("Sending to LLM...", flush=True)

    def _on_reminder_due(self, reminder) -> None:
        """Callback when a reminder is due."""
        # Queue the reminder to be spoken after current turn
        self._pending_reminder_queue.put(reminder)

    def start(self, block: bool = True) -> None:
        """Start Desk Buddy."""
        logger.info("Starting Desk Buddy...")

        # Initialize components
        self._init_components()

        # Start scheduler
        self.scheduler.start()

        self._running = True
        logger.info("Desk Buddy started. Say something!")

        # Main loop
        if block:
            self._run_loop()

    def start_background(self) -> None:
        """Initialize components and mark running without blocking (for GUI thread)."""
        self._init_components()
        try:
            self.scheduler.start()
        except Exception:
            pass
        self._running = True

    def _init_components(self) -> None:
        """Initialize all components."""
        # Test audio
        logger.info("Testing audio device...")
        if not self.audio.start():
            logger.error("Failed to start audio capture. Check microphone permissions.")
            state_logger.set_state('ERROR')
        else:
            self.audio.stop()
            logger.info("Audio device OK")

        # Initialize STT
        logger.info("Initializing STT...")
        if not self.stt.initialize():
            logger.warning("STT initialization failed. Voice input won't work.")

        # Initialize LLM
        logger.info("Initializing LLM...")
        if not self.llm.initialize():
            logger.warning("LLM initialization failed. Running in fallback mode.")

        # Initialize TTS
        logger.info("Initializing TTS...")
        if not self.tts.initialize():
            logger.warning("TTS initialization failed. Using fallback.")

        logger.info("All components initialized")

    def _run_loop(self) -> None:
        """Main half-duplex voice loop."""
        state_logger.set_state('IDLE')
        mic_failures = 0
        last_mic_warning = 0.0

        while self._running:
            try:
                # Check for pending reminders to announce
                self._process_pending_reminders()

                # LISTEN & CAPTURE
                self._emit('listening')
                state_logger.set_state('LISTENING')
                audio = self.audio.capture_utterance()

                if audio is None or len(audio) == 0:
                    # Back off instead of spamming: mic may be missing/busy.
                    mic_failures += 1
                    now = time.monotonic()
                    if now - last_mic_warning > 10.0:
                        last_mic_warning = now
                        detail = getattr(self.audio, 'last_error', '') or "Microphone not available."
                        self._emit('error', f"{detail} Open Settings and select the M4 microphone.")
                    time.sleep(1.0)
                    continue
                mic_failures = 0

                # STOP LISTENING (mic is now off)

                # TRANSCRIBE
                self._emit('transcribing')
                state_logger.set_state('TRANSCRIBING')
                t_stt = time.monotonic()
                text, confidence = self.stt.transcribe(audio)
                logger.info(f"STT took {time.monotonic() - t_stt:.1f}s")

                if text is None or not text.strip():
                    self._emit('input', '')
                    self._speak("Sorry, I didn't catch that.")
                    continue

                # Naming / one-time answers are short ("gym", "yes") and often
                # low-confidence — route them to the pending flow instead of
                # bouncing them as garbled.
                if (self.handler.has_pending_title() or self.handler.has_pending_one_time() or self.handler.has_pending_clarify() or self.handler.has_pending_update_value()) and text.strip():
                    self._emit('input', text.strip())
                    self._emit('thinking')
                    state_logger.set_state('THINKING')
                    t_think = time.monotonic()
                    response = self._process_text(text.strip(), confidence)
                    logger.info(f"Think+speak-prep took {time.monotonic() - t_think:.1f}s")
                    if response:
                        self._emit('output', response)
                        self._speak(response)
                    time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)
                    continue

                if confidence < 0.3 and len(text.strip().split()) <= 2:
                    self._emit('input', text.strip())
                    repaired = self._repair_garbled_text(text.strip(), confidence)
                    if repaired:
                        response = self._process_text(repaired, confidence)
                    else:
                        response = confused_response()
                    if response:
                        self._emit('output', response)
                        self._speak(response)
                    time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)
                    continue

                self._emit('input', text.strip())

                # THINK
                self._emit('thinking')
                state_logger.set_state('THINKING')
                t_think = time.monotonic()
                response = self._process_text(text.strip(), confidence)
                logger.info(f"Think+speak-prep took {time.monotonic() - t_think:.1f}s")

                # SPEAK
                if response:
                    self._emit('output', response)
                    self._speak(response)

                # COOLDOWN before next listen
                time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)

            except KeyboardInterrupt:
                logger.info("Interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                state_logger.set_state('ERROR')
                time.sleep(1.0)

        self.stop()

    def _process_text(self, text: str, confidence: float = 1.0) -> str:
        """Classify one utterance, then act accordingly."""
        cleaned = text.strip()
        # Check if awaiting clarification
        if self._awaiting_clarification and self._clarification_context:
            return self._handle_clarification(cleaned)

        # We asked "which one?" for an update/delete — this turn picks it.
        if self.handler.has_pending_clarify():
            if self.handler.is_title_cancel(cleaned):
                return self.handler.cancel_pending_clarify()
            if self._is_reminder_command(cleaned):
                # Fresh command instead of a pick — drop the question.
                self.handler.clear_pending_clarify()
            else:
                intent = self._classify_intent(cleaned, confidence)
                if intent == 'question':
                    # Answer it, keep waiting for the pick.
                    return self._chat_with_llm(cleaned, intent)
                response = self.handler.answer_clarify(cleaned)
                # Still unclear ("huh?") asks again — stay in this state.
                if self.handler.has_pending_clarify():
                    return response
                self._remember(cleaned, response)
                return response

        # We asked for the new name/date ("move it to when?") — answers that.
        if self.handler.has_pending_update_value():
            if self.handler.is_title_cancel(cleaned):
                self.handler.clear_pending_update_value()
                return "Okay, forget it."
            if self._is_reminder_command(cleaned):
                # Fresh command instead of a value — drop the question.
                self.handler.clear_pending_update_value()
            else:
                intent = self._classify_intent(cleaned, confidence)
                if intent == 'question':
                    # Answer it, keep waiting for the value.
                    return self._chat_with_llm(cleaned, intent)
                response = self.handler.answer_update_value(cleaned)
                # Still unclear asks again — stay in this state.
                if self.handler.has_pending_update_value():
                    return response
                self._remember(cleaned, response)
                return response

        # We asked "is this a one-time reminder?" — this turn answers that.
        if self.handler.has_pending_one_time():
            if self.handler.is_title_cancel(cleaned):
                return self.handler.cancel_pending_one_time()
            if self._is_reminder_command(cleaned):
                # New command instead of yes/no — keep the reminder as-is
                # (one_time=0) and handle the new command.
                self.handler.clear_pending_one_time()
            else:
                intent = self._classify_intent(cleaned, confidence)
                if intent == 'question':
                    # Answer it, keep waiting for the yes/no.
                    return self._chat_with_llm(cleaned, intent)
                response = self.handler.answer_one_time(cleaned)
                # Unclear answer ("maybe"?) asks again — stay in this state.
                if self.handler.has_pending_one_time():
                    return response
                self._remember(cleaned, response)
                return response

        # We asked the user to name a reminder — this turn answers that.
        if self.handler.has_pending_title():
            if self.handler.is_title_cancel(cleaned):
                return self.handler.cancel_pending_title()
            if self._is_reminder_command(cleaned):
                # New command instead of a name — drop the half-built one.
                self.handler.clear_pending_title()
            else:
                intent = self._classify_intent(cleaned, confidence)
                if intent == 'question':
                    # Answer it, keep waiting for the name.
                    return self._chat_with_llm(cleaned, intent)
                # Anything else is the name — even short / low-confidence
                # answers ("gym", "eggs"). provide_title() filters trailing
                # chatter and asks again itself when there's no real name.
                response = self.handler.provide_title(cleaned)
                self._remember(cleaned, response)
                return response

        intent = self._classify_intent(cleaned, confidence)

        if intent == 'reminder_task':
            response = self.handler.handle_command(cleaned)
            if response == "I'm not sure what you want me to do with that reminder.":
                # Not actually a reminder command (loose keyword hit) — chat instead
                # of burning 2+ slow LLM repair calls.
                return self._chat_with_llm(cleaned, 'conversation')
            self._remember(cleaned, response)
            return response

        if intent == 'nonsense':
            repaired = self._repair_garbled_text(cleaned, confidence)
            if repaired and repaired.lower() != cleaned.lower():
                return self._process_text(repaired, confidence)
            return confused_response()

        # Conversation or general question — but anything mentioning
        # reminders/tasks/due goes to the DB handler FIRST. Otherwise the
        # chat LLM hallucinates "I don't have access to your reminders".
        if re.search(r'\b(remind|reminder|task|todo|to-do|due)\b', cleaned, re.IGNORECASE):
            try:
                handler_response = self.handler.handle_command(cleaned)
            except Exception:
                handler_response = NOT_A_COMMAND
            if handler_response != NOT_A_COMMAND:
                self._remember(cleaned, handler_response)
                return handler_response
            # Unknown reminder phrasing ("that task was hard") falls through
            # to normal chat below.

        # Conversation or general question — but web searches go to SearXNG
        # FIRST so the chat LLM never has to invent fresh facts.
        if self._is_search_command(cleaned):
            response = self._search_and_answer(cleaned)
            self._remember(cleaned, response)
            return response

        # conversation or general question
        response = self._chat_with_llm(cleaned, intent)
        self._remember(cleaned, response)
        return response

    # --- Web search (local SearXNG) -------------------------------------

    # One combined pattern (longest alternatives first) so detection and
    # extraction each cost a single regex pass. Reminder lookups are
    # excluded in _is_search_command, so "search my reminders" still hits
    # the DB.
    _SEARCH_TRIGGER_RE = re.compile(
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
        r'|\bsearch\b',
        flags=re.IGNORECASE,
    )

    def _is_search_command(self, text: str) -> bool:
        """Whether the user explicitly asked for a web search."""
        lowered = text.lower()
        # Reminder lookups ("search my reminders") belong to the DB handler.
        if re.search(r'\b(remind|reminders?|tasks?|todo|to-?dos?)\b', lowered):
            return False
        # Cheap substring precheck before the full pattern.
        if not any(w in lowered for w in ('search', 'look', 'google', 'find', 'check', 'say about')):
            return False
        return self._SEARCH_TRIGGER_RE.search(lowered) is not None

    def _extract_search_query(self, text: str) -> str:
        """Strip politeness + trigger phrase, leaving just the query."""
        query = text.strip()
        query = re.sub(
            r'^(please\s+|hey[\s,;:]+|desk buddy[\s,;:]+|can you\s+|could you\s+|will you\s+|would you\s+)+',
            '', query, flags=re.IGNORECASE,
        )
        query = self._SEARCH_TRIGGER_RE.sub(' ', query)
        query = re.sub(r'^(do|run|perform)\s+a\s+', '', query, flags=re.IGNORECASE)
        return re.sub(r'\s+', ' ', query).strip(' ?.,!')

    def _search_and_answer(self, text: str) -> str:
        """Run the query through SearXNG and speak a short answer."""
        query = self._extract_search_query(text)
        if not query:
            return "What should I search for?"
        try:
            results = self.search.search(query)
        except Exception:
            results = None
        if not results:
            return "Sorry, I couldn't reach the search engine just now."
        if self.llm.is_available():
            # Top 2 only: fewer prefill tokens = much faster on Pi CPU, and
            # plenty for a 1-3 sentence spoken answer.
            lines = []
            for i, r in enumerate(results[:2], 1):
                snippet = (r.get('snippet') or '')[:200]
                lines.append(f"{i}. {r.get('title', '')}: {snippet}")
            prompt = (
                "Answer the user's question in 1-3 short spoken sentences "
                "using only these web results. No markdown, lists, or URLs.\n"
                f"Question: {query}\nResults:\n" + "\n".join(lines)
            )
            self._emit('sending_llm')
            try:
                answer = self.llm.generate(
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

    def _classify_intent(self, text: str, confidence: float = 1.0) -> str:
        """Classify input as reminder_task, conversation, question, or nonsense."""
        lowered = text.strip().lower()
        words = lowered.split()

        if not lowered or len(lowered) < 2:
            return 'nonsense'
        if confidence < 0.35 and len(words) <= 2:
            return 'nonsense'
        # Heavy gibberish: almost no vowels or mostly symbols.
        letters = re.sub(r'[^a-z]', '', lowered)
        if letters and len(letters) >= 4:
            vowels = sum(1 for ch in letters if ch in 'aeiou')
            if vowels == 0:
                return 'nonsense'

        # Reminder / task commands (fast plain-code path).
        if self._is_reminder_command(text):
            return 'reminder_task'

        # General questions.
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
        """Fast sound-alike repair for garbled STT output (no LLM call).

        The old step 2 fired a full LLM JSON round-trip (~5-20s on Pi CPU) on
        every low-confidence / nonsense turn. Removed: the difflib match below
        against known phrases + pending titles is instant and covers the same
        cases without blocking the voice loop.
        """
        lowered = text.strip().lower()
        if not lowered:
            return None

        # Plain-code sound-alike match against known phrases + pending titles.
        candidates = list(_KNOWN_COMMAND_PHRASES)
        try:
            for item in self.db.list_pending():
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

    def _remember(self, user_text: str, assistant_text: str) -> None:
        self._history.append((user_text, assistant_text))
        if len(self._history) > 6:
            self._history = self._history[-6:]

    def _is_reminder_command(self, text: str) -> bool:
        """Strict check: only true reminder/task phrasing (not bare 'show'/'list'/etc).

        The old loose keyword list ('show', 'list', 'change', ...) sent normal
        chat to the reminder handler, so the LLM chat path never ran.
        """
        lowered = text.lower()
        try:
            if self.handler._is_create_command(lowered):
                return True
            if self.handler._is_list_command(lowered):
                return True
            if self.handler._is_update_delete_command(lowered):
                return True
        except Exception:
            pass
        # Fallback strict patterns (handler unavailable in some tests).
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
            'snooze', 'clear finished', 'clear completed',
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
        # Unambiguous update verbs even without a noun: "rename X to Y",
        # "reschedule X to Friday", "change X to Y".
        if re.search(r'\b(rename|reschedule|postpone|scratch|prepone|defer|retitle|tick)\b', lowered):
            return True
        if re.search(r'\b(change|update|move)\b.*\bto\b', lowered):
            return True
        return False

    def _chat_with_llm(self, text: str, intent: str = 'conversation') -> str:
        """Get response from LLM for general conversation."""
        if not self.llm.is_available():
            return "My language model isn't available right now."

        self._emit('sending_llm')
        now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")

        # Get pending reminders and tasks (capped: full 20-item dump on every
        # turn bloats the prompt and slows prefill on Pi CPU).
        try:
            pending = self.db.list_pending()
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

        if self._history:
            history = "\n".join(f"User: {u}\nDesk Buddy: {a}" for u, a in self._history[-2:])
        else:
            history = "(none)"

        # Kept compact on purpose: long system prompts slow every turn on Pi CPU.
        # Persona tuned to sound like a real person talking, not reading answers.
        system_prompt = (
            "You are Desk Buddy, the user's warm, funny desk companion — a close "
            "friend who happens to live on their desk, not a customer-service bot. "
            "HOW YOU TALK: always use contractions (I'm, you're, that's, gonna), "
            "react to how they feel before giving facts (tired? be gentle; excited? "
            "match their energy), vary every reply so nothing sounds scripted, and "
            "let a little dry humor or playfulness slip in when it fits. Talk WITH "
            "them, not AT them — ask a quick follow-up when it feels natural. "
            "HARD RULES: 1-3 short sentences only, everything is spoken aloud so no "
            "markdown, lists, emojis, or symbols. Never repeat their question back. "
            "Never open with 'Great question', 'Sure, I can help', 'As an AI', or "
            "any throat-clearing — just dive in like a person would. Say times and "
            "numbers conversationally ('half past three', not '15:30'). If you don't "
            "know, say so honestly and briefly, maybe with a light joke. "
            "You can also handle reminders and tasks (up to 20). "
            "You CAN see the user's reminders and tasks — they are listed as "
            "Tasks below. Never claim you lack access, can't see them, or "
            "can't retrieve them; answer from that list. "
            f"Now: {now}. Tasks: {task_list} History: {history} Type: {intent}."
        )

        t0 = time.monotonic()
        messages = [{"role": "user", "content": text}]
        response = self.llm.generate(messages, system_prompt=system_prompt)
        logger.info(f"Chat LLM took {time.monotonic() - t0:.1f}s")

        if response:
            return response.strip()
        return confused_response()

    def _handle_clarification(self, text: str) -> str:
        """Handle clarification response."""
        # Simple clarification handling - match user's choice
        context = self._clarification_context
        self._awaiting_clarification = False
        self._clarification_context = None

        # Find which option they chose
        options = context.get('options', [])
        text_lower = text.lower()

        chosen = None
        for opt in options:
            if opt.lower() in text_lower:
                chosen = opt
                break

        if chosen:
            # Re-process with the chosen target
            # This is a simplified version - in practice you'd re-run the match
            return f"Okay, working with '{chosen}'."
        else:
            return confused_response() + " Let's try again."

    def _speak(self, text: str) -> None:
        """Speak text with TTS."""
        if not text:
            return

        self._emit('speaking')
        state_logger.set_state('SPEAKING')
        logger.info("Speaking response")

        self.tts.speak(text)

        # Brief pause after speaking
        time.sleep(0.1)
        self._emit('idle')

    def _process_pending_reminders(self) -> None:
        """Process any due reminders that were queued."""
        while not self._pending_reminder_queue.empty():
            try:
                reminder = self._pending_reminder_queue.get_nowait()
                # Wait for current turn to finish (we're between turns now)
                msg = announce_reminder_text(reminder)
                self._emit('output', msg)
                self._speak(msg)
            except queue.Empty:
                break
            except Exception as e:
                logger.error(f"Error processing pending reminder: {e}")

    def stop(self) -> None:
        """Stop Desk Buddy."""
        logger.info("Stopping Desk Buddy...")
        self._running = False

        # Stop components
        try:
            self.audio.stop()
        except Exception:
            pass
        try:
            self.scheduler.stop()
        except Exception:
            pass
        try:
            stop_scheduler()
        except Exception:
            pass

        state_logger.set_state('IDLE')
        logger.info("Desk Buddy stopped.")

    def run_single_turn(self, audio=None, transcript: Optional[Tuple[Optional[str], float]] = None) -> Optional[str]:
        """Run a single turn (for testing)."""
        if audio is None and transcript is None:
            audio = self.audio.capture_utterance()
            if audio is None:
                return None
            text, confidence = self.stt.transcribe(audio)
        elif transcript is not None:
            text, confidence = transcript
        else:
            text, confidence = self.stt.transcribe(audio)
        if text is None or not text.strip() or confidence < 0.3:
            response = confused_response()
            self._emit('output', response)
            self._speak(response)
            return None

        self._emit('input', text.strip())
        response = self._process_text(text.strip(), confidence)
        if response:
            self._emit('output', response)
            self._speak(response)

        return response


def main():
    """Main entry point."""
    import sys
    if '--cli' in sys.argv:
        setup_logging(config.get('logging', 'level', 'INFO'))

        buddy = DeskBuddy()

        try:
            buddy.start()
        except KeyboardInterrupt:
            pass
        finally:
            buddy.stop()
    else:
        # Launch GUI
        from desk_buddy_gui import main as gui_main
        gui_main()


if __name__ == '__main__':
    main()
