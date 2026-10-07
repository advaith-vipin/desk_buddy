"""Main voice loop for Desk Buddy."""
import difflib
import random
import re
import threading
import time
import queue
from datetime import datetime
from typing import Optional, Callable, Tuple
from desk_buddy.audio.capture import AudioCapture
from desk_buddy.stt.engine import STTEngine
from desk_buddy.llm.engine import LLMEngine, get_llm
from desk_buddy.tts.engine import TTSEngine
from desk_buddy.db.reminders import get_db
from desk_buddy.db.handler import ReminderHandler, get_reminder_handler
from desk_buddy.scheduler.reminder_scheduler import ReminderScheduler, get_scheduler, stop_scheduler
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger, setup_logging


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

        self._running = False
        self._turn_lock = threading.Lock()
        self._pending_reminder_queue = queue.Queue()
        self._current_turn_active = False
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

        # We asked the user to name a reminder — this turn answers that.
        if self.handler.has_pending_title():
            if self.handler.is_title_cancel(cleaned):
                return self.handler.cancel_pending_title()
            if self._is_reminder_command(cleaned):
                # New command instead of a name — drop the half-built one.
                self.handler.clear_pending_title()
            else:
                intent = self._classify_intent(cleaned, confidence)
                if intent == 'nonsense':
                    return confused_response()
                if intent == 'question':
                    # Answer it, keep waiting for the name.
                    return self._chat_with_llm(cleaned, intent)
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

        # conversation or general question
        response = self._chat_with_llm(cleaned, intent)
        self._remember(cleaned, response)
        return response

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
        """Try similar-sounding words / LLM repair for garbled STT output."""
        lowered = text.strip().lower()
        if not lowered:
            return None

        # 1) Plain-code sound-alike match against known phrases + pending titles.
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

        # 2) LLM repair for similar-sounding intent (single fast call, with UI feedback).
        if not self.llm.is_available():
            return None
        self._emit('sending_llm')
        pending_titles = []
        try:
            pending_titles = [r.title for r in self.db.list_pending()][:20]
        except Exception:
            pass
        prompt = (
            "The speech-to-text transcript may be garbled. "
            "Rewrite what the user most likely said using similar-sounding words. "
            "Return ONLY JSON: {\"cleaned\": \"...\", \"confident\": true/false}. "
            f"Transcript: {text!r} (confidence {confidence:.2f}). "
            f"Known reminders/tasks: {pending_titles}."
        )
        try:
            result = self.llm.generate_json(prompt)
        except Exception:
            result = None
        if isinstance(result, dict):
            cleaned = str(result.get('cleaned', '')).strip()
            if cleaned and result.get('confident') is True:
                return cleaned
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
            'what are my reminders', "what's on my list", 'whats on my list',
            'what is on my list', 'show my list',
            'when is my', 'what time is my',
            'snooze', 'clear finished', 'clear completed',
            'show my reminders', 'list my reminders', 'list my tasks',
            'any reminders', 'any tasks',
            "what's due", 'whats due', 'what is due', 'due tomorrow',
            'due today', 'due tonight',
        )
        if any(s in lowered for s in strict):
            return True
        if 'reminder' in lowered and any(
            w in lowered for w in ('delete', 'cancel', 'remove', 'move', 'change', 'rename', 'update', 'done', 'complete', 'finish', 'mark')
        ):
            return True
        if 'task' in lowered and any(
            w in lowered for w in ('delete', 'cancel', 'remove', 'done', 'complete', 'finish', 'mark')
        ):
            return True
        return False

    def _chat_with_llm(self, text: str, intent: str = 'conversation') -> str:
        """Get response from LLM for general conversation."""
        if not self.llm.is_available():
            return "My language model isn't available right now."

        self._emit('sending_llm')
        now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")

        # Get pending reminders and tasks
        try:
            pending = self.db.list_pending()
        except Exception:
            pending = []
        if pending:
            task_lines = []
            for r in pending:
                line = f"- {r.title} ({r.kind})"
                if r.due_at:
                    line += f" due {r.due_at}"
                task_lines.append(line)
            task_list = "\n".join(task_lines)
        else:
            task_list = "(none)"

        if self._history:
            history = "\n".join(f"User: {u}\nDesk Buddy: {a}" for u, a in self._history[-4:])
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
                msg = f"Reminder: {reminder.title}"
                if reminder.due_at:
                    try:
                        dt = datetime.fromisoformat(reminder.due_at)
                        msg += f" (was due {dt.strftime('%I:%M %p')})"
                    except:
                        pass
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
