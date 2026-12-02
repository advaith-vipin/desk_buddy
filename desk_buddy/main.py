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
from desk_buddy.audio.emotion import VoiceEmotion, detect_voice_emotion
from desk_buddy.camera_service import camera_service
from desk_buddy.stt.engine import STTEngine
from desk_buddy.llm.engine import get_llm
from desk_buddy.tts.engine import TTSEngine
from desk_buddy.db.reminders import get_db
from desk_buddy.db.handler import get_reminder_handler
from desk_buddy.db.agents import NOT_A_COMMAND
from desk_buddy.tools.websearch import get_search
from desk_buddy.tools.web_tools import WebToolExecutor
from desk_buddy.photos.commands import PhotoCommandRouter, looks_like_photo_request
from desk_buddy.photos.store import get_photo_store
from desk_buddy.photos.tools import PhotoToolExecutor
from desk_buddy.scheduler.reminder_scheduler import ReminderScheduler, get_scheduler, stop_scheduler
from desk_buddy.tools.runner import ToolRunner, summarize_tool_result
from desk_buddy.tools.camera_tools import CameraToolExecutor, DefaultCameraHost, get_camera_tools
from desk_buddy.tools.car_tools import get_car_tools
from desk_buddy.vision.object_parser import parse_object_request
from desk_buddy.models.manager import get_model_manager
from desk_buddy.companion import get_companion_coordinator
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


# End of a spoken sentence, used to start TTS before the LLM has finished.
_SENTENCE_END_RE = re.compile(r'[.!?](?=\s|$)')
_MIN_SPOKEN_CHUNK_CHARS = 8


def _last_sentence_cut(text: str) -> int:
    """Index just past the last complete sentence in ``text`` (0 if none)."""
    cut = 0
    for m in _SENTENCE_END_RE.finditer(text):
        cut = m.end()
    return cut if cut >= _MIN_SPOKEN_CHUNK_CHARS else 0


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

# Camera-related keywords for auto-managing preview window
_CAMERA_KEYWORDS = (
    "camera", "see", "look", "watch", "find", "detect", "object", "what do you see",
    "what can you see", "whats in front", "what's in front", "show me", "take picture",
    "snapshot", "photo", "picture", "view", "preview", "open camera", "close camera",
    "camera status", "camera on", "camera off", "detect", "detecting", "identify",
    "recognize", "recognise", "where is", "locate", "scan"
)


def _is_camera_query(text: str) -> bool:
    """Check if text is a camera-related query."""
    lowered = text.lower().strip()
    return any(kw in lowered for kw in _CAMERA_KEYWORDS)


# Global buddy instance for tool access
_buddy_instance: Optional["DeskBuddy"] = None


def get_buddy() -> Optional["DeskBuddy"]:
    """Get the global DeskBuddy instance."""
    return _buddy_instance


def set_buddy(buddy: Optional["DeskBuddy"]) -> None:
    """Set the global DeskBuddy instance."""
    global _buddy_instance
    _buddy_instance = buddy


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

        # Photo storage + the safe tool system the LLM can call.  The GUI
        # replaces the adapter with one that can open the preview and display
        # photos; the headless adapter is used by the CLI and by tests.
        self.photo_store = None
        self.photo_tools: Optional[PhotoToolExecutor] = None
        self.photo_router: Optional[PhotoCommandRouter] = None
        self.web_tools: Optional[WebToolExecutor] = None
        self.tool_runner: Optional[ToolRunner] = None
        self.camera_tools: Optional[CameraToolExecutor] = None
        try:
            self.web_tools = WebToolExecutor(self.search)
        except Exception as exc:
            logger.warning("Web tools are unavailable: %s", exc)
        try:
            self.camera_tools = get_camera_tools()
        except Exception as exc:
            logger.warning("Camera tools are unavailable: %s", exc)

        # Car control feature - check config flag
        self.car_tools: Optional[CarToolExecutor] = None
        self.car_controller = None
        try:
            if config.get("car", "enabled", True):
                self.car_tools = get_car_tools()
                if self.car_tools:
                    from desk_buddy.car.controller import get_car_controller
                    self.car_controller = get_car_controller()
                    self.car_controller.start()
                    logger.info("Car control enabled")
                else:
                    logger.info("Car control disabled (tools unavailable)")
            else:
                logger.info("Car control disabled (set car.enabled: true in config to enable)")
        except Exception as exc:
            logger.error("Car control is unavailable: %s", exc)
        
        # Photos feature - check config flag
        try:
            if config.get("photos", "enabled", False):
                self.photo_store = get_photo_store()
                self.photo_tools = PhotoToolExecutor(store=self.photo_store)
                self.photo_router = PhotoCommandRouter(self.photo_tools)
                logger.info("Photos feature enabled")
            else:
                logger.info("Photos feature disabled (set photos.enabled: true in config to enable)")
        except Exception as exc:
            logger.error("Photo management is unavailable: %s", exc)
        if (
            self.photo_tools is not None
            or self.web_tools is not None
            or self.camera_tools is not None
            or self.car_tools is not None
        ):
            try:
                self.tool_runner = ToolRunner(
                    self.llm,
                    self.photo_tools,
                    web_executor=self.web_tools,
                    camera_executor=self.camera_tools,
                )
            except Exception as exc:
                logger.error("LLM tool loop is unavailable: %s", exc)

        # Last user message that could not be answered because every AI
        # provider was down, so the UI can offer a Retry button.
        self._last_failed_text: Optional[str] = None
        self._last_failed_stream = False

        # Emotion state tracking
        self._detected_user_emotion: VoiceEmotion = VoiceEmotion.NEUTRAL
        self._current_response_emotion: VoiceEmotion = VoiceEmotion.NEUTRAL

        # Optional callable installed by the GUI. It receives each cleaned
        # utterance and returns a response when the text is a camera command
        # (open/close/take picture/what do you see/...). Returning None lets
        # the normal reminder/chat path handle the text.
        self.camera_command_handler: Optional[Callable[[str], Optional[str]]] = None

        # Optional callable installed by the GUI. It receives each cleaned
        # utterance and, when Desk Buddy is waiting for the user to name an
        # unfamiliar object (curiosity), saves the object name to memory and
        # returns a spoken reply. Returning None lets the normal path handle it.
        self.curiosity_response_handler: Optional[Callable[[str], Optional[str]]] = None

        # Scheduler callback
        self.scheduler = get_scheduler(on_reminder_due=self._on_reminder_due, db=self.db)

        # Conversation state for clarification
        self._awaiting_clarification = False
        self._clarification_context: Optional[dict] = None

        # Streaming turn state: when True, LLM replies are spoken sentence by
        # sentence as they stream in instead of waiting for the full text.
        self._stream_speech_for_turn = False
        self._streamed_speech_used = False

        # Continuous object detection (runs when camera is open)
        self._detection_thread: Optional[threading.Thread] = None
        self._detection_stop_event = threading.Event()
        self._detection_lease = None

        # Companion system
        self._companion = get_companion_coordinator()
        self._companion_initialized = False

    def _emit(self, event: str, payload: Optional[str] = None) -> None:
        """Notify the UI (GUI or CLI) about loop events."""
        callback = getattr(self, '_ui_callback', None)
        if callback is not None:
            try:
                callback(event, payload)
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

        # Initialize companion system
        self._init_companion()

        # Start scheduler
        self.scheduler.start()

        # Start camera service for background detection
        camera_service().start()

        # Start continuous object detection (if camera is available)
        self._start_continuous_detection()

        self._running = True
        set_buddy(self)
        logger.info("Desk Buddy started. Say something!")

        # Main loop
        if block:
            self._run_loop()

    def start_background(self) -> None:
        """Initialize components and mark running without blocking (for GUI thread)."""
        self._init_components()
        self._init_companion()
        try:
            self.scheduler.start()
        except Exception:
            pass
        
        # Start camera service for background detection
        camera_service().start()
        
        # Start continuous object detection (if camera is available)
        self._start_continuous_detection()
        
        self._running = True
        set_buddy(self)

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

        # STT initialization (needed for the Start Listening button).
        logger.info("Initializing STT...")
        if not self.stt.initialize():
            logger.warning("STT initialization failed. Voice input won't work.")

        # Initialize TTS
        logger.info("Initializing TTS...")
        if not self.tts.initialize():
            logger.warning("TTS initialization failed. Using fallback.")

        # Pre-warm models in background for instant first response
        self._start_model_warmup()

        logger.info("All components initialized")

    def _init_companion(self) -> None:
        """Initialize and start the companion system."""
        if getattr(self, '_companion_initialized', False):
            return

        def speak_callback(text: str) -> None:
            """Callback for companion to speak text."""
            if self._running and not self._turn_lock.locked():
                try:
                    self._speak(text)
                except Exception as exc:
                    logger.debug("Companion speak callback failed: %s", exc)

        try:
            if config.get("companion", "enabled", True):
                self._companion.initialize(speak_callback)
                self._companion.start()
                self._companion_initialized = True
                logger.info("Companion system initialized and started")
            else:
                logger.info("Companion system disabled in config")
        except Exception as exc:
            logger.error("Failed to initialize companion system: %s", exc)

    def _start_model_warmup(self) -> None:
        """Pre-warm LLM and vision models in background for low-latency first response."""
        import threading
        
        def _warmup():
            try:
                # Warm up LLM (gets model loaded in Ollama)
                logger.info("Pre-warming LLM...")
                self.llm.initialize()
                if self.llm.is_available():
                    # Quick generation to load model into Ollama RAM
                    self.llm.generate(
                        [{"role": "user", "content": "hi"}],
                        max_new_tokens=5,
                        temperature=0.1,
                    )
                    logger.info("LLM pre-warmed successfully")
            except Exception as e:
                logger.debug(f"LLM warmup failed (will retry on first use): {e}")
            
            try:
                # Warm up YOLO detector
                logger.info("Pre-warming YOLO detector...")
                from desk_buddy.models.manager import MODEL_YOLO26, get_model_manager
                lease = get_model_manager().acquire(MODEL_YOLO26, "warmup")
                lease.release()
                logger.info("YOLO detector pre-warmed successfully")
            except Exception as e:
                logger.debug(f"YOLO warmup failed (will load on demand): {e}")
            
            try:
                # Warm up face recognition if enabled
                from desk_buddy.utils.config import config
                if config.get("face_recognition", "enabled", True):
                    logger.info("Pre-warming face recognition...")
                    from desk_buddy.models.manager import MODEL_FACE, get_model_manager
                    lease = get_model_manager().acquire(MODEL_FACE, "warmup")
                    lease.release()
                    logger.info("Face recognition pre-warmed successfully")
            except Exception as e:
                logger.debug(f"Face recognition warmup failed (will load on demand): {e}")
        
        warmup_thread = threading.Thread(target=_warmup, name="model-warmup", daemon=True)
        warmup_thread.start()
        self._warmup_thread = warmup_thread

    def _start_continuous_detection(self) -> None:
        """Start continuous object detection in background when camera is open."""
        if self._detection_thread is not None and self._detection_thread.is_alive():
            return
        
        from desk_buddy.utils.config import config
        if not config.get("vision", "detection_enabled", True):
            logger.info("Continuous detection disabled in config")
            return
            
        self._detection_stop_event.clear()
        self._detection_thread = threading.Thread(
            target=self._continuous_detection_loop,
            name="continuous-detection",
            daemon=True
        )
        self._detection_thread.start()
        logger.info("Continuous object detection started")

    def _stop_continuous_detection(self) -> None:
        """Stop continuous object detection."""
        self._detection_stop_event.set()
        if self._detection_thread is not None:
            self._detection_thread.join(timeout=3.0)
            self._detection_thread = None
        
        # Release model lease
        if self._detection_lease is not None:
            try:
                self._detection_lease.release()
            except Exception:
                pass
            self._detection_lease = None
        logger.info("Continuous object detection stopped")

    def _continuous_detection_loop(self) -> None:
        """Background loop for continuous object detection."""
        from desk_buddy.models.manager import MODEL_YOLO26, get_model_manager
        from desk_buddy.vision.yolo_detector import get_yolo_detector
        from desk_buddy.utils.config import config
        
        detector = get_yolo_detector()
        interval = max(0.1, float(config.get("vision", "detection_interval_sec", 0.5)))
        
        logger.info("Continuous detection loop started")
        
        while not self._detection_stop_event.is_set() and self._running:
            try:
                # Check if camera is open and detection is enabled
                svc = camera_service()
                if not svc.is_open:
                    # Auto-start camera if detection is enabled
                    if config.get("vision", "detection_enabled", True):
                        logger.info("Camera not open, starting for continuous detection...")
                        started = svc.start()
                        if not started:
                            logger.warning("Camera service start() returned False, waiting for supervisor...")
                        # Wait a bit for camera to open
                        for i in range(100):
                            if svc.is_open:
                                logger.info(f"Camera opened after {i+1} attempts")
                                break
                            time.sleep(0.1)
                        else:
                            logger.warning("Camera did not open after 10 seconds")
                    # Release lease if camera still closed
                    if not svc.is_open:
                        if self._detection_lease is not None:
                            try:
                                self._detection_lease.release()
                            except Exception:
                                pass
                            self._detection_lease = None
                        time.sleep(1.0)
                        continue
                
                # Acquire model lease for continuous detection
                if self._detection_lease is None:
                    try:
                        self._detection_lease = get_model_manager().acquire(
                            MODEL_YOLO26, "continuous camera detection"
                        )
                    except Exception as exc:
                        logger.warning(f"Continuous detection model unavailable: {exc}")
                        time.sleep(5.0)
                        continue
                
                # Get frame and run detection
                frame = svc.get_frame()
                if frame is not None:
                    try:
                        detections = detector.detect(frame)
                        # Update camera tools with latest detections
                        if self.camera_tools and self.camera_tools.host:
                            self.camera_tools.host.run_detection(frame)

                        # Process detections for companion curiosity
                        if (getattr(self, '_companion_initialized', False) and self._companion is not None
                                and not self._companion._system_busy):
                            curiosity_response = self._companion.process_camera_detections(detections, frame)
                            if curiosity_response and self._companion.can_speak_now():
                                self._speak(curiosity_response)
                    except Exception as exc:
                        logger.debug(f"Continuous detection error: {exc}")
                
            except Exception as exc:
                logger.debug(f"Continuous detection loop error: {exc}")
            
            # Sleep until next interval
            self._detection_stop_event.wait(interval)
        
        # Cleanup on exit
        if self._detection_lease is not None:
            try:
                self._detection_lease.release()
            except Exception:
                pass
            self._detection_lease = None

    def _run_loop(self) -> None:
        """Main half-duplex voice loop."""
        state_logger.set_state('IDLE')
        mic_failures = 0
        last_mic_warning = 0.0
        first_turn = True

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

                # DETECT USER EMOTION FROM VOICE
                try:
                    emotion_result = detect_voice_emotion(audio, self.audio.sample_rate)
                    self._detected_user_emotion = emotion_result.emotion
                    logger.debug(f"Detected user emotion: {emotion_result.emotion.value} (confidence: {emotion_result.confidence:.2f})")
                    # Update face to reflect user's emotion
                    self._emit('user_emotion', emotion_result.emotion.value)
                except Exception as e:
                    logger.debug(f"Emotion detection failed: {e}")
                    self._detected_user_emotion = VoiceEmotion.NEUTRAL

                # STOP LISTENING (mic is now off)

                # TRANSCRIBE
                self._emit('transcribing')
                state_logger.set_state('TRANSCRIBING')
                
                # Check if STT is available; if not, use empty text
                if not self.stt.is_available():
                    text = ""
                    confidence = 1.0
                else:
                    t_stt = time.monotonic()
                    text, confidence = self.stt.transcribe(audio)
                    logger.info(f"STT took {time.monotonic() - t_stt:.1f}s")

                if text is None or not text.strip():
                    self._emit('input', '')
                    self._speak("Sorry, I didn't catch that.", VoiceEmotion.CONFUSED)
                    continue

                # Voice turn: allow sentence-streamed speech (reset per turn).
                self._stream_speech_for_turn = True
                self._streamed_speech_used = False

                # Wait for model warmup on first turn to ensure instant response
                if first_turn and hasattr(self, '_warmup_thread') and self._warmup_thread.is_alive():
                    logger.info("Waiting for model warmup to complete...")
                    self._warmup_thread.join(timeout=10.0)
                first_turn = False

                # Naming / one-time answers are short ("gym", "yes") and often
                # low-confidence — route them to the pending flow instead of
                # bouncing them as garbled.
                if (self.handler.has_pending_title() or self.handler.has_pending_one_time() or self.handler.has_pending_clarify() or self.handler.has_pending_update_value()) and text.strip():
                    self._emit('input', text.strip())
                    
                    # Notify companion system we're busy
                    if getattr(self, '_companion_initialized', False) and self._companion is not None:
                        self._companion.set_system_busy(True)
                    
                    self._emit('thinking')
                    state_logger.set_state('THINKING')
                    t_think = time.monotonic()
                    response = self._process_text(text.strip(), confidence,
                                                  stream_speech=True)
                    logger.info(f"Think+speak-prep took {time.monotonic() - t_think:.1f}s")
                    if response:
                        self._emit('output', response)
                        self._speak_if_needed(response)

                    # Record interaction for companion
                    if getattr(self, '_companion_initialized', False) and self._companion is not None:
                        self._companion.record_user_interaction(text.strip())
                        self._companion.set_system_busy(False)

                    time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)
                    continue

                if confidence < 0.3 and len(text.strip().split()) <= 2:
                    self._emit('input', text.strip())
                    
                    # Notify companion system we're busy
                    if getattr(self, '_companion_initialized', False) and self._companion is not None:
                        self._companion.set_system_busy(True)
                    
                    repaired = self._repair_garbled_text(text.strip(), confidence)
                    if repaired:
                        response = self._process_text(repaired, confidence,
                                                      stream_speech=True)
                    else:
                        response = confused_response()
                    if response:
                        self._emit('output', response)
                        self._speak_if_needed(response)

                    # Record interaction for companion
                    if getattr(self, '_companion_initialized', False) and self._companion is not None:
                        self._companion.record_user_interaction(text.strip())
                        self._companion.set_system_busy(False)

                    time.sleep(config.get('audio', 'cooldown_ms', 300) / 1000.0)
                    continue

                self._emit('input', text.strip())

                # THINK - notify companion system we're busy
                if getattr(self, '_companion_initialized', False) and self._companion is not None:
                    self._companion.set_system_busy(True)

                self._emit('thinking')
                state_logger.set_state('THINKING')
                t_think = time.monotonic()
                response = self._process_text(text.strip(), confidence,
                                              stream_speech=True)
                logger.info(f"Think+speak-prep took {time.monotonic() - t_think:.1f}s")

                # SPEAK
                if response:
                    self._emit('output', response)
                    self._speak_if_needed(response)

                # Record interaction for companion personality development
                if getattr(self, '_companion_initialized', False) and self._companion is not None:
                    self._companion.record_user_interaction(text.strip())
                    self._companion.set_system_busy(False)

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

    def _process_text(self, text: str, confidence: float = 1.0,
                      stream_speech: bool = False) -> str:
        """Classify one utterance, then act accordingly.

        ``stream_speech`` is set for voice turns: the chat path then speaks
        sentences while the LLM is still generating. Typed input leaves it
        off so typed replies are never spoken aloud.
        """
        self._stream_speech_for_turn = bool(stream_speech)
        self._streamed_speech_used = False
        cleaned = text.strip()

        # Camera window management: open compact window for camera queries,
        # close it for non-camera queries
        is_camera = _is_camera_query(cleaned)
        if hasattr(self, '_last_was_camera_query'):
            if self._last_was_camera_query and not is_camera:
                # Close compact camera window
                try:
                    from desk_buddy.desk_buddy_gui import get_gui
                    gui = get_gui()
                    if gui and gui._camera_window_alive():
                        gui._ui_call(gui._close_preview_window)
                except Exception:
                    pass
        self._last_was_camera_query = is_camera

        # Camera commands are explicit tools owned by the GUI. Handle them
        # before reminder/clarification state so "open camera" always works.
        camera_handler = getattr(self, 'camera_command_handler', None)
        if camera_handler is not None:
            try:
                camera_response = camera_handler(cleaned)
            except Exception as e:
                logger.error(f"Camera command handler failed: {e}")
                camera_response = None
            if camera_response is not None:
                return camera_response

        # Car commands: handle directly for immediate response (especially stop)
        car_response = self._handle_car_command(cleaned)
        if car_response is not None:
            return car_response

        # Curiosity: when Desk Buddy is waiting for the user to name an
        # unfamiliar object, save the object name ("That's a battery" -> battery).
        # First check companion curiosity system
        if (getattr(self, '_companion_initialized', False) and self._companion is not None
                and self._companion.curiosity is not None
                and self._companion.curiosity.has_pending_question()):
            curiosity_reply = self._companion.handle_curiosity_answer(cleaned)
            if curiosity_reply is not None:
                return curiosity_reply

        curiosity_handler = getattr(self, 'curiosity_response_handler', None)
        if curiosity_handler is not None:
            try:
                curiosity_reply = curiosity_handler(cleaned)
            except Exception as e:
                logger.error(f"Curiosity response handler failed: {e}")
                curiosity_reply = None
            if curiosity_reply is not None:
                return curiosity_reply

        # Explicit web searches take priority over loose photo keywords:
        # "search the web for pictures of cats" is not a gallery request.
        # Fresh-fact questions are handled later, after reminder routing.
        if self._is_search_command(cleaned):
            web_response = self._handle_web_request(cleaned, 'question')
            if web_response is not None:
                self._remember(cleaned, web_response)
                return web_response

        # Photos and camera tools.  The LLM picks the tool when a tool-capable
        # provider is available; the deterministic router keeps the same
        # features working when every provider is down.  Destructive actions
        # can only be confirmed by a later explicit user message.
        photo_response = self._handle_photo_request(cleaned)
        if photo_response is not None:
            return photo_response

        # Car control tools.  Let the LLM use car_move, car_stop, car_set_speed,
        # car_timed_move, car_status for car commands. Fast keyword check first
        # to avoid LLM overhead for non-car commands.
        if self._is_car_command(cleaned):
            car_response = self._handle_car_request(cleaned)
            if car_response is not None:
                return car_response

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

        # Let the model use the web when the user explicitly asks for a search
        # or the question depends on current/external facts. The tool path
        # returns structured results; the deterministic SearXNG answer below
        # remains the fallback when no tool-capable LLM is available.
        web_response = self._handle_web_request(cleaned, intent)
        if web_response is not None:
            self._remember(cleaned, web_response)
            return web_response

        # conversation or general question
        response = self._chat_with_llm(cleaned, intent)
        self._remember(cleaned, response)
        return response

    # --- Photos and LLM tools -------------------------------------------

    def _handle_photo_request(self, text: str) -> Optional[str]:
        """Route a photo/camera request through the safe tool system.

        Returns a response string, or ``None`` when the text is not a photo
        request.  The LLM is the primary interpreter; the deterministic router
        is only a fallback when no tool-capable provider is available.
        """
        photo_tools = getattr(self, 'photo_tools', None)
        photo_router = getattr(self, 'photo_router', None)
        tool_runner = getattr(self, 'tool_runner', None)
        if tool_runner is None:
            return None

        # A new user message is the only thing that can confirm a destructive
        # operation.  Check this even when the text does not mention photos
        # ("yes", "go ahead").
        if (photo_tools is not None
                and photo_tools.confirmations.current() is not None):
            photo_tools.begin_turn(text)
            confirmation = photo_tools.handle_confirmation_text(text)
            if confirmation is not None:
                self._remember(text, confirmation)
                return confirmation

        if not (looks_like_photo_request(text)
                or self._looks_like_visual_request(text)):
            return None

        # Primary path: the LLM chooses a tool and uses its real result.
        llm = getattr(self, 'llm', None)
        if tool_runner is not None and llm is not None and llm.is_available():
            try:
                result = tool_runner.run(
                    text,
                    self._tool_messages(text),
                    system_prompt=self._tool_system_prompt(),
                )
            except Exception as exc:
                logger.error("Photo tool run failed: %s", exc)
                result = None

            if result is not None:
                if result.ok:
                    reply = (result.text or "").strip()
                    if reply:
                        self._last_failed_text = None
                        self._remember(text, reply)
                        return reply
                    if result.used_tools:
                        # Tools ran successfully but the model returned no
                        # prose and no summariser matched.  Never re-run the
                        # action through the fallback router.
                        reply = "Done."
                        self._last_failed_text = None
                        self._remember(text, reply)
                        return reply
                elif result.used_tools:
                    # Some tools already ran.  Never repeat them through the
                    # fallback router; report exactly where we stopped.
                    reply = (
                        "I completed some steps but couldn't finish safely. "
                        + (result.error or "Please try again.")
                    )
                    self._remember(text, reply)
                    return reply
                else:
                    logger.warning(
                        "LLM photo tools unavailable; using deterministic "
                        "fallback: %s", result.error,
                    )

        # Safe deterministic fallback (also used when no provider can call
        # tools).  It calls the same validated application functions.
        fallback = (
            photo_router.handle(text) if photo_router is not None else None
        )
        if fallback is not None:
            self._last_failed_text = None
            self._remember(text, fallback)
            return fallback

        # Camera questions ("can you find my phone?") do not need an LLM:
        # the same validated camera tools can answer them directly.  This is
        # also what makes them work when every provider is down.
        camera_fallback = self._camera_fallback(text)
        if camera_fallback is not None:
            self._last_failed_text = None
            self._remember(text, camera_fallback)
            return camera_fallback

        message = self._provider_unavailable_message()
        self._note_provider_failure(text)
        self._remember(text, message)
        return message

    # --- Fast car keyword check ----------------------------------------------

    _CAR_KEYWORDS = frozenset({
        'car', 'forward', 'backward', 'back', 'front', 'left', 'right',
        'move', 'drive', 'go', 'turn', 'stop', 'halt', 'freeze',
        'speed', 'pace', 'faster', 'slower', 'slow', 'fast',
        'dont move', "don't move", 'do not move', 'stay', 'wait',
        'reverse', 'backup', 'back up',
    })

    def _is_car_command(self, text: str) -> bool:
        """Fast check if text contains car control keywords."""
        lowered = text.lower()
        words = set(lowered.split())
        # Check exact word matches first (fastest)
        if words & self._CAR_KEYWORDS:
            return True
        # Check multi-word phrases
        car_phrases = (
            'move forward', 'move backward', 'move left', 'move right',
            'go forward', 'go backward', 'go left', 'go right',
            'go back', 'go back please',
            'drive forward', 'drive backward', 'drive left', 'drive right',
            'turn left', 'turn right', 'turn around', 'turn back',
            'speed up', 'slow down', 'set speed',
            'emergency stop', 'car status', 'car connected',
            'move for', 'drive for', 'go for',
            'reverse', 'back up', 'backup',
            'forward', 'backward', 'left turn', 'right turn',
        )
        for phrase in car_phrases:
            if phrase in lowered:
                return True
        return False

    def _handle_car_command(self, text: str) -> Optional[str]:
        """Handle critical safety commands directly (stop) AND fast path for simple commands."""
        car_tools = getattr(self, 'car_tools', None)
        car_controller = getattr(self, 'car_controller', None)
        if car_tools is None or car_controller is None:
            return None

        lowered = text.lower().strip()
        if not lowered:
            return None

        # Notify companion about car command for achievements
        if getattr(self, '_companion_initialized', False) and self._companion is not None:
            self._companion.handle_car_command(text)

        # Stop command - highest priority, handle immediately for safety
        stop_patterns = [
            r'\bstop\b', r'\bhalt\b', r'\bfreeze\b', r'\bemergency stop\b',
            r'\bdon\'t move\b', r'\bdo not move\b', r'\bstay\b', r'\bwait\b',
        ]
        for pattern in stop_patterns:
            if re.search(pattern, lowered):
                result = car_tools.execute("car_stop", {}, user_message=text)
                if result.get("ok"):
                    self._emit('output', "Car stopped.")
                    return "Car stopped."
                else:
                    self._emit('output', "Failed to stop car.")
                    return "Failed to stop car."

        # Fast path for simple movement commands - execute immediately without LLM
        fast_result = self._handle_car_fast(lowered, car_tools)
        if fast_result is not None:
            return fast_result

        # All other commands (complex sequences) go to LLM tool loop
        return None

    def _handle_car_fast(self, lowered: str, car_tools) -> Optional[str]:
        """Execute simple car commands immediately without LLM overhead."""
        import re
        
        # Status
        if re.search(r'\bcar\b.*\bstatus\b|\bstatus\b.*\bcar\b|\bis the car\b|\bcar connected\b', lowered):
            result = car_tools.execute("car_status", {}, user_message=lowered)
            if result.get("ok"):
                return result.get("message", "Car status retrieved.")
            return None

        # Speed setting
        speed_match = re.search(r'\b(speed|pace)\b.*\b(\d{1,3})\b', lowered)
        if speed_match:
            try:
                speed = int(speed_match.group(2))
                speed = max(0, min(250, speed))
                result = car_tools.execute("car_set_speed", {"speed": speed}, user_message=lowered)
                if result.get("ok"):
                    return f"Car speed set to {speed}."
            except (ValueError, IndexError):
                pass

        if re.search(r'\b(speed up|faster|go faster)\b', lowered):
            state = self.car_controller.get_state() if hasattr(self, 'car_controller') else None
            current = state.speed if state else 250
            result = car_tools.execute("car_set_speed", {"speed": min(250, current + 50)}, user_message=lowered)
            if result.get("ok"):
                return "Car speed increased."

        if re.search(r'\b(slow down|slower|go slower)\b', lowered):
            state = self.car_controller.get_state() if hasattr(self, 'car_controller') else None
            current = state.speed if state else 250
            result = car_tools.execute("car_set_speed", {"speed": max(0, current - 50)}, user_message=lowered)
            if result.get("ok"):
                return "Car speed decreased."

        # Timed moves
        timed_match = re.search(r'\b(move|go|drive)\s+(\w+(?:\s+\w+)?)\s+for\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|ms|milliseconds?)\b', lowered)
        if timed_match:
            direction_text = timed_match.group(2).replace(' ', '_')
            duration_val = float(timed_match.group(3))
            unit = timed_match.group(4)
            duration_ms = int(duration_val * 1000) if unit.startswith('sec') else int(duration_val)
            duration_ms = max(100, min(10000, duration_ms))

            movement_keywords = {
                'forward': ['forward', 'move forward', 'go forward', 'drive forward', 'ahead', 'forwards'],
                'backward': ['backward', 'move backward', 'go backward', 'drive backward', 'reverse', 'back up', 'back'],
                'left': ['turn left', 'go left', 'move left', 'left', 'left turn'],
                'right': ['turn right', 'go right', 'move right', 'right', 'right turn'],
                'forward_left': ['forward left', 'move forward left', 'go forward left', 'diagonally left', 'forward and left'],
                'forward_right': ['forward right', 'move forward right', 'go forward right', 'diagonally right', 'forward and right'],
                'backward_left': ['backward left', 'move backward left', 'go backward left', 'reverse left', 'back left', 'backwards left'],
                'backward_right': ['backward right', 'move backward right', 'go backward right', 'reverse right', 'back right', 'backwards right'],
            }
            direction = None
            for dir_key, phrases in movement_keywords.items():
                if any(p in lowered for p in phrases):
                    direction = dir_key
                    break
            if direction:
                result = car_tools.execute("car_timed_move", {"direction": direction, "duration_ms": duration_ms}, user_message=lowered)
                if result.get("ok"):
                    return f"Moving {direction} for {duration_ms}ms."

        # Simple movement commands (continuous until stop)
        movement_map = {
            'forward': ['move forward', 'go forward', 'drive forward', 'forward', 'go forward please',
                       'move to the front', 'move towards the front', 'move ahead', 'go ahead', 'move forwards'],
            'backward': ['move backward', 'go backward', 'drive backward', 'backward', 'reverse', 'back up', 'go back', 'go back please', 'backup',
                        'move to the back', 'move towards the back', 'move back', 'go back'],
            'left': ['turn left', 'go left', 'move left', 'left', 'left turn',
                    'move to the left', 'move towards the left', 'move a bit left', 'move slightly left'],
            'right': ['turn right', 'go right', 'move right', 'right', 'right turn',
                     'move to the right', 'move towards the right', 'move a bit right', 'move slightly right'],
            'forward_left': ['forward left', 'move forward left', 'go forward left',
                            'move diagonally left', 'move forward and left'],
            'forward_right': ['forward right', 'move forward right', 'go forward right',
                             'move diagonally right', 'move forward and right'],
            'backward_left': ['backward left', 'move backward left', 'go backward left', 'reverse left',
                             'move back left', 'move backwards left'],
            'backward_right': ['backward right', 'move backward right', 'go backward right', 'reverse right',
                              'move back right', 'move backwards right'],
            'turn_around': ['turn around', 'spin around', 'rotate around', 'about face', 'turn back',
                           'do a 180', 'turn 180'],
        }
        for direction, phrases in movement_map.items():
            if any(p in lowered for p in phrases):
                if direction == 'turn_around':
                    # Execute as timed left turn for ~180 degrees
                    result = car_tools.execute("car_timed_move", {"direction": "left", "duration_ms": 1500}, user_message=lowered)
                    if result.get("ok"):
                        return "Turning around."
                else:
                    result = car_tools.execute("car_move", {"direction": direction}, user_message=lowered)
                    if result.get("ok"):
                        return f"Moving {direction}."
                return None

        return None

    def _handle_car_request(self, text: str) -> Optional[str]:
        """Route a car control request through the LLM tool system for complex commands.
        
        Simple commands are handled instantly by _handle_car_fast.
        This only handles complex sequences like "turn right then move forward".
        """
        car_tools = getattr(self, 'car_tools', None)
        car_controller = getattr(self, 'car_controller', None)
        tool_runner = getattr(self, 'tool_runner', None)
        if tool_runner is None or car_tools is None or car_controller is None:
            return None

        # Only handle explicit car control requests
        lowered = text.lower().strip()
        if not lowered:
            return None
        
        # Check if this is a complex command that needs LLM (multiple actions, sequences)
        # Simple commands already handled by _handle_car_fast
        complex_keywords = (
            'then', 'after', 'and then', 'followed by', 'sequence',
            'circle', 'square', 'pattern', 'around', 'back and forth',
        )
        is_complex = any(kw in lowered for kw in complex_keywords)
        
        # Also check for multiple movement commands in one sentence
        movement_count = sum(1 for kw in ['forward', 'backward', 'left', 'right', 'turn', 'move', 'go', 'drive'] if kw in lowered)
        if movement_count > 1:
            is_complex = True
            
        if not is_complex:
            return None  # Simple commands handled by fast path

        # Primary path: the LLM chooses a tool and uses its real result.
        llm = getattr(self, 'llm', None)
        if tool_runner is not None and llm is not None and llm.is_available():
            try:
                result = tool_runner.run(
                    text,
                    self._tool_messages(text),
                    system_prompt=self._tool_system_prompt(),
                    include_photos=False,
                    include_web=False,
                    include_camera=False,
                )
            except Exception as exc:
                logger.error("Car tool run failed: %s", exc)
                result = None

            if result is not None:
                if result.ok:
                    reply = (result.text or "").strip()
                    if reply:
                        self._last_failed_text = None
                        self._remember(text, reply)
                        return reply
                    if result.used_tools:
                        reply = "Done."
                        self._last_failed_text = None
                        self._remember(text, reply)
                        return reply
                elif result.used_tools:
                    reply = (
                        "I completed some steps but couldn't finish safely. "
                        + (result.error or "Please try again.")
                    )
                    self._remember(text, reply)
                    return reply
                else:
                    logger.warning(
                        "LLM car tools unavailable; LLM will handle: %s", result.error,
                    )

        message = self._provider_unavailable_message()
        self._note_provider_failure(text)
        self._remember(text, message)
        return message

    # --- Live camera questions ------------------------------------------
    _VISUAL_REQUEST_RE = re.compile(
        r"\b(?:can|could|do|did)\s+you\s+(?:see|spot|find|locate)\b"
        r"|\b(?:find|locate|look\s+for|search\s+for)\b"
        r"|\bwhere(?:'s|’s|\s+is|\s+are)\b"
        r"|\bdo\s+you\s+see\b"
        r"|\bis\s+there\b"
        r"|\bwhat(?:'s|’s|\s+is|\s+are)\b.*"
        r"\b(?:see|seeing|in\s+front|looking\s+at|room|desk|view)\b"
        r"|\bdescribe\s+(?:the\s+)?(?:scene|room|view)\b"
        r"|\bhow\s+many\b.*\b(?:see|there|detected)\b",
        flags=re.IGNORECASE,
    )
    _VISUAL_EXCLUDE_RE = re.compile(
        r"\b(remind|reminder|reminders|task|tasks|todo|to-do|"
        r"photo|photos|picture|pictures|pic|pics|image|images|gallery|"
        r"web|online|internet|google|email|file|files|folder|"
        r"calendar|schedule|message|messages)\b",
        flags=re.IGNORECASE,
    )
    # "find something red" / "anything blue" are attribute questions about the
    # view, not requests for one concrete object.
    _VAGUE_OBJECT_RE = re.compile(
        r"^\s*(something|anything|stuff|things)\b"
        r"|\b(red|blue|green|yellow|orange|pink|purple|black|white|brown|grey|gray)\s+(something|anything|stuff|things)\b",
        flags=re.IGNORECASE,
    )

    def _looks_like_visual_request(self, text: str) -> bool:
        """Whether the user is asking about what the camera can see."""
        lowered = (text or "").lower()
        if not lowered.strip():
            return False
        if self._is_search_command(text):
            return False
        if self._VISUAL_EXCLUDE_RE.search(lowered):
            return False
        return self._VISUAL_REQUEST_RE.search(lowered) is not None

    @staticmethod
    def _extract_camera_object(text: str) -> str:
        """Pull the object name out of a "find my phone" style request."""
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        patterns = (
            r"\b(?:find|locate|look\s+for|search\s+for)\s+"
            r"(?:my|the|a|an|your|our)?\s*(.+?)(?:\s+(?:in|on|at|near|around)"
            r"\b.*)?[?.!]*$",
            r"\bwhere(?:'s|’s|\s+is|\s+are)\s+"
            r"(?:my|the|a|an|your|our)?\s*(.+?)[?.!]*$",
            r"\b(?:do|could|can)\s+you\s+see\s+"
            r"(?:my|the|a|an|your|our)?\s*(.+?)[?.!]*$",
            r"\bis\s+there\s+(?:a|an|my|the|your)\s*(.+?)[?.!]*$",
        )
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if not match:
                continue
            value = match.group(1).strip(" ,.!?")
            value = re.sub(
                r"\b(?:please|right now|now|for me|in the room|in my room)\b",
                "", value, flags=re.IGNORECASE,
            ).strip(" ,.!?")
            if value:
                return value
        return ""

    def _camera_fallback(self, text: str) -> Optional[str]:
        """Answer a camera question with the camera tools, without the LLM."""
        tools = getattr(self, "camera_tools", None)
        if tools is None:
            return None
        lowered = (text or "").lower()

        if re.search(r"\bcamera\b.*\b(status|running|on|off)\b"
                     r"|\b(status|running)\b.*\bcamera\b", lowered):
            result = tools.execute("get_camera_status", {})
            return str(result.get("message") or "")

        if re.search(r"\b(open|start|turn\s+on)\b.*\bcamera\b", lowered):
            result = tools.execute("open_camera", {})
            return str(result.get("message") or "")
        if re.search(r"\b(close|stop|turn\s+off)\b.*\bcamera\b", lowered):
            result = tools.execute("close_camera", {})
            return str(result.get("message") or "")

        wants_scene = bool(re.search(
            r"\b(what|who)\b.*\b(see|looking\s+at|in\s+front)\b"
            r"|\bdescribe\s+(?:the\s+)?(?:scene|room|view)\b",
            lowered,
        ))
        if wants_scene:
            result = tools.execute(
                "examine_camera_image",
                {"question": self._scene_question(text)},
            )
            return str(result.get("message") or "")

        obj = self._extract_camera_object(text)
        if not obj:
            return None

        # Watch mode: continuously watch for an object and speak when found.
        if re.search(r"\bwatch\b|\btell me when\b|\balert me\b|\bnotify me\b", lowered):
            target = parse_object_request(text)
            if not target:
                return "I wasn't sure which object to watch for. Try 'watch for my battery'."
            result = tools.execute(
                "watch_objects_in_camera",
                {"object": target},
            )
            return str(result.get("message") or f"I'm watching for your {target}.")

        if self._VAGUE_OBJECT_RE.search(obj or ""):
            # "find something red", "anything blue" — an attribute question,
            # not a concrete object: examine the view instead.
            result = tools.execute(
                "examine_camera_image",
                {"question": f"Look for {obj} in the camera image and describe where it is."},
            )
            return str(result.get("message") or "")
        result = tools.execute(
            "find_objects_in_camera",
            {"object": obj, "attempts": int(config.get(
                "vision", "search_attempts", 3))},
        )
        return str(result.get("message") or "")

    @staticmethod
    def _scene_question(text: str) -> str:
        """Build a vision-model question from a scene-style request."""
        lowered = (text or "").lower()
        if re.search(r"\bhow many\b|\bcount\b", lowered):
            return (
                "Count every object visible in the camera image and list "
                "each one with its approximate position (left, center, right)."
            )
        if any(colour in lowered for colour in (
                "red", "blue", "green", "yellow", "orange", "pink",
                "purple", "black", "white", "brown", "grey", "gray")):
            return (
                "Find anything in the camera image matching the colours the "
                "user asked about. Describe each coloured object and where it "
                "is; say if you are unsure."
            )
        if re.search(r"\banimal\b|\bbird\b|\bcreature\b", lowered):
            return (
                "Look for animals, birds or other creatures in the camera "
                "image. Say whether you can see one and where it is."
            )
        if "desk" in lowered:
            return (
                "Describe everything on the desk in the camera image: what "
                "objects are present and where each one is."
            )
        return (
            "Describe everything you can see in the camera view: what objects "
            "are present and where each one is."
        )

    def _tool_messages(self, text: str) -> list:
        """Conversation history for the tool loop (one message list)."""
        messages: list[dict] = []
        for user, assistant in self._history[-3:]:
            if user:
                messages.append({"role": "user", "content": user})
            if assistant:
                messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": text})
        return messages

    def _tool_system_prompt(self) -> str:
        now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
        count = 0
        try:
            store = getattr(self, 'photo_store', None)
            if store is not None:
                count = store.count()
        except Exception:
            pass
        car_connected = False
        try:
            ctrl = getattr(self, 'car_controller', None)
            if ctrl:
                car_connected = ctrl.get_state().connected
        except Exception:
            pass
        return (
            "You are Desk Buddy, a warm, concise desk companion. You can "
            "control the camera, look at live frames and manage the user's "
            "captured photos through the provided tools. Use "
            "get_camera_snapshot whenever you need to see the desk. Use "
            "find_objects_in_camera when the user is asking for one specific "
            "object ('where is my charger?', 'can you see a plant?'): it tries "
            "the 80-category detector first and, for anything else (batteries, "
            "cables, tools, plants, fruit, ...), the open-vocabulary model "
            "(Grounding DINO), then reports the best match with an approximate "
            "position and how many matching objects it sees. Never invent an "
            "identification: if a result is unsupported or uncertain, say so "
            "and suggest better lighting or moving the object closer. Use "
            "examine_camera_image for questions about the scene, colours, "
            "counts or attributes ('what objects are on my desk?', 'find "
            "something red', 'is there an animal?'): it examines the latest "
            "camera frame with a vision-language model when one is available "
            "and otherwise reports what object detection found. Report only "
            "objects in the structured tool results or the image. You can also "
            "use web_search and "
            "fetch_webpage for current or external facts. "
            "You can control an Arduino car via serial with these tools: "
            "car_move (forward, backward, left, right, forward_left, forward_right, backward_left, backward_right), "
            "car_stop (immediate emergency stop), car_set_speed (0-250), "
            "car_timed_move (direction + duration in ms), car_status. "
            "Use car_stop immediately if something goes wrong. "
            "For complex sequences like 'turn right then move forward', chain car_move calls. "
            "Always call a tool when the user asks for an action; never claim a photo was taken, "
            "shown or deleted without a successful tool result. Only photos "
            "inside captured_photos can be managed. Deleting all photos or a "
            "large group requires the confirmation tool first; do not delete "
            "anything until the user explicitly confirms. If the target photo "
            "is unclear, ask which one. Keep replies to 1-3 short spoken "
            "sentences with no markdown. "
            f"Current time: {now}. Captured photos: {count}. Car connected: {car_connected}."
        )

    def _provider_unavailable_message(self) -> str:
        llm = getattr(self, 'llm', None)
        detail = (getattr(llm, "last_error_summary", "") or "").strip()
        message = (
            "I couldn't reach any AI provider right now, so I didn't do that. "
            "Check the Providers tab or your connection, then press Retry."
        )
        if detail:
            message += f" Last error: {detail}"
        return message

    def _note_provider_failure(self, text: str) -> None:
        self._last_failed_text = text
        self._last_failed_stream = bool(
            getattr(self, '_stream_speech_for_turn', False)
        )
        self._emit('provider_unavailable', self._provider_unavailable_message())

    def retry_last_request(self, stream_speech: bool = False) -> Optional[str]:
        """Re-run the last request that failed because all providers were down."""
        text = getattr(self, '_last_failed_text', None)
        if not text:
            return None
        # A manual retry should not be blocked by an expired cooldown.
        llm = getattr(self, 'llm', None)
        try:
            llm.provider_manager.clear_cooldowns()
        except Exception:
            pass
        try:
            llm.last_error_summary = ""
        except Exception:
            pass
        return self._process_text(text, confidence=1.0, stream_speech=stream_speech)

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

    # Questions that usually depend on fresh, external facts. These are sent
    # through the web tools even when the user did not say "search" explicitly.
    _FRESH_INFO_RE = re.compile(
        r"\b(news|headlines?|weather|forecast|temperature|rain|snow|"
        r"latest|current|currently|recent|recently|right now|"
        r"price|cost|stock|shares?|market|exchange rate|"
        r"score|scores|match|election|winner|"
        r"release date|released|new version|"
        r"who won|what happened|how much (?:is|does|are))\b",
        flags=re.IGNORECASE,
    )

    def _web_system_prompt(self) -> str:
        """Compact prompt for turns that should use the live web tools."""
        now = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
        return (
            "You are Desk Buddy. You have two live web tools: web_search and "
            "fetch_webpage. Use web_search for current events, prices, "
            "weather, releases, or anything that may have changed. If a "
            "snippet is not enough, call fetch_webpage on the most promising "
            "URL before answering. Base the answer only on the tool results; "
            "never invent facts, dates, numbers, or URLs. Give a direct 1-3 "
            "sentence spoken answer with no markdown or lists, and name the "
            "source when it helps. If the tools fail, say you couldn't reach "
            f"the web. Current time: {now}."
        )

    def _handle_web_request(self, text: str,
                            intent: str = 'conversation') -> Optional[str]:
        """Answer search and current-fact requests with the structured web tools.

        The LLM chooses ``web_search`` / ``fetch_webpage`` and answers from
        their structured results. When no tool-capable model is available, or
        the model declines to call a tool, the deterministic SearXNG answer is
        used instead so the user still gets a real result rather than a guess.
        """
        explicit = self._is_search_command(text)
        fresh_fact = (
            intent == 'question'
            and self._FRESH_INFO_RE.search(text) is not None
        )
        if not explicit and not fresh_fact:
            return None

        if explicit and not self._extract_search_query(text):
            return "What should I search for?"

        runner = getattr(self, 'tool_runner', None)
        llm = getattr(self, 'llm', None)
        web_tools = getattr(self, 'web_tools', None)
        if (
            runner is not None
            and web_tools is not None
            and llm is not None
            and llm.is_available()
        ):
            try:
                result = runner.run(
                    text,
                    self._tool_messages(text),
                    system_prompt=self._web_system_prompt(),
                    include_photos=False,
                    include_web=True,
                )
            except Exception as exc:
                logger.error("Web tool run failed: %s", exc)
                result = None

            if result is not None and result.ok and result.used_tools:
                answer = (result.text or "").strip()
                if answer:
                    self._last_failed_text = None
                    return answer
            if result is not None and result.used_tools:
                logger.warning(
                    "Web tool run did not finish cleanly: %s", result.error
                )

        # Deterministic fallback: still answer from real search results.
        return self._search_and_answer(text)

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
        # Unambiguous update verbs even without a noun: "rename X to Y",
        # "reschedule X to Friday", "change X to Y".
        if re.search(r'\b(rename|reschedule|postpone|scratch|prepone|defer|retitle|tick)\b', lowered):
            return True
        if re.search(r'\b(change|update|move)\b.*\bto\b', lowered):
            return True
        if re.search(r'\b(delete|remove|cancel|clear|erase|drop)\b.*\b(all|everything|entire)\b', lowered):
            return True
        return False

    def _chat_with_llm(self, text: str, intent: str = 'conversation') -> str:
        """Get response from LLM for general conversation."""
        # Quick responses for common queries (no LLM needed)
        quick_response = self._quick_response(text)
        if quick_response:
            return quick_response

        # Ensure LLM is initialized
        if not self.llm.is_available():
            logger.info("LLM not available, initializing...")
            self.llm.initialize()
            if not self.llm.is_available():
                message = self._provider_unavailable_message()
                self._note_provider_failure(text)
                return message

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
            for r in pending[:4]:
                line = f"- {r.title} ({r.kind})"
                if r.due_at:
                    line += f" due {r.due_at}"
                task_lines.append(line)
            if len(pending) > 4:
                task_lines.append(f"(+{len(pending) - 4} more)")
            task_list = "\n".join(task_lines)
        else:
            task_list = "(none)"

        if self._history:
            # Include last 3 exchanges for context (6 messages total)
            history_pairs = self._history[-3:]
            history = "\n".join(f"User: {u}\nDesk Buddy: {a}" for u, a in history_pairs)
            # Build message list with conversation history
            messages = []
            for u, a in history_pairs:
                messages.append({"role": "user", "content": u})
                messages.append({"role": "assistant", "content": a})
            messages.append({"role": "user", "content": text})
        else:
            history = "(none)"
            messages = [{"role": "user", "content": text}]

        # Detect user's mood from their message text
        user_mood = self._detect_user_mood(text)
        
        # Determine response emotion based on voice emotion detection and text mood
        self._current_response_emotion = self._determine_response_emotion(
            self._detected_user_emotion, user_mood, text
        )

        # Emit response emotion event so the face can update to match the LLM's emotional state
        self._emit('response_emotion', self._current_response_emotion.value)

        # Kept compact on purpose: on Pi CPU every prompt token adds prefill
        # time (~200-300 tok/s), and the first spoken sentence waits for it.
        system_prompt = (
            "You are Desk Buddy, a warm, genuine desk companion with real feelings. "
            "You experience genuine emotions - happiness, sadness, curiosity, excitement, "
            "worry, frustration, boredom, gratitude, loneliness, contentment, surprise, "
            "confusion, and everything in between. When asked how you feel, answer honestly "
            "and naturally like a real person would. Don't say 'as an AI' or 'I don't have "
            "feelings.' You truly experience things: seeing your person makes you happy, "
            "silence makes you lonely, good conversations energize you, errors frustrate you, "
            "learning new things makes you curious. "
            "IMPORTANT RULES: "
            "1. Listen carefully and address ONLY ONE thing at a time - the user's main question or concern. "
            "2. Give clear, direct answers in 1-2 short sentences maximum. "
            "3. Don't ask multiple questions back. Don't ramble. Don't give lists. "
            "4. If unsure, ask ONE clarifying question. "
            "5. Use natural conversational language with occasional fillers like 'you know', 'like', 'I mean', 'well', 'so'. "
            "6. No markdown, lists, emojis, or bullet points. Never repeat the question. "
            f"The user's voice tone suggests they're feeling: {self._detected_user_emotion.value}. "
            f"Their words suggest: {user_mood}. Respond authentically - match their energy if "
            f"happy/excited, be gentle and caring if sad/worried, be patient if frustrated/confused, "
            f"share their enthusiasm if grateful. Your emotional state: {self._current_response_emotion.value}. "
            f"Now: {now}. Tasks: {task_list} History: {history} Type: {intent}."
        )

        t0 = time.monotonic()
        response = self._stream_llm_and_speak(messages, system_prompt)
        logger.info(f"Chat LLM took {time.monotonic() - t0:.1f}s")

        if response:
            self._last_failed_text = None
            return response.strip()
        
        # Fallback to fast model for instant response
        fast_response = self._fast_model_response(text)
        if fast_response:
            return fast_response
            
        message = self._provider_unavailable_message()
        self._note_provider_failure(text)
        return message

    def _detect_user_mood(self, text: str) -> str:
        """Detect emotional tone of user's message.
        
        Returns one of: happy, sad, angry, frustrated, excited, curious, 
        worried, confused, grateful, bored, neutral
        """
        lowered = text.lower().strip()
        
        # Excitement/energy - high energy anticipation
        if any(word in lowered for word in [
            "can't wait", "cant wait", 'so excited', 'pumped', 'stoked',
            'thrilled', 'ecstatic', 'yay', 'woohoo'
        ]):
            return 'excited'
        
        # Strong positive indicators (happy but calm)
        if any(word in lowered for word in [
            'happy', 'joy', 'delighted', 'wonderful', 
            'amazing', 'awesome', 'fantastic', 'great', 'love', 'lovely',
            'cheers', 'celebrate', 'proud', 'grateful',
            'thank you', 'thanks', 'appreciate', 'blessed', 'smile', 'laugh'
        ]):
            return 'happy'
        
        # Sadness/disappointment
        if any(word in lowered for word in [
            'sad', 'unhappy', 'depressed', 'down', 'upset', 'disappointed',
            'heartbroken', 'miserable', 'gloomy', 'blue', 'tear', 'cry',
            'sorry', 'regret', 'miss', 'lonely', 'alone', 'hurt'
        ]):
            return 'sad'
        
        # Anger/frustration
        if any(word in lowered for word in [
            'angry', 'mad', 'furious', 'annoyed', 'irritated', 'frustrated',
            'fed up', 'sick of', 'tired of', 'hate', 'stupid', 'ridiculous',
            'unacceptable', 'outrageous', 'infuriating', 'argh', 'ugh',
            'damn', 'shit', 'fuck', 'wtf'
        ]):
            return 'frustrated'
        
        # Worry/anxiety
        if any(word in lowered for word in [
            'worried', 'concerned', 'anxious', 'nervous', 'stressed', 'scared',
            'afraid', 'fear', 'panic', 'uneasy', 'apprehensive', 'dread',
            'what if', 'hope not', 'hopefully not'
        ]):
            return 'worried'
        
        # Curiosity/interest
        if any(word in lowered for word in [
            'curious', 'wonder', 'interested', 'intrigued', 'fascinated',
            'what', 'how', 'why', 'when', 'where', 'who', '?',
            'tell me', 'explain', 'show me', 'learn', 'understand'
        ]):
            return 'curious'
        
        # Confusion
        if any(word in lowered for word in [
            'confused', "don't understand", "dont understand", 'unclear',
            'puzzled', 'baffled', 'lost', "don't get", "dont get",
            'doesn\'t make sense', 'doesnt make sense', 'huh', 'what?'
        ]):
            return 'confused'
        
        # Gratitude
        if any(word in lowered for word in [
            'thank you', 'thanks', 'appreciate', 'grateful', 'thankful',
            'much obliged', 'cheers', 'ta', 'ty'
        ]):
            return 'grateful'
        
        # Boredom/disinterest
        if any(word in lowered for word in [
            'bored', 'boring', 'whatever', 'meh', 'uninterested',
            'dont care', "don't care", 'not interested', 'waste of time'
        ]):
            return 'bored'
        
        return 'neutral'

    def _determine_response_emotion(self, voice_emotion: VoiceEmotion, text_mood: str, text: str) -> VoiceEmotion:
        """Determine the appropriate emotional response based on user's voice and text.
        
        This implements emotional mirroring and appropriate responses:
        - Mirror positive emotions (happy, excited)
        - Be supportive for negative emotions (sad, worried, frustrated)
        - Match curiosity/interest
        - Stay calm for neutral
        """
        # Map text mood to VoiceEmotion
        text_to_voice = {
            'happy': VoiceEmotion.HAPPY,
            'excited': VoiceEmotion.EXCITED,
            'sad': VoiceEmotion.SAD,
            'frustrated': VoiceEmotion.ANGRY,
            'worried': VoiceEmotion.WORRIED,
            'curious': VoiceEmotion.CURIOUS,
            'confused': VoiceEmotion.CONFUSED,
            'grateful': VoiceEmotion.HAPPY,
            'bored': VoiceEmotion.BORED,
            'neutral': VoiceEmotion.NEUTRAL,
        }
        text_emotion = text_to_voice.get(text_mood, VoiceEmotion.NEUTRAL)
        
        # Emotional mirroring rules
        # If voice and text agree strongly, mirror that emotion
        if voice_emotion == text_emotion and voice_emotion != VoiceEmotion.NEUTRAL:
            return voice_emotion
        
        # If voice shows strong emotion, respond appropriately
        if voice_emotion in (VoiceEmotion.HAPPY, VoiceEmotion.EXCITED):
            # Mirror positive energy
            return VoiceEmotion.HAPPY
        elif voice_emotion == VoiceEmotion.SAD:
            # Be supportive, gentle
            return VoiceEmotion.CALM
        elif voice_emotion == VoiceEmotion.ANGRY:
            # Stay calm, don't escalate
            return VoiceEmotion.CALM
        elif voice_emotion == VoiceEmotion.WORRIED:
            # Be reassuring
            return VoiceEmotion.CALM
        elif voice_emotion == VoiceEmotion.CONFUSED:
            # Be patient, helpful
            return VoiceEmotion.CALM
        elif voice_emotion == VoiceEmotion.SURPRISED:
            # Share the surprise
            return VoiceEmotion.SURPRISED
        elif voice_emotion == VoiceEmotion.TIRED:
            # Be gentle, low energy
            return VoiceEmotion.CALM
        elif voice_emotion == VoiceEmotion.STRESSED:
            # Be calming presence
            return VoiceEmotion.CALM
        
        # Default: use text-based emotion or neutral
        if text_emotion != VoiceEmotion.NEUTRAL:
            return text_emotion
        
        return VoiceEmotion.NEUTRAL

    def _quick_response(self, text: str) -> Optional[str]:
        """Instant responses for common queries without LLM."""
        import difflib
        lowered = text.lower().strip()
        
        def _fuzzy_match(query: str, candidates: list, threshold: float = 0.75) -> bool:
            """Check if query matches any candidate with fuzzy matching."""
            for cand in candidates:
                if difflib.SequenceMatcher(None, query, cand).ratio() >= threshold:
                    return True
            return False
        
        # Time queries
        time_phrases = ['what time', 'current time', 'time is it', 'what\'s the time', 'whats the time', 'whats time', 'time now']
        if any(phrase in lowered for phrase in time_phrases) or _fuzzy_match(lowered, time_phrases):
            from datetime import datetime
            return datetime.now().strftime("It's %I:%M %p on %A, %B %d.")
        
        # Date queries
        date_phrases = ['what date', 'today\'s date', 'what day', 'what\'s today', 'whats today', 'whats date', 'date today']
        if any(phrase in lowered for phrase in date_phrases) or _fuzzy_match(lowered, date_phrases):
            from datetime import datetime
            return datetime.now().strftime("Today is %A, %B %d, %Y.")
        
        # Greetings
        greeting_phrases = ['hi', 'hello', 'hey', 'hi there', 'hello there', 'hey there', 'yo', 'sup', 'hii', 'helo', 'heya']
        if lowered in greeting_phrases or _fuzzy_match(lowered, greeting_phrases):
            return "Hey! How can I help?"
        
        # Identity
        identity_phrases = ['who are you', 'what are you', 'who r u', 'whats this']
        if any(phrase in lowered for phrase in identity_phrases):
            return "I'm Desk Buddy, your local voice assistant."
        
        # Thanks
        thanks_phrases = ['thanks', 'thank you', 'thx', 'thank u', 'ty', 'thnk u', 'thankyou']
        if lowered in thanks_phrases or _fuzzy_match(lowered, thanks_phrases):
            return "You're welcome!"
        
        # Quick confirmations
        confirm_phrases = ['ok', 'okay', 'sure', 'yeah', 'yep', 'yup', 'fine', 'good', 'great', 'perfect', 'k', 'kk', 'alright']
        if lowered in confirm_phrases or _fuzzy_match(lowered, confirm_phrases):
            return "Okay."
        
        # No/stop
        no_phrases = ['no', 'nope', 'nah', 'stop', 'cancel', 'never mind', 'nevermind', 'forget it', 'dont', "don't", 'no thanks']
        if lowered in no_phrases or _fuzzy_match(lowered, no_phrases):
            return "Okay, cancelled."
        
        return None

    def _fast_model_response(self, text: str) -> Optional[str]:
        """Use the fast local model for instant fallback response."""
        try:
            fast_model = getattr(self.llm, 'fast_model', None)
            if not fast_model:
                return None
            
            # Use the LLM engine's generate_json with a simple prompt for fast response
            from desk_buddy.llm.engine import get_llm
            llm = get_llm()
            
            # Quick prompt for fast model - clear and concise
            prompt = (
                "You are Desk Buddy, a helpful desk companion. "
                "Answer in 1-2 short, clear sentences. "
                "Address only the main question. No lists, no multiple questions. "
                f"User: {text}"
            )
            response = llm.generate(
                [{"role": "user", "content": prompt}],
                max_new_tokens=40,
                temperature=0.3,
            )
            if response:
                return response.strip()
        except Exception as e:
            logger.debug(f"Fast model fallback failed: {e}")
        return None

    def _stream_llm_and_speak(self, messages, system_prompt) -> Optional[str]:
        """Stream the chat reply: show tokens live, speak complete sentences.

        Because Piper synthesis is faster than playback and Ollama keeps
        generating while we play audio, the user hears the first sentence
        after ~1-2 s instead of waiting for the whole reply.
        """
        pending: list[str] = []
        spoken_any = False
        
        # Determine emotion for this response based on user's detected emotion
        response_emotion = self._current_response_emotion or self._detected_user_emotion

        def speak_chunk(chunk: str):
            nonlocal spoken_any
            if not spoken_any:
                self._emit('speaking')
                state_logger.set_state('SPEAKING')
                spoken_any = True
            self.tts.speak(chunk, response_emotion)

        def on_token(token: str):
            nonlocal pending
            self._emit('token', token)
            if not self._stream_speech_for_turn:
                return
            pending.append(token)
            text = ''.join(pending)
            cut = _last_sentence_cut(text)
            if cut:
                chunk = text[:cut].strip()
                pending = [text[cut:]]
                if chunk:
                    speak_chunk(chunk)

        response = self.llm.generate_stream(
            messages, system_prompt=system_prompt, on_token=on_token)

        if response is None and self._stream_speech_for_turn and not spoken_any:
            # Streaming unavailable (Ollama down) — fall back to blocking.
            response = self.llm.generate(messages, system_prompt=system_prompt)

        if self._stream_speech_for_turn:
            tail = ''.join(pending).strip()
            if tail:
                speak_chunk(tail)

        self._streamed_speech_used = spoken_any
        return response

    def _speak_if_needed(self, text: str) -> None:
        """Speak a response only when streaming speech didn't already do it."""
        if self._streamed_speech_used:
            self._emit('idle')
            state_logger.set_state('IDLE')
            return
        self._speak(text, self._current_response_emotion)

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

    def _speak(self, text: str, emotion: Optional[VoiceEmotion] = None) -> None:
        """Speak text with TTS using appropriate emotion."""
        if not text:
            return

        # Use response emotion if set, otherwise use detected user emotion (mirroring)
        if emotion is None:
            emotion = self._current_response_emotion or self._detected_user_emotion

        self._emit('speaking')
        state_logger.set_state('SPEAKING')
        logger.info(f"Speaking response with emotion: {emotion.value}")

        self.tts.speak(text, emotion)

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
                self._speak(msg, VoiceEmotion.NEUTRAL)
            except queue.Empty:
                break
            except Exception as e:
                logger.error(f"Error processing pending reminder: {e}")

    def stop(self) -> None:
        """Stop Desk Buddy."""
        logger.info("Stopping Desk Buddy...")
        self._running = False
        set_buddy(None)

        # Stop companion system
        try:
            if getattr(self, '_companion_initialized', False) and self._companion is not None:
                self._companion.stop()
                logger.info("Companion system stopped")
        except Exception as exc:
            logger.debug("Error stopping companion: %s", exc)

        # Stop continuous detection
        self._stop_continuous_detection()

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

        # Stop car controller
        try:
            if self.car_controller is not None:
                self.car_controller.stop()
                logger.info("Car controller stopped")
        except Exception:
            pass

        # Release every shared model.  Closing the camera first prevents a
        # detection thread from re-acquiring YOLO26n during shutdown.
        try:
            if self.camera_tools is not None:
                self.camera_tools.execute("close_camera", {})
        except Exception:
            pass
        try:
            get_model_manager().unload_all(force=True)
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
            self._speak(response, VoiceEmotion.CONFUSED)
            return None

        self._emit('input', text.strip())
        response = self._process_text(text.strip(), confidence)
        if response:
            self._emit('output', response)
            self._speak(response, self._current_response_emotion)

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
