"""Text-to-Speech using Piper for Desk Buddy."""
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import wave
import shutil
from pathlib import Path
from typing import Optional
import numpy as np
import sounddevice as sd
from desk_buddy.utils.config import config, resolve_path
from desk_buddy.utils.logging import state_logger, logger
from desk_buddy.audio.emotion import VoiceEmotion

# In-process Piper (piper-tts >= 1.8). Loading the voice once removes the
# ~6 s model-load that the CLI paid on every single spoken reply.
try:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    _PIPER_API = True
except Exception:  # pragma: no cover - CLI fallback still works
    PiperVoice = None
    SynthesisConfig = None
    _PIPER_API = False


# Abbreviations expanded so the voice reads them like a person would.
_ABBREVIATIONS = [
    (r'\bMr\.', 'Mister'),
    (r'\bMrs\.', 'Missus'),
    (r'\bMs\.', 'Miss'),
    (r'\bDr\.', 'Doctor'),
    (r'\bSt\.', 'Saint'),
    (r'\be\.g\.', 'for example'),
    (r'\bi\.e\.', 'that is'),
    (r'\bvs\.', 'versus'),
    (r'\betc\.', 'etcetera'),
    (r'\bapprox\.', 'approximately'),
]

# Human-like filler words and phrases for more natural speech
_FILLER_WORDS = [
    "you know",
    "like",
    "I mean",
    "sort of",
    "kind of",
    "basically",
    "actually",
    "well",
    "so",
    "right",
]

# Emotion-specific voice parameters (length_scale, noise_scale, noise_w, speaker_id)
# These adjust the voice character for different emotions
_EMOTION_VOICE_PARAMS = {
    VoiceEmotion.NEUTRAL: {"length_scale": 1.0, "noise_scale": 0.667, "noise_w": 0.8, "speaker_id": 0},
    VoiceEmotion.HAPPY: {"length_scale": 0.9, "noise_scale": 0.6, "noise_w": 0.7, "speaker_id": 0},
    VoiceEmotion.EXCITED: {"length_scale": 0.8, "noise_scale": 0.5, "noise_w": 0.6, "speaker_id": 0},
    VoiceEmotion.SAD: {"length_scale": 1.2, "noise_scale": 0.8, "noise_w": 0.9, "speaker_id": 0},
    VoiceEmotion.ANGRY: {"length_scale": 0.85, "noise_scale": 0.5, "noise_w": 0.5, "speaker_id": 0},
    VoiceEmotion.CALM: {"length_scale": 1.15, "noise_scale": 0.7, "noise_w": 0.85, "speaker_id": 0},
    VoiceEmotion.CONFUSED: {"length_scale": 1.1, "noise_scale": 0.75, "noise_w": 0.8, "speaker_id": 0},
    VoiceEmotion.SURPRISED: {"length_scale": 0.85, "noise_scale": 0.55, "noise_w": 0.65, "speaker_id": 0},
    VoiceEmotion.WORRIED: {"length_scale": 1.1, "noise_scale": 0.75, "noise_w": 0.85, "speaker_id": 0},
    VoiceEmotion.BORED: {"length_scale": 1.25, "noise_scale": 0.85, "noise_w": 0.9, "speaker_id": 0},
    VoiceEmotion.TIRED: {"length_scale": 1.3, "noise_scale": 0.9, "noise_w": 0.95, "speaker_id": 0},
    VoiceEmotion.STRESSED: {"length_scale": 0.8, "noise_scale": 0.5, "noise_w": 0.5, "speaker_id": 0},
    VoiceEmotion.CURIOUS: {"length_scale": 1.0, "noise_scale": 0.7, "noise_w": 0.8, "speaker_id": 0},
}


def humanize_for_speech(text: str, emotion: VoiceEmotion = VoiceEmotion.NEUTRAL) -> str:
    """Rewrite LLM/markdown text the way a person would say it out loud.

    Strips formatting the voice would otherwise read literally (*, #, emojis),
    expands abbreviations, adds natural filler words based on emotion, and turns
    em-dashes/ellipses into natural pauses so sentence intonation lands.
    """
    if not text:
        return text
    
    # Strip markdown formatting.
    text = re.sub(r'(\*\*|__)(.*?)\1', r'\2', text)
    text = re.sub(r'[*_`~#>|\[\]]', '', text)
    # Strip emojis and other symbols the voice can't pronounce.
    text = re.sub(
        r'[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]',
        '', text,
    )
    # URLs and file paths are unreadable aloud — drop them.
    text = re.sub(r'https?://\S+', 'that link', text)
    # Ellipses and em/en-dashes become natural pauses.
    text = text.replace('...', '. ')
    text = text.replace('…', '. ')
    text = re.sub(r'\s*[—–]\s*', ', ', text)
    # '&' spoken as 'and', '+' as 'plus' in prose.
    text = re.sub(r'\s&\s', ' and ', text)
    for pattern, replacement in _ABBREVIATIONS:
        text = re.sub(pattern, replacement, text)
    # Collapse whitespace, tidy spacing around punctuation.
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\s+([,.!?;:])', r'\1', text)
    text = re.sub(r'\n{2,}', '. ', text).replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Add emotion-appropriate filler words for more natural speech
    text = _add_fillers(text, emotion)
    
    # A final period makes the voice fall instead of trailing up.
    if text and text[-1] not in '.!?,;:':
        text += '.'
    return text


def _add_fillers(text: str, emotion: VoiceEmotion) -> str:
    """Add natural filler words based on emotion."""
    # Don't add fillers to very short responses
    if len(text.split()) < 4:
        return text
        
    # Emotion-appropriate filler insertion
    filler_chance = {
        VoiceEmotion.NEUTRAL: 0.15,
        VoiceEmotion.HAPPY: 0.1,
        VoiceEmotion.EXCITED: 0.05,  # Excited people speak fast, fewer fillers
        VoiceEmotion.SAD: 0.25,      # Sad speech has more pauses/fillers
        VoiceEmotion.ANGRY: 0.05,    # Angry speech is direct
        VoiceEmotion.CALM: 0.2,
        VoiceEmotion.CONFUSED: 0.3,  # Confused speech has more fillers
        VoiceEmotion.SURPRISED: 0.1,
        VoiceEmotion.WORRIED: 0.25,
        VoiceEmotion.BORED: 0.3,
        VoiceEmotion.TIRED: 0.2,
        VoiceEmotion.STRESSED: 0.1,
        VoiceEmotion.CURIOUS: 0.2,   # Curious speech has some fillers
    }
    
    chance = filler_chance.get(emotion, 0.15)
    if random.random() > chance:
        return text
        
    filler = random.choice(_FILLER_WORDS)
    
    # Split into sentences while keeping punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) < 2:
        # Single sentence - insert at start or after first comma
        if ',' in text and random.random() < 0.5:
            # Insert after first comma
            parts = text.split(',', 1)
            return parts[0] + ', ' + filler + ', ' + parts[1].lstrip()
        else:
            # Insert at start
            return filler.capitalize() + ', ' + text.lstrip()
    
    # Multiple sentences - insert at a natural boundary
    insert_pos = random.randrange(len(sentences))
    if insert_pos == 0:
        # At the beginning
        sentences[0] = filler.capitalize() + ', ' + sentences[0].lstrip()
    else:
        # Before a sentence (after previous sentence's punctuation)
        sentences[insert_pos] = filler + ', ' + sentences[insert_pos].lstrip()
        
    return ' '.join(sentences)


def list_pulse_sinks() -> list:
    """List PipeWire/Pulse output sinks (where BT speakers like the M4 live).

    PortAudio on Raspberry Pi sees zero devices, so sounddevice playback
    always fails — sinks must be enumerated via Pulse/PipeWire. Never raises.
    """
    try:
        import pulsectl
    except Exception as e:
        logger.debug(f"pulsectl not available: {e}")
        return []
    try:
        with pulsectl.Pulse('desk-buddy-sinks') as pulse:
            out = []
            for s in pulse.sink_list():
                try:
                    name = str(s.name or '')
                    desc = str(getattr(s, 'description', '') or name)
                    out.append({'sink_name': name, 'name': desc})
                except Exception:
                    continue
            return out
    except Exception as e:
        logger.debug(f"Could not list Pulse sinks: {e}")
        return []


class TTSEngine:
    """Text-to-speech using Piper with emotion support."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None,
        speaker_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        noise_scale: Optional[float] = None,
        noise_w: Optional[float] = None,
    ):
        # Anchored at the project root (see config.resolve_path) so the
        # configured voice is found no matter where the app is launched from.
        raw_model = model_path or config.get('tts', 'model_path', './models/piper/en_US-lessac-medium.onnx')
        raw_config = config_path or config.get('tts', 'config_path', './models/piper/en_US-lessac-medium.onnx.json')
        self.model_path = resolve_path(raw_model) or raw_model
        self.config_path = resolve_path(raw_config) or raw_config
        self.default_speaker_id = speaker_id if speaker_id is not None else config.get('tts', 'speaker_id', 0)
        self.default_length_scale = length_scale or config.get('tts', 'length_scale', 1.0)
        self.default_noise_scale = noise_scale or config.get('tts', 'noise_scale', 0.667)
        self.default_noise_w = noise_w or config.get('tts', 'noise_w', 0.8)
        self.enabled = config.get('tts', 'enabled', True)
        
        self._piper_bin = None
        self._voice = None          # in-process PiperVoice (warm model)
        self._initialized = False
        self._fallback_mode = False
        # Only one utterance may own the speaker at a time: the voice loop and
        # the face-greeting both call speak() from different threads, and two
        # overlapping Piper streams would garble the audio device.
        self._speak_lock = threading.Lock()
    
    def _get_emotion_params(self, emotion: VoiceEmotion) -> dict:
        """Get voice parameters for a specific emotion."""
        base_params = {
            "length_scale": self.default_length_scale,
            "noise_scale": self.default_noise_scale,
            "noise_w": self.default_noise_w,
            "speaker_id": self.default_speaker_id,
        }
        emotion_params = _EMOTION_VOICE_PARAMS.get(emotion, {})
        # Merge emotion params with base params
        result = base_params.copy()
        result.update(emotion_params)
        return result
    
    def _find_piper(self) -> Optional[str]:
        """Find piper executable."""
        # Check if piper is in PATH
        for name in ['piper', 'piper-tts']:
            path = shutil.which(name)
            if path:
                return path

        # Check common install locations, plus this interpreter's venv
        # (PATH may not include .venv/bin when launched from the GUI).
        candidates = [
            Path(sys.prefix) / 'bin' / 'piper',
            Path.home() / '.local' / 'bin' / 'piper',
            Path('/usr/local/bin/piper'),
            Path('/opt/piper/piper'),
        ]
        for path in candidates:
            if path.exists():
                return str(path)

        return None
    
    def initialize(self) -> bool:
        """Initialize TTS engine.

        Preferred path: load the Piper voice in-process (once), so every reply
        only pays for synthesis (~0.5x realtime) instead of reloading the ~60 MB
        voice model (~6 s) like the CLI subprocess path does.
        """
        if self._initialized:
            return True

        # Check model files (try the fallback voice before giving up).
        model_path = Path(self.model_path)
        config_path = Path(self.config_path)
        if not model_path.exists() or not config_path.exists():
            fb_model = resolve_path(config.get('tts', 'fallback_model_path', '')) or ''
            fb_config = resolve_path(config.get('tts', 'fallback_config_path', '')) or ''
            if fb_model and Path(fb_model).exists() and fb_config and Path(fb_config).exists():
                logger.info(f"Main voice not found, using fallback voice: {fb_model}")
                self.model_path = fb_model
                self.config_path = fb_config
                model_path = Path(self.model_path)
                config_path = Path(self.config_path)

        if not model_path.exists():
            logger.warning(f"Piper model not found: {model_path}")
            logger.info("Download from: https://huggingface.co/rhasspy/piper-voices")
            self._fallback_mode = True
            return False

        if not config_path.exists():
            logger.warning(f"Piper config not found: {config_path}")
            self._fallback_mode = True
            return False

        # 1) In-process Piper: warm voice model, streamed playback.
        if _PIPER_API:
            try:
                import time as _time
                t0 = _time.monotonic()
                self._voice = PiperVoice.load(str(model_path), config_path=str(config_path))
                logger.info(
                    "Piper TTS initialized in-process (voice loaded in %.1fs)",
                    _time.monotonic() - t0,
                )
                self._initialized = True
                return True
            except Exception as e:
                logger.warning(f"In-process Piper unavailable ({e}); using CLI")
                self._voice = None

        # 2) CLI fallback: requires the piper executable.
        self._piper_bin = self._find_piper()
        if not self._piper_bin:
            logger.warning("Piper TTS not found. Install with: pip install piper-tts")
            self._fallback_mode = True
            return False

        self._initialized = True
        logger.info("Piper TTS initialized successfully (CLI)")
        return True
    
    def is_available(self) -> bool:
        """Check if TTS is available."""
        if not self._initialized:
            self.initialize()
        return not self._fallback_mode
    
    def speak(self, text: str, emotion: VoiceEmotion = VoiceEmotion.NEUTRAL) -> bool:
        """Speak text using Piper TTS with emotion support (serialized across threads)."""
        with self._speak_lock:
            return self._speak_unlocked(text, emotion)

    def _speak_unlocked(self, text: str, emotion: VoiceEmotion = VoiceEmotion.NEUTRAL) -> bool:
        """Speak text; callers must hold ``_speak_lock``."""
        if not text or not text.strip():
            return True

        # Respect the "speak aloud" setting: when disabled, just show text.
        if not self.enabled:
            state_logger.set_state('SPEAKING')
            logger.info(f"[TTS disabled] {text}")
            state_logger.set_state('IDLE')
            return True
        
        # Say it like a person: never feed raw markdown to the voice.
        text = humanize_for_speech(text, emotion)
        if not text or not text.strip():
            return True
        
        if not self._initialized:
            if not self.initialize():
                return self._fallback_speak(text)
        
        state_logger.set_state('SPEAKING')

        # Fast path: warm in-process voice, raw PCM streamed to the player
        # (playback starts before synthesis of the whole reply finishes).
        if self._voice is not None:
            return self._speak_inprocess(text, emotion)

        try:
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_path = tmp_file.name
            
            try:
                # Get emotion-specific parameters
                params = self._get_emotion_params(emotion)
                
                # Run piper to generate audio
                cmd = [
                    self._piper_bin,
                    '--model', self.model_path,
                    '--config', self.config_path,
                    '--output_file', tmp_path,
                    '--length_scale', str(params["length_scale"]),
                    '--noise_scale', str(params["noise_scale"]),
                    '--noise_w', str(params["noise_w"]),
                ]
                
                if params["speaker_id"] is not None:
                    cmd.extend(['--speaker', str(params["speaker_id"])])
                
                # Run piper with text as stdin
                result = subprocess.run(
                    cmd,
                    input=text.encode('utf-8'),
                    capture_output=True,
                    timeout=30,
                )
                
                if result.returncode != 0:
                    logger.error(f"Piper failed: {result.stderr.decode()}")
                    return self._fallback_speak(text)

                # Play the generated audio aloud (falls back to system TTS).
                if self._play_wav(tmp_path):
                    return True
                logger.warning("PipeWire/sounddevice playback failed, trying fallback TTS")
                return self._fallback_speak(text)
                
            finally:
                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                    
        except subprocess.TimeoutExpired:
            logger.error("Piper TTS timed out")
            return False
        except Exception as e:
            logger.error(f"TTS error: {e}")
            return False

    # ------------------------------------------------- in-process Piper path ---
    def _synthesis_config(self, emotion: VoiceEmotion = VoiceEmotion.NEUTRAL):
        """Voice tuning from config.yaml (so the sound matches the CLI path)."""
        if SynthesisConfig is None:
            return None
        params = self._get_emotion_params(emotion)
        try:
            return SynthesisConfig(
                speaker_id=params["speaker_id"],
                length_scale=params["length_scale"],
                noise_scale=params["noise_scale"],
                noise_w_scale=params["noise_w"],
            )
        except Exception:
            return None

    def _open_raw_player(self, sample_rate: int):
        """Start paplay/pw-play reading raw s16le mono PCM from stdin.

        Streaming raw PCM avoids the temp WAV file and lets audio start while
        Piper is still synthesizing the rest of the sentence.
        """
        sink = config.get('tts', 'output_sink', None) or None
        cmd = None
        tool = None
        for candidate in ('paplay', 'pw-play'):
            path = shutil.which(candidate)
            if not path:
                continue
            if candidate == 'paplay':
                cmd = [path, '--raw', f'--rate={sample_rate}',
                       '--format=s16le', '--channels=1']
                if sink:
                    cmd.append(f'--device={sink}')
            else:
                cmd = [path, f'--rate={sample_rate}',
                       '--format=s16le', '--channels=1', '-']
                if sink:
                    cmd.extend(['--target', sink])
            tool = candidate
            break
        if cmd is None:
            return None
        try:
            return subprocess.Popen(
                cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
        except Exception as e:
            logger.debug(f"Could not start {tool}: {e}")
            return None

    def _speak_inprocess(self, text: str, emotion: VoiceEmotion = VoiceEmotion.NEUTRAL) -> bool:
        """Synthesize with the warm voice and play as it is produced."""
        try:
            chunks = self._voice.synthesize(text, syn_config=self._synthesis_config(emotion))
        except Exception as e:
            logger.error(f"Piper synthesis failed: {e}")
            return self._fallback_speak(text)

        player = self._open_raw_player(self._voice.config.sample_rate)
        if player is None:
            # No Pulse/PipeWire player: render to a temp WAV and use the
            # generic playback chain (sounddevice / fallbacks).
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    tmp_path = tmp.name
                with wave.open(tmp_path, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self._voice.config.sample_rate)
                    for chunk in chunks:
                        wf.writeframes(chunk.audio_int16_bytes)
                return self._play_wav(tmp_path)
            except Exception as e:
                logger.error(f"Piper WAV fallback failed: {e}")
                return self._fallback_speak(text)
            finally:
                if tmp_path:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        try:
            for chunk in chunks:
                data = chunk.audio_int16_bytes
                if data:
                    player.stdin.write(data)
                    player.stdin.flush()
            player.stdin.close()
            if player.wait(timeout=120) == 0:
                return True
            err = (player.stderr.read() or b'').decode()[:200] if player.stderr else ''
            logger.warning(f"Raw audio playback failed: {err}")
            return self._fallback_speak(text)
        except Exception as e:
            logger.warning(f"Raw audio playback error: {e}")
            try:
                player.kill()
            except Exception:
                pass
            return self._fallback_speak(text)
        finally:
            try:
                if player.stdin and not player.stdin.closed:
                    player.stdin.close()
            except Exception:
                pass
            if player.stderr is not None:
                try:
                    player.stderr.close()
                except Exception:
                    pass
    
    def _play_wav(self, wav_path: str) -> bool:
        """Play WAV file aloud, preferring PipeWire (works with the M4 speaker)."""
        player = str(config.get('tts', 'player', 'auto') or 'auto').lower()
        sink = config.get('tts', 'output_sink', None) or None

        # 1) PipeWire/Pulse players: the only path that reaches BT speakers,
        # since PortAudio sees zero devices on this Pi.
        if player in ('auto', 'paplay', 'pw-play'):
            ordered = ['paplay', 'pw-play'] if player == 'auto' else [player]
            for tool in ordered:
                if self._play_via_tool(tool, wav_path, sink):
                    return True
            if player != 'auto':
                return False

        # 2) sounddevice fallback (USB/HDMI outputs on machines where PortAudio works).
        return self._play_via_sounddevice(wav_path)

    def _play_via_tool(self, tool: str, wav_path: str, sink: Optional[str]) -> bool:
        """Play WAV via paplay/pw-play. Returns True on success."""
        if shutil.which(tool) is None:
            logger.debug(f"{tool} not found, skipping")
            return False
        try:
            if tool == 'paplay':
                cmd = [tool]
                if sink:
                    cmd.append(f"--device={sink}")
                cmd.append(wav_path)
            else:  # pw-play
                cmd = [tool]
                if sink:
                    cmd.extend(["--target", sink])
                cmd.append(wav_path)
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            if result.returncode == 0:
                logger.info(f"Played reply aloud via {tool}"
                            + (f" on {sink}" if sink else " (default speaker)"))
                return True
            logger.warning(f"{tool} failed: {result.stderr.decode()[:200]}")
            return False
        except (subprocess.TimeoutExpired, OSError) as e:
            logger.warning(f"{tool} playback error: {e}")
            return False

    def _play_via_sounddevice(self, wav_path: str) -> bool:
        """Play WAV file using sounddevice."""
        try:
            with wave.open(wav_path, 'rb') as wf:
                sample_rate = wf.getframerate()
                channels = wf.getnchannels()
                frames = wf.getnframes()
                audio_data = wf.readframes(frames)
                
                # Convert to numpy array
                if wf.getsampwidth() == 2:
                    audio_array = np.frombuffer(audio_data, dtype=np.int16)
                    audio_array = audio_array.astype(np.float32) / 32768.0
                else:
                    logger.error(f"Unsupported sample width: {wf.getsampwidth()}")
                    return False
                
                if channels > 1:
                    audio_array = audio_array.reshape(-1, channels)
                
                # Play audio
                sd.play(audio_array, samplerate=sample_rate)
                sd.wait()
                
                return True
                
        except Exception as e:
            logger.error(f"Audio playback failed: {e}")
            return False
    
    def _fallback_speak(self, text: str) -> bool:
        """Fallback when Piper is unavailable: print only.

        The old chain (say → espeak-ng → espeak → spd-say, 10s timeout each)
        could hang a turn for up to 40s when nothing is installed. Removed —
        printing is instant and never blocks the voice loop.
        """
        state_logger.set_state('SPEAKING')
        logger.info(f"[FALLBACK TTS] {text}")
        print(f"\n🔊 Desk Buddy: {text}\n")
        return True


def speak(text: str) -> bool:
    """Convenience function for one-off speech."""
    engine = TTSEngine()
    return engine.speak(text)