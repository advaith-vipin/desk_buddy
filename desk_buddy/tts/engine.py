"""Text-to-Speech using Piper for Desk Buddy."""
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
import shutil
from pathlib import Path
from typing import Optional
import numpy as np
import sounddevice as sd
from desk_buddy.utils.config import config, resolve_path
from desk_buddy.utils.logging import state_logger, logger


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


def humanize_for_speech(text: str) -> str:
    """Rewrite LLM/markdown text the way a person would say it out loud.

    Strips formatting the voice would otherwise read literally (*, #, emojis),
    expands abbreviations, and turns em-dashes/ellipses into natural pauses so
    sentence intonation lands instead of running flat.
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
    # A final period makes the voice fall instead of trailing up.
    if text and text[-1] not in '.!?,;:':
        text += '.'
    return text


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
    """Text-to-speech using Piper."""
    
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
        self.speaker_id = speaker_id if speaker_id is not None else config.get('tts', 'speaker_id', 0)
        self.length_scale = length_scale or config.get('tts', 'length_scale', 1.0)
        self.noise_scale = noise_scale or config.get('tts', 'noise_scale', 0.667)
        self.noise_w = noise_w or config.get('tts', 'noise_w', 0.8)
        
        self._piper_bin = None
        self._initialized = False
        self._fallback_mode = False
    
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
        """Initialize TTS engine."""
        if self._initialized:
            return True
        
        self._piper_bin = self._find_piper()
        
        if not self._piper_bin:
            logger.warning("Piper TTS not found. Install with: pip install piper-tts")
            self._fallback_mode = True
            return False
        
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
        
        self._initialized = True
        logger.info("Piper TTS initialized successfully")
        return True
    
    def is_available(self) -> bool:
        """Check if TTS is available."""
        if not self._initialized:
            self.initialize()
        return not self._fallback_mode
    
    def speak(self, text: str) -> bool:
        """Speak text using Piper TTS."""
        if not text or not text.strip():
            return True

        # Say it like a person: never feed raw markdown to the voice.
        text = humanize_for_speech(text)
        if not text or not text.strip():
            return True
        
        if not self._initialized:
            if not self.initialize():
                return self._fallback_speak(text)
        
        state_logger.set_state('SPEAKING')
        
        try:
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_path = tmp_file.name
            
            try:
                # Run piper to generate audio
                cmd = [
                    self._piper_bin,
                    '--model', self.model_path,
                    '--config', self.config_path,
                    '--output_file', tmp_path,
                    '--length_scale', str(self.length_scale),
                    '--noise_scale', str(self.noise_scale),
                    '--noise_w', str(self.noise_w),
                ]
                
                if self.speaker_id is not None:
                    cmd.extend(['--speaker', str(self.speaker_id)])
                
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
        """Fallback TTS using system say/espeak."""
        state_logger.set_state('SPEAKING')
        logger.info(f"[FALLBACK TTS] {text}")
        
        # Try system TTS
        for cmd in [['say'], ['espeak-ng'], ['espeak'], ['spd-say']]:
            try:
                subprocess.run(cmd + [text], check=True, timeout=10)
                return True
            except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
                continue
        
        # Last resort: just print
        print(f"\n🔊 Desk Buddy: {text}\n")
        time.sleep(len(text) * 0.05)  # Simulate speech time
        return True


def speak(text: str) -> bool:
    """Convenience function for one-off speech."""
    engine = TTSEngine()
    return engine.speak(text)