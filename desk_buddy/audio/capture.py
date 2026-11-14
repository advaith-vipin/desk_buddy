"""Audio capture with voice activity detection for Desk Buddy."""
import shutil
import subprocess
import threading
import queue
import time
import numpy as np
import sounddevice as sd
from typing import Optional, Callable, Generator, Any
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger


def _ensure_pipewire() -> None:
    """Start PipeWire/PulseAudio if it isn't already running.

    Bluetooth mics like the M4 appear as PipeWire sources (e.g.
    ``bluez_input.XX``) and are invisible to PortAudio/ALSA. PipeWire must be
    running for them to be discoverable via pulsectl / parec.
    """
    import shutil as _shutil
    try:
        # Check if a PulseAudio-compatible server is already reachable.
        import pulsectl as _pulsectl
        with _pulsectl.Pulse('desk-buddy-probe') as _pulse:
            _pulse.source_list()
        return  # Already running.
    except Exception:
        pass

    # Try starting pipewire via systemd user service.
    for cmd in (["systemctl", "--user", "start", "pipewire"],
                ["systemctl", "--user", "start", "pipewire-pulse"]):
        try:
            subprocess.run(cmd, capture_output=True, timeout=5)
        except Exception:
            pass

    # Fallback: launch pipewire directly if available.
    pw = _shutil.which("pipewire")
    if pw:
        try:
            subprocess.Popen([pw], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except Exception:
            pass

    # Give the server a moment to start.
    time.sleep(1.0)


def _is_pulse_id(device_id: Any) -> bool:
    """Pulse/PipeWire sources are identified as 'pulse:<source_name>' strings."""
    return isinstance(device_id, str) and device_id.startswith("pulse:")


def _pulse_source_name(device_id: Any) -> str:
    if _is_pulse_id(device_id):
        return str(device_id).split(":", 1)[1]
    return str(device_id)


def list_pulse_sources() -> list:
    """List PipeWire/Pulse input sources via pulsectl (never raises).

    This is the path Bluetooth mics (e.g. M4 HSP/HFP) take on
    Raspberry Pi: they appear as PipeWire sources like
    ``bluez_input.XX`` but are invisible to PortAudio/ALSA, so
    sounddevice alone reports zero devices.
    """
    try:
        import pulsectl
    except Exception as e:
        logger.debug(f"pulsectl not available: {e}")
        return []
    try:
        with pulsectl.Pulse('desk-buddy-probe') as pulse:
            out = []
            for s in pulse.source_list():
                try:
                    # Skip monitor sources (they are loopbacks of outputs).
                    if getattr(s, 'monitor_of_sink', None) not in (None, 0xFFFFFFFF, 4294967295):
                        # pulsectl uses index 0xFFFFFFFF for non-monitors; keep those.
                        pass
                    name = str(s.name or '')
                    if name.endswith('.monitor'):
                        continue
                    desc = str(getattr(s, 'description', '') or name)
                    out.append({
                        'pulse_name': name,
                        'name': desc,
                        'description': desc,
                        'index': f"pulse:{name}",
                    })
                except Exception:
                    continue
            return out
    except Exception as e:
        logger.debug(f"Could not list Pulse sources: {e}")
        return []


class AudioCapture:
    """Captures audio from microphone with VAD-based utterance detection."""
    
    def __init__(
        self,
        sample_rate: Optional[int] = None,
        channels: Optional[int] = None,
        chunk_size: Optional[int] = None,
        device_index: Optional[Any] = None,
        loudness_threshold: Optional[float] = None,
        silence_duration_ms: Optional[int] = None,
        min_utterance_ms: Optional[int] = None,
    ):
        self.sample_rate = sample_rate or config.get('audio', 'sample_rate', 16000)
        self.channels = channels or config.get('audio', 'channels', 1)
        self.chunk_size = chunk_size or config.get('audio', 'chunk_size', 1024)
        self.device_index = device_index if device_index is not None else config.get('audio', 'device_index')
        self.loudness_threshold = loudness_threshold or config.get('audio', 'loudness_threshold', 0.015)
        self.silence_duration_ms = silence_duration_ms or config.get('audio', 'silence_duration_ms', 900)
        self.min_utterance_ms = min_utterance_ms or config.get('audio', 'min_utterance_ms', 250)
        
        self._stream: Optional[sd.InputStream] = None
        self._pulse_proc: Optional[subprocess.Popen] = None
        self._pulse_thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue()
        self._is_recording = False
        self._lock = threading.Lock()
        self._callback = None
        self.active_device_index: Optional[Any] = None
        self.active_device_name: str = ""
        self.active_sample_rate: Optional[int] = None
        self.active_channels: Optional[int] = None
        self.last_error: str = ""
        self._warned_no_device = False
        
        # VAD state
        self._silence_chunks = 0
        self._speech_chunks = 0
        self._utterance_started = False
        self._frames_per_chunk = self.chunk_size
        self._ms_per_chunk = (self.chunk_size / self.sample_rate) * 1000
        self._silence_chunks_needed = max(1, int(self.silence_duration_ms / self._ms_per_chunk))
        self._min_speech_chunks = max(1, int(self.min_utterance_ms / self._ms_per_chunk))
        
        # For capturing the first/loudest speaker
        self._max_loudness = 0.0
        self._locked_speaker = False
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Callback for audio stream - called from audio thread."""
        if status:
            logger.warning(f"Audio callback status: {status}")
        if self._is_recording:
            # Copy the audio data
            audio_data = indata.copy()
            self._audio_queue.put(audio_data)
    
    def _safe_devices(self):
        """Query PortAudio devices without raising."""
        try:
            devices = sd.query_devices()
        except Exception as e:
            self.last_error = f"Could not query audio devices: {e}"
            return []
        items = []
        for i, d in enumerate(devices):
            try:
                if d['max_input_channels'] > 0:
                    items.append((i, d))
            except Exception:
                continue
        return items

    def _candidate_params(self, info) -> list:
        """Build (samplerate, channels) candidates: requested first, then device defaults."""
        try:
            default_sr = int(info.get('default_samplerate') or 0)
        except Exception:
            default_sr = 0
        try:
            max_ch = int(info.get('max_input_channels') or 1)
        except Exception:
            max_ch = 1
        candidates: list = []
        for sr in (self.sample_rate, default_sr, 48000, 44100, 16000):
            if not sr:
                continue
            for ch in (self.channels, max_ch, 1):
                if not ch or ch < 1 or ch > max_ch:
                    continue
                pair = (int(sr), int(ch))
                if pair not in candidates:
                    candidates.append(pair)
        return candidates or [(self.sample_rate, self.channels)]

    def _start_pulse_stream(self, pulse_name: str, display_name: str = "") -> bool:
        """Start capture from a PipeWire/Pulse source via parec (for BT mics)."""
        if shutil.which("parec") is None:
            self.last_error = "parec not found (install pulseaudio-utils) for Bluetooth mic."
            return False
        target_sr = int(self.sample_rate or 16000) or 16000
        # Bluetooth HSP/HFP is typically 8/16 kHz mono; PipeWire resamples.
        cmd = [
            "parec",
            "--format=float32le",
            f"--rate={target_sr}",
            "--channels=1",
            f"--device={pulse_name}",
        ]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
        except Exception as e:
            self.last_error = f"Could not start parec for {display_name or pulse_name}: {e}"
            return False
        if proc.stdout is None:
            try:
                proc.terminate()
            except Exception:
                pass
            self.last_error = f"parec gave no audio stream for {display_name or pulse_name}."
            return False

        self._pulse_proc = proc
        self._is_recording = True
        self.active_device_index = f"pulse:{pulse_name}"
        self.active_device_name = display_name or pulse_name
        self.active_sample_rate = target_sr
        self.active_channels = 1
        self.sample_rate = target_sr
        self.channels = 1
        self._ms_per_chunk = (self.chunk_size / float(target_sr)) * 1000
        self._silence_chunks_needed = max(1, int(self.silence_duration_ms / self._ms_per_chunk))
        self._min_speech_chunks = max(1, int(self.min_utterance_ms / self._ms_per_chunk))
        self._silence_chunks = 0
        self._speech_chunks = 0
        self._utterance_started = False
        self._max_loudness = 0.0
        self._locked_speaker = False
        self._warned_no_device = False

        def _reader():
            chunk_bytes = int(self.chunk_size) * 4  # float32 mono
            buf = bytearray()
            stdout = proc.stdout
            try:
                while self._is_recording and proc.poll() is None:
                    try:
                        data = stdout.read(chunk_bytes - len(buf)) if stdout else None
                    except Exception:
                        break
                    if not data:
                        time.sleep(0.01)
                        # parec exited unexpectedly?
                        if proc.poll() is not None:
                            break
                        continue
                    buf.extend(data)
                    if len(buf) >= chunk_bytes:
                        raw = bytes(buf[:chunk_bytes])
                        del buf[:chunk_bytes]
                        arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, 1).copy()
                        self._audio_queue.put(arr)
            except Exception as e:
                logger.debug(f"Pulse reader ended: {e}")

        t = threading.Thread(target=_reader, daemon=True)
        self._pulse_thread = t
        t.start()
        logger.info(f"Using PulseAudio source: {self.active_device_name} ({target_sr} Hz, 1ch via parec)")
        return True

    def _stop_pulse_stream(self) -> None:
        proc, thread = self._pulse_proc, self._pulse_thread
        self._pulse_proc = None
        self._pulse_thread = None
        if proc is not None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _try_pulse_fallback(self, preferred: str, explicit: Any) -> bool:
        """Try PipeWire/Pulse sources (where BT mics live). Returns True on success."""
        sources = list_pulse_sources()
        if not sources:
            return False
        ordered = []
        if _is_pulse_id(explicit):
            want = _pulse_source_name(explicit)
            for s in sources:
                if s['pulse_name'] == want:
                    ordered.append(s)
            for s in sources:
                if s not in ordered:
                    ordered.append(s)
        elif isinstance(explicit, str) and explicit:
            # Raw pulse source name stored as string.
            for s in sources:
                if s['pulse_name'] == explicit or explicit.lower() in s['name'].lower():
                    ordered.append(s)
            for s in sources:
                if s not in ordered:
                    ordered.append(s)
        else:
            ordered = sorted(
                sources,
                key=lambda s: (preferred not in f"{s['name']} {s['pulse_name']}".lower(), s['pulse_name']),
            )
        first_error = ""
        for s in ordered:
            if self._start_pulse_stream(s['pulse_name'], s['name']):
                return True
            if not first_error:
                first_error = self.last_error
        if first_error:
            self.last_error = first_error
        return False

    def start(self) -> bool:
        """Start audio capture, preferring the M4 Bluetooth mic when present."""
        with self._lock:
            if self._is_recording:
                return True

            self.last_error = ""
            preferred = str(config.get('audio', 'preferred_device_name', 'M4') or 'M4').lower()
            explicit = self.device_index

            # Explicit Pulse source (e.g. "pulse:bluez_input.XX") goes straight to parec.
            if _is_pulse_id(explicit) or (
                isinstance(explicit, str) and explicit and explicit != "-1"
                and not explicit.lstrip("-").isdigit()
            ):
                if self._try_pulse_fallback(preferred, explicit):
                    return True
                # Fall through to PortAudio attempt before giving up.

            items = self._safe_devices()
            if items:
                ordered: list = []
                if isinstance(explicit, int) and explicit != -1:
                    for i, d in items:
                        if i == explicit:
                            ordered.append((i, d))
                    for i, d in items:
                        if i != explicit:
                            ordered.append((i, d))
                else:
                    ordered = sorted(items, key=lambda item: (preferred not in str(item[1].get('name', '')).lower(), item[0]))

                first_error = ""
                for i, info in ordered:
                    name = str(info.get('name', f'device {i}'))
                    for sr, ch in self._candidate_params(info):
                        try:
                            sd.check_input_settings(device=i, samplerate=sr, channels=ch)
                        except Exception as e:
                            if not first_error:
                                first_error = str(e)
                            continue
                        try:
                            self._stream = sd.InputStream(
                                samplerate=sr,
                                channels=ch,
                                blocksize=self.chunk_size,
                                device=i,
                                dtype='float32',
                                callback=self._audio_callback,
                            )
                            self._stream.start()
                        except Exception as e:
                            try:
                                if self._stream is not None:
                                    self._stream.close()
                            except Exception:
                                pass
                            self._stream = None
                            if not first_error:
                                first_error = str(e)
                            continue
                        self._is_recording = True
                        self.active_device_index = i
                        self.active_device_name = name
                        self.active_sample_rate = sr
                        self.active_channels = ch
                        self.sample_rate = sr
                        self.channels = ch
                        self._ms_per_chunk = (self.chunk_size / float(sr)) * 1000
                        self._silence_chunks_needed = max(1, int(self.silence_duration_ms / self._ms_per_chunk))
                        self._min_speech_chunks = max(1, int(self.min_utterance_ms / self._ms_per_chunk))
                        self._silence_chunks = 0
                        self._speech_chunks = 0
                        self._utterance_started = False
                        self._max_loudness = 0.0
                        self._locked_speaker = False
                        self._warned_no_device = False
                        logger.info(f"Using audio device {i}: {name} ({sr} Hz, {ch}ch)")
                        return True
                if first_error and not self.last_error:
                    self.last_error = first_error

            # PortAudio found nothing usable (normal for BT mics on Pi) — try PipeWire/Pulse.
            _ensure_pipewire()
            if self._try_pulse_fallback(preferred, explicit):
                return True

            if not self.last_error:
                self.last_error = "No audio input devices found."
            hint = (
                f"{self.last_error} "
                "For a Bluetooth mic: power it on, connect with 'bluetoothctl connect <MAC>', "
                "then Settings > Refresh Devices."
            )
            if not self._warned_no_device:
                logger.warning(hint)
                self._warned_no_device = True
            else:
                logger.debug(f"Audio retry failed: {self.last_error}")
            self._is_recording = False
            return False
    
    def stop(self) -> None:
        """Stop audio capture."""
        with self._lock:
            if not self._is_recording:
                # Still ensure stray pulse procs are reaped.
                try:
                    self._stop_pulse_stream()
                except Exception:
                    pass
                return
            
            self._is_recording = False
            if self._stream:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as e:
                    logger.warning(f"Error stopping audio stream: {e}")
                self._stream = None
            try:
                self._stop_pulse_stream()
            except Exception as e:
                logger.warning(f"Error stopping Pulse stream: {e}")
            
            # Clear queue
            while not self._audio_queue.empty():
                try:
                    self._audio_queue.get_nowait()
                except queue.Empty:
                    break
            
            logger.debug("Audio capture stopped")
    
    def is_recording(self) -> bool:
        """Check if currently recording."""
        return self._is_recording
    
    def get_audio_chunk(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """Get next audio chunk from queue."""
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def _compute_rms(self, audio: np.ndarray) -> float:
        """Compute RMS loudness of audio chunk."""
        return float(np.sqrt(np.mean(audio**2)))
    
    def capture_utterance(self) -> Optional[np.ndarray]:
        """
        Capture exactly one utterance using VAD.
        Returns concatenated audio data or None if failed.
        """
        state_logger.set_state('LISTENING')
        
        if not self.start():
            state_logger.set_state('ERROR')
            return None
        
        utterance_chunks = []
        utterance_started = False
        silence_chunks = 0
        speech_chunks = 0
        
        try:
            while self._is_recording:
                chunk = self.get_audio_chunk(timeout=0.5)
                if chunk is None:
                    continue
                
                # Compute loudness
                rms = self._compute_rms(chunk)
                
                # Lock onto first speaker above threshold
                if not self._locked_speaker and rms > self.loudness_threshold:
                    self._locked_speaker = True
                    self._max_loudness = rms
                    logger.debug(f"Locked onto speaker with loudness: {rms:.4f}")
                
                # If we've locked a speaker, track their speech/silence
                if self._locked_speaker:
                    if rms > self.loudness_threshold:
                        # Speech detected
                        speech_chunks += 1
                        silence_chunks = 0
                        utterance_chunks.append(chunk)
                        utterance_started = True
                        # Update max loudness for this speaker
                        self._max_loudness = max(self._max_loudness, rms)
                    else:
                        # Silence detected
                        if utterance_started:
                            silence_chunks += 1
                            utterance_chunks.append(chunk)
                            
                            # Check if silence duration exceeded
                            if silence_chunks >= self._silence_chunks_needed:
                                # Check minimum utterance length
                                if speech_chunks >= self._min_speech_chunks:
                                    logger.debug(f"Utterance complete: {speech_chunks} speech chunks, {silence_chunks} silence chunks")
                                    break
                                else:
                                    # Too short, treat as noise and reset
                                    logger.debug("Utterance too short, treating as noise")
                                    utterance_chunks = []
                                    utterance_started = False
                                    speech_chunks = 0
                                    silence_chunks = 0
                                    self._locked_speaker = False
                                    self._max_loudness = 0.0
                        # If not started yet, just ignore silence
                # If not locked yet, ignore everything below threshold
                
        except Exception as e:
            logger.error(f"Error during utterance capture: {e}")
            return None
        finally:
            self.stop()
        
        if not utterance_chunks:
            return None

        # Concatenate all chunks, downmix to mono, and resample to 16 kHz for STT.
        # Pure-numpy linear resample: avoids importing scipy (heavy) for a
        # mono voice utterance where quality difference is inaudible.
        audio_data = np.concatenate(utterance_chunks, axis=0)
        try:
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
            audio_data = np.asarray(audio_data, dtype=np.float32).flatten()
            src_sr = int(self.active_sample_rate or self.sample_rate or 16000)
            if src_sr != 16000 and len(audio_data) > 0:
                duration = len(audio_data) / float(src_sr)
                target_len = max(1, int(duration * 16000))
                xp = np.linspace(0, 1, num=len(audio_data))
                fp = np.linspace(0, 1, num=target_len)
                audio_data = np.interp(fp, xp, audio_data).astype(np.float32)
        except Exception:
            audio_data = np.concatenate(utterance_chunks, axis=0).flatten()
        return audio_data


def list_audio_devices() -> list:
    """List available audio input devices (never raises).

    Merges PortAudio devices (USB/built-in) with PipeWire/Pulse sources
    (where Bluetooth mics like the M4 appear). Pulse entries use a string
    index of the form ``"pulse:<source_name>"``.
    """
    out = []
    try:
        devices = sd.query_devices()
    except Exception as e:
        logger.warning(f"Could not query audio devices: {e}")
        devices = []
    for i, device in enumerate(devices or []):
        try:
            if device['max_input_channels'] > 0:
                out.append({
                    'index': i,
                    'name': str(device['name']),
                    'channels': int(device['max_input_channels']),
                    'sample_rate': float(device['default_samplerate']),
                })
        except Exception:
            continue
    # Bluetooth mics on PipeWire are invisible to PortAudio — add them.
    try:
        for s in list_pulse_sources():
            if any(str(e.get('index')) == s['index'] for e in out):
                continue
            out.append({
                'index': s['index'],
                'name': f"{s['name']} [Pulse: {s['pulse_name']}]",
                'channels': 1,
                'sample_rate': 16000.0,
                'pulse_name': s['pulse_name'],
            })
    except Exception as e:
        logger.debug(f"Pulse device merge failed: {e}")
    return out


def test_audio_device(device_index: Optional[Any] = None, duration: float = 1.5) -> bool:
    """Test if an audio device works, using its own default rate/channels."""
    # Pulse/Bluetooth path: short parec capture, check for non-silence.
    if _is_pulse_id(device_index) or (
        isinstance(device_index, str) and device_index and not device_index.lstrip("-").isdigit()
    ):
        pulse_name = _pulse_source_name(device_index)
        if shutil.which("parec") is None:
            logger.error("parec not found, cannot test Pulse device")
            return False
        try:
            proc = subprocess.Popen(
                ["parec", "--format=float32le", "--rate=16000", "--channels=1",
                 f"--device={pulse_name}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            import time as _time
            _time.sleep(duration)
            try:
                proc.terminate()
                out, _ = proc.communicate(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                out = b""
            if not out:
                return False
            arr = np.frombuffer(out, dtype=np.float32)
            if arr.size == 0:
                return False
            rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
            logger.info(f"Pulse audio test {pulse_name}: RMS={rms:.6f}")
            return rms > 1e-6
        except Exception as e:
            logger.error(f"Pulse audio device test failed: {e}")
            return False
    try:
        info = None
        try:
            if device_index is not None and device_index != -1:
                info = sd.query_devices(device_index)
        except Exception:
            info = None
        sr = int((info or {}).get('default_samplerate') or config.get('audio', 'sample_rate', 16000))
        ch = min(2, int((info or {}).get('max_input_channels') or 1))
        recording = sd.rec(
            int(duration * sr),
            samplerate=sr,
            channels=ch,
            device=device_index,
            dtype='float32'
        )
        sd.wait()
        rms = float(np.sqrt(np.mean(recording**2)))
        logger.info(f"Audio test: RMS={rms:.6f}")
        return rms > 1e-6
    except Exception as e:
        logger.error(f"Audio device test failed: {e}")
        return False