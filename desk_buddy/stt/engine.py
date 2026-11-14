"""Speech-to-Text using faster-whisper for Desk Buddy."""
import os
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from faster_whisper import WhisperModel
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger


class STTEngine:
    """Local speech-to-text using faster-whisper."""
    
    def __init__(
        self,
        model_size: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
        beam_size: Optional[int] = None,
        vad_filter: Optional[bool] = None,
    ):
        self.model_size = model_size or config.get('stt', 'model_size', 'tiny')
        self.device = device or config.get('stt', 'device', 'auto')
        self.compute_type = compute_type or config.get('stt', 'compute_type', 'auto')
        self.language = language or config.get('stt', 'language', 'en')
        # Greedy (1) is ~2x faster than beam 2 on Pi CPU; config default is 1.
        self.beam_size = beam_size or config.get('stt', 'beam_size', 1)
        # Off by default: AudioCapture already gates on loudness/silence, so the
        # extra Silero VAD model in faster-whisper is pure overhead.
        self.vad_filter = vad_filter if vad_filter is not None else config.get('stt', 'vad_filter', False)
        
        vad_params = config.get('stt', 'vad_parameters', {})
        self.vad_parameters = {
            'min_silence_duration_ms': vad_params.get('min_silence_duration_ms', 500) if isinstance(vad_params, dict) else 500,
            'speech_pad_ms': vad_params.get('speech_pad_ms', 200) if isinstance(vad_params, dict) else 200,
        }
        
        self._model: Optional[WhisperModel] = None
        self._initialized = False
    
    def _resolve_device(self) -> str:
        """Resolve device string to actual device (no torch import).

        Probing torch just to discover 'cpu' on a Pi costs ~1s import + RAM
        for zero benefit, so 'auto' simply means cpu unless explicitly set.
        """
        if self.device != 'auto':
            return self.device
        return 'cpu'
    
    def _resolve_compute_type(self, device: str) -> str:
        """Resolve compute type based on device."""
        if self.compute_type != 'auto':
            return self.compute_type
        
        if device == 'cuda':
            return 'float16'
        elif device == 'mps':
            return 'float16'
        return 'int8'
    
    def initialize(self) -> bool:
        """Initialize the Whisper model."""
        if self._initialized:
            return True
        
        device = self._resolve_device()
        compute_type = self._resolve_compute_type(device)
        
        try:
            logger.info(f"Loading Whisper model: {self.model_size} on {device} ({compute_type})")
            self._model = WhisperModel(
                self.model_size,
                device=device,
                compute_type=compute_type,
                download_root=str(Path(config.get('llm', 'cache_dir', './models')) / 'whisper'),
            )
            self._initialized = True
            logger.info("Whisper model loaded successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            self._initialized = False
            return False
    
    def transcribe(self, audio: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Transcribe audio to text.
        Returns (text, confidence) or (None, 0.0) on failure.
        """
        if not self._initialized:
            if not self.initialize():
                return None, 0.0
        
        state_logger.set_state('TRANSCRIBING')
        
        try:
            # Ensure audio is float32 and normalized
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            # Normalize if needed
            max_val = np.max(np.abs(audio))
            if max_val > 1.0:
                audio = audio / max_val
            elif max_val == 0:
                return "", 0.0
            
            # Transcribe (greedy, no word timestamps; VAD stays off unless enabled
            # since capture already trimmed silence).
            transcribe_kwargs = dict(
                language=self.language,
                beam_size=self.beam_size,
                word_timestamps=False,
            )
            if self.vad_filter:
                transcribe_kwargs['vad_filter'] = True
                transcribe_kwargs['vad_parameters'] = self.vad_parameters
            segments, info = self._model.transcribe(audio, **transcribe_kwargs)
            
            # Collect all segments
            text_parts = []
            total_confidence = 0.0
            segment_count = 0
            
            for segment in segments:
                text_parts.append(segment.text.strip())
                # Average log probability as confidence proxy
                if hasattr(segment, 'avg_logprob'):
                    total_confidence += segment.avg_logprob
                    segment_count += 1
            
            full_text = ' '.join(text_parts).strip()
            
            # Calculate confidence (convert logprob to 0-1 range)
            if segment_count > 0:
                avg_logprob = total_confidence / segment_count
                # Logprob is typically -1 to 0, convert to 0-1
                confidence = max(0.0, min(1.0, 1.0 + avg_logprob))
            else:
                confidence = 0.0
            
            logger.debug(f"Transcribed: '{full_text}' (confidence: {confidence:.2f})")
            return full_text, confidence
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return None, 0.0
    
    def is_available(self) -> bool:
        """Check if STT engine is available."""
        return self._initialized or self.initialize()


def transcribe_audio(audio: np.ndarray, **kwargs) -> Tuple[Optional[str], float]:
    """Convenience function for one-off transcription."""
    engine = STTEngine(**kwargs)
    return engine.transcribe(audio)