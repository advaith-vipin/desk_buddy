"""Voice emotion detection from audio features for Desk Buddy.

Analyzes audio characteristics (pitch, energy, speech rate, spectral features)
to infer emotional state. Runs locally with no external dependencies.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional, List
from collections import deque


class VoiceEmotion(Enum):
    """Detected emotional states from voice."""
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    EXCITED = "excited"
    CALM = "calm"
    CONFUSED = "confused"
    SURPRISED = "surprised"
    WORRIED = "worried"
    BORED = "bored"
    TIRED = "tired"
    STRESSED = "stressed"
    CURIOUS = "curious"


@dataclass
class EmotionResult:
    """Result of emotion detection."""
    emotion: VoiceEmotion
    confidence: float
    scores: dict  # All emotion scores


@dataclass
class AudioFeatures:
    """Extracted audio features for emotion analysis."""
    # Pitch features
    mean_pitch: float = 0.0
    pitch_std: float = 0.0
    pitch_range: float = 0.0
    
    # Energy features
    mean_energy: float = 0.0
    energy_std: float = 0.0
    energy_range: float = 0.0
    
    # Spectral features
    spectral_centroid_mean: float = 0.0
    spectral_centroid_std: float = 0.0
    spectral_rolloff_mean: float = 0.0
    spectral_bandwidth_mean: float = 0.0
    zero_crossing_rate_mean: float = 0.0
    
    # Temporal features
    speech_rate: float = 0.0  # Syllables per second estimate
    pause_ratio: float = 0.0  # Ratio of silence to speech
    duration: float = 0.0


class VoiceEmotionDetector:
    """Detect emotion from voice audio using acoustic features.
    
    Uses a lightweight rule-based approach with feature extraction
    that runs entirely on CPU with no ML model dependencies.
    """
    
    # Feature history for smoothing
    HISTORY_SIZE = 5
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._feature_history: deque[AudioFeatures] = deque(maxlen=self.HISTORY_SIZE)
        self._emotion_history: deque[VoiceEmotion] = deque(maxlen=self.HISTORY_SIZE)
        
        # Baseline values (updated during neutral speech)
        self._baseline_pitch: Optional[float] = None
        self._baseline_energy: Optional[float] = None
        self._baseline_rate: Optional[float] = None
        self._calibration_samples = 0
        self._calibration_needed = 10  # Number of samples to establish baseline
        
    def extract_features(self, audio: np.ndarray) -> AudioFeatures:
        """Extract acoustic features from audio signal."""
        if len(audio) == 0:
            return AudioFeatures()
            
        # Ensure float32
        audio = audio.astype(np.float32)
        
        # Normalize
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
            
        features = AudioFeatures()
        features.duration = len(audio) / self.sample_rate
        
        # Frame parameters
        frame_size = int(0.025 * self.sample_rate)  # 25ms
        hop_size = int(0.010 * self.sample_rate)    # 10ms
        
        if len(audio) < frame_size:
            return features
            
        # Extract frames
        frames = []
        energies = []
        pitches = []
        spectral_centroids = []
        spectral_rolloffs = []
        spectral_bandwidths = []
        zcrs = []
        
        for i in range(0, len(audio) - frame_size, hop_size):
            frame = audio[i:i + frame_size]
            
            # Apply window
            window = np.hanning(frame_size)
            frame = frame * window
            
            # Energy
            energy = np.sum(frame ** 2)
            energies.append(energy)
            
            # Zero crossing rate
            zcr = np.sum(np.diff(np.signbit(frame))) / frame_size
            zcrs.append(zcr)
            
            # FFT for spectral features
            fft = np.fft.rfft(frame)
            magnitude = np.abs(fft)
            freqs = np.fft.rfftfreq(frame_size, 1.0 / self.sample_rate)
            
            # Spectral centroid
            if np.sum(magnitude) > 0:
                centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
                spectral_centroids.append(centroid)
                
                # Spectral rolloff (85% of energy)
                cumsum = np.cumsum(magnitude)
                rolloff_idx = np.where(cumsum >= 0.85 * cumsum[-1])[0]
                if len(rolloff_idx) > 0:
                    spectral_rolloffs.append(freqs[rolloff_idx[0]])
                    
                # Spectral bandwidth
                if centroid > 0:
                    bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * magnitude) / np.sum(magnitude))
                    spectral_bandwidths.append(bandwidth)
            
            # Pitch estimation (simplified autocorrelation)
            pitch = self._estimate_pitch(frame)
            if pitch > 0:
                pitches.append(pitch)
                
        # Aggregate features
        if energies:
            features.mean_energy = float(np.mean(energies))
            features.energy_std = float(np.std(energies))
            features.energy_range = float(np.max(energies) - np.min(energies))
            
        if pitches:
            features.mean_pitch = float(np.mean(pitches))
            features.pitch_std = float(np.std(pitches))
            features.pitch_range = float(np.max(pitches) - np.min(pitches))
            
        if spectral_centroids:
            features.spectral_centroid_mean = float(np.mean(spectral_centroids))
            features.spectral_centroid_std = float(np.std(spectral_centroids))
            
        if spectral_rolloffs:
            features.spectral_rolloff_mean = float(np.mean(spectral_rolloffs))
            
        if spectral_bandwidths:
            features.spectral_bandwidth_mean = float(np.mean(spectral_bandwidths))
            
        if zcrs:
            features.zero_crossing_rate_mean = float(np.mean(zcrs))
            
        # Estimate speech rate (simplified: based on energy peaks)
        features.speech_rate = self._estimate_speech_rate(energies, hop_size)
        features.pause_ratio = self._estimate_pause_ratio(energies)
        
        return features
        
    def _estimate_pitch(self, frame: np.ndarray) -> float:
        """Estimate fundamental frequency using autocorrelation."""
        # Simplified pitch detection
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr)//2:]
        
        # Find first peak after lag 0
        min_lag = int(self.sample_rate / 500)  # 500 Hz max
        max_lag = int(self.sample_rate / 60)   # 60 Hz min
        
        if max_lag >= len(corr):
            max_lag = len(corr) - 1
            
        if min_lag < max_lag:
            peak_idx = np.argmax(corr[min_lag:max_lag]) + min_lag
            if corr[peak_idx] > 0.3 * corr[0]:  # Threshold
                return self.sample_rate / peak_idx
                
        return 0.0
        
    def _estimate_speech_rate(self, energies: List[float], hop_size: int) -> float:
        """Estimate syllables per second from energy peaks."""
        if len(energies) < 10:
            return 0.0
            
        energies = np.array(energies)
        # Find energy peaks (syllable nuclei)
        mean_e = np.mean(energies)
        std_e = np.std(energies)
        threshold = mean_e + 0.5 * std_e
        
        peaks = 0
        in_peak = False
        for e in energies:
            if e > threshold and not in_peak:
                peaks += 1
                in_peak = True
            elif e <= threshold:
                in_peak = False
                
        duration = len(energies) * hop_size / self.sample_rate
        if duration > 0:
            return peaks / duration
        return 0.0
        
    def _estimate_pause_ratio(self, energies: List[float]) -> float:
        """Estimate ratio of silence/pauses to speech."""
        if not energies:
            return 1.0
            
        energies = np.array(energies)
        threshold = np.mean(energies) * 0.1
        silence_frames = np.sum(energies < threshold)
        return float(silence_frames) / len(energies)
        
    def _update_baseline(self, features: AudioFeatures) -> None:
        """Update baseline values from neutral speech samples."""
        if self._calibration_samples < self._calibration_needed:
            if self._baseline_pitch is None:
                self._baseline_pitch = features.mean_pitch
                self._baseline_energy = features.mean_energy
                self._baseline_rate = features.speech_rate
            else:
                # Running average
                alpha = 0.1
                self._baseline_pitch = (1 - alpha) * self._baseline_pitch + alpha * features.mean_pitch
                self._baseline_energy = (1 - alpha) * self._baseline_energy + alpha * features.mean_energy
                self._baseline_rate = (1 - alpha) * self._baseline_rate + alpha * features.speech_rate
            self._calibration_samples += 1
            
    def _get_relative_features(self, features: AudioFeatures) -> dict:
        """Get features relative to baseline."""
        rel = {}
        if self._baseline_pitch and self._baseline_pitch > 0:
            rel['pitch_ratio'] = features.mean_pitch / self._baseline_pitch
        else:
            rel['pitch_ratio'] = 1.0
            
        if self._baseline_energy and self._baseline_energy > 0:
            rel['energy_ratio'] = features.mean_energy / self._baseline_energy
        else:
            rel['energy_ratio'] = 1.0
            
        if self._baseline_rate and self._baseline_rate > 0:
            rel['rate_ratio'] = features.speech_rate / self._baseline_rate
        else:
            rel['rate_ratio'] = 1.0
            
        rel['pitch_std'] = features.pitch_std
        rel['energy_std'] = features.energy_std
        rel['spectral_centroid'] = features.spectral_centroid_mean
        rel['spectral_bandwidth'] = features.spectral_bandwidth_mean
        rel['pause_ratio'] = features.pause_ratio
        rel['zcr'] = features.zero_crossing_rate_mean
        
        return rel
        
    def detect_emotion(self, audio: np.ndarray) -> EmotionResult:
        """Detect emotion from audio signal.
        
        Returns the most likely emotion with confidence score.
        """
        features = self.extract_features(audio)
        self._feature_history.append(features)
        
        # Update baseline during first samples (assumed neutral)
        self._update_baseline(features)
        
        # Get relative features
        rel = self._get_relative_features(features)
        
        # Compute emotion scores
        scores = self._compute_emotion_scores(rel, features)
        
        # Find top emotion
        top_emotion = max(scores, key=scores.get)
        confidence = scores[top_emotion]
        
        # Smooth with history
        self._emotion_history.append(top_emotion)
        smoothed_emotion = self._smooth_emotion(top_emotion)
        
        # Recompute confidence for smoothed emotion
        if smoothed_emotion != top_emotion:
            confidence = scores.get(smoothed_emotion, confidence) * 0.8
            
        return EmotionResult(
            emotion=smoothed_emotion,
            confidence=min(1.0, max(0.0, confidence)),
            scores=scores
        )
        
    def _compute_emotion_scores(self, rel: dict, features: AudioFeatures) -> dict:
        """Compute scores for each emotion based on acoustic features."""
        scores = {e: 0.0 for e in VoiceEmotion}
        
        pitch_ratio = rel['pitch_ratio']
        energy_ratio = rel['energy_ratio']
        rate_ratio = rel['rate_ratio']
        pitch_std = rel['pitch_std']
        energy_std = rel['energy_std']
        spectral_centroid = rel['spectral_centroid']
        spectral_bandwidth = rel['spectral_bandwidth']
        pause_ratio = rel['pause_ratio']
        zcr = rel['zcr']
        
        # NEUTRAL: baseline-like features
        scores[VoiceEmotion.NEUTRAL] = (
            1.0 - abs(pitch_ratio - 1.0) * 0.5
            - abs(energy_ratio - 1.0) * 0.3
            - abs(rate_ratio - 1.0) * 0.2
        )
        
        # HAPPY: high pitch, high energy, faster rate, high pitch variation
        scores[VoiceEmotion.HAPPY] = (
            max(0, (pitch_ratio - 1.0) * 0.8)
            + max(0, (energy_ratio - 1.0) * 0.5)
            + max(0, (rate_ratio - 1.0) * 0.4)
            + min(1.0, pitch_std * 10) * 0.3
        )
        
        # EXCITED: very high pitch, very high energy, very fast rate, high variation
        scores[VoiceEmotion.EXCITED] = (
            max(0, (pitch_ratio - 1.2) * 1.0)
            + max(0, (energy_ratio - 1.3) * 0.7)
            + max(0, (rate_ratio - 1.3) * 0.5)
            + min(1.0, pitch_std * 15) * 0.4
            + min(1.0, energy_std * 5) * 0.3
        )
        
        # SAD: low pitch, low energy, slow rate, low variation, high pauses
        scores[VoiceEmotion.SAD] = (
            max(0, (1.0 - pitch_ratio) * 0.8)
            + max(0, (1.0 - energy_ratio) * 0.6)
            + max(0, (1.0 - rate_ratio) * 0.5)
            + min(1.0, pause_ratio * 2) * 0.4
            + (1.0 - min(1.0, pitch_std * 10)) * 0.2
        )
        
        # ANGRY: high energy, high pitch, fast rate, high spectral centroid/bandwidth
        scores[VoiceEmotion.ANGRY] = (
            max(0, (energy_ratio - 1.1) * 0.8)
            + max(0, (pitch_ratio - 1.0) * 0.4)
            + max(0, (rate_ratio - 1.1) * 0.4)
            + min(1.0, spectral_centroid / 4000) * 0.4
            + min(1.0, spectral_bandwidth / 2000) * 0.3
            + min(1.0, energy_std * 8) * 0.3
        )
        
        # CALM: low energy, slow rate, low variation, low spectral features
        scores[VoiceEmotion.CALM] = (
            max(0, (1.0 - energy_ratio) * 0.5)
            + max(0, (1.0 - rate_ratio) * 0.4)
            + (1.0 - min(1.0, pitch_std * 8)) * 0.3
            + (1.0 - min(1.0, spectral_centroid / 3000)) * 0.3
        )
        
        # CONFUSED: medium pitch, irregular rate, high pauses, variable pitch
        scores[VoiceEmotion.CONFUSED] = (
            min(1.0, pause_ratio * 3) * 0.5
            + min(1.0, pitch_std * 12) * 0.4
            + abs(rate_ratio - 1.0) * 0.3
        )
        
        # SURPRISED: sudden high pitch, high energy, high spectral centroid
        scores[VoiceEmotion.SURPRISED] = (
            max(0, (pitch_ratio - 1.3) * 0.9)
            + max(0, (energy_ratio - 1.2) * 0.5)
            + min(1.0, spectral_centroid / 5000) * 0.4
        )
        
        # WORRIED: slightly high pitch, low energy, slow rate, high pauses
        scores[VoiceEmotion.WORRIED] = (
            max(0, (pitch_ratio - 1.05) * 0.4)
            + max(0, (1.0 - energy_ratio) * 0.4)
            + max(0, (1.0 - rate_ratio) * 0.4)
            + min(1.0, pause_ratio * 2.5) * 0.5
        )
        
        # BORED: low pitch variation, low energy, slow rate, monotone
        scores[VoiceEmotion.BORED] = (
            (1.0 - min(1.0, pitch_std * 15)) * 0.5
            + max(0, (1.0 - energy_ratio) * 0.3)
            + max(0, (1.0 - rate_ratio) * 0.3)
        )
        
        # TIRED: low pitch, low energy, very slow rate, low spectral centroid
        scores[VoiceEmotion.TIRED] = (
            max(0, (1.0 - pitch_ratio) * 0.4)
            + max(0, (1.0 - energy_ratio) * 0.5)
            + max(0, (1.0 - rate_ratio) * 0.6)
            + (1.0 - min(1.0, spectral_centroid / 2500)) * 0.3
        )
        
        # STRESSED: high pitch, high energy, fast rate, high variation, irregular
        scores[VoiceEmotion.STRESSED] = (
            max(0, (pitch_ratio - 1.1) * 0.5)
            + max(0, (energy_ratio - 1.1) * 0.4)
            + max(0, (rate_ratio - 1.1) * 0.4)
            + min(1.0, pitch_std * 15) * 0.4
            + min(1.0, energy_std * 8) * 0.3
            + min(1.0, pause_ratio * 2) * 0.2
        )
        
        # Normalize scores to 0-1 range
        max_score = max(scores.values())
        if max_score > 0:
            for k in scores:
                scores[k] = scores[k] / max_score
                
        return scores
        
    def _smooth_emotion(self, current: VoiceEmotion) -> VoiceEmotion:
        """Smooth emotion detection with history."""
        if len(self._emotion_history) < 2:
            return current
            
        # Count recent emotions
        counts = {}
        for e in self._emotion_history:
            counts[e] = counts.get(e, 0) + 1
            
        # Return most frequent if it's dominant
        most_common = max(counts, key=counts.get)
        if counts[most_common] >= len(self._emotion_history) * 0.6:
            return most_common
            
        return current
        
    def reset(self) -> None:
        """Reset detector state."""
        self._feature_history.clear()
        self._emotion_history.clear()
        self._baseline_pitch = None
        self._baseline_energy = None
        self._baseline_rate = None
        self._calibration_samples = 0


# Global detector instance
_detector: Optional[VoiceEmotionDetector] = None


def get_emotion_detector(sample_rate: int = 16000) -> VoiceEmotionDetector:
    """Get or create the global emotion detector."""
    global _detector
    if _detector is None:
        _detector = VoiceEmotionDetector(sample_rate)
    return _detector


def detect_voice_emotion(audio: np.ndarray, sample_rate: int = 16000) -> EmotionResult:
    """Convenience function to detect emotion from audio."""
    detector = get_emotion_detector(sample_rate)
    return detector.detect_emotion(audio)