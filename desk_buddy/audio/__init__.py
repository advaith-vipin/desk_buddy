"""Audio package for Desk Buddy."""

from desk_buddy.audio.emotion import (
    VoiceEmotion,
    VoiceEmotionDetector,
    AudioFeatures,
    EmotionResult,
    get_emotion_detector,
    detect_voice_emotion,
)

__all__ = [
    "VoiceEmotion",
    "VoiceEmotionDetector",
    "AudioFeatures",
    "EmotionResult",
    "get_emotion_detector",
    "detect_voice_emotion",
]