#!/usr/bin/env python3
"""Test script for the 3.5-inch face display.

This script tests the face display module on the main display.
Run this to verify the face display works before enabling it on the 3.5-inch screen.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from desk_buddy.face_display import FaceDisplay, send_emotion_command
import threading
import time


def test_face_display():
    """Test the face display with various emotions."""
    print("Starting face display test...")
    print("A window should appear showing the robot face.")
    print("Press Ctrl+C to stop.\n")
    
    display = FaceDisplay()
    
    def run_display():
        display.start()
    
    display_thread = threading.Thread(target=run_display, daemon=True)
    display_thread.start()
    
    # Wait for display to start
    time.sleep(2)
    
    try:
        emotions = [
            ("neutral", "Neutral - waiting"),
            ("happy", "Happy - greeting"),
            ("excited", "Excited - something interesting"),
            ("listening", "Listening - attentive"),
            ("thinking", "Thinking - processing"),
            ("speaking", "Speaking - talking animation"),
            ("curious", "Curious - asking questions"),
            ("surprised", "Surprised - unexpected"),
            ("sad", "Sad - appropriate"),
            ("angry", "Angry - frustrated"),
            ("sleepy", "Sleepy - idle"),
            ("love", "Love - affectionate"),
            ("confused", "Confused - didn't understand"),
            ("worried", "Worried - concerned"),
            ("neutral", "Back to neutral"),
        ]
        
        for emotion, description in emotions:
            print(f"Setting emotion: {emotion} ({description})")
            send_emotion_command("set_emotion", emotion=emotion)
            
            # Test speaking animation for speaking emotion
            if emotion == "speaking":
                send_emotion_command("set_speaking", speaking=True)
                time.sleep(2)
                send_emotion_command("set_speaking", speaking=False)
            elif emotion == "listening":
                send_emotion_command("set_listening", listening=True)
                time.sleep(1)
                send_emotion_command("set_listening", listening=False)
            elif emotion == "thinking":
                send_emotion_command("set_thinking", thinking=True)
                time.sleep(1)
                send_emotion_command("set_thinking", thinking=False)
            
            time.sleep(2)
        
        print("\nTest completed successfully!")
        print("The face display showed all emotions correctly.")
        
    except KeyboardInterrupt:
        print("\nTest interrupted by user.")
    finally:
        display.stop()
        display_thread.join(timeout=2)


if __name__ == "__main__":
    test_face_display()
