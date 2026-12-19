# Desk Buddy 3.5-inch Face Display - Hardware Setup Guide

## Hardware Detection Results

The Raspberry Pi 5 has a 3.5-inch display connected that appears as a firmware simple-framebuffer:
- **Resolution**: 640x480
- **Color format**: 16-bit (r5g6b5)
- **Physical address**: 0x3fb00000
- **Framebuffer size**: 0x96000 bytes (614,400 bytes = 640*480*2)
- **Interface**: DPI (parallel RGB) on GPIO header

The display is initialized by the firmware at boot but is not picked up by the vc4 KMS driver without a proper dtoverlay.

## Required config.txt Changes

Add the following to `/boot/firmware/config.txt` to enable the display as a second framebuffer (fb1):

```ini
# Enable DRM VC4 V3D driver
dtoverlay=vc4-kms-v3d
max_framebuffers=2

# 3.5-inch 640x480 DPI display
dtoverlay=vc4-kms-dpi-generic
dtoverlay=vc4-kms-dpi-generic,hactive=640,vactive=480,clock-frequency=25175000,hfp=16,hsync=96,hbp=48,vfp=10,vsync=2,vbp=33

# Don't have the firmware create an initial video= setting in cmdline.txt.
disable_fw_kms_setup=1
```

**Note**: The timing parameters above are for standard 640x480@60Hz (VESA). If your display has different timing requirements, adjust accordingly:
- `clock-frequency`: Pixel clock in Hz (25,175,000 for 640x480@60Hz)
- `hfp`, `hsync`, `hbp`: Horizontal front porch, sync pulse, back porch
- `vfp`, `vsync`, `vbp`: Vertical front porch, sync pulse, back porch

## Applying the Changes

1. Edit `/boot/firmware/config.txt` (requires sudo):
   ```bash
   sudo nano /boot/firmware/config.txt
   ```

2. Add the dtoverlay lines shown above

3. Reboot:
   ```bash
   sudo reboot
   ```

4. After reboot, verify the display is detected:
   ```bash
   # Check for second framebuffer
   ls -la /dev/fb*
   
   # Check DRM connectors
   for d in /sys/class/drm/card*/card*-*; do echo "=== $d ==="; cat "$d/modes" 2>/dev/null; cat "$d/status" 2>/dev/null; done
   
   # Should show fb0 (HDMI) and fb1 (3.5-inch 640x480)
   ```

## Software Implementation Summary

### New Files Created

1. **`desk_buddy/display_detector.py`** - Dynamic Wayland display detection
   - Uses `wlr-randr` to detect all connected displays
   - Identifies displays by connector name, resolution, position, and status
   - Heuristic detection of small displays (≤640x480 or ≤5" diagonal)
   - Background monitoring for display hotplug events (connect/disconnect)
   - Callbacks for automatic face display recovery

2. **`desk_buddy/face_display.py`** - Dedicated face display process (updated)
   - Accepts `DisplayConfig` with target display name, resolution, and position
   - Dynamically scales font size based on actual display resolution
   - Centers face horizontally and vertically on any resolution
   - Runs as a separate process on the target display
   - Fullscreen tkinter window with no decorations (`overrideredirect`)
   - Unix socket communication for emotion updates
   - Smooth animations: blinking, talking, idle bobbing
   - All 18 emotions from robot_face.py supported
   - Command-line argument for display name: `python3 -m desk_buddy.face_display DPI-1`

3. **`test_face_display.py`** - Test script for verifying the display

### Modified Files

1. **`desk_buddy/desk_buddy_gui.py`** - Integrated face display client (updated)
   - `FaceDisplayClient` now uses `display_detector` for dynamic display detection
   - Auto-detects small display (DPI-1, 640x480) on startup
   - Starts face display process with correct display name
   - Background monitoring thread for display hotplug events
   - Automatic restart when small display reconnects
   - Graceful shutdown of face display process
   - Configuration option `gui.face_display_enabled` in config.yaml

2. **`config.yaml`** - Configuration option
   ```yaml
   gui:
     face_display_enabled: true
   ```

### Automatic Display Detection

The system now automatically:
1. Scans all Wayland outputs using `wlr-randr --json`
2. Identifies the small display by resolution (≤640x480) or physical size (≤5" diagonal)
3. Gets the display's actual resolution and position
4. Launches the face display process targeting that specific display
5. Monitors for display changes every 5 seconds
6. Automatically restarts face display on the correct display if it reconnects
7. Falls back to primary display if small display is unavailable

### Emotion Mapping

The face display receives these commands from the GUI:

| Event | Face Display Action |
|-------|---------------------|
| `listening` | Shows LISTENING emotion, attentive expression |
| `transcribing` | Shows CURIOUS emotion |
| `thinking` / `sending_llm` | Shows THINKING emotion |
| `speaking` | Enables talking animation (mouth movement) |
| `output` | Disables talking animation, keeps response emotion |
| `response_emotion` | Sets emotion from LLM response |
| `user_emotion` | Mirrors detected user voice emotion |
| `idle` | Clears speaking/listening/thinking flags |
| `error` | Shows CONFUSED emotion |
| `provider_unavailable` | Shows SAD emotion |
| `microphone_off` | Shows NEUTRAL emotion |

### Supported Emotions

All 18 emotions from robot_face.py:
- NEUTRAL, EXCITED, LAUGHING, HAPPY, SAD, CRYING, ANGRY
- SURPRISED, SHOCKED, CONFUSED, THINKING, CURIOUS, WORRIED, SCARED
- SLEEPY, WINKING, LOVE, PROUD, EMBARRASSED, BORED
- LISTENING, SPEAKING, THINKING_HARD, SNEAKY

### Animations

- **Blinking**: Natural random blinks every 3.5-6.5 seconds
- **Talking**: Mouth animation synced to speech (6 FPS frame switching)
- **Idle movement**: Subtle vertical bobbing (breathing effect)
- **Smooth transitions**: Instant emotion changes with animation continuity

### Dynamic Font Scaling

The face display automatically computes font size based on display resolution:
- Base: 96pt at 640x480
- Scales proportionally: `min(width/640, height/480) * 96`
- Minimum font size: 12pt
- Examples:
  - 320x240 → 48pt
  - 640x480 → 96pt
  - 800x800 → 120pt
  - 1680x1050 → 210pt
  - 1920x1080 → 216pt

## Testing

### Test Display Detection
```bash
cd /home/aadi/Developer/desk_buddy
python3 -c "
from desk_buddy.display_detector import detect_displays, get_small_display, get_primary_display
displays = detect_displays()
for d in displays:
    print(f'{d.name}: {d.width}x{d.height} @ {d.position_x},{d.position_y} enabled={d.enabled} small={d.is_small_display}')
print(f'Small display: {get_small_display().name if get_small_display() else None}')
print(f'Primary display: {get_primary_display().name if get_primary_display() else None}')
"
```

### Test Face Display Process
```bash
# Run on specific display
cd /home/aadi/Developer/desk_buddy
python3 -m desk_buddy.face_display DPI-1

# Or auto-detect
python3 -m desk_buddy.face_display
```

### Test with Desk Buddy GUI
```bash
cd /home/aadi/Developer/desk_buddy
python3 desk_buddy_gui.py
```

The face display will auto-start on the detected small display.

### Test Emotion Commands
```bash
cd /home/aadi/Developer/desk_buddy
python3 -c "
from desk_buddy.face_display import send_emotion_command
send_emotion_command('set_emotion', emotion='happy')
send_emotion_command('set_speaking', speaking=True)
import time; time.sleep(2)
send_emotion_command('set_speaking', speaking=False)
"
```

## Troubleshooting

### Display not detected
- Verify dtoverlay is in config.txt
- Check `dmesg | grep -i dpi` for DPI initialization messages
- Verify GPIO connections for DPI interface
- Run `wlr-randr --json` to see what Wayland detects

### Face display not starting
- Check logs for "Starting face display on..."
- Verify `wlr-randr` shows the small display as enabled
- Check socket: `ls -la /tmp/deskbuddy_face_display.sock`
- Ensure `face_display_enabled: true` in config.yaml

### Face display on wrong display
- Check `wlr-randr --json` output for correct position
- The small display should be at position (0,0) or similar
- Face display uses geometry `WIDTHxHEIGHT+X+Y` to position window

### Performance issues
- Face display runs at ~30 FPS (ANIMATION_INTERVAL_MS = 33)
- Uses minimal CPU (text rendering only)
- Runs in separate process, doesn't block main GUI
- Display monitoring polls every 5 seconds (lightweight)

### Display hotplug not working
- Check logs for "Small display disconnected" / "Small display reconnected"
- Monitoring thread runs every 5 seconds
- Face display process restarts automatically on reconnect

## Architecture

```
┌─────────────────────┐     wlr-randr      ┌──────────────────────┐
│  DisplayDetector    │  ◄───────────────  │  Wayland Compositor  │
│  (Polling + Events) │   Display State    │  (labwc/sway/etc)    │
└─────────┬───────────┘                    └──────────────────────┘
          │
          ▼
┌─────────────────────┐     Unix Socket      ┌──────────────────────┐
│   Desk Buddy GUI    │  ─────────────────►  │  Face Display Process │
│   (Main Process)    │   Emotion Commands   │  (Target Display)    │
└─────────┬───────────┘                      └──────────────────────┘
          │                                             │
          ▼                                             ▼
┌─────────────────────┐                      ┌──────────────────────┐
│  RobotFaceWindow    │                      │  Fullscreen Tkinter  │
│  (Main Display)     │                      │  Window (Dedicated)  │
└─────────────────────┘                      └──────────────────────┘
```

The face display process is completely independent and communicates via a Unix socket, ensuring:
- No blocking of main GUI
- Crash isolation
- Clean startup/shutdown
- Low resource usage
- Automatic recovery on display hotplug