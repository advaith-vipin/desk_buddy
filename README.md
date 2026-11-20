# Desk Buddy

A voice assistant that keeps speech, reminders, camera processing, and conversation entirely on your machine. Conversation and general questions run locally through Ollama on Qwen3.5:4B, with smaller local models as automatic fallbacks.

## Features

- **Strict half-duplex voice loop** — Only one utterance processed at a time; mic is off while thinking/speaking
- **Local speech-to-text** — Uses faster-whisper (no cloud APIs)
- **Local chat + fallback chain** — Qwen3.5:4B via Ollama for conversation and general questions; if that model is unavailable, Desk Buddy automatically tries qwen3:4b, qwen3:1.7b, and llama3.2:1b
- **Local text-to-speech** — Piper TTS with natural voices
- **Reminders & tasks** — Full CRUD with SQLite persistence, repeating reminders, 20-item limit
- **Background scheduler** — Speaks reminders when due, waits for current turn to finish
- **Photo gallery** — Every picture is saved to `captured_photos/` with a date/time filename; browse thumbnails, view, delete one, or delete all (with confirmation) from the Photos tab
- **Safe AI photo tools** — The LLM can take pictures and manage photos only through validated application functions, with confirmation required before bulk deletion
- **Live camera tools for every provider** — `get_camera_snapshot`, `find_objects_in_camera`, `examine_camera_image`, `get_camera_status`, `open_camera`, and `close_camera` are available to every tool-capable LLM; image-capable providers also receive the latest frame, while all providers get structured detections
- **Expanded general object recognition** — The DEIMv2 DINOv3-X detector (80 COCO categories) stays the primary, always-consulted detector. When a requested object is outside those categories, or the primary detector cannot find it, Desk Buddy automatically falls back to Grounding DINO (open vocabulary: anything you can name in plain English — batteries, chargers, cables, tools, plants, fruit, ...). Results from both models are merged, near-duplicate boxes removed, and only the best-supported match is reported, with uncertainty explained instead of guessed.
- **Vision-language model** — `examine_camera_image` answers scene and attribute questions ("what objects are on my desk?", "find something red", "is there an animal?") through a vision-language model on Ollama (for example `llava:7b` or `qwen2.5vl:7b`); when no vision model is configured, it falls back to object detection and says so.
- **On-demand model management** — Qwen, DEIMv2, Grounding DINO, and face models load only when needed, share counted leases, and unload when idle so a Raspberry Pi does not keep everything in RAM. Grounding DINO is never preloaded at startup.
- **Model failover** — Local Ollama models are tried in priority order; a model that fails to load is skipped automatically, preserving conversation history
- **Privacy-first audio** — No audio saved to disk and no transcripts logged; only chat text is sent to the conversation model

## Quick Start

```bash
# Clone and run
git clone <repo-url>
cd desk_buddy
./run.sh
```

The `run.sh` script will:
1. Create a Python virtual environment (`.venv`)
2. Install dependencies from `requirements.txt`
3. Download Piper TTS voice model (~50 MB)
4. Pull the local models (~8 GB total: qwen3.5:4b, qwen3:4b, qwen3:1.7b, llama3.2:1b)
5. Start Desk Buddy

No cloud key is needed. Everything runs locally through
[Ollama](https://ollama.com). Make sure the Ollama server is running:

```bash
ollama serve
```

You can also enable, disable, reorder, and test the local models in the GUI's
**Providers** tab. All settings stay on your machine.

## Requirements

- **Python 3.10+**
- **Microphone** (tested with built-in and USB mics)
- **Audio output** (speakers/headphones)
- **~8 GB disk space** for local models
- **~1 GB extra** for PyTorch/Transformers and the DEIMv2 DINOv3-X weights (~205 MB checkpoint); Grounding DINO-tiny (~235 MB) is downloaded only on first use for open-vocabulary searches
- **Ollama** running locally (no cloud key required)

### System Dependencies

**Ubuntu/Debian:**
```bash
sudo apt update && sudo apt install -y \
    python3-venv python3-dev \
    portaudio19-dev \
    espeak-ng libespeak-ng1 \
    ffmpeg
```

**macOS:**
```bash
brew install portaudio espeak ffmpeg
```

**Arch:**
```bash
sudo pacman -S python portaudio espeak-ng ffmpeg
```

## Configuration

Edit `config.yaml` to customize:

```yaml
audio:
  sample_rate: 16000
  loudness_threshold: 0.015    # Voice activation sensitivity
  silence_duration_ms: 900     # Pause before ending utterance
  min_utterance_ms: 250        # Ignore shorter sounds
  cooldown_ms: 300             # Wait after speaking before listening

stt:
  model_size: "base"           # tiny, base, small, medium, large-v3
  device: "auto"               # auto, cpu, cuda
  language: "en"

llm:
  backend: "ollama"                           # local only; no cloud provider
  ollama_model: "qwen3.5:4b"                  # conversation/questions
  fallback_models:                            # tried in order if it fails
    - "qwen3.5:4b"
    - "qwen3:4b"
    - "qwen3:1.7b"
    - "llama3.2:1b-instruct-q4_K_M"
  fast_model: "llama3.2:1b-instruct-q4_K_M"   # fast JSON/intent work
  ollama_host: "http://localhost:11434"
  temperature: 0.7
  max_new_tokens: 80

tts:
  model_path: "./models/piper/en_US-amy-medium.onnx"

database:
  max_pending_items: 20

photos:
  directory: "./captured_photos"   # dedicated camera-photo folder
  jpeg_quality: 90
  min_free_mb: 50                  # refuse a capture below this free space
  confirmation_ttl_sec: 120        # destructive confirmation lifetime
  confirm_delete_threshold: 2      # groups this large need confirmation

vision:
  detector: "deimv2"
  deimv2_model_path: "./models/deimv2_x"
  score_threshold: 0.25            # lower = more candidates, more false positives
  confident_threshold: 0.45        # below this the assistant says "I might see..."
  detection_enabled: true
  detection_interval_sec: 0.5
  max_results: 8
  min_scene_brightness: 35        # darker frames are reported as unreliable
  min_scene_sharpness: 20         # out-of-focus frames are reported as unreliable
  num_threads: 2                   # Pi 5 CPU sweet spot
  search_attempts: 3               # newer frames tried by find_objects_in_camera
  grounding_dino_model_repo: "IDEA-Research/grounding-dino-tiny"
  grounding_dino_model_path: "./models/grounding_dino"
  grounding_dino_box_threshold: 0.30
  grounding_dino_text_threshold: 0.25
  grounding_dino_max_results: 8    # open-vocabulary fallback; on demand only
  vlm_model: ""                    # e.g. "llava:7b" or "qwen2.5vl:7b" via Ollama
  vlm_timeout_sec: 90              # vision-language model examination timeout
```

### Local Models and Failover

Only local Ollama models are used. Models are tried in the order below; if one
fails to load, the next is used without losing the conversation.

```yaml
llm:
  provider_priority:
    - "ollama"
  transient_backoff_sec: 5
  providers:
    - id: "ollama"
      name: "Local Ollama"
      type: "ollama"
      enabled: true
      priority: 0
      base_url: "http://localhost:11434"
      model: "qwen3.5:4b"
      models:
        - "qwen3.5:4b"
        - "qwen3:4b"
        - "qwen3:1.7b"
        - "llama3.2:1b-instruct-q4_K_M"
      supports_tools: true
```

The **Providers** tab edits these settings without hand-editing YAML. It can
enable/disable the local provider, change its priority, set the active model,
and test the connection. Settings live in `data/ai_providers.json`.

When a model fails to load or Ollama is temporarily unavailable, Desk Buddy
backs off briefly and tries the next model in priority order. The conversation
(including completed tool calls) is preserved, so an action is never performed
twice. If every model is unavailable, the UI shows a clear message and enables
**Retry**, which clears the cooldowns and re-runs the last request.

### Object Detection (DEIMv2 DINOv3-X)

Object detection uses the largest verified DEIMv2 checkpoint,
[`alessioarcara/deimv2-deimv2_dinov3_x_coco`](https://huggingface.co/alessioarcara/deimv2-deimv2_dinov3_x_coco)
(DINOv3, COCO, 640×640, ~51 M parameters) through its Transformers
`AutoModelForObjectDetection` implementation — no YOLO or other DEIMv2
variant. The checkpoint is verified on Hugging Face before download; if the X
checkpoint is unavailable, loading fails with a clear message rather than
silently substituting a smaller model.

```bash
# One-time download (~205 MB weights; the first run does this automatically)
.venv/bin/python - <<'PY'
from desk_buddy.vision.object_detector import ensure_deimv2_model
print("DEIMv2-X ready:", ensure_deimv2_model())
PY
```

- **CPU only** — `torch.set_num_threads(vision.num_threads)`; 2 threads is the
  best trade-off on a Raspberry Pi 5.
- **COCO only** — the model recognises the 80 COCO classes (phone, cup,
  bottle, laptop, person, chair, tv, remote, keyboard, book, and so on).
  Anything else is reported as unsupported instead of guessed.
- **Honest confidence** — detections at or above
  `vision.confident_threshold` are spoken as found; lower scores are reported
  as uncertain. Tiny/low-quality boxes are filtered out, and a cheap
  brightness/sharpness check (`min_scene_brightness`, `min_scene_sharpness`)
  makes the assistant say the view is too dark or out of focus instead of
  claiming an unreliable identification.
- **Shared lifecycle** — the detector is a process-wide singleton leased from
  the central model manager. Continuous detection holds one long lease while
  the preview is open, and `find_objects_in_camera` holds a second lease for
  the whole multi-frame search. When the last lease is released, DEIMv2 is
  unloaded.
- **No eager preload** — models load only when a feature actually uses them:
  Qwen on the first chat/tool turn, DEIMv2 when detection is enabled with an
  open camera (or a search starts), and the face model when face recognition
  starts. The Vision tab shows each model's state, active reasons, and the
  detection FPS/inference time/object count.

Continuous detection stops (and the model unloads) when the camera preview is
closed or the **Object detection** checkbox is turned off; the preview itself
stays open. The model object and its tensors are released and the status line
reports `unloaded`. The PyTorch runtime itself stays mapped (roughly 0.8 GB RSS
on a Pi 5) so the next load is fast; that library memory is not model state.

#### Open vocabulary (Grounding DINO)

For anything outside the 80 COCO categories — a battery, charger, cable,
screwdriver, house plant, fruit, tool, ... — Desk Buddy automatically loads
Grounding DINO (`IDEA-Research/grounding-dino-tiny`, ~235 MB, CPU only) on
demand and asks it about the latest camera frame in plain words. Grounding DINO
is never preloaded at startup; it is leased from the same model manager, so it
shares RAM with DEIMv2 and is unloaded when idle. When both models see the same
object the boxes are merged and de-duplicated, and the result says which model(s)
supported the identification. Grounding DINO does not identify species: a plant
is reported as "a plant", never as a specific kind.

#### Vision-language model (VLM)

`examine_camera_image` handles scene-level questions — colours, counts, "what
objects are on my desk?", "find something red", "is there an animal?" — through
a vision-language model on Ollama (for example `ollama pull llava:7b` or
`ollama pull qwen2.5vl:7b`), configured with `vision.vlm_model`. The prompt
instructs the model to say where things are and to admit uncertainty instead of
guessing a species or exact model number. When no vision model is configured or
reachable, Desk Buddy falls back to object detection and reports exactly what it
can (and cannot) see.

### Environment Variables

Override config without editing the file:

```bash
DESKBUDDY_AUDIO_DEVICE=1           # Microphone device index
DESKBUDDY_STT_MODEL=small          # Whisper model size
DESKBUDDY_LLM_OLLAMA_MODEL=qwen3.5:4b
DESKBUDDY_LLM_FAST_MODEL=llama3.2:1b-instruct-q4_K_M
DESKBUDDY_LOG_LEVEL=DEBUG          # Logging verbosity
```

## Example Voice Commands

### Reminders
| Command | Action |
|---------|--------|
| "Remind me to call Mom at 3 PM" | One-time reminder |
| "Remind me every day at 9 to check email" | Daily repeating |
| "Remind me on weekdays at 8:30 to take a break" | Weekdays only |
| "Remind me weekly on Monday to plan the week" | Weekly repeating |

### Tasks
| Command | Action |
|---------|--------|
| "Add a task to buy milk" | Task with no due time |
| "Add a task to finish report by Friday 5 PM" | Task with due date |

### Queries
| Command | Action |
|---------|--------|
| "What are my reminders?" | List all pending |
| "What's on my list today?" | List pending |
| "When is my dentist reminder?" | Check specific reminder |

### Updates
| Command | Action |
|---------|--------|
| "Move my dentist reminder to 4 PM" | Change due time |
| "Rename buy milk to buy oat milk" | Change title |
| "Mark buy milk as done" | Complete task |
| "Snooze that for 10 minutes" | Delay reminder |

### Deletion
| Command | Action |
|---------|--------|
| "Delete the reminder about Mom" | Delete specific |
| "Cancel my 3 PM reminder" | Cancel by time |
| "Clear finished tasks" | Remove completed |

### Photos and Camera
| Command | Action |
|---------|--------|
| "Take a picture" | Saves a photo to `captured_photos/` and shows the filename/time |
| "Take a picture and show it to me" | Multi-step: capture, then open the photo viewer |
| "How many photos do I have?" | Count of saved photos |
| "Show my latest photo" | Opens the newest photo |
| "List my photos" | Lists recent filenames and times |
| "Find yesterday's photos" | Search by date |
| "Delete that photo" | Deletes one photo (asks which one if ambiguous) |
| "Delete all photos" | Requires an explicit confirmation in a later turn |
| "Open the camera" / "Close the camera" | Controls the live preview |
| "Is the camera running?" | Reports camera status |
| "Can you find my phone?" | Searches several newer camera frames and reports an approximate position |
| "Find a battery" / "Where is my charger?" | Tries the 80-category detector first, then Grounding DINO for anything it cannot name |
| "Can you see any flowers?" | Open-vocabulary search for plants, fruit, animals, tools and more |
| "Find something red." | Scene question answered by the vision-language model, or detection when no vision model is available |
| "What objects are on my desk?" | Examines the camera view and lists what is visible and where |
| "Is there an animal in the camera?" | Looks for animals and reports an approximate position |
| "What can you see?" | Captures the latest frame and reports structured detections |
| "Which AI model are you using?" | Reports the active provider/model |

Deleting all photos, a date group of two or more photos, or any large group
always requires confirmation. The confirmation is tied to the exact filenames
and expires after `photos.confirmation_ttl_sec`; a new photo or a changed list
invalidates it. The LLM cannot delete anything outside `captured_photos/`,
cannot follow symlinks, and cannot use paths containing folders.

### Web Search
| Command | Action |
|---------|--------|
| "Search the web for today's news" | Searches via local SearXNG and answers from the results |
| "Look up the latest Python release" | Reads current sources instead of relying on model memory |
| "What's the weather in London?" | Detects a fresh-fact question and searches automatically |
| "Fetch https://example.com/page" | The model can read a result page when snippets are incomplete |

Web access uses two structured tools: `web_search` (title, URL, snippet,
engine, publication date) and `fetch_webpage` (title, readable text, source
URL). The model is instructed to answer only from those results, so it does
not invent facts or links. If the tools or SearXNG are unavailable, Desk Buddy
falls back to the same local search results rather than guessing.

```yaml
search:
  provider: "searxng"   # local instance, no API key
  base_url: "http://localhost:8080"
  language: "en"
  max_results: 2
  timeout_sec: 10
```

Point `base_url` at your SearXNG instance and enable its JSON API. Set
`provider: "disabled"` to turn web access off.

## How It Works

### Voice Loop (Half-Duplex)

```
LISTEN → CAPTURE → STOP → TRANSCRIBE → THINK → SPEAK → COOLDOWN → REPEAT
```

1. **LISTEN**: Microphone opens, waits for speech above threshold
2. **CAPTURE**: Locks onto first loudest speaker, ends after 900ms silence
3. **STOP**: Microphone closes immediately—no audio queued
4. **TRANSCRIBE**: faster-whisper converts audio to text
5. **THINK**: Reminder commands handled locally; other queries go to LLM
6. **SPEAK**: Piper TTS plays response; waits for playback to finish
7. **COOLDOWN**: 300ms pause to avoid picking up speaker echo

### Reminder Matching (Two-Step LLM Flow)

For update/delete commands:

```
User: "Move my dentist reminder to 4 PM"
         ↓
Step A: LLM extracts → {"action": "update", "target": "dentist", "changes": {"due_at": "..."}}
         ↓
Step B: LLM matches target against pending items → {"match_id": 5, "confidence": "high"}
         ↓
Apply change & confirm: "Done, I moved 'dentist appointment' to 4 PM."
```

- **High confidence**: Apply immediately
- **Low confidence / multiple matches**: Ask "Do you mean X or Y?"
- **No match**: "I couldn't find that one."
- **LLM fails**: Falls back to keyword matching

## Project Structure

```
desk_buddy/
├── run.sh                    # Setup & run script
├── requirements.txt          # Python dependencies
├── config.yaml               # Configuration
├── captured_photos/          # Every camera photo (date/time filenames)
├── data/
│   ├── deskbuddy.db          # SQLite database
│   ├── ai_providers.json     # Non-secret provider settings (optional)
│   └── ai_provider_keys.json # API keys (mode 0600, gitignored)
├── models/
│   ├── whisper/              # faster-whisper models (auto-downloaded)
│   ├── piper/                # Piper TTS voice models
│   ├── deimv2_x/             # exact DEIMv2 DINOv3-X COCO Transformers model
│   └── gguf/                 # Optional GGUF LLM models
└── desk_buddy/
    ├── main.py               # Main voice loop
    ├── models/
    │   └── manager.py        # Ref-counted, on-demand model lifecycle
    ├── vision/
    │   ├── object_detector.py  # DEIMv2 DINOv3-X (CPU)
    │   ├── detector.py       # Continuous detection loop
    │   └── face_recognition.py # ArcFace/InsightFace recognition
    ├── audio/
    │   └── capture.py        # Microphone + VAD
    ├── stt/
    │   └── engine.py         # faster-whisper STT
    ├── llm/
    │   ├── engine.py         # Provider-aware generation + tool calls
    │   └── providers.py      # Provider pool, health, secure keys
    ├── photos/
    │   ├── store.py          # Safe storage, search, deletion, thumbnails
    │   ├── tools.py          # Tool schemas + validated executor
    │   ├── confirmation.py   # Destructive-action tokens/expiry
    │   └── commands.py       # Deterministic fallback router
    ├── tools/
    │   ├── runner.py         # LLM <-> tool loop with dedup
    │   ├── camera_tools.py   # Camera + DEIMv2 tools for every provider
    │   └── websearch.py      # Local SearXNG search
    ├── tts/
    │   └── engine.py         # Piper TTS
    ├── db/
    │   ├── reminders.py      # SQLite schema & CRUD
    │   └── handler.py        # Command parsing + 2-step LLM flow
    ├── scheduler/
    │   └── reminder_scheduler.py  # Background due-checker
    └── utils/
        ├── config.py         # YAML + env config
        └── logging.py        # State display + logging
```

## Troubleshooting

### "No microphone found" / "Permission denied"
```bash
# Linux: Add user to audio group
sudo usermod -a -G audio $USER
# Log out and back in

# Check devices
python -c "import sounddevice as sd; print(sd.query_devices())"
```

### "Piper model not found"
```bash
# Re-run to trigger download
./run.sh

# Or manually download:
mkdir -p models/piper
wget -P models/piper https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
wget -P models/piper https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
```

### "LLM out of memory" / Slow on CPU
```yaml
# In config.yaml, enable GGUF:
llm:
  use_gguf: true
```
Then re-run `./run.sh` to download the quantized model (~600 MB).

### "STT not understanding me"
- Try larger Whisper model: `DESKBUDDY_STT_MODEL=small ./run.sh`
- Adjust `audio.loudness_threshold` in config.yaml
- Speak closer to microphone

### "Reminders not firing"
- Check system time/timezone is correct
- Scheduler checks every second; reminders fire at exact due time
- If a turn is in progress, reminder waits until it finishes

### PortAudio errors on macOS
```bash
brew install portaudio
# If still failing:
export LDFLAGS="-L/opt/homebrew/lib"
export CPPFLAGS="-I/opt/homebrew/include"
pip install --force-reinstall sounddevice
```

## Testing

Run unit tests:
```bash
source .venv/bin/activate
pytest tests/ -v
```

Tests cover:
- 20-item limit enforcement
- CRUD operations (create, read, update, delete)
- Two-step LLM update/delete flow (with mocked LLM)
- One-input-at-a-time voice loop behavior
- Photo storage safety (traversal, symlinks, atomic writes), search/delete by date, thumbnails
- Destructive-action confirmation tokens, expiry, and list invalidation
- Provider failover on quota/rate-limit/outage, cooldowns, secure key storage, masked keys
- The LLM tool loop: deduplication, history preservation, and real tool results
- Photo routing through `DeskBuddy._process_text` and the deterministic fallback

## Privacy

- **No audio saved to disk** — Audio processed in memory only
- **No transcripts logged** — Only confidence scores in debug logs
- **Photos stay local** — Captured images live only in `captured_photos/`; they are never uploaded
- **Fully local AI** — Whisper, Piper, and Ollama chat models all run on your machine
- **No cloud calls** — Conversation text, reminders, and camera processing never leave the device

## License

MIT License — See LICENSE file for details.

## Acknowledgments

- [faster-whisper](https://github.com/guillaumekln/faster-whisper) by Guillaume Klein
- [Ollama](https://ollama.com) for local model serving
- [Qwen](https://github.com/QwenLM/Qwen) for the local conversation model
- [Piper TTS](https://github.com/rhasspy/piper) by RHVoice/piper team