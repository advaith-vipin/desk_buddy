# Desk Buddy — OKF Knowledge Graph

## Overview
**Desk Buddy** is a fully local, privacy-first voice assistant running on Raspberry Pi (and Linux). All AI inference runs locally via Ollama; no cloud APIs or keys are used. The system uses a strict half-duplex voice loop with faster-whisper STT, Piper TTS, and local LLM (Qwen3.5:4B primary, with fallback chain).

---

## Node: Architecture Layers

### Layer 1: Entry Points
- **`run.sh`** — Setup script: creates venv, installs deps, downloads Piper voice, pulls Ollama models, launches GUI or CLI
- **`desk_buddy_gui.py`** — Tkinter GUI (Settings, Camera, Photos, Providers tabs)
- **`desk_buddy/main.py`** — `DeskBuddy` class: main half-duplex voice loop (CLI/headless)

### Layer 2: Core Services (Singletons)
| Service | Module | Responsibility |
|---------|--------|----------------|
| `CameraService` | `camera_service.py` | Singleton Pi camera; background supervisor caches latest frame; auto-retries on busy |
| `ModelManager` | `models/manager.py` | Ref-counted, on-demand model lifecycle (YOLO26n, Face, LLM); RAM guard unloads idle models |
| `ProviderManager` | `llm/providers.py` | Multi-provider pool with health tracking, cooldowns, secure key storage (0600), automatic failover |
| `PhotoStore` | `photos/store.py` | Safe photo folder (`captured_photos/`); atomic writes, traversal protection, thumbnails |
| `ObjectMemoryStore` | `vision/object_memory.py` | 20-object LRU memory; staged learn/confirm/cancel; lightweight embeddings |
| `Personality` | `vision/personality.py` | Independent proactive conversation gatekeeper (cooldown, silence, ask-about-unknown) |
| `RemindersDB` | `db/reminders.py` | SQLite CRUD for reminders/tasks; 20-item limit; repeating (daily/weekdays/weekly); one-time flag |
| `Scheduler` | `scheduler/reminder_scheduler.py` | Background thread checks due reminders every 5s; queues announcement after current turn |

### Layer 3: Processing Pipelines
| Pipeline | Modules | Description |
|----------|---------|-------------|
| **Audio Capture** | `audio/capture.py` | PortAudio + PipeWire/Pulse fallback (Bluetooth M4 mic); VAD (energy-based); locks onto first loudest speaker |
| **STT** | `stt/engine.py` | faster-whisper (tiny/base/small); greedy decode; no Silero VAD (capture handles it) |
| **LLM Engine** | `llm/engine.py` | Local Ollama chat + tool calling; streaming; auto fallback chain (qwen3.5:4b → qwen3:4b → qwen3:1.7b → llama3.2:1b); model lease via ModelManager |
| **TTS** | `tts/engine.py` | Piper (in-process warm voice ~0.5x realtime); CLI fallback; paplay/pw-play for BT speaker; humanize_for_speech |
| **Reminder Handler** | `db/handler.py` | Two-step LLM flow: Step A extracts action/target/changes; Step B matches target to pending items; clarification states (pending title, one-time, clarify, update value) |
| **Tool Runner** | `tools/runner.py` | Conversation + tool loop (max 6 rounds); deduplicates tool calls by name+args; preserves history on provider switch |

### Layer 4: Vision & Camera Tools
| Component | Module | Description |
|-----------|--------|-------------|
| **YOLO26n Detector** | `vision/yolo_detector.py` | Primary detector (COCO 80 classes); on-demand via ModelManager; filters tiny/distant boxes; honest confidence |
| **Face Recognition** | `vision/face_recognition.py` | InsightFace (ArcFace) + Haar cascade; parallel Aadi/Aami threads; shared model lease; no TTS/sounds |
| **Camera Tools** | `tools/camera_tools.py` | LLM tools: `get_camera_snapshot`, `find_objects_in_camera`, `examine_camera_image`, `get_camera_status`, `open_camera`, `close_camera`, `watch_objects_in_camera`, `learn_object`, `list_learned_objects` |
| **Unified Search** | `vision/unified_search.py` | Label normalization + alias map (phone→cell phone, tv→tv, plant→potted plant, etc.) |
| **Object Parser** | `vision/object_parser.py` | Natural language → target object (typos, descriptions, pronouns) |

### Layer 5: Photo & Web Tools
| Tool Set | Module | Description |
|----------|--------|-------------|
| **Photo Tools** | `photos/tools.py`, `photos/commands.py` | Safe LLM tools: take_picture, list_photos, get_latest_photo, search_photos, show_photo, delete_photo, delete_photos_by_date, delete_all_photos (confirmation required), request_delete_all_photos_confirmation |
| **Web Search** | `tools/websearch.py`, `tools/web_tools.py` | Local SearXNG (no API key); `web_search` + `fetch_webpage`; 10-min cache; fresh-fact auto-detection |

---

## Edges: Key Relationships

### Voice Loop Flow (Half-Duplex)
```
LISTEN → CAPTURE (AudioCapture) → STOP
  → TRANSCRIBE (STTEngine)
  → THINK (DeskBuddy._process_text)
      ├─ Camera commands (GUI handler)
      ├─ Curiosity naming (GUI handler)
      ├─ Web search (_is_search_command → _handle_web_request)
      ├─ Photo requests (_handle_photo_request → ToolRunner)
      ├─ Clarification states (pending title/one-time/clarify/update_value)
      ├─ Reminder commands (ReminderHandler → DB)
      ├─ Web fallback (_handle_web_request → ToolRunner → SearXNG)
      └─ Conversation/Question (_chat_with_llm → LLMEngine)
  → SPEAK (TTSEngine)
  → COOLDOWN (300ms)
```

### Model Lifecycle (ModelManager)
```
Feature requests lease (e.g., "object detection")
  → ModelManager.acquire(MODEL_YOLO26, "object detection")
      ├─ If loaded: increment refcount, return ModelLease
      ├─ If unloaded: RAM guard (unload idle models if free RAM < 500MB)
      ├─ Load model (single global load lock)
      ├─ On success: state=active, record memory_mb, return lease
      └─ On failure: state=failed, retry_after=30s, raise ModelLoadError
  → Feature uses model.value
  → lease.release() → decrement refcount
      └─ If refcount==0: idle_unload_sec timer (LLM=300s) or immediate unload
```

### Provider Failover (ProviderManager)
```
LLMEngine.generate() / chat_with_tools()
  → _provider_attempts(require_tools) → ordered list of (Provider, model)
  → For each attempt:
      ├─ provider.is_available()? (cooldowns: quota=3600s, rate=60s, transient=backoff)
      ├─ _generate_with_provider / _chat_with_tools_provider
      ├─ On success: mark_success, record switch, return result
      └─ On failure: classify_exception → mark_failure (sets status, disabled_until)
          ├─ quota_exhausted → disable for 1h
          ├─ rate_limited → disable for 60s
          ├─ transient/error → exponential backoff (max 300s)
          ├─ auth_error → disable for 10min
          ├─ unsupported_feature → disable for 5min
          └─ request_error → STOP (don't switch)
```

### Reminder Two-Step LLM Flow
```
User: "Move my dentist reminder to 4 PM"
  → Step A (SHORTEN_PROMPT): LLM extracts {"action":"update","target":"dentist","changes":{"due_at":"..."}}
  → Step B (MATCH_PROMPT): LLM matches target against pending list → {"match_id":5,"confidence":"high"}
  → High confidence: apply immediately
  → Low confidence: ask "Do you mean X or Y?" → pending_clarify
  → No match: "I couldn't find that one"
  → LLM fails: fallback to keyword matching
```

### Photo Safety Invariants
- Filenames generated by app (YYYY-MM-DD_HH-MM-SS.jpg), never from LLM
- `_safe_path()` validates: direct child of folder, no symlinks, no traversal, no nested paths, allowed extensions only
- Atomic write: temp file + `os.replace`
- Free space check before write (`min_free_mb`)
- Delete confirmation: threshold=2, TTL=120s, invalidated by new photos
- Thumbnails via Pillow (never full-res for gallery)

### Object Memory LRU
- Max 20 objects
- `learn()`: stage (begin_learn) → confirm (confirm_learn) or cancel
- Recognition: cosine similarity ≥ 0.72 on 16×16 grayscale embedding
- Re-sighting updates `last_seen` and `sightings` (no duplicate)
- Eviction: least-recently-seen first when at cap

### Camera Tool Execution
```
ToolRunner → CameraToolExecutor.execute(name, args)
  → DefaultCameraHost (headless) or GUI host (preview + overlay)
  → CameraService.get_frame() (non-blocking cached frame)
  → YoloDetector.detect() (acquires ModelManager lease)
  → Enrich detections: position, size, obstruction, clarity, same-category count
  → ObjectMemory.recognize(crop) → familiar/unfamiliar flag
  → For find_objects_in_camera: multi-frame search (3 attempts), optional tracking (15s)
  → For examine_camera_image: VLM via Ollama (llava:7b/qwen2.5vl:7b) or detection fallback
```

---

## Configuration (config.yaml)

```yaml
audio:
  sample_rate: 16000
  loudness_threshold: 0.015
  silence_duration_ms: 450
  min_utterance_ms: 200
  cooldown_ms: 200
  input_mode: "text"        # "voice" or "text"

stt:
  model_size: "tiny"
  device: "auto"
  compute_type: "auto"
  language: "en"
  beam_size: 1
  vad_filter: false

llm:
  backend: "ollama"
  provider_priority: ["ollama"]
  fallback_models: [qwen3.5:4b, qwen3:4b, qwen3:1.7b, llama3.2:1b-instruct-q4_K_M]
  fast_model: "llama3.2:1b-instruct-q4_K_M"
  ollama_host: "http://localhost:11434"
  keep_alive: "5m"
  idle_unload_sec: 300
  temperature: 0.7
  max_new_tokens: 80

tts:
  engine: "piper"
  model_path: "./models/piper/en_US-amy-medium.onnx"
  fallback_model_path: "./models/piper/en_US-lessac-medium.onnx"
  length_scale: 0.97
  noise_scale: 0.667
  noise_w: 0.8

database:
  path: "./data/deskbuddy.db"
  max_pending_items: 20

scheduler:
  check_interval_sec: 5

search:
  provider: "searxng"
  base_url: "http://localhost:8080"
  max_results: 2
  timeout_sec: 10

photos:
  directory: "./captured_photos"
  jpeg_quality: 90
  min_free_mb: 50
  confirmation_ttl_sec: 120
  confirm_delete_threshold: 2

vision:
  enabled: true
  camera_index: 0
  detector: "yolo26n"
  yolo_score_threshold: 0.35
  confident_threshold: 0.45
  max_results: 8
  min_box_area: 0.003
  min_box_side: 0.03
  min_scene_brightness: 35
  min_scene_sharpness: 20
  num_threads: 2
  detection_enabled: true
  detection_interval_sec: 0.5
  search_attempts: 3
  vlm_model: ""
  vlm_timeout_sec: 90

object_memory:
  enabled: true
  max_objects: 20
  match_threshold: 0.72
  directory: "./data/object_memory"

personality:
  enabled: true
  proactive: true
  ask_about_unknown: true
  cooldown_sec: 45
  silence: false
  max_remark_len: 60

face_recognition:
  enabled: true
  threshold: 0.25
  margin: 0.02
  history_len: 5
  interval_sec: 0.5
  weights: "./Face_Project/arcface_r50/arcface_r50.safetensors"
```

---

## Data Flow Summary

| Data | Producer | Consumers | Persistence |
|------|----------|-----------|-------------|
| Audio frames | `AudioCapture` | `STTEngine` | Memory only |
| Transcript | `STTEngine` | `DeskBuddy._process_text` | Memory only |
| LLM messages | `DeskBuddy` | `LLMEngine` → Ollama | Conversation history (6 turns) |
| TTS audio | `TTSEngine` | `sounddevice`/`paplay` | Memory only |
| Reminders | `ReminderHandler` | `RemindersDB` → SQLite | `data/deskbuddy.db` |
| Photos | `PhotoStore.save_frame` | `PhotoStore` list/search/delete | `captured_photos/*.jpg` |
| Object memory | `ObjectMemoryStore` | `CameraToolExecutor` | `data/object_memory/memory.json` + crops |
| Face embeddings | `recognize_aadi/aami` | `FaceDetector` | `Face_Project/trained_faces.pkl` |
| Model state | `ModelManager` | All vision/LLM features | Runtime only |
| Provider health | `ProviderManager` | `LLMEngine` | `data/ai_providers.json` + `data/ai_provider_keys.json` (0600) |

---

## Concurrency Model

| Component | Threading |
|-----------|-----------|
| Main voice loop | Main thread (blocks on `run_loop`) |
| Camera supervisor | Daemon thread (`_supervisor_loop`) |
| STT transcription | Main thread (blocking) |
| LLM generation | Main thread (blocking HTTP) |
| TTS playback | Main thread (blocking subprocess) |
| Reminder scheduler | Daemon thread (5s interval) |
| Face detection | Daemon thread (0.5s interval) |
| ModelManager locks | `RLock` per model + global `load_lock` |
| ProviderManager locks | `RLock` for provider state |
| PhotoStore/ObjectMemory/RemindersDB | `RLock` per instance |
| CameraToolExecutor | Main thread (tools called from ToolRunner) |
| Watch mode | Background thread per watch |

---

## Privacy Guarantees

1. **No audio saved to disk** — processed in memory only
2. **No transcripts logged** — only confidence scores in debug logs
3. **Photos stay local** — `captured_photos/` never uploaded
4. **Fully local AI** — Whisper, Piper, Ollama all on-device
5. **No cloud calls** — conversation, reminders, camera never leave device
6. **API keys** — stored in `data/ai_provider_keys.json` with mode 0600, gitignored
7. **Photo safety** — traversal/symlink/nested-path protection; LLM only gets validated tool results

---

## Testing

Run: `source .venv/bin/activate && pytest tests/ -v`

Coverage areas:
- 20-item limit enforcement
- CRUD operations
- Two-step LLM update/delete flow (mocked LLM)
- Half-duplex voice loop behavior
- Photo storage safety (traversal, symlinks, atomic writes)
- Destructive-action confirmation tokens, expiry, list invalidation
- Provider failover (quota/rate-limit/outage), cooldowns, secure key storage
- LLM tool loop: deduplication, history preservation, real tool results
- Photo routing through `DeskBuddy._process_text`
- Camera tools, object detection, face recognition, unified search

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Half-duplex voice loop | Prevents echo/feedback; simpler state machine |
| Ollama-only LLM | No cloud keys; models load on demand; keep_alive manages RAM |
| ModelManager ref-counting | Pi RAM constraints; models unload when idle |
| YOLO26n only (no Grounding DINO) | Speed on Pi CPU; honest "unsupported" vs guessing |
| SQLite for reminders | Zero-config, embedded, atomic transactions |
| SearXNG for web search | No API key; local instance; privacy |
| Confirmation tokens for bulk delete | Prevents accidental data loss |
| Staged learn for objects | User can cancel before write |
| Personality cooldown | Avoids annoying chatter |
| Humanize_for_speech | TTS reads abbreviations/markdown naturally |

---

## External Dependencies

| Dependency | Purpose | Source |
|------------|---------|--------|
| `ollama` | Local LLM server | `ollama serve` (user runs) |
| `faster-whisper` | STT | PyPI |
| `piper-tts` | TTS | PyPI |
| `ultralytics` | YOLO26n | PyPI |
| `torch` + `transformers` | DEIMv2 (removed, was for object detection) | PyPI (CPU wheel) |
| `insightface` | Face recognition (ArcFace) | PyPI |
| `opencv-python-headless` | Camera frames, drawing | PyPI |
| `picamera2` | Pi camera access | System/APT |
| `sounddevice` + `pulsectl` | Audio I/O (PortAudio + PipeWire) | PyPI |
| `python-dateutil` | Date parsing | PyPI |
| `pyyaml` | Config | PyPI |
| `pytest` + `pytest-mock` + `pytest-asyncio` | Testing | PyPI |

---

## Directory Structure

```
desk_buddy/
├── run.sh                      # Setup & run
├── requirements.txt            # Python deps
├── config.yaml                 # Configuration
├── captured_photos/            # Camera photos (date/time filenames)
├── data/
│   ├── deskbuddy.db           # SQLite reminders
│   ├── ai_providers.json      # Provider settings (non-secret)
│   ├── ai_provider_keys.json  # API keys (mode 0600, gitignored)
│   └── object_memory/
│       ├── memory.json        # Learned objects
│       └── crops/             # Reference crops
├── models/
│   ├── whisper/               # faster-whisper models (auto)
│   ├── piper/                 # Piper voice models
│   └── yolo26n/               # YOLO26n weights (downloaded by ultralytics)
├── Face_Project/
│   ├── dataset/Aadi/photos/   # Aadi reference photos
│   ├── dataset/Aami/photos/   # Aami reference photos
│   ├── arcface_r50/           # ArcFace weights (.safetensors)
│   └── trained_faces.pkl      # Computed embeddings
└── desk_buddy/
    ├── main.py                # Voice loop
    ├── camera_service.py      # Shared camera singleton
    ├── camera.py              # Picamera2 wrapper
    ├── desk_buddy_gui.py      # Tkinter GUI
    ├── models/manager.py      # Model lifecycle
    ├── audio/capture.py       # Mic + VAD
    ├── stt/engine.py          # faster-whisper
    ├── tts/engine.py          # Piper TTS
    ├── llm/
    │   ├── engine.py          # Ollama + tools + fallback
    │   └── providers.py       # Multi-provider pool
    ├── db/
    │   ├── reminders.py       # SQLite CRUD
    │   ├── handler.py         # NL reminder parsing
    │   └── agents.py          # Multi-agent pipeline
    ├── scheduler/reminder_scheduler.py
    ├── vision/
    │   ├── yolo_detector.py   # YOLO26n
    │   ├── face_recognition.py
    │   ├── recognize_aadi.py
    │   ├── recognize_aami.py
    │   ├── object_memory.py
    │   ├── personality.py
    │   ├── unified_search.py
    │   ├── object_parser.py
    │   └── engine.py          # (placeholder, vision LLM removed)
    ├── photos/
    │   ├── store.py           # Safe photo folder
    │   ├── tools.py           # LLM photo tools
    │   ├── commands.py        # Deterministic router
    │   └── confirmation.py    # Destructive action tokens
    ├── tools/
    │   ├── runner.py          # LLM ↔ tool loop
    │   ├── camera_tools.py    # Camera + vision tools
    │   ├── web_tools.py       # Web search executor
    │   └── websearch.py       # SearXNG client
    └── utils/
        ├── config.py          # YAML + env config
        └── logging.py         # State display + logging
```

---

## OKF Graph Representation (Mermaid)

```mermaid
graph TD
    %% Entry Points
    run_sh[run.sh] --> venv[.venv]
    run_sh --> pip[pip install]
    run_sh --> piper[Piper model]
    run_sh --> ollama[ollama pull models]
    run_sh --> gui[desk_buddy_gui.py]
    run_sh --> cli[desk_buddy/main.py]

    %% Core Singletons
    subgraph Singletons
        cam_svc[CameraService]
        model_mgr[ModelManager]
        prov_mgr[ProviderManager]
        photo_store[PhotoStore]
        obj_mem[ObjectMemoryStore]
        personality[Personality]
        reminders_db[RemindersDB]
        scheduler[ReminderScheduler]
    end

    %% Voice Loop
    subgraph VoiceLoop
        audio[AUDIO: AudioCapture]
        stt[STT: STTEngine]
        think[THINK: DeskBuddy._process_text]
        llm[LLM: LLMEngine]
        tts[TTS: TTSEngine]
        handler[ReminderHandler]
        tool_runner[ToolRunner]
    end

    audio --> stt
    stt --> think
    think -->|camera cmds| gui_handler[GUI Camera Handler]
    think -->|curiosity| curiosity_handler[GUI Curiosity Handler]
    think -->|web search| web[WebSearch]
    think -->|photos| tool_runner
    think -->|clarification| handler
    think -->|reminders| handler
    think -->|conversation| llm
    llm --> tts
    tts --> audio

    %% Model Manager
    model_mgr -->|MODEL_YOLO26| yolo[YOLO26n Detector]
    model_mgr -->|MODEL_FACE| face[FaceRecognizer]
    model_mgr -->|MODEL_LLM| llm

    %% Vision Pipeline
    subgraph Vision
        yolo
        face
        cam_tools[CameraToolExecutor]
        obj_mem
        personality
        unified[UnifiedSearch]
        parser[ObjectParser]
    end

    cam_svc -->|get_frame| cam_tools
    cam_tools -->|detect| yolo
    cam_tools -->|recognize| obj_mem
    cam_tools -->|search| unified
    cam_tools -->|parse| parser
    face -->|Aadi| rec_aadi[recognize_aadi]
    face -->|Aami| rec_aami[recognize_aami]

    %% Photo Pipeline
    subgraph Photos
        photo_store
        photo_tools[PhotoToolExecutor]
        photo_router[PhotoCommandRouter]
        confirmation[ConfirmationTokens]
    end

    tool_runner -->|photo tools| photo_tools
    photo_tools --> photo_store
    photo_tools --> confirmation

    %% Web Pipeline
    subgraph Web
        web_search[SearxngSearch]
        web_tools[WebToolExecutor]
    end

    tool_runner -->|web tools| web_tools
    web_tools --> web_search

    %% Database
    handler --> reminders_db
    scheduler --> reminders_db
    reminders_db -->|SQLite| db_file[(data/deskbuddy.db)]

    %% Config
    config[config.yaml] -.-> all[All Components]
    env[Environment Variables] -.-> all
```

---

## End of Knowledge Graph