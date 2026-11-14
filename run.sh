#!/usr/bin/env bash
# Desk Buddy - Run script
# Creates virtual environment, installs dependencies, and starts the app

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
REQUIREMENTS_FILE="$PROJECT_DIR/requirements.txt"
REQUIREMENTS_HASH="$VENV_DIR/.requirements_hash"

echo -e "${BLUE}╔══════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║       Desk Buddy - Local Voice Assistant   ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════╝${NC}"
echo

# Function to compute hash of requirements.txt
compute_hash() {
    if [[ -f "$REQUIREMENTS_FILE" ]]; then
        sha256sum "$REQUIREMENTS_FILE" | cut -d' ' -f1
    else
        echo ""
    fi
}

# Function to check if requirements have changed
requirements_changed() {
    local current_hash=$(compute_hash)
    local stored_hash=""
    
    if [[ -f "$REQUIREMENTS_HASH" ]]; then
        stored_hash=$(cat "$REQUIREMENTS_HASH")
    fi
    
    [[ "$current_hash" != "$stored_hash" ]]
}

# Function to update stored hash
update_requirements_hash() {
    mkdir -p "$VENV_DIR"
    compute_hash > "$REQUIREMENTS_HASH"
}

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d'.' -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d'.' -f2)

if [[ $PYTHON_MAJOR -lt 3 ]] || [[ $PYTHON_MAJOR -eq 3 && $PYTHON_MINOR -lt 10 ]]; then
    echo -e "${RED}Error: Python 3.10+ required. Found: $PYTHON_VERSION${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} Python $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [[ ! -d "$VENV_DIR" ]]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv "$VENV_DIR"
    echo -e "${GREEN}✓${NC} Virtual environment created"
fi

# Activate virtual environment
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo -e "${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip -q

# Install dependencies if requirements changed
if requirements_changed; then
    echo -e "${YELLOW}Installing/updating dependencies...${NC}"
    pip install -r "$REQUIREMENTS_FILE"
    update_requirements_hash
    echo -e "${GREEN}✓${NC} Dependencies installed"
else
    echo -e "${GREEN}✓${NC} Dependencies up to date"
fi

# Check for Piper TTS model (warm, conversational Amy voice; lessac kept as fallback)
PIPER_MODEL_DIR="$PROJECT_DIR/models/piper"
PIPER_MODEL="$PIPER_MODEL_DIR/en_US-amy-medium.onnx"
PIPER_CONFIG="$PIPER_MODEL_DIR/en_US-amy-medium.onnx.json"

if [[ ! -f "$PIPER_MODEL" ]] || [[ ! -f "$PIPER_CONFIG" ]]; then
    echo -e "${YELLOW}Piper TTS model not found. Downloading...${NC}"
    mkdir -p "$PIPER_MODEL_DIR"
    
    # Download model and config
    MODEL_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx"
    CONFIG_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json"
    
    if command -v wget &> /dev/null; then
        wget -q --show-progress -O "$PIPER_MODEL" "$MODEL_URL"
        wget -q --show-progress -O "$PIPER_CONFIG" "$CONFIG_URL"
    elif command -v curl &> /dev/null; then
        curl -L -o "$PIPER_MODEL" "$MODEL_URL"
        curl -L -o "$PIPER_CONFIG" "$CONFIG_URL"
    else
        echo -e "${RED}Error: wget or curl required to download Piper model${NC}"
        exit 1
    fi
    
    if [[ -f "$PIPER_MODEL" ]] && [[ -f "$PIPER_CONFIG" ]]; then
        echo -e "${GREEN}✓${NC} Piper model downloaded"
    else
        echo -e "${RED}Failed to download Piper model${NC}"
        exit 1
    fi
else
    echo -e "${GREEN}✓${NC} Piper model found"
fi

# Check for the object-detection models (fast local boxes for the camera).
# YOLO26n ONNX is the default box model (static 640px input); the MediaPipe
# EfficientDet file stays as an automatic fallback.
DETECT_MODEL_DIR="$PROJECT_DIR/models/mediapipe"
DETECT_MODEL="$DETECT_MODEL_DIR/efficientdet_lite0.tflite"
YOLO_MODEL_DIR="$PROJECT_DIR/models/yolo"
YOLO_MODEL="$YOLO_MODEL_DIR/yolo26n.onnx"

if [[ ! -f "$YOLO_MODEL" ]]; then
    echo -e "${YELLOW}YOLO26n detection model not found. Downloading (~10 MB)...${NC}"
    mkdir -p "$YOLO_MODEL_DIR"

    YOLO_URL="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.onnx"

    if command -v wget &> /dev/null; then
        wget -q --show-progress -O "$YOLO_MODEL" "$YOLO_URL" || rm -f "$YOLO_MODEL"
    elif command -v curl &> /dev/null; then
        curl -L -o "$YOLO_MODEL" "$YOLO_URL" || rm -f "$YOLO_MODEL"
    else
        echo -e "${YELLOW}Warning: wget or curl required to download the detection model${NC}"
    fi

    if [[ -f "$YOLO_MODEL" ]]; then
        echo -e "${GREEN}✓${NC} YOLO26n detection model downloaded"
    else
        echo -e "${YELLOW}Warning: YOLO26n unavailable; will fall back to EfficientDet${NC}"
    fi
else
    echo -e "${GREEN}✓${NC} YOLO26n detection model found"
fi

if [[ ! -f "$DETECT_MODEL" ]]; then
    echo -e "${YELLOW}EfficientDet fallback model not found. Downloading (~4.5 MB)...${NC}"
    mkdir -p "$DETECT_MODEL_DIR"

    DETECT_URL="https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite"

    if command -v wget &> /dev/null; then
        wget -q --show-progress -O "$DETECT_MODEL" "$DETECT_URL" || rm -f "$DETECT_MODEL"
    elif command -v curl &> /dev/null; then
        curl -L -o "$DETECT_MODEL" "$DETECT_URL" || rm -f "$DETECT_MODEL"
    else
        echo -e "${YELLOW}Warning: wget or curl required to download the object-detection model${NC}"
    fi

    if [[ -f "$DETECT_MODEL" ]]; then
        echo -e "${GREEN}✓${NC} EfficientDet fallback model downloaded"
    else
        echo -e "${YELLOW}Warning: object-detection model unavailable; live boxes disabled${NC}"
    fi
else
    echo -e "${GREEN}✓${NC} EfficientDet fallback model found"
fi

# Check for GGUF model if enabled
if grep -q "use_gguf.*true" "$PROJECT_DIR/config.yaml" 2>/dev/null; then
    GGUF_DIR="$PROJECT_DIR/models/gguf"
    GGUF_MODEL="$GGUF_DIR/MiniCPM5-1B-Q4_K_M.gguf"
    
    if [[ ! -f "$GGUF_MODEL" ]]; then
        echo -e "${YELLOW}GGUF model not found. Downloading...${NC}"
        mkdir -p "$GGUF_DIR"
        
        GGUF_URL="https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/resolve/main/MiniCPM5-1B-Q4_K_M.gguf"
        
        if command -v wget &> /dev/null; then
            wget -q --show-progress -O "$GGUF_MODEL" "$GGUF_URL"
        elif command -v curl &> /dev/null; then
            curl -L -o "$GGUF_MODEL" "$GGUF_URL"
        else
            echo -e "${RED}Error: wget or curl required to download GGUF model${NC}"
            exit 1
        fi
        
        if [[ -f "$GGUF_MODEL" ]]; then
            echo -e "${GREEN}✓${NC} GGUF model downloaded"
        else
            echo -e "${YELLOW}Warning: Failed to download GGUF model, will use transformers${NC}"
        fi
    else
        echo -e "${GREEN}✓${NC} GGUF model found"
    fi
fi

# Everything runs locally through Ollama. Conversation and general questions
# use Qwen3.5:4B; the small models below handle JSON/intent work and act as an
# automatic fallback chain.
if command -v ollama &> /dev/null; then
    CHAT_MODEL=$(grep -E "^  ollama_model:" "$PROJECT_DIR/config.yaml" 2>/dev/null | sed -E 's/.*"([^"]+)".*/\1/')
    CHAT_MODEL=${CHAT_MODEL:-qwen3.5:4b}
    FAST_MODEL=$(grep -E "^  fast_model:" "$PROJECT_DIR/config.yaml" 2>/dev/null | sed -E 's/.*"([^"]+)".*/\1/')
    FAST_MODEL=${FAST_MODEL:-llama3.2:1b-instruct-q4_K_M}

    # Read the YAML list under `fallback_models:`.
    mapfile -t FALLBACK_MODELS < <(
        awk '
            /^  fallback_models:/ {flag=1; next}
            flag && /^  [[:alnum:]_]+:/ {flag=0}
            flag && /^[[:space:]]*-/ {
                sub(/^[[:space:]]*-[[:space:]]*/, "")
                gsub(/"/, "")
                print
            }
        ' "$PROJECT_DIR/config.yaml" 2>/dev/null
    )

    PULLED=" "
    for MODEL in "$CHAT_MODEL" "$FAST_MODEL" "${FALLBACK_MODELS[@]}"; do
        [[ -z "$MODEL" || "$MODEL" == *":cloud"* ]] && continue
        [[ "$PULLED" == *" $MODEL "* ]] && continue
        PULLED="$PULLED$MODEL "
        if ollama list 2>/dev/null | grep -q "$MODEL"; then
            echo -e "${GREEN}✓${NC} Local model $MODEL found"
        else
            echo -e "${YELLOW}Pulling local model $MODEL (one-time)...${NC}"
            ollama pull "$MODEL" || echo -e "${YELLOW}Warning: could not pull $MODEL${NC}"
        fi
    done
fi

# Create data directory
mkdir -p "$PROJECT_DIR/data"

# Print startup info
echo
echo -e "${BLUE}Starting Desk Buddy...${NC}"
echo -e "${YELLOW}Commands:${NC}"
echo "  - 'Remind me to call Mom at 3 PM'"
echo "  - 'Add a task to buy milk'"
echo "  - 'What are my reminders?'"
echo "  - 'Delete the reminder about Mom'"
echo "  - Press Ctrl+C to quit"
echo

# Run the application
cd "$PROJECT_DIR"
if [[ "${1:-}" == "--cli" ]]; then
    python -m desk_buddy.main
else
    python desk_buddy_gui.py
fi