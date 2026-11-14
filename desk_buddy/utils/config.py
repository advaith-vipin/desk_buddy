"""Configuration loader for Desk Buddy."""
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


def _audio_device_converter(value: str):
    """Allow int PortAudio indexes or 'pulse:<source>' strings for BT mics."""
    value = value.strip()
    try:
        return int(value)
    except (ValueError, TypeError):
        return value


def _csv_list(value: str):
    """Split a comma-separated environment value into a clean list."""
    return [part.strip() for part in value.split(',') if part.strip()]


# Project root (owns config.yaml, data/, models/) derived from this file's
# location — never from the current working directory. The app can be
# launched from anywhere (run.sh, GUI double-click, tests) and must always
# open the SAME database and models instead of silently creating fresh,
# empty ones next to whatever the cwd happens to be.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding the shell."""
    if not path.exists():
        return
    try:
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            if key.startswith('export '):
                key = key[len('export '):].strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


# Optional local secrets (API keys) live in a gitignored .env at the root.
_load_dotenv(PROJECT_ROOT / ".env")


def resolve_path(value: Optional[str]) -> Optional[str]:
    """Resolve a config path against the project root.

    Absolute paths (and env-override paths the user gave explicitly) pass
    through untouched; bare relative paths like './data/deskbuddy.db' or
    'data/deskbuddy.db' are anchored at the project root.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return text
    p = Path(text)
    if p.is_absolute():
        return str(p)
    if text.startswith("./") or text.startswith(".\\"):
        text = text[2:]
    return str(PROJECT_ROOT / text)


class Config:
    """Configuration manager with YAML file and environment variable support."""
    
    _instance: Optional['Config'] = None
    _config: Dict[str, Any] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._config:
            self.load()
    
    def load(self, config_path: Optional[str] = None) -> None:
        """Load configuration from YAML file (defaults to the project root)."""
        path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.exists():
            with open(path, 'r') as f:
                self._config = yaml.safe_load(f) or {}
        else:
            self._config = {}
        # Apply environment variable overrides
        self._apply_env_overrides()
    
    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides."""
        env_mappings = {
            'DESKBUDDY_AUDIO_DEVICE': ('audio', 'device_index', _audio_device_converter),
            'DESKBUDDY_SAMPLE_RATE': ('audio', 'sample_rate', int),
            'DESKBUDDY_LOUDNESS_THRESHOLD': ('audio', 'loudness_threshold', float),
            'DESKBUDDY_SILENCE_MS': ('audio', 'silence_duration_ms', int),
            'DESKBUDDY_STT_MODEL': ('stt', 'model_size', str),
            'DESKBUDDY_STT_DEVICE': ('stt', 'device', str),
            'DESKBUDDY_LLM_BACKEND': ('llm', 'backend', str),
            'DESKBUDDY_LLM_OLLAMA_MODEL': ('llm', 'ollama_model', str),
            'DESKBUDDY_LLM_FAST_MODEL': ('llm', 'fast_model', str),
            'DESKBUDDY_LLM_OPENAI_BASE_URL': ('llm', 'openai_base_url', str),
            'DESKBUDDY_LLM_OPENAI_MODEL': ('llm', 'openai_model', str),
            'DESKBUDDY_LLM_OPENAI_FALLBACK_MODELS': (
                'llm', 'openai_fallback_models', _csv_list
            ),
            'DESKBUDDY_LLM_FALLBACK_MODELS': ('llm', 'fallback_models', _csv_list),
            'DESKBUDDY_LLM_OPENAI_THINKING': (
                'llm', 'openai_thinking', lambda x: x.lower() == 'true'
            ),
            'DESKBUDDY_LLM_MODEL': ('llm', 'model_id', str),
            'DESKBUDDY_LLM_USE_GGUF': ('llm', 'use_gguf', lambda x: x.lower() == 'true'),
            'DESKBUDDY_TTS_MODEL': ('tts', 'model_path', str),
            'DESKBUDDY_TTS_PLAYER': ('tts', 'player', str),
            'DESKBUDDY_TTS_SINK': ('tts', 'output_sink', str),
            'DESKBUDDY_DB_PATH': ('database', 'path', str),
            'DESKBUDDY_MAX_ITEMS': ('database', 'max_pending_items', int),
            'DESKBUDDY_SEARCH_PROVIDER': ('search', 'provider', str),
            'DESKBUDDY_SEARCH_BASE_URL': ('search', 'base_url', str),
            'DESKBUDDY_LOG_LEVEL': ('logging', 'level', str),
        }
        
        for env_var, (section, key, converter) in env_mappings.items():
            value = os.environ.get(env_var)
            if value is not None:
                if section not in self._config:
                    self._config[section] = {}
                try:
                    self._config[section][key] = converter(value)
                except (ValueError, TypeError):
                    pass
    
    def get(self, section: str, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        return self._config.get(section, {}).get(key, default)
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """Get an entire configuration section."""
        return self._config.get(section, {}).copy()
    
    def set(self, section: str, key: str, value: Any) -> None:
        """Set a configuration value."""
        if section not in self._config:
            self._config[section] = {}
        self._config[section][key] = value

    def save(self, config_path: Optional[str] = None) -> bool:
        """Persist the current configuration to YAML.

        Writes to a temporary file first and replaces the original only after
        the write succeeds, so a crash can never leave a half-written config.
        Returns True on success.
        """
        path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        tmp = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w") as f:
                yaml.safe_dump(self._config, f, sort_keys=False,
                               default_flow_style=False)
            os.replace(tmp, path)
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return False


config = Config()