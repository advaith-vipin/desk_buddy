"""LLM integration for Desk Buddy.

Conversation and general questions run on the local Ollama model
(Qwen3.5:4B by default). A small local Ollama model handles fast JSON/intent
work. No cloud provider or API key is required.
"""
import json
import os
import time
import uuid
from contextlib import contextmanager
from functools import wraps
from typing import Optional, List, Dict, Any, Tuple
from desk_buddy.utils.config import config
from desk_buddy.utils.logging import state_logger, logger
from desk_buddy.llm.providers import (
    Provider,
    ProviderManager,
    ProviderRequestError,
    classify_exception,
    classify_http_error,
    get_provider_manager,
)


class LLMEngine:
    """Local chat through Ollama, with automatic model fallback.

    The old transformers / llama-cpp-python backends were removed: on a Pi
    they load torch (~GBs of deps, slow imports, RAM pressure → swap), run
    full-precision Python inference on CPU, and made every turn slower. Ollama
    serves the models in a separate process and keeps them warm via
    keep_alive. Everything stays on the local machine.
    """

    def __init__(
        self,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        backend: Optional[str] = None,
        ollama_model: Optional[str] = None,
        fast_model: Optional[str] = None,
        ollama_host: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        openai_model: Optional[str] = None,
        openai_fallback_models: Optional[List[str]] = None,
        openai_api_key: Optional[str] = None,
        openai_api_key_env: Optional[str] = None,
        openai_thinking: Optional[bool] = None,
        fallback_models: Optional[List[str]] = None,
        provider_manager: Optional[ProviderManager] = None,
        # Removed backend options — accepted and ignored so old saved
        # settings / tests constructing LLMEngine(...) don't crash.
        model_id: Optional[str] = None,
        cache_dir: Optional[str] = None,
        use_gguf: Optional[bool] = None,
        gguf_model: Optional[str] = None,
        gguf_filename: Optional[str] = None,
        device: Optional[str] = None,
        **_ignored: Any,
    ):
        self.temperature = temperature or config.get('llm', 'temperature', 0.7)
        self.top_p = top_p or config.get('llm', 'top_p', 0.95)
        self.max_new_tokens = max_new_tokens or config.get('llm', 'max_new_tokens', 80)

        raw_backend = str(
            backend or config.get('llm', 'backend', 'ollama')
        ).strip().lower()
        if raw_backend in ('openai', 'openai_compatible', 'openai-compatible',
                           'router', 'openrouter'):
            self.backend = 'openai_compatible'
        elif raw_backend in ('ollama', 'auto'):
            self.backend = 'ollama'
        else:
            logger.warning(
                f"Unsupported LLM backend '{raw_backend}'; using ollama."
            )
            self.backend = 'ollama'

        self.ollama_model = ollama_model or config.get(
            'llm', 'ollama_model', 'qwen3.5:4b'
        )
        # Small local model for JSON/agent work and as an instant fallback.
        self.fast_model = fast_model or config.get(
            'llm', 'fast_model', 'llama3.2:1b-instruct-q4_K_M'
        )
        self.ollama_host = (
            ollama_host
            or config.get('llm', 'ollama_host', 'http://localhost:11434')
        ).rstrip('/')

        # Optional OpenAI-compatible endpoint for embedded/custom use. The
        # default configuration is local-only, so these stay empty.
        self.openai_base_url = (
            openai_base_url
            or config.get('llm', 'openai_base_url', '')
        ).rstrip('/')
        self.openai_model = openai_model or config.get(
            'llm', 'openai_model', ''
        )
        self.openai_fallback_models = self._as_model_list(
            openai_fallback_models
            if openai_fallback_models is not None
            else config.get('llm', 'openai_fallback_models', [])
        )
        # Local models tried in order when the router is unavailable or out
        # of free-tier requests.
        self.fallback_models = self._as_model_list(
            fallback_models
            if fallback_models is not None
            else config.get('llm', 'fallback_models', [])
        )
        self.openai_api_key_env = openai_api_key_env or config.get(
            'llm', 'openai_api_key_env', ''
        )
        self.openai_api_key = (
            openai_api_key
            or os.environ.get(self.openai_api_key_env, '')
            or str(config.get('llm', 'openai_api_key', '') or '')
        )
        self.openai_thinking = bool(
            config.get('llm', 'openai_thinking', False)
            if openai_thinking is None else openai_thinking
        )

        # Multi-provider failover. Callers that pass explicit credentials
        # (tests, embedded use) get an isolated manager; normal app startup
        # shares the settings-panel manager.
        explicit_credentials = any(
            value is not None
            for value in (openai_base_url, openai_model, openai_api_key)
        )
        if provider_manager is not None:
            self.provider_manager = provider_manager
        elif explicit_credentials:
            self.provider_manager = ProviderManager.from_legacy(
                base_url=self.openai_base_url,
                api_key=self.openai_api_key,
                model=self.openai_model,
                fallback_models=self.openai_fallback_models,
            )
        else:
            self.provider_manager = get_provider_manager()

        self._initialized = False
        self._fallback_mode = False
        self._ollama_ready = False
        self._backend = None
        self.last_model_used: Optional[str] = None
        self.last_provider_used: Optional[str] = None
        self.last_error_summary: str = ""
        self.last_switch_reason: str = ""

    @staticmethod
    def _is_cloud_model(model: Optional[str]) -> bool:
        """True for Ollama Cloud models such as ``qwen3.5:4b-cloud``."""
        return bool(model and ':cloud' in str(model).lower())

    @staticmethod
    def _ollama_keep_alive() -> Any:
        """Residency requested from Ollama for local models.

        The old code used ``-1`` (never unload).  That kept the chat model in
        RAM forever, even when Desk Buddy only needed the camera.  A normal
        5-minute keep-alive lets Ollama release it naturally; the model
        manager can also unload it explicitly after the idle grace period.
        """
        value = config.get("llm", "keep_alive", "5m")
        return value if value not in (None, "") else "5m"

    @staticmethod
    def _model_present(model: str, installed: List[str]) -> bool:
        return any(model == name or model in name or name in model
                   for name in installed)

    @staticmethod
    def _as_model_list(value: Any) -> List[str]:
        """Normalize a YAML list or comma-separated string of model ids."""
        if value is None:
            return []
        if isinstance(value, str):
            parts = value.split(',')
        elif isinstance(value, (list, tuple)):
            parts = value
        else:
            return []
        models: List[str] = []
        for part in parts:
            model = str(part).strip()
            if model and model not in models:
                models.append(model)
        return models

    def _local_models(self) -> List[str]:
        """Ordered local Ollama models: configured chat model, then fallbacks."""
        models: List[str] = []
        for model in (
            self.ollama_model,
            *self.fallback_models,
            self.fast_model,
        ):
            if (
                model
                and not self._is_cloud_model(model)
                and model not in models
            ):
                models.append(model)
        return models

    def _provider_attempts(
        self, require_tools: bool = False
    ) -> List[Tuple[Provider, str]]:
        """Ordered (provider, model) attempts from the provider manager.

        Every model listed on a provider is tried before moving to the next
        provider. Unavailable providers (quota/rate-limit/backoff) are skipped
        automatically and become available again when their cooldown expires.
        """
        attempts: List[Tuple[Provider, str]] = []
        for provider in self.provider_manager.ordered(require_tools=require_tools):
            # An OpenAI-compatible provider without a key can never succeed.
            # Skipping it keeps is_available() honest and avoids a pointless
            # auth failure before the real fallback is tried.
            if provider.type != 'ollama' and not provider.api_key:
                continue
            models = provider.models or ([provider.model] if provider.model else [])
            for model in models:
                if model and (provider, model) not in attempts:
                    attempts.append((provider, model))
        return attempts

    # ---------------------------------------------------- model lifecycle ---
    @contextmanager
    def _llm_lease(self, reason: str):
        """Count this LLM request in the central model manager.

        The manager never preloads anything: it only records that the model is
        in use.  When the last request finishes, the model stays resident for
        the configured idle grace period and is then unloaded from Ollama.
        Lease failures are non-fatal (a remote provider does not need a local
        model), so the request still runs.
        """
        lease = None
        try:
            from desk_buddy.models.manager import MODEL_LLM, get_model_manager

            lease = get_model_manager().acquire(MODEL_LLM, reason)
        except Exception as exc:
            logger.debug("LLM model tracking unavailable: %s", exc)
        try:
            yield
        finally:
            if lease is not None:
                try:
                    lease.release()
                except Exception:
                    pass

    @staticmethod
    def _track_llm(reason: str):
        """Decorator: hold a model lease for the duration of one LLM call."""
        def decorator(func):
            @wraps(func)
            def wrapper(self, *args, **kwargs):
                with self._llm_lease(reason):
                    return func(self, *args, **kwargs)

            return wrapper

        return decorator

    def unload_local_models(self) -> None:
        """Ask Ollama to release every local model now (idle/shutdown)."""
        import urllib.request

        for model in self._local_models():
            try:
                payload = {
                    "model": model,
                    "keep_alive": 0,
                    "stream": False,
                }
                req = urllib.request.Request(
                    f"{self.ollama_host}/api/generate",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3):
                    pass
                logger.info("Asked Ollama to unload %s", model)
            except Exception as exc:
                logger.debug("Could not unload Ollama model %s: %s", model, exc)

    # -------------------------------------------------- image attachments ---
    @staticmethod
    def _split_message_images(message: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Remove image payloads from a tool message.

        The camera tools put base64 images in ``images``.  Tool-result JSON
        sent back to the model must not contain the base64 blob (it would be
        billed/processed as text), so the engine lifts it out and adds a real
        image message for providers that support vision.
        """
        clean = dict(message)
        raw = clean.pop("images", None)
        if raw is None:
            # Tool results may carry a private ``_image_base64`` field.
            content = clean.get("content")
            images: List[str] = []
            if isinstance(content, str) and content.strip().startswith("{"):
                try:
                    parsed = json.loads(content)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    image = parsed.pop("_image_base64", "")
                    if image:
                        images.append(str(image))
                    clean["content"] = json.dumps(parsed, default=str)
            return clean, images
        if isinstance(raw, str):
            return clean, [raw] if raw else []
        return clean, [str(item) for item in raw if item]

    def _prepare_messages_for_provider(
        self,
        messages: List[Dict[str, Any]],
        provider: Provider,
        supports_images: bool,
    ) -> List[Dict[str, Any]]:
        """Convert provider-neutral image tool messages for one provider.

        * Text-only providers receive the structured JSON only, so detection
          results still work.
        * Ollama vision models receive a follow-up user message with
          ``images``.
        * OpenAI-compatible vision models receive a follow-up user message
          whose content is a text part plus an ``image_url`` data URL.
        """
        prepared: List[Dict[str, Any]] = []
        attached = 0
        for message in messages:
            clean, images = self._split_message_images(message)
            prepared.append(clean)
            if not images or not supports_images or attached >= 2:
                continue
            for image in images[:2 - attached]:
                attached += 1
                if provider.type == "ollama":
                    prepared.append({
                        "role": "user",
                        "content": (
                            "This is the latest camera frame from the "
                            "camera tool result above."
                        ),
                        "images": [image],
                    })
                else:
                    prepared.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "This is the latest camera frame from the "
                                    "camera tool result above."
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image}",
                                },
                            },
                        ],
                    })
        return prepared

    def _chat_attempts(self) -> List[tuple[str, str]]:
        """Backwards-compatible (provider type, model) view of attempts."""
        return [
            ('openai' if provider.type != 'ollama' else 'ollama', model)
            for provider, model in self._provider_attempts()
        ]

    def initialize(self) -> bool:
        """Prepare the provider pool without preloading any model."""
        if self._initialized:
            return True

        has_ollama = any(
            provider.type == 'ollama' and provider.enabled
            for provider in self.provider_manager.providers.values()
        )
        local_ok = self._check_ollama(warm=False) if has_ollama else False
        router_ready = any(
            provider.type != 'ollama' and provider.enabled and provider.api_key
            for provider in self.provider_manager.providers.values()
        )

        if not router_ready and not local_ok:
            # No key and no local model: keep the manager intact so the user
            # can add a key in Settings and retry without restarting.
            self._fallback_mode = True
            self._initialized = True
            logger.warning(
                "No AI provider is ready yet. Add an API key in the Providers "
                "tab or start Ollama; your messages will be kept for retry."
            )
            return False

        self._backend = 'openai_compatible' if router_ready else 'ollama'
        self._initialized = True
        self._fallback_mode = not bool(self.provider_manager.ordered())
        active = self.provider_manager.active_provider()
        if active is not None:
            logger.info(
                "LLM provider ready: %s (%s)",
                active.name, active.model,
            )
        return True

    def _check_ollama(self, warm: bool = False) -> bool:
        """Verify Ollama is reachable.

        Nothing is preloaded: models load on the first real request, and the
        model manager tracks that use.  ``warm`` is kept for API compatibility
        and is intentionally ignored.
        """
        import urllib.request
        try:
            req = urllib.request.Request(
                f"{self.ollama_host}/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.loads(r.read() or b"{}")
            models = [m.get("name", "") for m in data.get("models", [])]
            self._ollama_ready = True
        except Exception as e:
            logger.error(f"Ollama not reachable at {self.ollama_host}: {e}")
            self._ollama_ready = False
            return False

        for model in self._local_models():
            if models and not self._model_present(model, models):
                logger.warning(
                    f"Ollama model {model} is not installed; "
                    f"run: ollama pull {model}"
                )
        return True

    def _init_ollama(self) -> bool:
        """Use local/Ollama Cloud models without an external router."""
        if not self._check_ollama(warm=False):
            self._fallback_mode = True
            return False
        self._backend = 'ollama'
        self._initialized = True
        self._fallback_mode = False
        logger.info(
            "Ollama backend ready (chat=%s, fast=%s)",
            self.ollama_model, self.fast_model,
        )
        if self._is_cloud_model(self.ollama_model):
            logger.info(
                "Using Ollama Cloud chat model %s; if requests fail with "
                "Unauthorized, run: ollama signin", self.ollama_model,
            )
        return True

    def _init_openai_compatible(self) -> bool:
        """Check the router key and prepare the local fallback."""
        local_ok = self._check_ollama(warm=False)
        if not self.openai_api_key:
            logger.warning(
                "No API key in %s; chat will use the local Ollama model %s. "
                "Set the key to enable %s.",
                self.openai_api_key_env, self.fast_model, self.openai_model,
            )
        if not self.openai_api_key and not local_ok:
            self._fallback_mode = True
            return False

        self._backend = 'openai_compatible'
        self._initialized = True
        self._fallback_mode = False
        if self.openai_api_key:
            logger.info(
                "Router backend ready (%s via %s); local fallback %s",
                self.openai_model, self.openai_base_url, self.fast_model,
            )
        else:
            logger.info("Local chat model ready (%s)", self.fast_model)
        return True

    def is_available(self) -> bool:
        """True when at least one configured provider can be attempted."""
        if not self._initialized:
            self.initialize()
        available = bool(self._provider_attempts())
        self._fallback_mode = not available
        return available

    def active_provider_info(self) -> dict:
        """Public provider/model info safe to show in the UI and tool results."""
        return self.provider_manager.active_info()

    def provider_statuses(self) -> List[dict]:
        return self.provider_manager.statuses()

    @_track_llm("chat")
    def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Generate a full reply (router first, local fallback second)."""
        if not self._initialized:
            if not self.initialize():
                return None

        if self._fallback_mode and not self.provider_manager.ordered():
            return None

        state_logger.set_state('THINKING')
        self.last_error_summary = ""

        attempts = self._provider_attempts()
        if not attempts:
            self.last_error_summary = self.provider_manager.unavailable_reason()
            return None

        previous_provider: Optional[str] = None
        for provider, model in attempts:
            # A previous model on this provider may have just disabled it
            # (quota/rate limit/outage); skip its remaining models.
            if not provider.is_available():
                continue
            try:
                result = self._generate_with_provider(
                    provider, model, messages, system_prompt,
                    temperature, top_p, max_new_tokens,
                )
                if result:
                    self.last_model_used = model
                    self.last_provider_used = provider.id
                    self.provider_manager.mark_success(provider)
                    if previous_provider and previous_provider != provider.id:
                        self.last_switch_reason = (
                            f"Switched from {previous_provider} to {provider.name}"
                        )
                        self.provider_manager.record_switch(
                            previous_provider, provider.id,
                            "Previous provider was unavailable",
                        )
                    return result
            except Exception as e:
                classified = self.provider_manager.mark_failure(provider, e)
                logger.warning(
                    "Generation with %s/%s failed (%s): %s",
                    provider.id, model, classified.kind,
                    classified.safe_message(),
                )
                self.last_error_summary = (
                    f"{provider.name}: {classified.safe_message()}"
                )
                if classified.kind == 'request_error':
                    # The request itself is invalid; trying every other
                    # provider would just repeat the same failure.
                    break
                previous_provider = provider.id
                self.provider_manager.record_switch(
                    provider.id, None, classified.safe_message()
                )
                continue
        return None

    # ---------------------------------------------------------------- streaming
    @_track_llm("streaming chat")
    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        on_token: Optional[Any] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Stream a reply token-by-token (router first, local fallback last).

        ``on_token`` is called with each text piece as it arrives, so the UI
        can show the reply live and TTS can speak whole sentences before the
        model has finished the rest. Returns the full text, or ``None`` when
        no model could answer. Partial text is returned if the stream breaks
        midway (the caller can still use what was already said).
        """
        if not self._initialized:
            if not self.initialize():
                if not self.provider_manager.ordered():
                    return None
        if self._fallback_mode and not self.provider_manager.ordered():
            return None

        state_logger.set_state('THINKING')

        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            full_messages = messages

        self.last_error_summary = ""
        attempts = self._provider_attempts()
        if not attempts:
            self.last_error_summary = self.provider_manager.unavailable_reason()
            return None

        # Try providers in priority order; switch only when the stream fails
        # before any visible token was emitted, so the user never hears the
        # same reply twice.
        previous_provider: Optional[str] = None
        for provider, model in attempts:
            if not provider.is_available():
                continue
            t0 = time.monotonic()
            first_token_at: Optional[float] = None
            parts: List[str] = []

            def _emit(piece: str, _parts=parts) -> None:
                nonlocal first_token_at
                if first_token_at is None:
                    first_token_at = time.monotonic() - t0
                _parts.append(piece)
                if on_token is not None:
                    try:
                        on_token(piece)
                    except Exception as e:
                        logger.debug(f"on_token handler failed: {e}")

            try:
                self._stream_with_provider(
                    provider, model, full_messages, _emit,
                    temperature, top_p, max_new_tokens,
                )
            except Exception as e:
                classified = self.provider_manager.mark_failure(provider, e)
                if not parts:
                    logger.warning(
                        "%s/%s stream failed (%s): %s",
                        provider.id, model, classified.kind,
                        classified.safe_message(),
                    )
                    self.last_error_summary = (
                        f"{provider.name}: {classified.safe_message()}"
                    )
                    if classified.kind == 'request_error':
                        break
                    previous_provider = provider.id
                    self.provider_manager.record_switch(
                        provider.id, None, classified.safe_message()
                    )
                    continue
                logger.warning(
                    "%s/%s stream ended early (%s): %s",
                    provider.id, model, classified.kind,
                    classified.safe_message(),
                )
                # Keep whatever was already spoken rather than restarting.

            if not parts:
                logger.warning(
                    "%s/%s returned an empty reply; trying fallback",
                    provider.id, model,
                )
                previous_provider = provider.id
                continue

            text = "".join(parts)
            if " thinking" in text:
                import re as _re
                text = _re.sub(
                    r" thinking.*?</think>", "", text, flags=_re.DOTALL
                )
            text = text.strip()
            first = (
                f"{first_token_at:.1f}s"
                if first_token_at is not None else "n/a"
            )
            elapsed = time.monotonic() - t0
            logger.info(
                "Stream (%s/%s): first token %s, %d chars in %.1fs",
                provider.id, model, first, len(parts), elapsed,
            )
            if text:
                self.last_model_used = model
                self.last_provider_used = provider.id
                self.provider_manager.mark_success(provider)
                if previous_provider and previous_provider != provider.id:
                    self.last_switch_reason = (
                        f"Switched from {previous_provider} to {provider.name}"
                    )
                    self.provider_manager.record_switch(
                        previous_provider, provider.id,
                        "Previous provider was unavailable",
                    )
            return text or None

        return None

    def _stream_openai(
        self,
        messages: List[Dict[str, str]],
        model: str,
        emit: Any,
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
        provider: Optional[Provider] = None,
    ) -> None:
        """Stream one OpenAI-compatible (SSE) chat completion."""
        import urllib.error
        import urllib.request

        base_url = (provider.base_url if provider else self.openai_base_url).rstrip("/")
        api_key = provider.api_key if provider else self.openai_api_key
        if not api_key:
            raise ProviderRequestError(
                f"{provider.name if provider else 'Provider'} has no API key configured.",
                kind="auth_error",
            )

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": (
                self.temperature if temperature is None else temperature
            ),
            "top_p": self.top_p if top_p is None else top_p,
            "max_tokens": max_new_tokens or self.max_new_tokens,
        }
        if not self.openai_thinking:
            # Reasoning traces add seconds of latency and are useless for
            # spoken replies. OpenAI-compatible routers that support it treat
            # reasoning_effort="none" as non-thinking mode.
            payload["reasoning_effort"] = "none"

        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            response = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            retry_after = e.headers.get("Retry-After") if e.headers else None
            raise classify_http_error(int(e.code), body, retry_after) from e

        with response as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    raise classify_exception(RuntimeError(str(chunk["error"])))
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    emit(piece)

    def _stream_ollama(
        self,
        messages: List[Dict[str, str]],
        model: str,
        emit: Any,
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
        provider: Optional[Provider] = None,
    ) -> None:
        """Stream one Ollama (NDJSON) chat completion."""
        import urllib.request

        host = (provider.base_url if provider else self.ollama_host).rstrip("/")
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": False,  # reasoning traces are far too slow for voice
            "options": {
                "temperature": (
                    self.temperature if temperature is None else temperature
                ),
                "top_p": self.top_p if top_p is None else top_p,
                "num_predict": max_new_tokens or self.max_new_tokens,
            },
        }
        if not self._is_cloud_model(model):
            # Keep the local model resident: cold reloads cost ~15-25s.
            payload["keep_alive"] = self._ollama_keep_alive()

        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    raise classify_exception(RuntimeError(str(chunk["error"])))
                piece = (chunk.get("message") or {}).get("content") or ""
                if piece:
                    emit(piece)
                if chunk.get("done"):
                    break

    # ------------------------------------------------------- provider dispatch
    def _generate_with_provider(
        self,
        provider: Provider,
        model: str,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
    ) -> Optional[str]:
        if provider.type == 'ollama':
            return self._generate_ollama(
                messages, system_prompt, temperature, top_p,
                max_new_tokens, model=model, provider=provider,
            )
        return self._generate_openai(
            messages, system_prompt, temperature, top_p,
            max_new_tokens, model=model, provider=provider,
        )

    def _stream_with_provider(
        self,
        provider: Provider,
        model: str,
        messages: List[Dict[str, str]],
        emit: Any,
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
    ) -> None:
        if provider.type == 'ollama':
            self._stream_ollama(
                messages, model, emit, temperature, top_p,
                max_new_tokens, provider=provider,
            )
        else:
            self._stream_openai(
                messages, model, emit, temperature, top_p,
                max_new_tokens, provider=provider,
            )

    # ------------------------------------------------------- tool calling ----
    @staticmethod
    def _normalise_tool_calls(raw_calls: Any) -> List[dict]:
        """Convert OpenAI/Ollama tool calls to one internal shape."""
        calls: List[dict] = []
        for index, call in enumerate(raw_calls or []):
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            name = str(function.get("name") or "").strip()
            if not name:
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, (dict, list)):
                arguments = json.dumps(arguments)
            elif arguments is None:
                arguments = "{}"
            else:
                arguments = str(arguments)
            calls.append({
                "id": str(call.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments,
                },
                "_index": index,
            })
        return calls

    @staticmethod
    def _messages_for_ollama(messages: List[dict]) -> List[dict]:
        """Ollama expects tool arguments as objects, not JSON strings."""
        converted = []
        for message in messages:
            item = dict(message)
            calls = item.get("tool_calls")
            if calls:
                new_calls = []
                for call in calls:
                    function = dict(call.get("function") or {})
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        try:
                            function["arguments"] = json.loads(arguments)
                        except Exception:
                            function["arguments"] = {}
                    new_calls.append({"function": function})
                item["tool_calls"] = new_calls
            converted.append(item)
        return converted

    def _chat_with_tools_provider(
        self,
        provider: Provider,
        model: str,
        messages: List[dict],
        tools: List[dict],
        temperature: Optional[float],
        max_new_tokens: Optional[int],
    ) -> dict:
        """One non-streaming tool-enabled chat completion."""
        import urllib.error
        import urllib.request

        if not provider.supports_tools:
            raise ProviderRequestError(
                f"{provider.name} does not support tool calling.",
                kind="unsupported_feature",
            )

        supports_images = provider.accepts_images(model)
        provider_messages = self._prepare_messages_for_provider(
            messages, provider, supports_images
        )

        if provider.type == 'ollama':
            host = provider.base_url.rstrip("/")
            payload = {
                "model": model,
                "messages": self._messages_for_ollama(provider_messages),
                "tools": tools,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": self.temperature if temperature is None else temperature,
                    "num_predict": max_new_tokens or self.max_new_tokens,
                },
            }
            if not self._is_cloud_model(model):
                payload["keep_alive"] = self._ollama_keep_alive()
            req = urllib.request.Request(
                f"{host}/api/chat",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as response:
                    data = json.loads(response.read() or b"{}")
            except urllib.error.HTTPError as exc:
                body = ""
                try:
                    body = exc.read().decode("utf-8", "replace")[:500]
                except Exception:
                    pass
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                raise classify_http_error(int(exc.code), body, retry_after) from exc
            if data.get("error"):
                raise classify_exception(RuntimeError(str(data["error"])))
            message = data.get("message") or {}
            return {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": self._normalise_tool_calls(message.get("tool_calls")),
            }

        if not provider.api_key:
            raise ProviderRequestError(
                f"{provider.name} has no API key configured.",
                kind="auth_error",
            )
        payload = {
            "model": model,
            "messages": provider_messages,
            "tools": tools,
            "tool_choice": "auto",
            "stream": False,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_new_tokens or self.max_new_tokens,
        }
        if not self.openai_thinking:
            payload["reasoning_effort"] = "none"
        req = urllib.request.Request(
            f"{provider.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {provider.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                data = json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            raise classify_http_error(int(exc.code), body, retry_after) from exc
        if data.get("error"):
            raise classify_exception(RuntimeError(str(data["error"])))
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": self._normalise_tool_calls(message.get("tool_calls")),
        }

    @_track_llm("tool calling")
    def chat_with_tools(
        self,
        messages: List[dict],
        tools: List[dict],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Optional[dict]:
        """Return one assistant message, switching providers on failure.

        The caller owns the message list and appends tool results, so a
        provider switch preserves the full conversation and all completed
        tool output.  ``None`` means every configured tool-capable provider is
        currently unavailable.
        """
        if not self._initialized:
            self.initialize()

        full_messages = list(messages)
        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + full_messages

        self.last_error_summary = ""
        attempts = self._provider_attempts(require_tools=True)
        if not attempts:
            self.last_error_summary = (
                "No configured provider can currently handle tool calls. "
                + self.provider_manager.unavailable_reason()
            )
            return None

        previous_provider: Optional[str] = None
        for provider, model in attempts:
            if not provider.is_available():
                continue
            transient_retries = 1
            while True:
                try:
                    message = self._chat_with_tools_provider(
                        provider, model, full_messages, tools,
                        temperature, max_new_tokens,
                    )
                    self.last_model_used = model
                    self.last_provider_used = provider.id
                    self.provider_manager.mark_success(provider)
                    if previous_provider and previous_provider != provider.id:
                        self.last_switch_reason = (
                            f"Switched from {previous_provider} to {provider.name}"
                        )
                        self.provider_manager.record_switch(
                            previous_provider, provider.id,
                            "Previous provider was unavailable",
                        )
                    return {
                        "provider": provider.id,
                        "provider_name": provider.name,
                        "model": model,
                        "message": message,
                    }
                except Exception as exc:
                    classified = self.provider_manager.mark_failure(provider, exc)
                    self.last_error_summary = (
                        f"{provider.name}: {classified.safe_message()}"
                    )
                    logger.warning(
                        "Tool call with %s/%s failed (%s): %s",
                        provider.id, model, classified.kind,
                        classified.safe_message(),
                    )
                    if classified.kind == 'request_error':
                        return None
                    if classified.kind == 'transient' and transient_retries > 0:
                        transient_retries -= 1
                        time.sleep(min(2.0, max(0.25, self.provider_manager.transient_base_sec / 2)))
                        continue
                    previous_provider = provider.id
                    self.provider_manager.record_switch(
                        provider.id, None, classified.safe_message()
                    )
                    break
        return None

    def _generate_openai(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
        model: Optional[str] = None,
        provider: Optional[Provider] = None,
    ) -> Optional[str]:
        """Generate one full reply through an OpenAI-compatible router."""
        import time
        import urllib.error
        import urllib.request

        model = model or (provider.model if provider else self.openai_model)
        base_url = (provider.base_url if provider else self.openai_base_url).rstrip("/")
        api_key = provider.api_key if provider else self.openai_api_key
        if not api_key:
            raise ProviderRequestError(
                f"{provider.name if provider else 'Provider'} has no API key configured.",
                kind="auth_error",
            )
        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            full_messages = messages

        payload = {
            "model": model,
            "messages": full_messages,
            "stream": False,
            "temperature": (
                self.temperature if temperature is None else temperature
            ),
            "top_p": self.top_p if top_p is None else top_p,
            "max_tokens": max_new_tokens or self.max_new_tokens,
        }
        if not self.openai_thinking:
            payload["reasoning_effort"] = "none"

        t0 = time.monotonic()
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            retry_after = e.headers.get("Retry-After") if e.headers else None
            raise classify_http_error(int(e.code), body, retry_after) from e

        if data.get("error"):
            raise classify_exception(RuntimeError(str(data["error"])))
        choices = data.get("choices") or []
        text = ""
        if choices:
            text = (
                (choices[0].get("message") or {}).get("content") or ""
            )
        if "<think>" in text:
            import re as _re
            text = _re.sub(
                r"<think>.*?</think>", "", text, flags=_re.DOTALL
            ).strip()
        logger.info(
            f"Router generate ({model}) took {time.monotonic() - t0:.1f}s"
        )
        return text.strip() or None

    def _generate_ollama(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        top_p: Optional[float],
        max_new_tokens: Optional[int],
        model: Optional[str] = None,
        provider: Optional[Provider] = None,
    ) -> Optional[str]:
        """Generate a full reply with the primary or fallback Ollama model."""
        import time
        import urllib.request

        model = model or (provider.model if provider else self.ollama_model)
        host = (provider.base_url if provider else self.ollama_host).rstrip("/")
        if system_prompt:
            full_messages = [{"role": "system", "content": system_prompt}] + messages
        else:
            full_messages = messages

        payload = {
            "model": model,
            "messages": full_messages,
            "stream": False,
            "think": False,  # reasoning traces are far too slow/verbose for voice
            "options": {
                "temperature": temperature or self.temperature,
                "top_p": top_p or self.top_p,
                "num_predict": max_new_tokens or self.max_new_tokens,
            },
        }
        if not self._is_cloud_model(model):
            # Never unload the local model: cold reloads cost ~15-25s on Pi.
            payload["keep_alive"] = self._ollama_keep_alive()

        t0 = time.monotonic()
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read() or b"{}")
        if data.get("error"):
            raise classify_exception(RuntimeError(str(data["error"])))
        text = (data.get("message", {}) or {}).get("content", "") or ""
        # Strip stray <think> blocks if the model emits them anyway.
        if "<think>" in text:
            import re as _re
            text = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL).strip()
        logger.info(
            f"Ollama generate ({model}) took {time.monotonic() - t0:.1f}s"
        )
        return text.strip() or None

    def _generate_ollama_json(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Single Ollama call with JSON format enforced."""
        import time
        import urllib.request

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        if not self._initialized:
            if not self.initialize():
                return None

        # Internal JSON work (intent parsing, reminder matching) uses the
        # small local model: it is instant and avoids paying cloud latency
        # and token costs for non-conversational work.
        models: List[str] = []
        for model in (self.fast_model or self.ollama_model, self.ollama_model):
            if model and model not in models:
                models.append(model)

        for model in models:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"temperature": 0.2, "num_predict": 120},
            }
            if not self._is_cloud_model(model):
                payload["keep_alive"] = self._ollama_keep_alive()
            try:
                t0 = time.monotonic()
                req = urllib.request.Request(
                    f"{self.ollama_host}/api/chat",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.loads(r.read() or b"{}")
                text = (data.get("message", {}) or {}).get("content", "") or ""
                logger.info(
                    f"Ollama JSON ({model}) took "
                    f"{time.monotonic() - t0:.1f}s"
                )
                start = text.find('{')
                end = text.rfind('}') + 1
                if start >= 0 and end > start:
                    return json.loads(text[start:end])
                return json.loads(text)
            except json.JSONDecodeError as e:
                logger.warning(f"Ollama JSON from {model} was invalid: {e}")
                return None
            except Exception as e:
                logger.warning(f"Ollama JSON with {model} failed: {e}")
                continue
        return None

    @_track_llm("JSON task")
    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_retries: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Generate JSON response: one Ollama JSON-mode call, no prose retries."""
        return self._generate_ollama_json(prompt, system_prompt)


# Global LLM instance
_llm_instance: Optional[LLMEngine] = None


def get_llm() -> LLMEngine:
    """Get or create the global LLM instance."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMEngine()
    return _llm_instance


def is_llm_available() -> bool:
    """Check if LLM is available."""
    return get_llm().is_available()
