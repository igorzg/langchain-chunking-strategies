"""Chat and embedding providers behind one registry.

Most hosted and local LLM servers expose an OpenAI-compatible HTTP API
(``POST /chat/completions`` and ``POST /embeddings``). Instead of one client per
vendor this module implements that protocol once — :class:`OpenAICompatibleChat`
and :class:`OpenAICompatibleEmbeddingProvider` — and a :class:`ProviderRegistry`
that maps a provider name to its endpoint, API-key environment variable and
default models.

OpenAI-compatible providers: ``openai``, ``openai-compatible``, ``vllm``,
``lmstudio``, ``gemini``, ``qwen``, ``deepseek``. Anthropic speaks its own
``/v1/messages`` API (:class:`AnthropicChat`) and offers no embeddings API.
Ollama keeps its native provider so the local default works without extra setup;
Ollama also serves an OpenAI-compatible ``/v1`` endpoint, reachable through
``openai-compatible`` with ``--base-url http://localhost:11434/v1``.

Selection:

- Chat: ``CHAT_PROVIDER`` env or ``--provider`` on ``chunking-rag-eval``; the
  model is ``--chat-model``, then ``<PROVIDER>_MODEL``, then ``CHAT_MODEL``,
  then the provider's default. API keys come from env only.
- Embeddings: ``EMBED_PROVIDER`` env (used by strategies, sweep and benchmark);
  the model is the explicit argument, then ``<PROVIDER>_EMBED_MODEL``, then
  ``EMBED_MODEL``, then the provider's default.

An unknown provider name or a missing key/model raises a message naming the
environment variable or flag to set, before any request is made.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

from langchain_core.embeddings import Embeddings

from .chat import ChatModel, OllamaChat
from .embeddings import EmbeddingProvider, OllamaEmbeddingProvider

DEFAULT_TIMEOUT = 120.0
DEFAULT_BATCH_SIZE = 64


@dataclass(frozen=True)
class ProviderSpec:
    """How to reach one provider: endpoint, env vars, default models.

    Attributes:
        name: Registry key (lower case).
        kind: ``ollama``, ``openai-compatible`` or ``anthropic``. Decides which
            client class is instantiated.
        base_url: Default endpoint; ``None`` means it must be supplied (e.g.
            the generic ``openai-compatible`` entry).
        base_url_envs: Environment variables checked for a base URL override.
        chat_model: Default chat model; ``None`` means it must be supplied.
        chat_model_envs: Environment variables checked for a chat model override.
        embedding_model: Default embeddings model, or ``None``.
        embedding_model_envs: Environment variables checked for an embeddings
            model override.
        api_key_envs: Environment variables checked for the API key.
        api_key_required: Whether a missing key is an error.
        api_key_placeholder: Value sent when the provider needs no key (some
            OpenAI-compatible servers ignore the header but reject an empty one).
        supports_embeddings: Whether the provider has an embeddings API.
    """

    name: str
    kind: str
    base_url: str | None
    base_url_envs: tuple[str, ...]
    chat_model: str | None
    chat_model_envs: tuple[str, ...]
    embedding_model: str | None
    embedding_model_envs: tuple[str, ...]
    api_key_envs: tuple[str, ...] = ()
    api_key_required: bool = False
    api_key_placeholder: str = ""
    supports_embeddings: bool = True


class OpenAICompatibleChat(ChatModel):
    """Chat completion against any OpenAI-compatible ``/chat/completions`` API.

    One implementation covers OpenAI itself and every provider that offers an
    OpenAI-compatible endpoint (vLLM, LM Studio, Gemini, Qwen/DashScope,
    DeepSeek) — no per-vendor client.

    Args:
        model: Model name as the provider expects it.
        base_url: API root including the version prefix, e.g.
            ``https://api.openai.com/v1``. A trailing slash is stripped.
        api_key: Bearer token. Omitted or ``None`` sends no Authorization
            header (some local servers do not need one).
        timeout: Request timeout in seconds.
        temperature: Sampling temperature; ``0`` for reproducible evaluation.
        max_tokens: Optional output cap. Left out of the payload when ``None``.
        retries: Extra attempts after a transport/HTTP/parse error.
        backoff: Base delay in seconds for exponential backoff, capped at 8 s.
        post: HTTP POST function, injectable for tests. Defaults to ``httpx.post``.
        sleep: Sleep function, injectable for tests. Defaults to ``time.sleep``.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        retries: int = 2,
        backoff: float = 0.5,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.backoff = backoff
        self._post = post
        self._sleep = sleep or time.sleep

    def complete(self, prompt: str) -> str:
        """Send one prompt to ``/chat/completions`` and return the reply text.

        Reads ``choices[0].message.content``. Retries transport, HTTP and parse
        errors with bounded exponential backoff.

        Raises:
            RuntimeError: If every attempt fails.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        def _parse(data: Any) -> str:
            content = data["choices"][0]["message"]["content"]
            return content if isinstance(content, str) else ""

        return _retrying_post(
            post=self._post,
            sleep=self._sleep,
            url=f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            retries=self.retries,
            backoff=self.backoff,
            parse=_parse,
            label=f"chat provider {self.base_url}",
        )


class AnthropicChat(ChatModel):
    """Chat completion against Anthropic's native ``/v1/messages`` API.

    Anthropic is not OpenAI-compatible, so it gets its own client. The
    ``max_tokens`` field is mandatory on this API; a default is supplied.

    Args:
        model: Anthropic model name.
        api_key: Anthropic API key (sent as ``x-api-key``).
        base_url: API root, default ``https://api.anthropic.com``.
        anthropic_version: Value for the ``anthropic-version`` header.
        max_tokens: Output cap sent with every request.
        timeout: Request timeout in seconds.
        temperature: Sampling temperature; ``0`` for reproducible evaluation.
        retries: Extra attempts after a transport/HTTP/parse error.
        backoff: Base delay in seconds for exponential backoff, capped at 8 s.
        post: HTTP POST function, injectable for tests.
        sleep: Sleep function, injectable for tests.
    """

    DEFAULT_BASE_URL = "https://api.anthropic.com"
    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        anthropic_version: str = ANTHROPIC_VERSION,
        max_tokens: int = 512,
        timeout: float = DEFAULT_TIMEOUT,
        temperature: float = 0.0,
        retries: int = 2,
        backoff: float = 0.5,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("AnthropicChat requires an API key (ANTHROPIC_API_KEY)")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.anthropic_version = anthropic_version
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.temperature = temperature
        self.retries = retries
        self.backoff = backoff
        self._post = post
        self._sleep = sleep or time.sleep

    def complete(self, prompt: str) -> str:
        """Send one prompt to ``/v1/messages`` and return the joined text blocks.

        Raises:
            RuntimeError: If every attempt fails.
        """
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }

        def _parse(data: Any) -> str:
            blocks = data.get("content") or []
            return "".join(
                block.get("text", "")
                for block in blocks
                if block.get("type") == "text"
            )

        return _retrying_post(
            post=self._post,
            sleep=self._sleep,
            url=f"{self.base_url}/v1/messages",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            retries=self.retries,
            backoff=self.backoff,
            parse=_parse,
            label=f"anthropic {self.base_url}",
        )


class OpenAICompatibleEmbeddings(Embeddings):
    """LangChain ``Embeddings`` backed by an OpenAI-compatible ``/embeddings`` API.

    Args:
        model: Embeddings model name.
        base_url: API root, e.g. ``https://api.openai.com/v1``.
        api_key: Bearer token, optional for local servers.
        timeout: Request timeout in seconds.
        batch_size: Inputs per request.
        retries: Extra attempts after a transport/HTTP/parse error.
        backoff: Base delay in seconds for exponential backoff, capped at 8 s.
        post: HTTP POST function, injectable for tests.
        sleep: Sleep function, injectable for tests.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        batch_size: int = DEFAULT_BATCH_SIZE,
        retries: int = 2,
        backoff: float = 0.5,
        post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = max(1, int(batch_size))
        self.retries = retries
        self.backoff = backoff
        self._post = post
        self._sleep = sleep or time.sleep

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": list(texts)}

        def _parse(data: Any) -> list[list[float]]:
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            return [list(item["embedding"]) for item in items]

        return _retrying_post(
            post=self._post,
            sleep=self._sleep,
            url=f"{self.base_url}/embeddings",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            retries=self.retries,
            backoff=self.backoff,
            parse=_parse,
            label=f"embeddings {self.base_url}",
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches, returning vectors in input order."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_documents([text])[0]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """``EmbeddingProvider`` for any OpenAI-compatible ``/embeddings`` endpoint.

    Args:
        model: Embeddings model name.
        base_url: API root, e.g. ``https://api.openai.com/v1``.
        api_key: Bearer token, optional for local servers.
        timeout: Request timeout in seconds.
        batch_size: Inputs per request.
        cache: Wrap the embeddings in an ``EmbeddingCache``.
        cache_path: Optional JSON file for the cache.
    """

    kind = "openai-compatible"

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        batch_size: int = DEFAULT_BATCH_SIZE,
        cache: bool = False,
        cache_path: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = batch_size
        self.cache = cache
        self.cache_path = cache_path

    def embeddings(self) -> Embeddings:
        """Build the OpenAI-compatible embeddings object, optionally cached."""
        embeddings: Embeddings = OpenAICompatibleEmbeddings(
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
            batch_size=self.batch_size,
        )
        if self.cache:
            from .performance import EmbeddingCache

            embeddings = EmbeddingCache(embeddings, path=self.cache_path, namespace=self.model)
        return embeddings


class ProviderRegistry:
    """Known chat and embedding providers and how to build them.

    ``PROVIDERS`` maps a name to its :class:`ProviderSpec`. ``create_chat`` and
    ``create_embedding`` resolve endpoint, key and model (argument, then the
    provider's env vars, then the generic env var, then the default) and return
    the right client.
    """

    PROVIDERS: ClassVar[dict[str, ProviderSpec]] = {
        "ollama": ProviderSpec(
            name="ollama",
            kind="ollama",
            base_url="http://localhost:11434",
            base_url_envs=("OLLAMA_BASE_URL",),
            chat_model="qwen2.5:3b",
            chat_model_envs=("OLLAMA_CHAT_MODEL",),
            embedding_model="nomic-embed-text",
            embedding_model_envs=("EMBED_MODEL",),
        ),
        "openai": ProviderSpec(
            name="openai",
            kind="openai-compatible",
            base_url="https://api.openai.com/v1",
            base_url_envs=("OPENAI_BASE_URL",),
            chat_model="gpt-4o-mini",
            chat_model_envs=("OPENAI_MODEL",),
            embedding_model="text-embedding-3-small",
            embedding_model_envs=("OPENAI_EMBED_MODEL",),
            api_key_envs=("OPENAI_API_KEY",),
            api_key_required=True,
        ),
        "openai-compatible": ProviderSpec(
            name="openai-compatible",
            kind="openai-compatible",
            base_url=None,
            base_url_envs=("OPENAI_COMPATIBLE_BASE_URL",),
            chat_model=None,
            chat_model_envs=("OPENAI_COMPATIBLE_MODEL",),
            embedding_model=None,
            embedding_model_envs=("OPENAI_COMPATIBLE_EMBED_MODEL",),
            api_key_envs=("OPENAI_COMPATIBLE_API_KEY",),
            api_key_required=False,
            api_key_placeholder="not-needed",
        ),
        "vllm": ProviderSpec(
            name="vllm",
            kind="openai-compatible",
            base_url="http://localhost:8000/v1",
            base_url_envs=("VLLM_BASE_URL",),
            chat_model=None,
            chat_model_envs=("VLLM_MODEL",),
            embedding_model=None,
            embedding_model_envs=("VLLM_EMBED_MODEL",),
            api_key_envs=("VLLM_API_KEY",),
            api_key_required=False,
            api_key_placeholder="EMPTY",
        ),
        "lmstudio": ProviderSpec(
            name="lmstudio",
            kind="openai-compatible",
            base_url="http://localhost:1234/v1",
            base_url_envs=("LMSTUDIO_BASE_URL",),
            chat_model=None,
            chat_model_envs=("LMSTUDIO_MODEL",),
            embedding_model=None,
            embedding_model_envs=("LMSTUDIO_EMBED_MODEL",),
            api_key_envs=("LMSTUDIO_API_KEY",),
            api_key_required=False,
            api_key_placeholder="lm-studio",
        ),
        "gemini": ProviderSpec(
            name="gemini",
            kind="openai-compatible",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            base_url_envs=("GEMINI_BASE_URL",),
            chat_model="gemini-2.5-flash",
            chat_model_envs=("GEMINI_MODEL",),
            embedding_model="text-embedding-004",
            embedding_model_envs=("GEMINI_EMBED_MODEL",),
            api_key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            api_key_required=True,
        ),
        "qwen": ProviderSpec(
            name="qwen",
            kind="openai-compatible",
            base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            base_url_envs=("QWEN_BASE_URL", "DASHSCOPE_BASE_URL"),
            chat_model="qwen-plus",
            chat_model_envs=("QWEN_MODEL",),
            embedding_model="text-embedding-v3",
            embedding_model_envs=("QWEN_EMBED_MODEL",),
            api_key_envs=("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
            api_key_required=True,
        ),
        "deepseek": ProviderSpec(
            name="deepseek",
            kind="openai-compatible",
            base_url="https://api.deepseek.com/v1",
            base_url_envs=("DEEPSEEK_BASE_URL",),
            chat_model="deepseek-chat",
            chat_model_envs=("DEEPSEEK_MODEL",),
            embedding_model=None,
            embedding_model_envs=(),  # no embeddings API
            api_key_envs=("DEEPSEEK_API_KEY",),
            api_key_required=True,
            supports_embeddings=False,
        ),
        "anthropic": ProviderSpec(
            name="anthropic",
            kind="anthropic",
            base_url="https://api.anthropic.com",
            base_url_envs=("ANTHROPIC_BASE_URL",),
            chat_model="claude-sonnet-4-5",
            chat_model_envs=("ANTHROPIC_MODEL",),
            embedding_model=None,
            embedding_model_envs=(),  # no embeddings API
            api_key_envs=("ANTHROPIC_API_KEY",),
            api_key_required=True,
            supports_embeddings=False,
        ),
    }

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Provider names in registry order."""
        return tuple(cls.PROVIDERS)

    @classmethod
    def spec(cls, name: str) -> ProviderSpec:
        """Return the spec for a provider name.

        Raises:
            ValueError: If the name is not registered.
        """
        key = name.lower()
        if key not in cls.PROVIDERS:
            raise ValueError(
                f"unknown provider {name!r}; choose from: {', '.join(cls.names())}"
            )
        return cls.PROVIDERS[key]

    @classmethod
    def chat_spec(cls, provider: str | None = None) -> ProviderSpec:
        """Spec for chat use: explicit name, then ``CHAT_PROVIDER``, then ollama."""
        return cls.spec(provider or os.environ.get("CHAT_PROVIDER") or "ollama")

    @classmethod
    def embedding_spec(cls, provider: str | None = None) -> ProviderSpec:
        """Spec for embeddings: explicit name, then ``EMBED_PROVIDER``, then ollama."""
        return cls.spec(provider or os.environ.get("EMBED_PROVIDER") or "ollama")

    @staticmethod
    def _first_env(names: tuple[str, ...]) -> str | None:
        for name in names:
            value = os.environ.get(name)
            if value:
                return value
        return None

    @classmethod
    def resolve_base_url(cls, spec: ProviderSpec, base_url: str | None = None) -> str:
        """Resolve the endpoint: argument, then env, then spec default."""
        value = base_url or cls._first_env(spec.base_url_envs) or spec.base_url
        if not value:
            envs = " or ".join(spec.base_url_envs) or "(no env configured)"
            raise RuntimeError(
                f"provider {spec.name!r} needs a base URL: pass --base-url or set {envs}"
            )
        return value.rstrip("/")

    @classmethod
    def resolve_api_key(cls, spec: ProviderSpec, api_key: str | None = None) -> str | None:
        """Resolve the API key from the argument or env; enforce if required."""
        value = api_key or cls._first_env(spec.api_key_envs)
        if value:
            return value
        if spec.api_key_required:
            envs = " or ".join(spec.api_key_envs) or "(none configured)"
            raise RuntimeError(
                f"provider {spec.name!r} needs an API key: set {envs}"
            )
        return spec.api_key_placeholder or None

    @classmethod
    def resolve_chat_model(cls, spec: ProviderSpec, model: str | None = None) -> str:
        """Resolve the chat model: argument, then env, then spec default."""
        value = (
            model
            or cls._first_env(spec.chat_model_envs)
            or cls._first_env(("CHAT_MODEL",))
            or spec.chat_model
        )
        if not value:
            envs = " or ".join(spec.chat_model_envs + ("CHAT_MODEL",))
            raise RuntimeError(
                f"provider {spec.name!r} needs a chat model: pass --chat-model or set {envs}"
            )
        return value

    @classmethod
    def resolve_embedding_model(cls, spec: ProviderSpec, model: str | None = None) -> str:
        """Resolve the embeddings model: argument, then env, then spec default."""
        value = (
            model
            or cls._first_env(spec.embedding_model_envs)
            or cls._first_env(("EMBED_MODEL",))
            or spec.embedding_model
        )
        if not value:
            envs = " or ".join(spec.embedding_model_envs + ("EMBED_MODEL",))
            raise RuntimeError(
                f"provider {spec.name!r} needs an embeddings model: pass model or set {envs}"
            )
        return value

    @classmethod
    def create_chat(
        cls,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        **options: Any,
    ) -> ChatModel:
        """Build a chat client for a provider.

        Args:
            provider: Provider name; ``None`` uses ``CHAT_PROVIDER`` or ollama.
            model: Model override; ``None`` uses the provider default.
            base_url: Endpoint override.
            api_key: API key override; ``None`` reads the provider env var.
            **options: Passed to the client (``timeout``, ``temperature``,
                ``retries``, ``backoff``, ``max_tokens``, ``post``, ``sleep``).

        Returns:
            A :class:`ChatModel` ready to ``complete(prompt)``.
        """
        spec = cls.chat_spec(provider)
        resolved_model = cls.resolve_chat_model(spec, model)
        resolved_base = cls.resolve_base_url(spec, base_url)
        if spec.kind == "ollama":
            return OllamaChat(model=resolved_model, base_url=resolved_base, **options)
        key = cls.resolve_api_key(spec, api_key)
        if spec.kind == "anthropic":
            return AnthropicChat(
                model=resolved_model, base_url=resolved_base, api_key=key, **options
            )
        return OpenAICompatibleChat(
            model=resolved_model, base_url=resolved_base, api_key=key, **options
        )

    @classmethod
    def create_embedding(
        cls,
        provider: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        **options: Any,
    ) -> EmbeddingProvider:
        """Build an embedding provider for a name.

        Args:
            provider: Provider name; ``None`` uses ``EMBED_PROVIDER`` or ollama.
            model: Model override; ``None`` uses the provider default.
            base_url: Endpoint override.
            api_key: API key override; ``None`` reads the provider env var.
            **options: Passed to the provider (``timeout``, ``cache``,
                ``cache_path``, ``batch_size``).

        Returns:
            An :class:`EmbeddingProvider`.

        Raises:
            RuntimeError: If the provider has no embeddings API (anthropic,
                deepseek).
        """
        spec = cls.embedding_spec(provider)
        if spec.kind == "ollama":
            return OllamaEmbeddingProvider(
                model=cls.resolve_embedding_model(spec, model),
                base_url=cls.resolve_base_url(spec, base_url),
                **options,
            )
        if not spec.supports_embeddings:
            raise RuntimeError(
                f"provider {spec.name!r} has no embeddings API; set EMBED_PROVIDER to "
                "one that does (e.g. ollama, openai, openai-compatible)"
            )
        return OpenAICompatibleEmbeddingProvider(
            model=cls.resolve_embedding_model(spec, model),
            base_url=cls.resolve_base_url(spec, base_url),
            api_key=cls.resolve_api_key(spec, api_key),
            **options,
        )


def _retrying_post(
    *,
    post: Callable[..., Any] | None,
    sleep: Callable[[float], None],
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    retries: int,
    backoff: float,
    parse: Callable[[Any], Any],
    label: str,
) -> Any:
    """POST JSON with bounded exponential backoff and parse the response.

    Retries transport/HTTP errors and response-shape errors (KeyError,
    IndexError, TypeError, ValueError from a malformed body).

    Args:
        post: HTTP POST function (``httpx.post`` when ``None``).
        sleep: Sleep function used between attempts.
        url: Endpoint.
        payload: JSON body.
        headers: Request headers.
        timeout: Request timeout in seconds.
        retries: Extra attempts after the first.
        backoff: Base delay; each retry waits ``backoff * 2**attempt``, capped at 8 s.
        parse: Callable turning the decoded JSON into the result.
        label: Prefix for the error message.

    Returns:
        The value returned by ``parse``.

    Raises:
        RuntimeError: If every attempt fails.
    """
    import httpx

    http_post = post or httpx.post
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = http_post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            return parse(response.json())
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            last_error = error
            if attempt < retries:
                sleep(min(backoff * (2 ** attempt), 8.0))
    raise RuntimeError(
        f"{label}: failed after {retries + 1} attempts: {last_error}"
    ) from last_error
