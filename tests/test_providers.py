"""Unit tests for chat and embedding providers (offline, injectable HTTP)."""

import httpx
import pytest

from chunking_core import (
    AnthropicChat,
    OllamaChat,
    OllamaEmbeddingProvider,
    OpenAICompatibleChat,
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleEmbeddings,
    ProviderRegistry,
)


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def clear_provider_env(monkeypatch):
    for name in (
        "CHAT_PROVIDER", "EMBED_PROVIDER", "CHAT_MODEL", "EMBED_MODEL",
        "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_EMBED_MODEL",
        "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL",
        "DASHSCOPE_API_KEY", "QWEN_API_KEY", "QWEN_MODEL",
        "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL",
        "VLLM_API_KEY", "VLLM_MODEL", "LMSTUDIO_API_KEY", "LMSTUDIO_MODEL",
        "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


# --- registry ------------------------------------------------------------

def test_registry_names_cover_expected_providers():
    names = ProviderRegistry.names()
    for expected in (
        "ollama", "openai", "anthropic", "openai-compatible",
        "vllm", "lmstudio", "gemini", "qwen", "deepseek",
    ):
        assert expected in names


def test_openai_like_providers_use_openai_compatible_kind():
    for name in ("openai", "openai-compatible", "vllm", "lmstudio", "gemini", "qwen", "deepseek"):
        assert ProviderRegistry.spec(name).kind == "openai-compatible"
    assert ProviderRegistry.spec("anthropic").kind == "anthropic"
    assert ProviderRegistry.spec("ollama").kind == "ollama"


def test_unknown_provider_raises():
    with pytest.raises(ValueError):
        ProviderRegistry.spec("nope")
    with pytest.raises(ValueError):
        ProviderRegistry.create_chat("nope")


def test_anthropic_and_deepseek_have_no_embeddings(monkeypatch):
    clear_provider_env(monkeypatch)
    with pytest.raises(RuntimeError):
        ProviderRegistry.create_embedding("anthropic")
    with pytest.raises(RuntimeError):
        ProviderRegistry.create_embedding("deepseek")


def test_openaicompat_chat_requires_base_url_and_model(monkeypatch):
    clear_provider_env(monkeypatch)
    with pytest.raises(RuntimeError) as err:
        ProviderRegistry.create_chat("openai-compatible")
    assert "chat model" in str(err.value)
    with pytest.raises(RuntimeError) as err:
        ProviderRegistry.create_chat("openai-compatible", model="m")
    assert "base URL" in str(err.value)
    with pytest.raises(RuntimeError):
        ProviderRegistry.create_chat("vllm")


def test_openaicompat_chat_uses_env_configuration(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://my-server:9000/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL", "my-model")
    chat = ProviderRegistry.create_chat("openai-compatible")
    assert isinstance(chat, OpenAICompatibleChat)
    assert chat.model == "my-model"
    assert chat.base_url == "http://my-server:9000/v1"
    assert chat.api_key == "not-needed"


def test_openai_provider_reads_api_key_and_defaults(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    chat = ProviderRegistry.create_chat("openai")
    assert isinstance(chat, OpenAICompatibleChat)
    assert chat.model == "gpt-4o-mini"
    assert chat.base_url == "https://api.openai.com/v1"
    assert chat.api_key == "sk-test"


def test_openai_provider_without_key_raises(monkeypatch):
    clear_provider_env(monkeypatch)
    with pytest.raises(RuntimeError) as err:
        ProviderRegistry.create_chat("openai")
    assert "OPENAI_API_KEY" in str(err.value)


def test_vllm_and_lmstudio_have_placeholders_and_local_urls(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("VLLM_MODEL", "my-vllm-model")
    vllm = ProviderRegistry.create_chat("vllm")
    assert vllm.base_url == "http://localhost:8000/v1"
    assert vllm.api_key == "EMPTY"
    assert vllm.model == "my-vllm-model"

    monkeypatch.setenv("LMSTUDIO_MODEL", "my-lmstudio-model")
    lm = ProviderRegistry.create_chat("lmstudio")
    assert lm.base_url == "http://localhost:1234/v1"
    assert lm.api_key == "lm-studio"
    assert lm.model == "my-lmstudio-model"


def test_gemini_qwen_deepseek_defaults(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    gemini = ProviderRegistry.create_chat("gemini")
    assert gemini.base_url.startswith("https://generativelanguage.googleapis.com/v1beta/openai")
    assert gemini.model == "gemini-2.5-flash"

    monkeypatch.setenv("DASHSCOPE_API_KEY", "d")
    qwen = ProviderRegistry.create_chat("qwen")
    assert "dashscope" in qwen.base_url
    assert qwen.model == "qwen-plus"

    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    deepseek = ProviderRegistry.create_chat("deepseek")
    assert "deepseek" in deepseek.base_url
    assert deepseek.model == "deepseek-chat"


def test_gemini_accepts_google_api_key_fallback(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    assert ProviderRegistry.create_chat("gemini").api_key == "google-key"


def test_anthropic_provider_builds_anthropic_chat(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
    chat = ProviderRegistry.create_chat("anthropic")
    assert isinstance(chat, AnthropicChat)
    assert chat.base_url == "https://api.anthropic.com"
    assert chat.api_key == "a-key"
    assert chat.model == "claude-sonnet-4-5"


def test_ollama_chat_is_default_and_uses_native_client(monkeypatch):
    clear_provider_env(monkeypatch)
    chat = ProviderRegistry.create_chat()
    assert isinstance(chat, OllamaChat)
    assert chat.model == "qwen2.5:3b"
    assert "localhost:11434" in chat.base_url


def test_ollama_embedding_default_provider(monkeypatch):
    clear_provider_env(monkeypatch)
    provider = ProviderRegistry.create_embedding()
    assert isinstance(provider, OllamaEmbeddingProvider)
    assert provider.model == "nomic-embed-text"


def test_embedding_provider_from_env(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    provider = ProviderRegistry.create_embedding()
    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
    assert provider.model == "text-embedding-3-small"
    assert provider.base_url == "https://api.openai.com/v1"


def test_chat_provider_from_env(monkeypatch):
    clear_provider_env(monkeypatch)
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    chat = ProviderRegistry.create_chat()
    assert isinstance(chat, OpenAICompatibleChat)
    assert "deepseek" in chat.base_url


# --- OpenAICompatibleChat ------------------------------------------------

def test_openai_compatible_chat_request_shape():
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers, timeout=timeout)
        return FakeResponse({"choices": [{"message": {"content": "the reply"}}]})

    chat = OpenAICompatibleChat(
        model="gpt-4o-mini", base_url="https://api.openai.com/v1/", api_key="k", post=fake_post
    )
    assert chat.complete("hello") == "the reply"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["json"]["model"] == "gpt-4o-mini"
    assert captured["json"]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["json"]["temperature"] == 0.0
    assert "max_tokens" not in captured["json"]


def test_openai_compatible_chat_optional_max_tokens_and_no_key():
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(json=json, headers=headers)
        return FakeResponse({"choices": [{"message": {"content": "x"}}]})

    chat = OpenAICompatibleChat(
        model="m", base_url="http://localhost/v1", api_key=None, max_tokens=64, post=fake_post
    )
    assert chat.complete("hi") == "x"
    assert captured["json"]["max_tokens"] == 64
    assert "Authorization" not in captured["headers"]


def test_openai_compatible_chat_retries_and_backoff():
    attempts = {"n": 0}
    sleeps = []

    def flaky(url, json, headers, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise httpx.ConnectError("down")
        return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    chat = OpenAICompatibleChat(
        model="m", base_url="http://x/v1", retries=2, backoff=0.5,
        post=flaky, sleep=sleeps.append,
    )
    assert chat.complete("hi") == "ok"
    assert attempts["n"] == 3
    assert sleeps == [0.5, 1.0]


def test_openai_compatible_chat_raises_after_retries():
    def down(url, json, headers, timeout):
        raise httpx.ConnectError("down")

    chat = OpenAICompatibleChat(model="m", base_url="http://x/v1", retries=1, post=down, sleep=lambda _: None)
    with pytest.raises(RuntimeError):
        chat.complete("hi")


# --- AnthropicChat -------------------------------------------------------

def test_anthropic_chat_request_shape_and_response_parsing():
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers, timeout=timeout)
        return FakeResponse({
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "thinking", "text": "ignored"},
                {"type": "text", "text": "world"},
            ]
        })

    chat = AnthropicChat(model="claude-sonnet-4-5", api_key="a-key", post=fake_post)
    assert chat.complete("question") == "hello world"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "a-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["json"]["model"] == "claude-sonnet-4-5"
    assert captured["json"]["max_tokens"] == 512
    assert captured["json"]["messages"] == [{"role": "user", "content": "question"}]


def test_anthropic_chat_requires_api_key():
    with pytest.raises(ValueError):
        AnthropicChat(model="m", api_key="")


# --- OpenAICompatibleEmbeddings -----------------------------------------

def test_openai_compatible_embeddings_payload_and_order():
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers)
        return FakeResponse({
            "data": [
                {"embedding": [2.0], "index": 1},
                {"embedding": [1.0], "index": 0},
            ]
        })

    emb = OpenAICompatibleEmbeddings(
        model="text-embedding-3-small", base_url="https://api.openai.com/v1", api_key="k", post=fake_post
    )
    assert emb.embed_documents(["a", "b"]) == [[1.0], [2.0]]
    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["json"] == {"model": "text-embedding-3-small", "input": ["a", "b"]}


def test_openai_compatible_embeddings_batching_and_query():
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append(list(json["input"]))
        return FakeResponse({"data": [{"embedding": [float(len(t))], "index": 0} for t in json["input"]]})

    emb = OpenAICompatibleEmbeddings(model="m", base_url="http://x/v1", batch_size=2, post=fake_post)
    assert emb.embed_documents(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert calls == [["a", "bb"], ["ccc"]]
    assert emb.embed_query("hi") == [2.0]


def test_env_example_documents_every_provider_env_var():
    from pathlib import Path
    from chunking_core import ProviderRegistry

    text = Path(".env.example").read_text(encoding="utf-8")
    expected = {"CHAT_PROVIDER", "EMBED_PROVIDER", "CHAT_MODEL", "EMBED_MODEL"}
    for spec in ProviderRegistry.PROVIDERS.values():
        expected.update(spec.base_url_envs)
        expected.update(spec.chat_model_envs)
        expected.update(spec.embedding_model_envs)
        expected.update(spec.api_key_envs)
    expected.update({
        "QDRANT_URL", "QDRANT_COLLECTION_PREFIX", "EMBED_TIMEOUT",
        "CHUNKING_CORPUS_DIR", "CHUNKING_EVAL_FILE",
        "CHUNKING_ALLOW_TOKENIZER_DOWNLOAD", "CHUNKING_LOG_LEVEL",
    })
    missing = sorted(name for name in expected if name not in text)
    assert not missing, f".env.example is missing: {missing}"


def test_providers_without_embeddings_have_no_embedding_model_env():
    for name in ("anthropic", "deepseek"):
        spec = ProviderRegistry.spec(name)
        assert spec.supports_embeddings is False
        assert spec.embedding_model_envs == ()
        assert spec.embedding_model is None
