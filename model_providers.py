"""Provider-aware chat model creation and token-usage recording."""
import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from broker_secrets import load_model_provider_secrets
from master_store import record_model_usage
from ollama_models import available_chat_models


MODEL_PROVIDERS = ("ollama", "openai", "openrouter")
PROVIDER_SECRET_NAMES = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_AI_API_KEY",
}
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def available_models(provider: str) -> list[str]:
    if provider == "ollama":
        return available_chat_models()
    if provider not in PROVIDER_SECRET_NAMES:
        raise ValueError(f"Unsupported model provider: {provider}")

    secret_name = PROVIDER_SECRET_NAMES[provider]
    api_key = load_model_provider_secrets().get(provider)
    if not api_key:
        raise RuntimeError(
            f"Add a non-empty {secret_name} value to Secrets.json to use {provider}."
        )

    if provider == "openai":
        url = "https://api.openai.com/v1/models"
        headers = {"Authorization": f"Bearer {api_key}"}
    else:
        url = f"{OPENROUTER_BASE_URL}/models?output_modalities=text"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-OpenRouter-Title": "Trading Master",
        }

    request = Request(url, headers={"Accept": "application/json", **headers})
    try:
        with urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(
            f"{provider} model listing failed with HTTP {error.code}."
        ) from error
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to load model list from {provider}: {error}") from error

    raw_models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(raw_models, list):
        raise RuntimeError(f"{provider} returned an invalid model list.")
    names = {
        model_id
        for item in raw_models
        if isinstance(item, dict)
        and isinstance((model_id := item.get("id")), str)
        and model_id.strip()
        and _is_text_model(item)
    }
    return sorted(names)


def _is_text_model(item: dict[str, Any]) -> bool:
    model_id = str(item.get("id", "")).lower()
    if any(
        term in model_id
        for term in (
            "embed",
            "whisper",
            "transcribe",
            "tts",
            "moderation",
            "image",
            "audio",
        )
    ):
        return False
    architecture = item.get("architecture")
    if isinstance(architecture, dict):
        input_modalities = architecture.get("input_modalities")
        output_modalities = architecture.get("output_modalities")
        if isinstance(input_modalities, list) and "text" not in input_modalities:
            return False
        if isinstance(output_modalities, list) and "text" not in output_modalities:
            return False
    supported_parameters = item.get("supported_parameters")
    if isinstance(supported_parameters, list) and "tools" not in supported_parameters:
        return False
    return True


def build_chat_model(provider: str, model_name: str):
    if provider == "ollama":
        return ChatOllama(
            model=model_name,
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider not in PROVIDER_SECRET_NAMES:
        raise ValueError(f"Unsupported model provider: {provider}")
    api_key = load_model_provider_secrets().get(provider)
    if not api_key:
        secret_name = PROVIDER_SECRET_NAMES[provider]
        raise RuntimeError(
            f"Add a non-empty {secret_name} value to Secrets.json to use {provider}."
        )
    options: dict[str, Any] = {"model": model_name, "api_key": api_key}
    if provider == "openrouter":
        options["base_url"] = OPENROUTER_BASE_URL
        options["default_headers"] = {"X-OpenRouter-Title": "Trading Master"}
    return ChatOpenAI(**options)


class ModelUsageCallback(BaseCallbackHandler):
    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usage = extract_token_usage(response)
        if usage is None:
            return
        input_tokens, output_tokens = usage
        record_model_usage(
            self.provider,
            self.model,
            input_tokens,
            output_tokens,
        )


def extract_token_usage(response: Any) -> tuple[int, int] | None:
    llm_output = getattr(response, "llm_output", None)
    if isinstance(llm_output, dict):
        for key in ("token_usage", "usage", "usage_metadata"):
            usage = _token_pair(llm_output.get(key))
            if usage is not None:
                return usage

    for generation_group in getattr(response, "generations", []):
        for generation in generation_group:
            message = getattr(generation, "message", None)
            if message is None:
                continue
            usage = _token_pair(getattr(message, "usage_metadata", None))
            if usage is not None:
                return usage
            response_metadata = getattr(message, "response_metadata", None)
            if isinstance(response_metadata, dict):
                for key in ("token_usage", "usage", "usage_metadata"):
                    usage = _token_pair(response_metadata.get(key))
                    if usage is not None:
                        return usage
    return None


def _token_pair(usage: Any) -> tuple[int, int] | None:
    if not isinstance(usage, dict):
        return None
    input_tokens = _first_token_count(
        usage,
        ("input_tokens", "prompt_tokens", "prompt_eval_count"),
    )
    output_tokens = _first_token_count(
        usage,
        ("output_tokens", "completion_tokens", "eval_count"),
    )
    if input_tokens is None or output_tokens is None:
        return None
    return input_tokens, output_tokens


def _first_token_count(usage: dict[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None
