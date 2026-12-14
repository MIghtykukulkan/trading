"""Helpers for selecting installed local Ollama chat models."""
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen


def available_chat_models() -> list[str]:
    base_url = os.environ.get(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ).rstrip("/")
    request = Request(
        f"{base_url}/api/tags",
        headers={"Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Unable to load installed models from local Ollama at {base_url}: {error}"
        ) from error

    raw_models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(raw_models, list):
        raise RuntimeError("Ollama returned an invalid model list.")
    embedding_model = os.environ.get(
        "OLLAMA_EMBEDDING_MODEL",
        "nomic-embed-text",
    )
    names = {
        str(item["name"])
        for item in raw_models
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item["name"] != embedding_model
        and "embed" not in item["name"].lower()
        and not item["name"].endswith(":cloud")
    }
    return sorted(names)
