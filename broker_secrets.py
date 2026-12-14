import json
from pathlib import Path
from typing import Any


SECRETS_PATH = Path(__file__).resolve().with_name("Secrets.json")
REQUIRED_KEYS = ("API_KEY", "API_SECRET", "SESSION_TOKEN")
MODEL_PROVIDER_KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_AI_API_KEY", "OPENROUTER_API_KEY"),
}


def _read_secrets_file() -> dict[str, Any]:
    try:
        with SECRETS_PATH.open(encoding="utf-8") as secrets_file:
            data = json.load(secrets_file)
    except FileNotFoundError as error:
        raise RuntimeError(f"Required secrets file not found: {SECRETS_PATH}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"{SECRETS_PATH} contains invalid JSON at line {error.lineno}, "
            f"column {error.colno}."
        ) from error

    if not isinstance(data, dict):
        raise RuntimeError(f"{SECRETS_PATH} must contain a JSON object.")
    return data


def load_breeze_secrets() -> dict[str, str]:
    data = _read_secrets_file()

    missing = [
        key
        for key in REQUIRED_KEYS
        if not isinstance(data.get(key), str) or not data[key].strip()
    ]
    if missing:
        raise RuntimeError(
            f"{SECRETS_PATH} must contain non-empty string values for: "
            f"{', '.join(missing)}."
        )

    return {key: data[key] for key in REQUIRED_KEYS}


def load_model_provider_secrets() -> dict[str, str]:
    data = _read_secrets_file()
    providers: dict[str, str] = {}
    for provider, key_names in MODEL_PROVIDER_KEYS.items():
        value = next(
            (
                data[key]
                for key in key_names
                if isinstance(data.get(key), str) and data[key].strip()
            ),
            None,
        )
        if value is not None:
            providers[provider] = value.strip()
    return providers
