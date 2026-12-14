import json
from pathlib import Path


SECRETS_PATH = Path(__file__).resolve().with_name("Secrets.json")
REQUIRED_KEYS = ("API_KEY", "API_SECRET", "SESSION_TOKEN")


def load_breeze_secrets() -> dict[str, str]:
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
