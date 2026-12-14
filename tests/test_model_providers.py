import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import broker_secrets
import master_store
from model_providers import (
    OPENROUTER_BASE_URL,
    ModelUsageCallback,
    available_models,
    build_chat_model,
    extract_token_usage,
)


class ModelProviderTests(unittest.TestCase):
    def test_loads_optional_provider_keys_without_requiring_breeze_values(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            secrets_path = Path(temporary_directory) / "Secrets.json"
            secrets_path.write_text(
                json.dumps(
                    {
                        "OPENAI_API_KEY": "test-openai-key",
                        "OPENROUTER_AI_API_KEY": "test-openrouter-key",
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(broker_secrets, "SECRETS_PATH", secrets_path):
                secrets = broker_secrets.load_model_provider_secrets()

        self.assertEqual(
            secrets,
            {
                "openai": "test-openai-key",
                "openrouter": "test-openrouter-key",
            },
        )

    def test_loads_standard_openrouter_key_alias(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            secrets_path = Path(temporary_directory) / "Secrets.json"
            secrets_path.write_text(
                json.dumps({"OPENROUTER_API_KEY": "test-openrouter-key"}),
                encoding="utf-8",
            )
            with patch.object(broker_secrets, "SECRETS_PATH", secrets_path):
                secrets = broker_secrets.load_model_provider_secrets()

        self.assertEqual(secrets, {"openrouter": "test-openrouter-key"})

    @patch(
        "model_providers.load_model_provider_secrets",
        return_value={"openrouter": "test-key"},
    )
    @patch("model_providers.urlopen")
    def test_openrouter_lists_text_tool_models(self, open_url, _load_secrets):
        open_url.return_value = BytesIO(
            json.dumps(
                {
                    "data": [
                        {
                            "id": "openai/gpt-4o-mini",
                            "architecture": {
                                "input_modalities": ["text"],
                                "output_modalities": ["text"],
                            },
                            "supported_parameters": ["tools"],
                        },
                        {
                            "id": "vendor/text-no-tools",
                            "supported_parameters": ["temperature"],
                        },
                        {"id": "vendor/example-embedding"},
                    ]
                }
            ).encode()
        )

        models = available_models("openrouter")

        self.assertEqual(models, ["openai/gpt-4o-mini"])
        request = open_url.call_args.args[0]
        self.assertEqual(
            request.full_url,
            f"{OPENROUTER_BASE_URL}/models?output_modalities=text",
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")

    @patch(
        "model_providers.load_model_provider_secrets",
        return_value={"openai": "test-key"},
    )
    @patch("model_providers.urlopen")
    def test_openai_filters_non_text_models(self, open_url, _load_secrets):
        open_url.return_value = BytesIO(
            json.dumps(
                {
                    "data": [
                        {"id": "gpt-4.1-mini"},
                        {"id": "text-embedding-3-small"},
                        {"id": "whisper-1"},
                    ]
                }
            ).encode()
        )

        self.assertEqual(available_models("openai"), ["gpt-4.1-mini"])

    @patch("model_providers.load_model_provider_secrets", return_value={})
    def test_missing_provider_secret_is_reported(self, _load_secrets):
        with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
            available_models("openai")

    @patch(
        "model_providers.load_model_provider_secrets",
        return_value={"openrouter": "test-key"},
    )
    @patch("model_providers.ChatOpenAI")
    def test_openrouter_chat_model_uses_compatible_endpoint(
        self,
        chat_openai,
        _load_secrets,
    ):
        build_chat_model("openrouter", "openai/gpt-4o-mini")

        options = chat_openai.call_args.kwargs
        self.assertEqual(options["model"], "openai/gpt-4o-mini")
        self.assertEqual(options["api_key"], "test-key")
        self.assertEqual(options["base_url"], OPENROUTER_BASE_URL)

    def test_extracts_openai_and_ollama_token_metadata(self):
        openai_result = SimpleNamespace(
            llm_output={"token_usage": {"prompt_tokens": 12, "completion_tokens": 4}},
            generations=[],
        )
        ollama_result = SimpleNamespace(
            llm_output=None,
            generations=[
                [
                    SimpleNamespace(
                        message=SimpleNamespace(
                            usage_metadata={"input_tokens": 9, "output_tokens": 3}
                        )
                    )
                ]
            ],
        )

        self.assertEqual(extract_token_usage(openai_result), (12, 4))
        self.assertEqual(extract_token_usage(ollama_result), (9, 3))

    def test_callback_persists_usage_aggregated_by_provider_and_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            with (
                patch.object(master_store, "DATA_DIR", data_dir),
                patch.object(master_store, "DATABASE_PATH", data_dir / "test.sqlite3"),
            ):
                callback = ModelUsageCallback("openai", "gpt-4.1-mini")
                result = SimpleNamespace(
                    llm_output={
                        "token_usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 5,
                        }
                    },
                    generations=[],
                )
                callback.on_llm_end(result)
                callback.on_llm_end(result)

                report = master_store.model_usage_report()

        self.assertEqual(
            report,
            [
                {
                    "provider": "openai",
                    "model": "gpt-4.1-mini",
                    "requests": 2,
                    "input_tokens": 40,
                    "output_tokens": 10,
                    "total_tokens": 50,
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
