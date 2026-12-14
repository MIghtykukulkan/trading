import json
import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import URLError

from ollama_models import available_chat_models


class OllamaModelTests(unittest.TestCase):
    @patch.dict("os.environ", {"OLLAMA_BASE_URL": "http://127.0.0.1:11434"})
    @patch("ollama_models.urlopen")
    def test_lists_installed_local_chat_models_only(self, open_url):
        open_url.return_value = BytesIO(
            json.dumps(
                {
                    "models": [
                        {"name": "qwen2.5:7b"},
                        {"name": "nomic-embed-text:latest"},
                        {"name": "glm-5.3-flash:cloud"},
                    ]
                }
            ).encode()
        )

        models = available_chat_models()

        self.assertEqual(models, ["qwen2.5:7b"])
        self.assertEqual(
            open_url.call_args.args[0].full_url,
            "http://127.0.0.1:11434/api/tags",
        )

    @patch("ollama_models.urlopen", side_effect=URLError("connection refused"))
    def test_ollama_connection_failure_is_reported(self, _open_url):
        with self.assertRaisesRegex(RuntimeError, "Unable to load installed models"):
            available_chat_models()


if __name__ == "__main__":
    unittest.main()
