"""Tests for local .env credential loading."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config.env import load_dotenv


class EnvTests(unittest.TestCase):
    def test_load_dotenv_sets_missing_values_without_overriding_shell(self):
        original = os.environ.copy()
        try:
            os.environ.clear()
            os.environ["EXISTING_KEY"] = "from-shell"
            with tempfile.TemporaryDirectory() as directory:
                env_path = Path(directory) / ".env"
                env_path.write_text(
                    "\n".join([
                        "# comment",
                        "GEMINI_API_KEY='from-env-file'",
                        "export OTHER_KEY=\"other value\"",
                        "EXISTING_KEY=from-env-file",
                    ]),
                    encoding="utf-8",
                )

                load_dotenv(env_path)

            self.assertEqual(os.environ["GEMINI_API_KEY"], "from-env-file")
            self.assertEqual(os.environ["OTHER_KEY"], "other value")
            self.assertEqual(os.environ["EXISTING_KEY"], "from-shell")
        finally:
            os.environ.clear()
            os.environ.update(original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
