"""Tests for selecting an agent's retrieval mode."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from harness.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config, load_search_mode


class AgentConfigTests(unittest.TestCase):
    def test_default_and_preset_files(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_search_mode(), "lexical")
        self.assertEqual(load_search_mode(DEFAULT_CONFIG), "lexical")
        self.assertEqual(load_search_mode("src/harness/configs/semantic_only.yaml"), "semantic")
        self.assertEqual(load_search_mode("src/harness/configs/lexical_semantic.yaml"), "lexical_semantic")

    def test_invalid_and_missing_config_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for content in ("", "search_mode: both", "search_mode: lexical\nextra: true",
                            "search_mode: ["):
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_search_mode(path)
            with self.assertRaises(FileNotFoundError):
                load_search_mode(Path(directory) / "missing.yaml")

    def test_invalid_field_values_are_rejected(self):
        baseline = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        changes = (
            {"max_matches": 30},
            {"max_tool_calls": -1}, {"tools": "key_word"},
            {"max_read_lines": 200}, {"citations": True}, {"temperature": 0},
            {"model": "ollama_chat/custom"}, {"description": ""},
            {"search_mode": "semantic", "tools": ["semantic_search", "key_word"]},
            {"search_mode": "lexical_semantic"},
            {"search_mode": "lexical_semantic", "tools": ["semantic_search"]},
            {"tools": ["key_word", "ranked_keyword_search", "read_catalog", "read_document", "similar_word"]},
            {"tools": ["key_word", "ranked_keyword_search", "read_catalog", "read_document"]},
            {"tools": ["key_word", "key_word"]},
            {"tools": ["key_word", "ranked_keyword_search", "read_document", "unknown"]},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for change in changes:
                with self.subTest(change=change):
                    path.write_text(yaml.safe_dump({**baseline, **change}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_selected_mode_controls_the_actual_agent(self):
        # A fresh process ensures module initialization reads the selected config.
        code = (
            "from harness.agent import root_agent; "
            "print(root_agent.name); "
            "print(','.join(tool.__name__ for tool in root_agent.tools)); "
            "print('PROMPT:', root_agent.instruction.splitlines()[4])"
        )
        cases = {
            "lexical_only": ("lexical_search_agent",
                             "key_word,ranked_keyword_search,read_catalog,read_document,rephrase_prompt,similar_word,cross_encoder_rerank",
                             "Use only lexical tools"),
            "semantic_only": (
                "semantic_search_agent",
                "semantic_search,read_catalog,cross_encoder_rerank",
                "Use only semantic_search",
            ),
            "lexical_semantic": (
                "lexical_semantic_search_agent",
                "semantic_search,key_word,ranked_keyword_search,read_catalog,read_document,rephrase_prompt,similar_word,cross_encoder_rerank",
                "Use both semantic and lexical search",
            ),
        }
        for preset, expected in cases.items():
            with self.subTest(preset=preset):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=PROJECT_ROOT,
                    env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src"),
                         "AGENT_CONFIG": f"src/harness/configs/{preset}.yaml",
                         "PYTHONDONTWRITEBYTECODE": "1"},
                    capture_output=True, text=True, check=True,
                )
                lines = result.stdout.splitlines()
                self.assertEqual(lines[0], expected[0])
                self.assertEqual(lines[1], expected[1])
                self.assertIn(expected[2], lines[2])
                self.assertIn("cross_encoder_rerank", result.stdout)

    def test_custom_lexical_config_respects_tool_order(self):
        config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        config["tools"] = list(reversed(config["tools"]))
        code = (
            "from harness.agent import root_agent; "
            "print(','.join(tool.__name__ for tool in root_agent.tools)); "
            "print(root_agent.instruction)"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=PROJECT_ROOT,
                env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src"),
                     "AGENT_CONFIG": str(path), "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True, text=True, check=True,
            )
        self.assertIn("cross_encoder_rerank,similar_word,rephrase_prompt,read_document,read_catalog,ranked_keyword_search,key_word", result.stdout)
        self.assertIn("Cite exact document paths and titles.", result.stdout)

    def test_launcher_passes_preset_and_rejects_bad_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "run_agent.sh"
            script.write_text((PROJECT_ROOT / "run_agent.sh").read_text(encoding="utf-8"), encoding="utf-8")
            (root / ".env").write_text(
                "AGENT_CONFIG=from-env.yaml\nUV_PROJECT_ENVIRONMENT=wrong-env\n"
                "UV_ISOLATED=1\nUV_NO_PROJECT=1\n", encoding="utf-8"
            )
            bin_dir = root / "bin"
            bin_dir.mkdir()
            ollama = bin_dir / "ollama"
            ollama.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            uv = bin_dir / "uv"
            uv.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$AGENT_CONFIG" "$UV_PROJECT_ENVIRONMENT" '
                '"$UV_ISOLATED" "$UV_NO_PROJECT"\n', encoding="utf-8"
            )
            ollama.chmod(0o755)
            uv.chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                   "UV_PROJECT_ENVIRONMENT": "other-env", "UV_ISOLATED": "1", "UV_NO_PROJECT": "1"}
            for args, expected in (
                ([], "from-env.yaml"),
                (["lexical_only"], str(root / "src/harness/configs/lexical_only.yaml")),
                (["semantic_only"], str(root / "src/harness/configs/semantic_only.yaml")),
                (["lexical_semantic"], str(root / "src/harness/configs/lexical_semantic.yaml")),
            ):
                with self.subTest(args=args):
                    result = subprocess.run(
                        ["sh", str(script), *args], env=env, capture_output=True, text=True, check=True
                    )
                    self.assertEqual(result.stdout.splitlines(), [
                        expected, f"{root}/.venv_rag_hotpotqa", "0", "0",
                    ])
            for args in (["bad"], ["lexical_only", "semantic_only"]):
                result = subprocess.run(
                    ["sh", str(script), *args], env=env, capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertTrue(result.stderr)


if __name__ == "__main__":
    unittest.main()
