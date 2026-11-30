"""Verify campaign judge scoring and output schema."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from judge.judge import DEFAULT_OUTPUT_NAME, _select_reference, judge_campaign


class JudgeTests(unittest.TestCase):
    def test_select_reference_prefers_dataset_reference(self):
        campaign = {"dataset": {"reference": "data/reference/golden_qa.yaml"}}
        selected = _select_reference(campaign)
        self.assertTrue(str(selected).endswith("data/reference/golden_qa.yaml"))

    @patch("judge.judge._ollama_json")
    def test_judge_campaign_writes_yaml_with_scores(self, mock_ollama_json):
        mock_ollama_json.return_value = {
            "scores": {
                "faithfulness": 4,
                "correctness": 5,
                "relevance": 4,
                "completeness": 3,
                "citation_grounding": 4,
            },
            "overall": 4,
            "verdict": "Mostly correct",
            "strengths": ["Correct entity"],
            "weaknesses": ["Could add detail"],
            "justification": "Matches the reference with minor omissions.",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            campaign = root / "campaign_a"
            campaign.mkdir()
            reference = root / "reference.yaml"
            reference.write_text(
                yaml.safe_dump(
                    {
                        "questions": [
                            {
                                "id": 1,
                                "question": "Who wrote X?",
                                "answer": "Dana Fox",
                                "supporting_facts": [{"file": "data/corpus/prepared/validation/a.md"}],
                            }
                        ]
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            (campaign / "campaign.yaml").write_text(
                yaml.safe_dump({"dataset": {"reference": str(reference)}}, sort_keys=False),
                encoding="utf-8",
            )
            (campaign / "responses.jsonl").write_text(
                json.dumps(
                    {
                        "question_id": 1,
                        "question": "Who wrote X?",
                        "try": 1,
                        "status": "completed",
                        "answer": "Dana Fox wrote it.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            output = judge_campaign(campaign)
            report = yaml.safe_load(output.read_text(encoding="utf-8"))

        self.assertEqual(output.name, DEFAULT_OUTPUT_NAME)
        self.assertEqual(report["summary"]["questions"], 1)
        self.assertEqual(report["summary"]["judged"], 1)
        self.assertNotIn("overall", report["summary"]["average_scores"])
        self.assertEqual(report["summary"]["low_scores"]["faithfulness"], 0)
        self.assertEqual(report["results"][0]["judge"]["scores"]["correctness"], 5)
        self.assertEqual(report["results"][0]["judge"]["verdict"], "Mostly correct")


if __name__ == "__main__":
    unittest.main()
