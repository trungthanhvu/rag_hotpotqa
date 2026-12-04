"""Verify judge-aware campaign report rendering."""

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from evaluation.analyze_campaigns import _campaign_summary, _report_markdown


def _write_campaign(path: Path, *, with_judge: bool) -> None:
    path.mkdir()
    (path / "campaign.yaml").write_text(
        yaml.safe_dump(
            {
                "status": "completed",
                "configuration": {"name": "lexical_only", "model": "ollama_chat/test", "tool_call_budget": 10},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (path / "responses.jsonl").write_text(
        json.dumps(
            {
                "question_id": 1,
                "status": "completed",
                "answer": "A",
                "latency_s": 1.0,
                "tool_calls": 2,
                "reranker_calls": 0,
                "reranker_used": False,
                "tokens": {"total_token_count": 10},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (path / "scores.jsonl").write_text(
        json.dumps(
            {
                "question_id": 1,
                "status": "completed",
                "document_recall": {"retrieved_recall": 1.0, "read_recall": 1.0, "cited_recall": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    if with_judge:
        (path / "judge.yaml").write_text(
            yaml.safe_dump(
                {
                    "summary": {
                        "questions": 1,
                        "judged": 1,
                        "criteria": ["faithfulness", "correctness"],
                        "average_scores": {"faithfulness": 4.0, "correctness": 5.0},
                        "low_scores": {"faithfulness": 0, "correctness": 0},
                        "low_overall_count": 0,
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )


class AnalyzeJudgeSectionTests(unittest.TestCase):
    def test_report_includes_judge_section_when_all_campaigns_have_judge_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_campaign(root / "a", with_judge=True)
            _write_campaign(root / "b", with_judge=True)
            report = _report_markdown([_campaign_summary(root / "a"), _campaign_summary(root / "b")])
        self.assertIn("## LLM judge comparison", report)
        self.assertIn("Avg faithfulness", report)
        self.assertIn("Low faithfulness (<=2)", report)
        self.assertIn("Judge metrics", report)

    def test_report_skips_judge_comparison_when_one_campaign_is_missing_judge_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_campaign(root / "a", with_judge=True)
            _write_campaign(root / "b", with_judge=False)
            report = _report_markdown([_campaign_summary(root / "a"), _campaign_summary(root / "b")])
        self.assertIn("## LLM judge comparison", report)
        self.assertIn("Skipped because judge.yaml is missing", report)


if __name__ == "__main__":
    unittest.main()
