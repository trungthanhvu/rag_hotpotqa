"""Score campaign answers with an LLM judge and save per-campaign YAML reports."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from harness.ollama_client import _ollama_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_ROOT / "data/reference/golden_qa.yaml"
DEFAULT_REFERENCE_1000 = PROJECT_ROOT / "data/reference/golden_qa1000.yaml"
DEFAULT_OUTPUT_NAME = "judge.yaml"
DEFAULT_CRITERIA = (
    "faithfulness",
    "correctness",
    "relevance",
    "completeness",
    "citation_grounding",
)


@dataclass(frozen=True)
class QuestionJudgment:
    """Structured scores and explanation for one campaign answer."""

    scores: dict[str, int]
    overall: int
    verdict: str
    strengths: list[str]
    weaknesses: list[str]
    justification: str


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_reference(path: Path) -> dict[int, dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError(f"{path} must contain a questions list")
    rows: dict[int, dict[str, Any]] = {}
    for item in data["questions"]:
        if not isinstance(item, dict):
            raise ValueError(f"{path} contains a non-mapping question entry")
        question_id = item.get("id")
        if isinstance(question_id, bool) or not isinstance(question_id, int) or question_id < 1:
            raise ValueError(f"{path} contains invalid question id: {question_id!r}")
        if question_id in rows:
            raise ValueError(f"{path} contains duplicate question id: {question_id}")
        answer = item.get("answer")
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{path} question {question_id} is missing non-empty question text")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"{path} question {question_id} is missing non-empty reference answer")
        rows[question_id] = {
            "question": question,
            "answer": answer,
            "supporting_facts": item.get("supporting_facts") if isinstance(item.get("supporting_facts"), list) else [],
        }
    if not rows:
        raise ValueError(f"{path} has no reference questions")
    return rows


def _select_reference(campaign_data: dict[str, Any]) -> Path:
    dataset = campaign_data.get("dataset") if isinstance(campaign_data.get("dataset"), dict) else {}
    configured = dataset.get("reference")
    if isinstance(configured, str) and configured.strip():
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()
    question_file = str(dataset.get("file", ""))
    if "1000" in Path(question_file).name:
        return DEFAULT_REFERENCE_1000
    return DEFAULT_REFERENCE


def _latest_attempts(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_question: dict[int, dict[str, Any]] = {}
    for row in responses:
        question_id = row.get("question_id")
        attempt = row.get("try")
        if not isinstance(question_id, int):
            continue
        if not isinstance(attempt, int):
            attempt = 0
        previous = best_by_question.get(question_id)
        if previous is None or attempt >= int(previous.get("try", -1)):
            best_by_question[question_id] = row
    return [best_by_question[qid] for qid in sorted(best_by_question)]


def _score_to_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Score must be numeric, got {value!r}")
    integer = int(round(float(value)))
    return min(5, max(0, integer))


def _judge_answer(
    *,
    question: str,
    reference_answer: str,
    predicted_answer: str,
    supporting_facts: list[dict[str, Any]],
) -> QuestionJudgment:
    instruction = (
        "You are evaluating QA outputs against references.\n"
        "Score each criterion from 0 to 5 where 5 is best.\n"
        "Criteria:\n"
        "- faithfulness: answer is supported by provided evidence and does not invent facts.\n"
        "- correctness: answer matches the reference answer factually.\n"
        "- relevance: answer directly addresses the question.\n"
        "- completeness: answer covers required detail without critical omissions.\n"
        "- citation_grounding: cited provenance in the answer supports key claims.\n"
        "Return strict JSON only. Keep justification concise and specific."
    )
    schema = {
        "type": "object",
        "required": ["scores", "overall", "verdict", "strengths", "weaknesses", "justification"],
        "properties": {
            "scores": {
                "type": "object",
                "required": list(DEFAULT_CRITERIA),
                "additionalProperties": False,
                "properties": {name: {"type": "integer", "minimum": 0, "maximum": 5} for name in DEFAULT_CRITERIA},
            },
            "overall": {"type": "integer", "minimum": 0, "maximum": 5},
            "verdict": {"type": "string"},
            "strengths": {"type": "array", "items": {"type": "string"}},
            "weaknesses": {"type": "array", "items": {"type": "string"}},
            "justification": {"type": "string"},
        },
        "additionalProperties": False,
    }
    payload = {
        "question": question,
        "reference_answer": reference_answer,
        "predicted_answer": predicted_answer,
        "supporting_facts": supporting_facts,
    }
    parsed = _ollama_json(instruction, payload, schema)
    scores_raw = parsed.get("scores")
    if not isinstance(scores_raw, dict):
        raise ValueError("Judge output is missing scores")
    scores = {name: _score_to_int(scores_raw.get(name)) for name in DEFAULT_CRITERIA}
    strengths = parsed.get("strengths")
    weaknesses = parsed.get("weaknesses")
    justification = parsed.get("justification")
    verdict = parsed.get("verdict")
    if not isinstance(strengths, list) or not all(isinstance(item, str) for item in strengths):
        raise ValueError("Judge output has invalid strengths")
    if not isinstance(weaknesses, list) or not all(isinstance(item, str) for item in weaknesses):
        raise ValueError("Judge output has invalid weaknesses")
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("Judge output has empty justification")
    if not isinstance(verdict, str) or not verdict.strip():
        raise ValueError("Judge output has empty verdict")
    return QuestionJudgment(
        scores=scores,
        overall=_score_to_int(parsed.get("overall")),
        verdict=verdict.strip(),
        strengths=[item.strip() for item in strengths if item.strip()],
        weaknesses=[item.strip() for item in weaknesses if item.strip()],
        justification=justification.strip(),
    )


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    judged = [row for row in rows if isinstance(row.get("judge"), dict)]
    averages: dict[str, float | None] = {}
    low_scores: dict[str, int] = {}
    for criterion in DEFAULT_CRITERIA:
        values = []
        low_count = 0
        for row in judged:
            judge_data = row["judge"]
            value = (judge_data.get("scores") or {}).get(criterion)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric = float(value)
                values.append(numeric)
                if numeric <= 2.0:
                    low_count += 1
        averages[criterion] = round(sum(values) / len(values), 3) if values else None
        low_scores[criterion] = low_count
    low_confidence = sum(
        1
        for row in judged
        if isinstance(row["judge"].get("overall"), (int, float))
        and float(row["judge"]["overall"]) <= 2.0
    )
    return {
        "questions": len(rows),
        "judged": len(judged),
        "criteria": list(DEFAULT_CRITERIA),
        "average_scores": averages,
        "low_scores": low_scores,
        "low_overall_count": low_confidence,
    }


def judge_campaign(campaign_path: Path, output_name: str = DEFAULT_OUTPUT_NAME) -> Path:
    """Score one campaign folder and write judge results to YAML."""
    campaign_file = campaign_path / "campaign.yaml"
    responses_file = campaign_path / "responses.jsonl"
    if not campaign_file.is_file():
        raise FileNotFoundError(f"Missing file: {campaign_file}")
    if not responses_file.is_file():
        raise FileNotFoundError(f"Missing file: {responses_file}")
    campaign_data = yaml.safe_load(campaign_file.read_text(encoding="utf-8")) or {}
    reference_path = _select_reference(campaign_data)
    if not reference_path.is_file():
        raise FileNotFoundError(f"Missing reference file: {reference_path}")
    references = _load_reference(reference_path)
    attempts = _latest_attempts(_read_jsonl(responses_file))
    results: list[dict[str, Any]] = []
    for attempt in attempts:
        question_id = attempt.get("question_id")
        if not isinstance(question_id, int):
            continue
        reference = references.get(question_id)
        if reference is None:
            raise ValueError(f"Reference question {question_id} not found in {reference_path}")
        result_row: dict[str, Any] = {
            "question_id": question_id,
            "try": attempt.get("try"),
            "status": attempt.get("status"),
            "question": attempt.get("question"),
            "reference_answer": reference["answer"],
            "answer": attempt.get("answer"),
        }
        answer = attempt.get("answer")
        if attempt.get("status") != "completed" or not isinstance(answer, str) or not answer.strip():
            result_row["judge_error"] = "No completed answer to judge"
            results.append(result_row)
            continue
        judgment = _judge_answer(
            question=str(attempt.get("question", "")),
            reference_answer=reference["answer"],
            predicted_answer=answer,
            supporting_facts=reference.get("supporting_facts", []),
        )
        result_row["judge"] = {
            "scores": judgment.scores,
            "overall": judgment.overall,
            "verdict": judgment.verdict,
            "strengths": judgment.strengths,
            "weaknesses": judgment.weaknesses,
            "justification": judgment.justification,
        }
        results.append(result_row)

    report = {
        "version": 1,
        "judged_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": os.environ.get("ADK_MODEL", "ollama_chat/llama3.1:8b"),
        "campaign": str(campaign_path.resolve()),
        "reference_file": str(reference_path),
        "summary": _aggregate(results),
        "results": results,
    }
    output_path = campaign_path / output_name
    output_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaigns", nargs="+", type=Path, help="Campaign directories to judge")
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME, help="Judge file name inside each campaign")
    args = parser.parse_args()
    for campaign in args.campaigns:
        path = campaign.expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"Campaign directory does not exist: {path}")
        output_path = judge_campaign(path, output_name=args.output_name)
        print(f"Judge report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
