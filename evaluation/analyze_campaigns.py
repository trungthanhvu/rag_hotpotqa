"""Analyze one or more campaign folders and write a Markdown comparison report."""

import argparse
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation/campaign"


@dataclass(frozen=True)
class CampaignSummary:
    """Aggregated metrics for one campaign folder."""

    name: str
    path: Path
    status: str
    config_name: str
    model: str
    tool_budget: int | None
    responses: int
    completed: int
    errors: int
    warnings: int
    avg_latency_s: float | None
    median_latency_s: float | None
    avg_tool_calls: float | None
    avg_reranker_calls: float | None
    reranker_usage_rate: float | None
    total_tokens: int | None
    avg_retrieved_recall: float | None
    avg_read_recall: float | None
    avg_cited_recall: float | None
    best_cited_recall: float | None
    insufficient_answers: int
    error_types: dict[str, int]
    question_rows: dict[int, dict[str, Any]]
    judge: "JudgeSummary | None"


@dataclass(frozen=True)
class JudgeSummary:
    """Aggregated judge metrics loaded from judge.yaml."""

    criteria: tuple[str, ...]
    judged: int
    questions: int
    average_scores: dict[str, float | None]
    low_scores: dict[str, int]
    low_overall_count: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into dictionaries."""
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mean(values: list[float]) -> float | None:
    """Return a mean for non-empty lists, otherwise None."""
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    """Return a median for non-empty lists, otherwise None."""
    return statistics.median(values) if values else None


def _fmt_float(value: float | None, digits: int = 3) -> str:
    """Render optional floats for Markdown tables."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_percent(value: float | None, digits: int = 1) -> str:
    """Render optional [0,1] ratios as percentages."""
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def _fmt_int(value: int | None) -> str:
    """Render optional integer values."""
    return "n/a" if value is None else str(value)


def _is_insufficient(answer: str | None) -> bool:
    """Detect explicit insufficient-evidence answers in final text."""
    if not isinstance(answer, str):
        return False
    normalized = answer.casefold()
    markers = (
        "cannot be answered",
        "can't be answered",
        "cannot answer",
        "can't answer",
        "insufficient evidence",
        "evidence is insufficient",
    )
    return any(marker in normalized for marker in markers)


def _campaign_summary(campaign_path: Path) -> CampaignSummary:
    """Load one campaign folder and compute summary metrics."""
    # Step 1: Load required campaign files.
    campaign_file = campaign_path / "campaign.yaml"
    responses_file = campaign_path / "responses.jsonl"
    scores_file = campaign_path / "scores.jsonl"
    if not campaign_file.is_file():
        raise FileNotFoundError(f"Missing file: {campaign_file}")
    if not responses_file.is_file():
        raise FileNotFoundError(f"Missing file: {responses_file}")
    if not scores_file.is_file():
        raise FileNotFoundError(f"Missing file: {scores_file}")
    campaign_data = yaml.safe_load(campaign_file.read_text(encoding="utf-8")) or {}
    responses = _read_jsonl(responses_file)
    scores = _read_jsonl(scores_file)

    # Step 2: Aggregate response-level metrics.
    latencies = [row["latency_s"] for row in responses if isinstance(row.get("latency_s"), (int, float))]
    tool_calls = [row["tool_calls"] for row in responses if isinstance(row.get("tool_calls"), int)]
    reranker_calls = [row["reranker_calls"] for row in responses if isinstance(row.get("reranker_calls"), int)]
    reranker_used_values = [row["reranker_used"] for row in responses if isinstance(row.get("reranker_used"), bool)]
    token_totals = [
        row.get("tokens", {}).get("total_token_count")
        for row in responses
        if isinstance(row.get("tokens"), dict)
    ]
    token_totals = [value for value in token_totals if isinstance(value, int)]
    warnings = sum(len(row.get("warnings", [])) for row in responses if isinstance(row.get("warnings"), list))
    errors = [row.get("error", {}).get("type") for row in responses if isinstance(row.get("error"), dict)]
    error_types = Counter(error for error in errors if isinstance(error, str))
    insufficient_answers = sum(1 for row in responses if _is_insufficient(row.get("answer")))

    # Step 3: Aggregate retrieval/citation recall from score rows.
    retrieved = []
    read = []
    cited = []
    question_rows: dict[int, dict[str, Any]] = {}
    for row in scores:
        question_id = row.get("question_id")
        recall = row.get("document_recall", {}) if isinstance(row.get("document_recall"), dict) else {}
        retrieved_value = recall.get("retrieved_recall")
        read_value = recall.get("read_recall")
        cited_value = recall.get("cited_recall")
        if isinstance(retrieved_value, (int, float)):
            retrieved.append(float(retrieved_value))
        if isinstance(read_value, (int, float)):
            read.append(float(read_value))
        if isinstance(cited_value, (int, float)):
            cited.append(float(cited_value))
        if isinstance(question_id, int):
            question_rows[question_id] = {
                "status": row.get("status"),
                "retrieved_recall": retrieved_value,
                "read_recall": read_value,
                "cited_recall": cited_value,
            }

    config = campaign_data.get("configuration") if isinstance(campaign_data.get("configuration"), dict) else {}
    completed = sum(1 for row in responses if row.get("status") == "completed")
    judge = _load_judge_summary(campaign_path)

    return CampaignSummary(
        name=campaign_path.name,
        path=campaign_path.resolve(),
        status=str(campaign_data.get("status", "unknown")),
        config_name=str(config.get("name", "unknown")),
        model=str(config.get("model", "unknown")),
        tool_budget=config.get("tool_call_budget") if isinstance(config.get("tool_call_budget"), int) else None,
        responses=len(responses),
        completed=completed,
        errors=len(responses) - completed,
        warnings=warnings,
        avg_latency_s=_mean([float(v) for v in latencies]),
        median_latency_s=_median([float(v) for v in latencies]),
        avg_tool_calls=_mean([float(v) for v in tool_calls]),
        avg_reranker_calls=_mean([float(v) for v in reranker_calls]),
        reranker_usage_rate=_mean([1.0 if used else 0.0 for used in reranker_used_values]),
        total_tokens=sum(token_totals) if token_totals else None,
        avg_retrieved_recall=_mean(retrieved),
        avg_read_recall=_mean(read),
        avg_cited_recall=_mean(cited),
        best_cited_recall=max(cited) if cited else None,
        insufficient_answers=insufficient_answers,
        error_types=dict(error_types),
        question_rows=question_rows,
        judge=judge,
    )


def _load_judge_summary(campaign_path: Path) -> JudgeSummary | None:
    """Load judge.yaml summary if present and valid."""
    judge_file = campaign_path / "judge.yaml"
    if not judge_file.is_file():
        return None
    data = yaml.safe_load(judge_file.read_text(encoding="utf-8")) or {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    criteria = summary.get("criteria")
    if not isinstance(criteria, list) or not all(isinstance(item, str) for item in criteria):
        criteria_tuple: tuple[str, ...] = ()
    else:
        criteria_tuple = tuple(criteria)
    average_scores_raw = summary.get("average_scores")
    average_scores: dict[str, float | None] = {}
    if isinstance(average_scores_raw, dict):
        for key, value in average_scores_raw.items():
            if isinstance(key, str):
                if isinstance(value, (int, float)):
                    average_scores[key] = float(value)
                elif value is None:
                    average_scores[key] = None
    low_scores_raw = summary.get("low_scores")
    low_scores: dict[str, int] = {}
    if isinstance(low_scores_raw, dict):
        for key, value in low_scores_raw.items():
            if isinstance(key, str) and isinstance(value, int):
                low_scores[key] = value
    else:
        results = data.get("results")
        if isinstance(results, list):
            for criterion in criteria_tuple:
                low_scores[criterion] = sum(
                    1
                    for row in results
                    if isinstance(row, dict)
                    and isinstance(row.get("judge"), dict)
                    and isinstance((row["judge"].get("scores") or {}).get(criterion), (int, float))
                    and float((row["judge"].get("scores") or {}).get(criterion)) <= 2.0
                )
    return JudgeSummary(
        criteria=criteria_tuple,
        judged=summary.get("judged") if isinstance(summary.get("judged"), int) else 0,
        questions=summary.get("questions") if isinstance(summary.get("questions"), int) else 0,
        average_scores=average_scores,
        low_scores=low_scores,
        low_overall_count=(
            summary.get("low_overall_count")
            if isinstance(summary.get("low_overall_count"), int)
            else 0
        ),
    )


def _report_markdown(summaries: list[CampaignSummary]) -> str:
    """Render the full Markdown report."""
    # Step 1: Rank campaigns by average cited recall, then average read recall.
    ranked = sorted(
        summaries,
        key=lambda summary: (
            summary.avg_cited_recall if summary.avg_cited_recall is not None else -1.0,
            summary.avg_read_recall if summary.avg_read_recall is not None else -1.0,
            summary.avg_retrieved_recall if summary.avg_retrieved_recall is not None else -1.0,
        ),
        reverse=True,
    )

    lines = [
        "# Campaign Analysis Report",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Campaigns analyzed: {len(summaries)}",
        "",
        "## Executive summary",
        "",
        "| Campaign | Config | Status | Completed | Errors | Avg latency (s) | Avg tool calls | Reranker usage (%) | Avg reranker calls | Avg retrieved recall (%) | Avg read recall (%) | Avg cited recall (%) | Total tokens |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in ranked:
        lines.append(
            "| "
            + " | ".join(
                [
                    summary.name,
                    summary.config_name,
                    summary.status,
                    f"{summary.completed}/{summary.responses}",
                    str(summary.errors),
                    _fmt_float(summary.avg_latency_s, 1),
                    _fmt_float(summary.avg_tool_calls, 2),
                    _fmt_percent(summary.reranker_usage_rate, 1),
                    _fmt_float(summary.avg_reranker_calls, 2),
                    _fmt_percent(summary.avg_retrieved_recall, 1),
                    _fmt_percent(summary.avg_read_recall, 1),
                    _fmt_percent(summary.avg_cited_recall, 1),
                    _fmt_int(summary.total_tokens),
                ]
            )
            + " |"
        )

    # Step 2: Add qualitative insights and error breakdown.
    winner = ranked[0] if ranked else None
    lines.extend(["", "## Key observations", ""])
    if winner is not None:
        lines.append(
            f"- Best average cited recall: **{winner.config_name}** "
            f"({_fmt_percent(winner.avg_cited_recall, 1)}) in `{winner.name}`."
        )
    error_totals = sum(summary.errors for summary in summaries)
    lines.append(f"- Total failed attempts across campaigns: **{error_totals}**.")
    lines.append(
        "- Insufficient-evidence answers are counted when final text explicitly states "
        "the answer cannot be determined from retrieved passages."
    )

    lines.extend(["", "## Average recall comparison", ""])
    lines.extend([
        "| Metric | " + " | ".join(summary.config_name for summary in summaries) + " |",
        "| --- | " + " | ".join(["---:"] * len(summaries)) + " |",
        "| Reranker usage rate | "
        + " | ".join(_fmt_percent(summary.reranker_usage_rate, 1) for summary in summaries)
        + " |",
        "| Average reranker calls | "
        + " | ".join(_fmt_float(summary.avg_reranker_calls, 2) for summary in summaries)
        + " |",
        "| Retrieved recall (avg) | "
        + " | ".join(_fmt_percent(summary.avg_retrieved_recall, 1) for summary in summaries)
        + " |",
        "| Read recall (avg) | "
        + " | ".join(_fmt_percent(summary.avg_read_recall, 1) for summary in summaries)
        + " |",
        "| Cited recall (avg) | "
        + " | ".join(_fmt_percent(summary.avg_cited_recall, 1) for summary in summaries)
        + " |",
    ])

    judges = [summary.judge for summary in summaries]
    if all(judge is not None for judge in judges):
        lines.extend(["", "## LLM judge comparison", ""])
        criteria_order = []
        for summary in summaries:
            assert summary.judge is not None
            for criterion in summary.judge.criteria:
                if criterion not in criteria_order:
                    criteria_order.append(criterion)
        score_columns: list[str] = []
        for criterion in criteria_order:
            score_columns.extend([f"Avg {criterion}", f"Low {criterion} (<=2)"])
        lines.extend([
            "| Campaign | Judged questions | " + " | ".join(score_columns) + " | Low-overall (<=2) |",
            "| --- | ---: | " + " | ".join(["---:"] * len(score_columns)) + " | ---: |",
        ])
        for summary in summaries:
            assert summary.judge is not None
            score_cells: list[str] = []
            for criterion in criteria_order:
                score_cells.extend([
                    _fmt_float(summary.judge.average_scores.get(criterion), 2),
                    str(summary.judge.low_scores.get(criterion, 0)),
                ])
            lines.append(
                "| "
                + " | ".join(
                    [
                        summary.name,
                        f"{summary.judge.judged}/{summary.judge.questions}",
                        *score_cells,
                        str(summary.judge.low_overall_count),
                    ]
                )
                + " |"
            )
    else:
        missing = [summary.name for summary in summaries if summary.judge is None]
        if missing:
            lines.extend(
                [
                    "",
                    "## LLM judge comparison",
                    "",
                    "- Skipped because judge.yaml is missing for: "
                    + ", ".join(f"`{name}`" for name in missing)
                    + ".",
                ]
            )

    # Step 3: Add detailed per-campaign sections.
    for summary in summaries:
        lines.extend(
            [
                "",
                f"## Campaign: {summary.name}",
                "",
                f"- Path: `{summary.path}`",
                f"- Config: `{summary.config_name}`",
                f"- Model: `{summary.model}`",
                f"- Status: `{summary.status}`",
                f"- Tool-call budget: `{summary.tool_budget if summary.tool_budget is not None else 'n/a'}`",
                "",
                "### Metrics",
                "",
                f"- Completed attempts: **{summary.completed}/{summary.responses}**",
                f"- Errors: **{summary.errors}**",
                f"- Warnings: **{summary.warnings}**",
                f"- Insufficient-evidence answers: **{summary.insufficient_answers}**",
                f"- Average latency: **{_fmt_float(summary.avg_latency_s, 2)} s**",
                f"- Median latency: **{_fmt_float(summary.median_latency_s, 2)} s**",
                f"- Average tool calls: **{_fmt_float(summary.avg_tool_calls, 2)}**",
                f"- Reranker usage rate: **{_fmt_percent(summary.reranker_usage_rate, 1)}**",
                f"- Average reranker calls: **{_fmt_float(summary.avg_reranker_calls, 2)}**",
                f"- Total tokens: **{_fmt_int(summary.total_tokens)}**",
                f"- Average retrieved recall: **{_fmt_percent(summary.avg_retrieved_recall, 1)}**",
                f"- Average read recall: **{_fmt_percent(summary.avg_read_recall, 1)}**",
                f"- Average cited recall: **{_fmt_percent(summary.avg_cited_recall, 1)}**",
                f"- Best cited recall on one question: **{_fmt_percent(summary.best_cited_recall, 1)}**",
            ]
        )
        if summary.judge is not None:
            lines.extend(
                [
                    "",
                    "### Judge metrics",
                    "",
                    f"- Judged answers: **{summary.judge.judged}/{summary.judge.questions}**",
                    f"- Low-overall answers (<=2): **{summary.judge.low_overall_count}**",
                ]
            )
            if summary.judge.criteria:
                for criterion in summary.judge.criteria:
                    lines.append(
                        f"- Average {criterion}: **{_fmt_float(summary.judge.average_scores.get(criterion), 2)} / 5**"
                    )
                    lines.append(
                        f"- Low {criterion} (<=2): **{summary.judge.low_scores.get(criterion, 0)}**"
                    )
        if summary.error_types:
            lines.extend(["", "### Error types", ""])
            for error_type, count in sorted(summary.error_types.items()):
                lines.append(f"- `{error_type}`: {count}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Parse input campaigns, analyze them, and write a Markdown report."""
    # Step 1: Parse command-line arguments.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "campaigns",
        nargs="+",
        type=Path,
        help="Campaign directories containing campaign.yaml, responses.jsonl, and scores.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Markdown report path (default: evaluation/campaign/report_<timestamp>.md)",
    )
    args = parser.parse_args()

    # Step 2: Resolve campaign paths and compute summaries.
    summaries = []
    for campaign in args.campaigns:
        path = campaign.expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"Campaign directory does not exist: {path}")
        summaries.append(_campaign_summary(path))

    # Step 3: Write report to disk.
    output = args.output
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output = DEFAULT_OUTPUT_DIR / f"report_{stamp}.md"
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_report_markdown(summaries), encoding="utf-8")
    print(f"Campaign report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
