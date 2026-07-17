"""End-to-end eval — runs the full graph and uses an LLM judge to score report quality."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client, evaluate

load_dotenv()

GOLDEN_PATH = Path(__file__).parent / "golden.jsonl"
DEFAULT_MODEL = os.getenv("MONK_MODEL", "bedrock_converse:openai.gpt-oss-120b-1:0")
FAIL_THRESHOLD = 3


def _load_golden() -> list[dict]:
    rows: list[dict] = []
    with open(GOLDEN_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_full_graph(inputs: dict) -> dict:
    """Run the complete research graph synchronously."""
    from app.graph import ResearchState, build_graph

    state: ResearchState = {
        "question": inputs["question"],
        "user_id": "eval",
        "memories": [],
        "sub_questions": [],
        "findings": [],
        "report": "",
        "step_log": [],
    }
    graph = build_graph()
    result = graph.invoke(state)
    return {
        "report": result.get("report", ""),
        "findings": result.get("findings", []),
        "step_log": result.get("step_log", []),
    }


def _parse_judge_response(text: str) -> tuple[int, str]:
    """Extract score and feedback from the judge's JSON response."""
    text = text.strip()
    json_match = re.search(r"\{[^{}]*}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            score = int(data.get("score", 0))
            feedback = str(data.get("feedback", ""))
            return max(1, min(5, score)), feedback
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    num_match = re.search(r"[1-5]", text)
    if num_match:
        return int(num_match.group()), text[:200]
    return 1, f"Could not parse judge response: {text[:200]}"


def _quality_evaluator(run, example) -> dict:
    """LLM-as-judge: scores report quality 1-5."""
    report = run.outputs.get("report", "")
    question = example.inputs.get("question", "")
    expected = example.inputs.get("expected_sections", [])

    judge_model = init_chat_model(DEFAULT_MODEL)
    prompt = (
        f"Question asked:\n{question}\n\n"
        f"Expected coverage areas: {json.dumps(expected)}\n\n"
        f"Report produced:\n{report[:4000]}\n\n"
        "On a scale of 1-5, how well does this report answer the question?\n"
        "Consider: completeness, accuracy of claims, citation quality, "
        "and coverage of expected areas.\n"
        'Return JSON with "score" (int 1-5) and "feedback" (one sentence).'
    )
    ai_msg = judge_model.invoke(
        [
            SystemMessage(
                content="You are a strict research report evaluator. "
                "Respond with only a JSON object containing score and feedback."
            ),
            HumanMessage(content=prompt),
        ]
    )
    content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
    score, feedback = _parse_judge_response(content)

    return {
        "key": "quality_score",
        "score": score / 5.0,
        "comment": f"[{score}/5] {feedback}",
    }


def _has_sections_evaluator(run, example) -> dict:
    """Programmatic check: report contains expected section keywords."""
    report = run.outputs.get("report", "").lower()
    expected = example.inputs.get("expected_sections", [])

    if not expected:
        return {"key": "section_coverage", "score": 1.0, "comment": "no expected sections"}

    found = [s for s in expected if s.lower() in report]
    ratio = len(found) / len(expected)
    missing = [s for s in expected if s.lower() not in report]
    comment = f"{len(found)}/{len(expected)} sections found"
    if missing:
        comment += f", missing: {missing}"

    return {"key": "section_coverage", "score": ratio}


def _report_length_evaluator(run, example) -> dict:
    """Sanity check: report is non-trivial (>200 chars)."""
    report = run.outputs.get("report", "")
    ok = len(report) >= 200
    return {
        "key": "report_length",
        "score": 1.0 if ok else 0.0,
        "comment": f"{len(report)} chars",
    }


def main() -> None:
    golden = _load_golden()
    if not golden:
        print("No rows in golden.jsonl")
        sys.exit(1)

    client = Client()

    dataset_name = "e2e-eval-golden"
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except Exception:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Golden dataset for end-to-end report quality eval",
        )
        for row in golden:
            client.create_example(
                inputs={
                    "question": row["question"],
                    "expected_sections": row["expected_sections"],
                    "min_citations": row["min_citations"],
                },
                outputs={
                    "expected_sections": row["expected_sections"],
                    "min_citations": row["min_citations"],
                },
                dataset_id=dataset.id,
            )

    results = evaluate(
        _run_full_graph,
        data=dataset_name,
        evaluators=[_quality_evaluator, _has_sections_evaluator, _report_length_evaluator],
        experiment_prefix="e2e-quality",
        description="End-to-end report quality: LLM judge (1-5), section coverage, length",
        max_concurrency=1,
    )

    print("\n" + "=" * 70)
    print("E2E EVAL RESULTS")
    print("=" * 70)

    quality_scores: list[int] = []
    section_scores: list[float] = []
    length_scores: list[float] = []

    for r in results:
        q = r["run"].inputs.get("question", "?")[:55]
        feedback = {}
        for f in r["evaluation_results"]["results"]:
            feedback[f.key] = (f.score, getattr(f, "comment", ""))

        raw_quality, q_comment = feedback.get("quality_score", (0.0, ""))
        quality = round((raw_quality or 0.0) * 5)
        quality_scores.append(quality)

        sect_score, _ = feedback.get("section_coverage", (0.0, ""))
        section_scores.append(sect_score or 0.0)

        len_score, _ = feedback.get("report_length", (0.0, ""))
        length_scores.append(len_score or 0.0)

        passed = quality >= FAIL_THRESHOLD
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}]  quality={quality}/5  sections={sect_score:.0%}  len={'ok' if len_score else 'SHORT'}  {q}")
        if q_comment:
            print(f"          {q_comment}")

    print()
    avg_q = sum(quality_scores) / len(quality_scores) if quality_scores else 0
    avg_s = sum(section_scores) / len(section_scores) if section_scores else 0
    q_pass = sum(1 for s in quality_scores if s >= FAIL_THRESHOLD)
    print(f"  Quality:  {q_pass}/{len(quality_scores)} passed (>= {FAIL_THRESHOLD}/5)  |  avg={avg_q:.1f}/5")
    print(f"  Sections: avg coverage={avg_s:.0%}")
    print(f"  Length:   {sum(1 for s in length_scores if s)}/{len(length_scores)} non-trivial")
    print("=" * 70)

    exp_url = getattr(results, "experiment_url", None)
    if not exp_url:
        eid = getattr(results, "experiment_id", None)
        if eid:
            exp_url = f"https://smith.langchain.com/experiments/{eid}"
    if exp_url:
        print(f"\nLangSmith experiment: {exp_url}")


if __name__ == "__main__":
    main()
