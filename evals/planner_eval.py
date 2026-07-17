"""Planner node eval — checks sub-question coverage against golden expected sections."""

from __future__ import annotations

import json
import os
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
PASS_THRESHOLD = 0.5


def _load_golden() -> list[dict]:
    rows: list[dict] = []
    with open(GOLDEN_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_planner(inputs: dict) -> dict:
    """Target function: runs planner_node on a single golden row."""
    from app.nodes.planner import planner_node

    state = {
        "question": inputs["question"],
        "user_id": "eval",
        "memories": [],
        "sub_questions": [],
        "findings": [],
        "report": "",
        "step_log": [],
    }
    result = planner_node(state)
    return {
        "sub_questions": result["sub_questions"],
        "step_log": result["step_log"],
    }


def _coverage_evaluator(run, example) -> dict:
    """LLM-as-judge: scores how well sub-questions cover expected sections."""
    sqs = run.outputs.get("sub_questions", [])
    expected = example.inputs.get("expected_sections", [])

    sqs_text = json.dumps(sqs, indent=2)
    expected_text = json.dumps(expected)

    judge_model = init_chat_model(DEFAULT_MODEL)
    prompt = (
        f"Given the sub-questions:\n{sqs_text}\n\n"
        f"and the expected coverage areas: {expected_text}\n\n"
        "Return a single number 0.0-1.0 representing how well the sub-questions "
        "cover the expected areas. 1.0 means every area is clearly addressed. "
        "Return only a number, nothing else."
    )
    ai_msg = judge_model.invoke(
        [
            SystemMessage(content="You are an eval judge. Respond with only a float."),
            HumanMessage(content=prompt),
        ]
    )
    content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)

    try:
        score = float(content.strip())
        score = max(0.0, min(1.0, score))
    except ValueError:
        score = 0.0

    return {"key": "coverage_score", "score": score}


def _count_evaluator(run, example) -> dict:
    """Programmatic check: did the planner produce 3-7 sub-questions?"""
    sqs = run.outputs.get("sub_questions", [])
    in_range = 3 <= len(sqs) <= 7
    return {"key": "count_in_range", "score": 1.0 if in_range else 0.0}


def main() -> None:
    golden = _load_golden()
    if not golden:
        print("No rows in golden.jsonl")
        sys.exit(1)

    client = Client()

    dataset_name = "planner-eval-golden"
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except Exception:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Golden dataset for planner node coverage eval",
        )
        for row in golden:
            client.create_example(
                inputs={
                    "question": row["question"],
                    "expected_sections": row["expected_sections"],
                    "min_citations": row["min_citations"],
                },
                outputs={"expected_sections": row["expected_sections"]},
                dataset_id=dataset.id,
            )

    results = evaluate(
        _run_planner,
        data=dataset_name,
        evaluators=[_coverage_evaluator, _count_evaluator],
        experiment_prefix="planner-coverage",
        description="Planner sub-question coverage vs golden expected sections",
        max_concurrency=2,
    )

    print("\n" + "=" * 70)
    print("PLANNER EVAL RESULTS")
    print("=" * 70)

    scores: list[float] = []
    for r in results:
        q = r["run"].inputs.get("question", "?")[:60]
        feedback = {f.key: f.score for f in r["evaluation_results"]["results"]}
        coverage = feedback.get("coverage_score", 0.0)
        count_ok = feedback.get("count_in_range", 0.0)
        passed = coverage >= PASS_THRESHOLD and count_ok == 1.0
        scores.append(coverage)
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}]  coverage={coverage:.2f}  count_ok={count_ok:.0f}  {q}")

    avg = sum(scores) / len(scores) if scores else 0.0
    passed_count = sum(1 for s in scores if s >= PASS_THRESHOLD)
    print(f"\nAggregate: {passed_count}/{len(scores)} passed  |  avg coverage={avg:.2f}")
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
