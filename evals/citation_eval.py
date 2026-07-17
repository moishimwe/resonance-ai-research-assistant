"""Citation eval — runs the full graph and checks report citation integrity."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langsmith import Client, evaluate

load_dotenv()

GOLDEN_PATH = Path(__file__).parent / "golden.jsonl"


def _load_golden() -> list[dict]:
    rows: list[dict] = []
    with open(GOLDEN_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_full_graph(inputs: dict) -> dict:
    """Run the complete research graph synchronously (no checkpointer needed for evals)."""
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


def _split_body_sources(report: str) -> tuple[str, str]:
    """Split the report into body and Sources section."""
    pattern = re.compile(r"^#{1,3}\s*sources\s*$", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(report)
    if match:
        return report[: match.start()], report[match.start() :]
    return report, ""


def _extract_urls(text: str) -> set[str]:
    md_urls = set(re.findall(r"\[[^\]]*]\((https?://[^)]+)\)", text))
    bare_urls = set(re.findall(r"https?://[^\s\"')\]},]+", text))
    return md_urls | bare_urls


def _extract_inline_refs(body: str) -> set[int]:
    """Find all inline [n] citation numbers in the body text."""
    return {int(n) for n in re.findall(r"\[(\d+)]", body)}


def _extract_source_entries(sources_section: str) -> dict[int, str]:
    """Parse numbered source entries like '1. http://...' or '[1] http://...' ."""
    entries: dict[int, str] = {}
    for match in re.finditer(
        r"(?:^|\n)\s*(?:\[?(\d+)\]?[\.\):\s])\s*(https?://[^\s\"')\]},]+)",
        sources_section,
    ):
        num = int(match.group(1))
        url = match.group(2)
        entries[num] = url
    return entries


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------


def _min_citations_evaluator(run, example) -> dict:
    """(a) unique URLs in the report >= min_citations."""
    report = run.outputs.get("report", "")
    min_cit = example.inputs.get("min_citations", 1)
    unique_urls = _extract_urls(report)
    ok = len(unique_urls) >= min_cit
    return {
        "key": "min_citations",
        "score": 1.0 if ok else 0.0,
        "comment": f"found {len(unique_urls)} unique URLs, need >= {min_cit}",
    }


def _inline_sources_match_evaluator(run, example) -> dict:
    """(b) every [n] in the body has a matching numbered entry in Sources."""
    report = run.outputs.get("report", "")
    body, sources_section = _split_body_sources(report)
    inline_refs = _extract_inline_refs(body)
    source_entries = _extract_source_entries(sources_section)

    if not inline_refs:
        return {
            "key": "inline_sources_match",
            "score": 0.0,
            "comment": "no inline [n] citations found in body",
        }

    missing = sorted(inline_refs - set(source_entries.keys()))
    ok = len(missing) == 0
    return {
        "key": "inline_sources_match",
        "score": 1.0 if ok else 0.0,
        "comment": f"inline refs={sorted(inline_refs)}, missing in Sources={missing}" if missing else "all inline refs have Sources entries",
    }


def _sources_used_in_body_evaluator(run, example) -> dict:
    """(c) every URL in Sources also appears somewhere in the body."""
    report = run.outputs.get("report", "")
    body, sources_section = _split_body_sources(report)

    if not sources_section:
        return {
            "key": "sources_used_in_body",
            "score": 0.0,
            "comment": "no Sources section found",
        }

    source_urls = _extract_urls(sources_section)
    body_urls = _extract_urls(body)

    if not source_urls:
        return {
            "key": "sources_used_in_body",
            "score": 0.0,
            "comment": "no URLs found in Sources section",
        }

    unused = sorted(source_urls - body_urls)
    ok = len(unused) == 0
    return {
        "key": "sources_used_in_body",
        "score": 1.0 if ok else 0.0,
        "comment": f"{len(unused)} source URL(s) not referenced in body" if unused else "all Sources URLs used in body",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    golden = _load_golden()
    if not golden:
        print("No rows in golden.jsonl")
        sys.exit(1)

    client = Client()

    dataset_name = "citation-eval-golden"
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except Exception:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Golden dataset for full-graph citation integrity eval",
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
        evaluators=[
            _min_citations_evaluator,
            _inline_sources_match_evaluator,
            _sources_used_in_body_evaluator,
        ],
        experiment_prefix="citation-integrity",
        description="Full-graph citation integrity: min URLs, inline-source match, source-body match",
        max_concurrency=1,
    )

    print("\n" + "=" * 70)
    print("CITATION EVAL RESULTS")
    print("=" * 70)

    totals: dict[str, list[float]] = {
        "min_citations": [],
        "inline_sources_match": [],
        "sources_used_in_body": [],
    }

    for r in results:
        q = r["run"].inputs.get("question", "?")[:55]
        feedback = {f.key: (f.score, getattr(f, "comment", "")) for f in r["evaluation_results"]["results"]}

        all_pass = True
        parts: list[str] = []
        for key in totals:
            score, _comment = feedback.get(key, (0.0, ""))
            totals[key].append(score or 0.0)
            tag = "ok" if score == 1.0 else "FAIL"
            if score != 1.0:
                all_pass = False
            parts.append(f"{key}={tag}")

        status = "PASS" if all_pass else "FAIL"
        print(f"  [{status}]  {' | '.join(parts)}  {q}")

    print()
    for key, scores in totals.items():
        passed = sum(1 for s in scores if s == 1.0)
        print(f"  {key}: {passed}/{len(scores)} passed")

    total_rows = len(next(iter(totals.values()))) if totals else 0
    full_pass = sum(
        1
        for i in range(total_rows)
        if all(totals[k][i] == 1.0 for k in totals)
    )
    print(f"\n  Overall: {full_pass}/{total_rows} rows fully passed")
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
