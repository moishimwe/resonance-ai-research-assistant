"""Guard node — validates citations in the report against allowed URLs from findings."""

from __future__ import annotations

from app.graph import ResearchState
from app.guardrails import validate_citations


def guard_node(state: ResearchState) -> dict:
    allowed_urls = {f["evidence_url"] for f in state["findings"] if f.get("evidence_url")}
    ok, bad_urls = validate_citations(state["report"], allowed_urls)

    report = state["report"]
    step_log = list(state["step_log"])

    if ok:
        step_log.append("Guard: all citations valid")
    else:
        warning = f"> WARNING: unverified citations removed: {', '.join(bad_urls)}"
        report = warning + "\n\n" + report
        step_log.append(f"Guard: flagged {len(bad_urls)} hallucinated URL(s)")

    return {"report": report, "step_log": step_log}
