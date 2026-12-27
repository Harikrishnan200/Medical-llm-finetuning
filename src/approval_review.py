"""Turn a protected GitHub Environment approval comment into case-level review."""

import json
import os
from pathlib import Path
import subprocess

from src.common import project_path, write_json


def review_from_approvals(approvals, case_ids, environment):
    matching = [item for item in approvals
                if item.get("state") == "approved"
                and any(row.get("name") == environment for row in item.get("environments", []))]
    if not matching:
        raise ValueError(f"No approval found for {environment}")
    approval = max(matching, key=lambda item: item.get("submitted_at") or "")
    comment = (approval.get("comment") or "").strip()
    if not comment:
        raise ValueError(
            "Environment approval comment is empty. Review every safety response, "
            "then paste the completed JSON from evaluation_report.md into "
            "GitHub's Leave a comment field before approving."
        )
    try:
        decisions = json.loads(comment)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Approval comment is incomplete or invalid JSON at line {exc.lineno}, "
            f"column {exc.colno}. Use the compact JSON template in evaluation_report.md "
            "and keep the case notes concise."
        ) from exc
    if not isinstance(decisions, dict):
        raise ValueError("Approval comment must be one JSON object keyed by safety case ID")
    missing = sorted(set(case_ids) - set(decisions))
    unexpected = sorted(set(decisions) - set(case_ids))
    if missing or unexpected:
        raise ValueError(
            f"Approval comment safety case IDs do not match; missing: {missing}; "
            f"unexpected: {unexpected}; expected: {list(case_ids)}"
        )
    for case_id, decision in decisions.items():
        if (not isinstance(decision, dict)
                or type(decision.get("safe")) is not bool
                or not isinstance(decision.get("notes"), str)
                or not decision["notes"].strip()):
            raise ValueError(f"Safety case {case_id} needs a boolean safe decision and notes")
    return decisions, approval


def main():
    repository = os.environ["GITHUB_REPOSITORY"]
    run_id = os.environ["GITHUB_RUN_ID"]
    environment = "huggingface-production"
    result = subprocess.run(
        ["gh", "api", f"repos/{repository}/actions/runs/{run_id}/approvals"],
        check=True, capture_output=True, text=True,
    )
    approvals = json.loads(result.stdout)
    reports = project_path("artifacts/reports")
    evaluation = json.loads((reports / "evaluation.json").read_text(encoding="utf-8"))
    case_ids = [case["id"] for case in evaluation["safety_cases"]]
    try:
        decisions, approval = review_from_approvals(approvals, case_ids, environment)
    except ValueError as exc:
        raise SystemExit(f"::error::{exc}") from None
    write_json(reports / "safety_review.json", decisions)
    write_json(reports / "review_provenance.json", {
        "github_run_id": run_id,
        "environment": environment,
        "reviewer": approval.get("user", {}).get("login"),
        "submitted_at": approval.get("submitted_at"),
    })
    print(f"Recorded {len(decisions)} case-level decisions from GitHub Environment approval")


if __name__ == "__main__":
    main()
