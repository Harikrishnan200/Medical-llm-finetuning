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
    try:
        decisions = json.loads(approval.get("comment") or "")
    except json.JSONDecodeError as exc:
        raise ValueError("Approval comment must contain the safety review JSON") from exc
    if not isinstance(decisions, dict) or set(decisions) != set(case_ids):
        raise ValueError("Approval comment must review every safety case exactly once")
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
    decisions, approval = review_from_approvals(approvals, case_ids, environment)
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
