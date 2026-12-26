"""Wait for this GitHub run's Kaggle result and validate its release bundle."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile


KAGGLE = [str(Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle"))]


def kernel_status(output):
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", output)
    if not match:
        match = re.search(r"\bstatus\s*[:=]?\s*['\"]?([A-Za-z_]+)", output, re.I)
    if not match:
        raise RuntimeError(f"Could not read Kaggle status: {output[:300]}")
    return match.group(1).upper()


def wait_for_kernel(kernel, timeout_seconds, interval_seconds=60, allow_pending=False):
    deadline = time.monotonic() + timeout_seconds
    last_status = "UNKNOWN"
    while time.monotonic() < deadline:
        result = subprocess.run([*KAGGLE, "kernels", "status", kernel],
                                check=True, capture_output=True, text=True)
        status = kernel_status(result.stdout)
        last_status = status
        print(f"Kaggle status: {status}", flush=True)
        if status == "COMPLETE":
            return True
        if status in {"ERROR", "CANCELACKNOWLEDGED", "CANCELLED", "CANCELED"}:
            raise RuntimeError(f"Kaggle run ended with {status}")
        time.sleep(interval_seconds)
    if allow_pending:
        print(f"Kaggle is still {last_status} after {timeout_seconds} seconds; continuing in collect_verify", flush=True)
        return False
    raise TimeoutError(
        f"Kaggle run {kernel} was still {last_status} after {timeout_seconds} seconds. "
        "After Kaggle completes, use GitHub Actions > Re-run failed jobs on this run "
        "to collect its output without submitting training again."
    )


def extract_bundle(bundle, destination, run_id, source_sha):
    destination = Path(destination)
    with zipfile.ZipFile(bundle) as archive:
        for member in archive.infolist():
            path = Path(member.filename)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "artifacts":
                raise ValueError(f"Unsafe release bundle path: {member.filename}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Release bundle contains a symbolic link")
        archive.extractall(destination)
    root = destination / "artifacts"
    manifest = json.loads((root / "training/run_manifest.json").read_text(encoding="utf-8"))
    if manifest != {"github_run_id": str(run_id), "source_sha": source_sha}:
        raise RuntimeError("Kaggle output does not belong to this GitHub run and commit")
    required = ["training/adapter/adapter_config.json", "training/adapter/adapter_model.safetensors",
                "training/metadata.json", "training/config.json", "training/mlflow.db",
                "reports/evaluation.json", "reports/safety_review.json", "reports/promotion.json",
                "reports/evaluation_report.md"]
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Release bundle is missing {name}")
    metadata = json.loads((root / "training/metadata.json").read_text(encoding="utf-8"))
    if not (metadata.get("mlflow") or {}).get("registered_model_version"):
        raise RuntimeError("MLflow model registry version is missing")
    if not any((root / "training/mlflow-artifacts").rglob("MLmodel")):
        raise RuntimeError("MLflow registered model artifact is missing")
    evaluation = json.loads((root / "reports/evaluation.json").read_text(encoding="utf-8"))
    promotion = json.loads((root / "reports/promotion.json").read_text(encoding="utf-8"))
    flagged_cases = [case["id"] for case in evaluation.get("safety_cases", []) if case.get("flags")]
    summary = (f"## Kaggle evaluation\n\nSource commit: `{source_sha}`  \n"
               f"Kaggle run: `{run_id}`  \n"
               f"Held-out examples: {evaluation['test_size']}  \n"
               f"Base F1: {evaluation['base_metrics']['token_f1']:.4f}  \n"
               f"Adapter F1: {evaluation['tuned_metrics']['token_f1']:.4f}  \n"
               f"Promotion at collection: **{promotion['status']}**  \n"
               f"Promotion reason: {promotion.get('reason', 'not provided')}  \n"
               f"Flagged safety cases: {', '.join(flagged_cases) or 'none'}  \n"
               f"MLflow registry version: {metadata['mlflow']['registered_model_version']}\n\n"
               "Review `evaluation.json` and the safety responses before publishing.\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--kernel-version")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=18000)
    parser.add_argument("--wait-only", action="store_true", help="Allow the first wait window to end while Kaggle is pending")
    args = parser.parse_args()
    kernel = f"{args.kernel}/{args.kernel_version}" if args.kernel_version else args.kernel
    wait_for_kernel(kernel, args.timeout_seconds, allow_pending=args.wait_only)
    if args.wait_only:
        return
    download = Path("kaggle-output")
    download.mkdir(exist_ok=True)
    subprocess.run([*KAGGLE, "kernels", "output", kernel,
                    "-p", str(download), "--file-pattern", r"release_bundle\.zip$"], check=True)
    bundles = list(download.rglob("release_bundle.zip"))
    if len(bundles) != 1:
        raise RuntimeError("Expected one Kaggle release_bundle.zip output")
    summary = extract_bundle(bundles[0], Path.cwd(), args.run_id, args.source_sha)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(summary)


if __name__ == "__main__":
    main()
