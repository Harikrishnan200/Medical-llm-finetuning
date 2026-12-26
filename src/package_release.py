"""Create the small, versioned output that GitHub retrieves from Kaggle."""

import json
import os
from pathlib import Path
import zipfile

from src.common import project_path, write_json


def main():
    run_id = os.environ.get("PIPELINE_GITHUB_RUN_ID", "")
    source_sha = os.environ.get("PIPELINE_GIT_SHA", "")
    if not (run_id.isdigit() or run_id == "local") or len(source_sha) != 40:
        raise RuntimeError("This notebook needs a GitHub run ID and source commit")
    root = project_path("artifacts")
    required = [
        root / "training/adapter/adapter_config.json",
        root / "training/adapter/adapter_model.safetensors",
        root / "training/metadata.json",
        root / "training/config.json",
        root / "training/mlflow.db",
        root / "reports/evaluation.json",
        root / "reports/safety_review.json",
        root / "reports/promotion.json",
        root / "reports/evaluation_report.md",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required release output is missing: {path}")
    metadata = json.loads((root / "training/metadata.json").read_text(encoding="utf-8"))
    if not (metadata.get("mlflow") or {}).get("registered_model_version"):
        raise RuntimeError("MLflow adapter registration did not finish")
    write_json(root / "training/run_manifest.json", {"github_run_id": run_id, "source_sha": source_sha})
    bundle = project_path("release_bundle.zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        paths = [*required, root / "training/run_manifest.json"]
        paths += sorted((root / "training/mlflow-artifacts").rglob("*"))
        paths += sorted((root / "training/adapter").rglob("*"))
        paths += sorted((root / "reports").rglob("*"))
        paths += sorted((root / "plots").rglob("*"))
        for path in sorted(set(paths)):
            if path.is_file():
                archive.write(path, path.relative_to(root.parent))
    print(f"Release bundle ready: {bundle}")


if __name__ == "__main__":
    main()
