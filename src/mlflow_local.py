"""Open a downloaded Kaggle MLflow run in a local browser."""

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import webbrowser
import zipfile


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".mlflow-local"


def latest_local_bundle():
    candidates = []
    for folder in (ROOT, Path.home() / "Downloads"):
        for pattern in ("release_bundle*.zip", "medquad-release*.zip"):
            candidates.extend(folder.glob(pattern))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def download_bundle():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    username = os.environ.get("KAGGLE_USERNAME")
    if not username:
        raise RuntimeError("Set KAGGLE_USERNAME in .env or pass --bundle with a downloaded ZIP")
    kernel = f"{username}/medical-medquad-qlora"
    executable = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    if not executable.is_file():
        raise RuntimeError("Kaggle CLI is missing from the MLflow environment")
    command = [str(executable), "kernels"]
    result = subprocess.run([*command, "status", kernel], capture_output=True, text=True)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        key = os.environ.get("KAGGLE_KEY")
        if key:
            detail = detail.replace(key, "[REDACTED]")
        raise RuntimeError(f"Kaggle status request failed: {detail[:500]}")
    status = re.search(r"KernelWorkerStatus\.([A-Z_]+)", result.stdout, re.I)
    if not status:
        raise RuntimeError(f"Could not read Kaggle status: {result.stdout.strip()[:500]}")
    if status.group(1).upper() != "COMPLETE":
        raise RuntimeError(f"Kaggle notebook is {status.group(1).upper()}. Wait for COMPLETE or pass --bundle with a completed release ZIP")
    folder = CACHE / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([*command, "output", kernel, "-p", str(folder),
                    "--file-pattern", r"release_bundle\.zip$", "-o"], check=True)
    bundles = list(folder.rglob("release_bundle.zip"))
    if len(bundles) != 1:
        raise RuntimeError("Expected one release_bundle.zip from Kaggle")
    return bundles[0]


def rebase_sqlite(database, local_root):
    """Rewrite Kaggle-local file URIs in a copied SQLite database."""
    old_uri = "file:///kaggle/working/medical-project"
    old_path = "/kaggle/working/medical-project"
    new_uri = local_root.resolve().as_uri()
    new_path = local_root.resolve().as_posix()
    with sqlite3.connect(database) as connection:
        tables = [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            quoted_table = '"' + table.replace('"', '""') + '"'
            for _, column, kind, *_ in connection.execute(f"PRAGMA table_info({quoted_table})"):
                kind = (kind or "").upper()
                if kind and not any(name in kind for name in ("TEXT", "CHAR", "CLOB", "STRING")):
                    continue
                quoted_column = '"' + column.replace('"', '""') + '"'
                connection.execute(
                    f"UPDATE {quoted_table} SET {quoted_column} = "
                    f"REPLACE(REPLACE({quoted_column}, ?, ?), ?, ?) "
                    f"WHERE INSTR({quoted_column}, ?) > 0",
                    (old_uri, new_uri, old_path, new_path, old_path),
                )


def extract_mlflow(bundle, destination):
    """Extract only MLflow's database and artifacts from either release ZIP layout."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(bundle) as archive:
        for member in archive.infolist():
            name = member.filename
            parts = PurePosixPath(name).parts
            if (not parts or name.startswith("/") or "\\" in name or ".." in parts
                    or ":" in parts[0] or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe release ZIP member: {name}")
            if parts[0] == "artifacts":
                relative = Path(*parts)
            elif parts[0] == "training":
                relative = Path("artifacts", *parts)
            else:
                continue
            db_name = Path("artifacts/training/mlflow.db")
            store = Path("artifacts/training/mlflow-artifacts")
            if relative != db_name and not relative.is_relative_to(store):
                continue
            if member.is_dir():
                continue
            target = (destination / relative).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe release ZIP member: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    database = destination / "artifacts/training/mlflow.db"
    if not database.is_file():
        raise FileNotFoundError("The ZIP does not contain artifacts/training/mlflow.db")
    if not any((destination / "artifacts/training/mlflow-artifacts").rglob("MLmodel")):
        raise FileNotFoundError("The ZIP does not contain the registered MLflow model")
    rebase_sqlite(database, destination)
    return database


def prepared_database(bundle):
    with Path(bundle).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
    directory = CACHE / digest
    database = directory / "artifacts/training/mlflow.db"
    if (directory / ".ready").is_file() and database.is_file():
        return database
    if directory.exists():
        if not directory.resolve().is_relative_to(CACHE.resolve()):
            raise ValueError("Invalid MLflow cache path")
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    try:
        extract_mlflow(bundle, directory)
        (directory / ".ready").write_text(str(Path(bundle).resolve()), encoding="utf-8")
    except Exception:
        shutil.rmtree(directory)
        raise
    return database


def open_ui(database, port):
    executable = Path(sys.executable).with_name("mlflow.exe" if os.name == "nt" else "mlflow")
    if not executable.is_file():
        raise RuntimeError("MLflow is not installed in this Python environment; run .\\mlflow.cmd")
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use; try --port {port + 1}")
    uri = "sqlite:///" + Path(database).resolve().as_posix()
    process = subprocess.Popen([str(executable), "ui", "--backend-store-uri", uri,
                                "--host", "127.0.0.1", "--port", str(port)])
    address = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            if process.poll() is not None:
                raise RuntimeError("MLflow exited before opening the UI")
            with socket.socket() as connection:
                if connection.connect_ex(("127.0.0.1", port)) == 0:
                    print(f"MLflow UI: {address}")
                    webbrowser.open(address)
                    process.wait()
                    return
            time.sleep(0.5)
        raise TimeoutError("MLflow UI did not start within 30 seconds")
    except KeyboardInterrupt:
        if process.poll() is None:
            process.terminate()
        print("MLflow UI stopped")
    except (TimeoutError, RuntimeError):
        if process.poll() is None:
            process.terminate()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Kaggle release_bundle.zip or GitHub medquad-release.zip")
    parser.add_argument("--refresh", action="store_true", help="Download the latest complete Kaggle output")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.bundle and args.refresh:
        parser.error("Use either --bundle or --refresh")
    bundle = args.bundle or (download_bundle() if args.refresh else latest_local_bundle())
    if bundle is None:
        cached = sorted(CACHE.glob("*/.ready"), key=lambda path: path.stat().st_mtime)
        if cached:
            database = cached[-1].parent / "artifacts/training/mlflow.db"
        else:
            bundle = download_bundle()
    if bundle is not None:
        if not Path(bundle).is_file():
            raise FileNotFoundError(bundle)
        database = prepared_database(bundle)
    print(f"Using MLflow database: {database}")
    open_ui(database, args.port)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"MLflow launcher: {exc}", file=sys.stderr)
        sys.exit(1)
