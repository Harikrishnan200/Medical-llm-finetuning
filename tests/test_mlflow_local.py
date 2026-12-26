"""Local MLflow release viewer tests, without installing or starting MLflow."""

import sqlite3
import os
from types import SimpleNamespace
import zipfile

import pytest

from src.mlflow_local import extract_mlflow, prepared_database


def test_kaggle_status_uses_installed_cli(tmp_path, monkeypatch):
    import src.mlflow_local as local

    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    cli = scripts / ("kaggle.exe" if os.name == "nt" else "kaggle")
    cli.touch()
    monkeypatch.setattr(local.sys, "executable", str(scripts / "python.exe"))
    monkeypatch.setenv("KAGGLE_USERNAME", "test-user")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0,
                               stdout='test-user/medical-medquad-qlora has status "KernelWorkerStatus.RUNNING"',
                               stderr="")

    monkeypatch.setattr(local.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="Kaggle notebook is RUNNING"):
        local.download_bundle()
    assert calls == [[str(cli), "kernels", "status", "test-user/medical-medquad-qlora"]]


@pytest.mark.parametrize("prefix", ["artifacts/", ""])
def test_extract_and_rebase_mlflow_bundle(tmp_path, monkeypatch, prefix):
    import src.mlflow_local as local

    monkeypatch.setattr(local, "CACHE", tmp_path / "cache")
    source_db = tmp_path / "source.db"
    with sqlite3.connect(source_db) as connection:
        connection.execute("CREATE TABLE experiments (artifact_location VARCHAR(500))")
        connection.execute("CREATE TABLE model_versions (source TEXT)")
        connection.execute("INSERT INTO experiments VALUES (?)", (
            "file:///kaggle/working/medical-project/artifacts/training/mlflow-artifacts/1",))
        connection.execute("INSERT INTO model_versions VALUES (?)", (
            "/kaggle/working/medical-project/artifacts/training/mlflow-artifacts/1/model",))

    bundle = tmp_path / "release_bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.write(source_db, prefix + "training/mlflow.db")
        archive.writestr(prefix + "training/mlflow-artifacts/1/model/MLmodel", "flavors: {}")
        archive.writestr(prefix + "training/adapter/adapter_model.safetensors", "ignored")

    database = prepared_database(bundle)
    assert database.is_file()
    assert (database.parent / "mlflow-artifacts/1/model/MLmodel").is_file()
    assert not (database.parent / "adapter").exists()
    assert prepared_database(bundle) == database
    with sqlite3.connect(database) as connection:
        uri = connection.execute("SELECT artifact_location FROM experiments").fetchone()[0]
        path = connection.execute("SELECT source FROM model_versions").fetchone()[0]
    assert uri == database.parents[2].as_uri() + "/artifacts/training/mlflow-artifacts/1"
    assert path == database.parents[2].as_posix() + "/artifacts/training/mlflow-artifacts/1/model"
    with sqlite3.connect(source_db) as connection:
        original = connection.execute("SELECT artifact_location FROM experiments").fetchone()[0]
    assert original.startswith("file:///kaggle/working/")


def test_rejects_unsafe_zip_member(tmp_path):
    bundle = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("../artifacts/training/mlflow.db", "unsafe")
    with pytest.raises(ValueError, match="Unsafe release ZIP member"):
        extract_mlflow(bundle, tmp_path / "output")
