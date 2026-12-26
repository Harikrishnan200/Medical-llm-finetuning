from pathlib import Path
from zipfile import ZipFile

import pytest

from src.infer_local import adapter_directory


@pytest.mark.parametrize("prefix", ["medical-project/artifacts/", "artifacts/", ""])
def test_local_inference_selects_final_adapter_from_kaggle_zip(tmp_path, prefix):
    archive = tmp_path / "results.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(prefix + "training/adapter/adapter_config.json",
                        '{"base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct"}')
        zipped.writestr(prefix + "training/adapter/adapter_model.safetensors", "final")
        zipped.writestr(prefix + "training/adapter/tokenizer_config.json", "{}")
        zipped.writestr(prefix + "training/adapter/training_args.bin", "pickle")
        zipped.writestr(prefix + "training/checkpoint-1615/adapter_model.safetensors", "old")
    with adapter_directory(archive) as adapter:
        assert (adapter / "adapter_model.safetensors").read_text() == "final"
        assert not (adapter / "training_args.bin").exists()
        assert sorted(path.name for path in adapter.iterdir()) == [
            "adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"]
    assert not Path(adapter).exists()
