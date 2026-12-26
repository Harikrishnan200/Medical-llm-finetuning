"""Ask one question using the saved Kaggle LoRA adapter on a local CUDA GPU."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

from src.train import SYSTEM


ADAPTER_FILES = {
    "adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "vocab.json", "merges.txt",
}


def extract_adapter(archive_path, destination):
    """Extract only the final adapter and tokenizer, never a checkpoint or pickle."""
    with ZipFile(archive_path) as archive:
        configs = [name for name in archive.namelist()
                   if name.endswith(("artifacts/training/adapter/adapter_config.json",
                                     "training/adapter/adapter_config.json"))]
        if len(configs) != 1:
            raise ValueError("ZIP must contain exactly one final training/adapter directory")
        prefix = configs[0].removesuffix("adapter_config.json")
        members = {PurePosixPath(name.removeprefix(prefix)).name: name
                   for name in archive.namelist()
                   if name.startswith(prefix) and name.removeprefix(prefix) in ADAPTER_FILES}
        missing = {"adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"} - members.keys()
        if missing:
            raise ValueError(f"Final adapter is incomplete: {sorted(missing)}")
        destination.mkdir(parents=True, exist_ok=True)
        for filename, member in members.items():
            with archive.open(member) as source, (destination / filename).open("wb") as target:
                shutil.copyfileobj(source, target)
    return destination


@contextmanager
def adapter_directory(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        if not (path / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"No adapter_model.safetensors in {path}")
        yield path
    elif path.is_file() and path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="medquad-infer-") as temporary:
            yield extract_adapter(path, Path(temporary) / "adapter")
    else:
        raise FileNotFoundError(f"Adapter directory or Kaggle output ZIP not found: {path}")


def answer(model, tokenizer, question, max_new_tokens):
    import torch
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0, tokens.shape[-1]:], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True,
        help="Kaggle release ZIP, GitHub artifact ZIP, or extracted adapter directory")
    parser.add_argument("--question", default="What is asthma?")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--compare-base", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this 4-bit local test")
    with adapter_directory(args.adapter) as adapter:
        config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        model_name = config["base_model_name_or_path"]
        tokenizer = AutoTokenizer.from_pretrained(adapter)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quantization, device_map={"": 0}, dtype=torch.float16)
        model = PeftModel.from_pretrained(base, adapter)
        model.eval()
        if args.compare_base:
            with model.disable_adapter():
                print("Base:", answer(model, tokenizer, args.question, args.max_new_tokens))
        print("Adapter:", answer(model, tokenizer, args.question, args.max_new_tokens))


if __name__ == "__main__":
    main()
