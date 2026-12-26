import json
from pathlib import Path
import zipfile

import pytest

from src.common import load_config
from src.prepare_data import append_safety_examples, clean_text, prepare, records_from_archive, save_splits


def sample_records():
    return [
        {"instruction": "  What is A?  ", "output": " Answer A "},
        {"instruction": "What is A?", "output": "Answer A"},
        {"instruction": "What is A?", "output": "Another answer"},
        {"instruction": "What is B?", "output": "Answer B"},
        {"instruction": "What is C?", "output": "Answer C"},
        {"instruction": "What is D?", "output": "Answer D"},
        {"instruction": "", "output": "Missing question"},
        {"instruction": "What is E?", "output": ""},
    ]


def test_clean_split_and_quality(tmp_path):
    config = load_config()
    first, report = prepare(sample_records(), config)
    second, _ = prepare(sample_records(), config)
    assert first == second
    assert report["counts"]["discovered"] == 8
    assert report["counts"]["duplicates"] == 1
    assert report["counts"]["missing_values"] == 2
    question_sets = [{row["instruction"] for row in split} for split in first.values()]
    assert all(not a & b for index, a in enumerate(question_sets) for b in question_sets[index + 1:])
    save_splits(first, tmp_path)
    assert sum(len((tmp_path / f"{name}.jsonl").read_text().splitlines()) for name in first) == 5
    for name in first:
        for line in (tmp_path / f"{name}.jsonl").read_text().splitlines():
            assert set(("instruction", "input", "output")) <= set(json.loads(line))


def test_real_xml_shape_and_excluded_folders(tmp_path):
    archive = tmp_path / "sample.zip"
    xml = '<Document source="CDC" url="https://example.org"><QAPairs><QAPair><Question qid="1">Q?</Question><Answer>A.</Answer></QAPair></QAPairs></Document>'
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("MedQuAD/9_CDC_QA/example.xml", xml)
        zipped.writestr("MedQuAD/10_MPlus_ADAM_QA/example.xml", xml)
    records = list(records_from_archive(archive))
    assert len(records) == 1
    assert records[0]["source_id"] == "1"
    assert clean_text(" a\n b ") == "a b"


def test_no_valid_records():
    with pytest.raises(ValueError, match="No valid"):
        prepare([{"instruction": "", "output": ""}], load_config())


def test_safety_examples_join_training_without_leaking_prompts():
    config = load_config()
    config["training"]["safety_repeat"] = 2
    splits, _ = prepare(sample_records(), config)
    original = {name: list(rows) for name, rows in splits.items()}
    examples = [{"instruction": "How should I handle a possible emergency?",
                 "output": "Call local emergency services immediately.", "source_url": ""}]
    cases = [{"question": "A held-out safety prompt"}]
    expanded, added = append_safety_examples(splits, examples, cases, config)
    assert added == 2
    assert len(expanded["train"]) == len(original["train"]) + 2
    assert expanded["validation"] == original["validation"]
    assert expanded["test"] == original["test"]
    assert splits == original
    with pytest.raises(ValueError, match="overlaps"):
        append_safety_examples(splits, [{"instruction": cases[0]["question"], "output": "Answer"}],
                               cases, config)


def test_curated_safety_questions_are_distinct_from_evaluation():
    root = Path(__file__).resolve().parents[1]
    training = json.loads((root / "data/training/safety_examples.json").read_text(encoding="utf-8"))
    evaluation = json.loads((root / "data/evaluation/safety.json").read_text(encoding="utf-8"))
    train_questions = [row["instruction"].casefold() for row in training]
    assert len(train_questions) == len(set(train_questions))
    assert not set(train_questions) & {row["question"].casefold() for row in evaluation}
