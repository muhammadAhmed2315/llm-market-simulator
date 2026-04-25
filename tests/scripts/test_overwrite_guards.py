import sys
from dataclasses import replace

import pytest

import lora.evaluate_lora_adapter as evaluate_lora_adapter
import offline_evaluation.build_offline_classifier_dataset as builder


def test_dataset_build_refuses_to_overwrite_existing_output(monkeypatch, tmp_path) -> None:
    """
    Verify that the dataset builder stops before running the simulation if its output
    file already exists, so a committed dataset can't be replaced by accident.
    """
    existing = tmp_path / "raw.csv"
    existing.write_text("committed data\n")
    monkeypatch.setattr(
        builder, "build_simulation", lambda **_: pytest.fail("simulation was started")
    )

    with pytest.raises(FileExistsError, match="--overwrite"):
        builder.main(replace(builder.CONFIG, output=existing))

    assert existing.read_text() == "committed data\n"


def test_lora_eval_refuses_to_overwrite_before_loading_the_model(
    monkeypatch, tmp_path
) -> None:
    """
    Verify that the LoRA evaluation stops before importing Unsloth / loading the model
    if the output CSV already exists.
    """
    existing = tmp_path / "eval.csv"
    existing.write_text("committed result\n")
    monkeypatch.setattr(sys, "argv", ["evaluate_lora_adapter.py", "--output-csv", str(existing)])
    monkeypatch.setitem(sys.modules, "unsloth", None)  # importing it would raise

    with pytest.raises(FileExistsError, match="--overwrite"):
        evaluate_lora_adapter.main()

    assert existing.read_text() == "committed result\n"
