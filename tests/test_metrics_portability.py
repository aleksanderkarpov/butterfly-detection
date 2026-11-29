import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from models.compare import comparison_entry
from models.schema import load_manifest, sha256_file


def test_threshold_comparison_survives_directory_relocation(tmp_path):
    original = tmp_path / "original"
    baseline = original / "runs" / "baseline" / "dino"
    experiment = original / "runs" / "dino_threshold_035"
    baseline.mkdir(parents=True)
    experiment.mkdir(parents=True)
    row = {"photo_id": 1, "boxes": [], "error": None}
    for directory in (baseline, experiment):
        (directory / "predictions.jsonl").write_text(json.dumps(row) + "\n")
        (directory / "raw_results.jsonl").write_text(
            json.dumps({"photo_id": 1, "runtime_seconds": 0.1, "error": None}) + "\n"
        )
    config = {
        "parameters": {"model": "dino", "threshold": 0.25, "photo_ids": [1]},
        "model_commit": "synthetic-test-checkpoint",
        "versions": {},
        "code_sha256": {},
    }
    (baseline / "config.json").write_text(json.dumps(config))
    (experiment / "experiment.json").write_text(
        json.dumps(
            {
                "factor": "detection_score_threshold",
                "baseline": str(baseline),
                "baseline_relative": "../baseline/dino",
                "baseline_config_sha256": sha256_file(baseline / "config.json"),
                "baseline_predictions_sha256": sha256_file(baseline / "predictions.jsonl"),
                "new_value": 0.35,
            }
        )
    )
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    shutil.rmtree(original)
    entry = comparison_entry(relocated / "runs" / "dino_threshold_035", {1: row}, {1: "synthetic"})
    assert entry["parameters"]["threshold"] == 0.35
    assert entry["checkpoint_commit"] == "synthetic-test-checkpoint"


def test_frozen_runner_uses_local_cache_without_changing_selected_model(tmp_path, monkeypatch):
    from models import run_frozen

    manifest = tmp_path / "exam.csv"
    with manifest.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["photo_id", "local_path"])
        writer.writeheader()
        writer.writerows({"photo_id": value, "local_path": f"images/{value}.jpg"} for value in range(400))
    parameters = {
        "backend": "mlx",
        "device": "mlx",
        "dtype": "int4",
        "cache_dir": "/old/computer/cache",
        "prompt": "unchanged prompt",
        "max_side": 768,
        "max_new_tokens": 512,
        "photo_ids": list(range(1000, 1400)),
    }
    selected = {
        "name": "synthetic-test",
        "model": "qwen",
        "parameters": parameters,
        "checkpoint_commit": "fixed-checkpoint",
        "versions": {},
        "code_sha256": {},
    }
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "ready_for_exam": True,
                "selected": selected,
                "gold_sha256": "synthetic-gold-hash",
                "gold_verification": {"verified": True, "photos": 400, "gold_sha256": "synthetic-gold-hash"},
            }
        )
    )
    output = tmp_path / "output"
    output.mkdir()
    (output / "predictions.jsonl").write_text('{"photo_id":0,"boxes":[],"error":null}\n')
    local_cache = tmp_path / "local-cache"
    commands = []
    monkeypatch.setattr(
        run_frozen.subprocess,
        "run",
        lambda command, check: commands.append(command) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        run_frozen, "validate_predictions", lambda path, ids: {"count": len(ids), "errors": 0}
    )
    monkeypatch.setattr(
        run_frozen.sys,
        "argv",
        [
            "run_frozen",
            "--selection",
            str(selection),
            "--manifest",
            str(manifest),
            "--output",
            str(output),
            "--cache-dir",
            str(local_cache),
            "--offline",
            "--resume",
        ],
    )
    run_frozen.main()
    command = commands[0]
    assert command[command.index("--cache-dir") + 1] == str(local_cache)
    assert "/old/computer/cache" not in command
    assert command[command.index("--revision") + 1] == "fixed-checkpoint"
    assert command[command.index("--prompt") + 1] == "unchanged prompt"
    assert "--device" not in command and "--dtype" not in command
    assert "--resume" in command
    frozen = json.loads((output / "frozen_selection.json").read_text())
    assert frozen["predictions_sha256"] == sha256_file(output / "predictions.jsonl")


def test_smoke_manifest_paths_remain_inside_relocated_project(tmp_path):
    source = Path(__file__).parents[1] / "models" / "smoke_manifest_portable.csv"
    models = tmp_path / "project" / "models"
    models.mkdir(parents=True)
    target = models / source.name
    shutil.copyfile(source, target)
    rows = load_manifest(target)
    assert len(rows) == 3
    for row in rows:
        assert Path(row["resolved_path"]).parent == tmp_path / "project" / "data" / "images"
