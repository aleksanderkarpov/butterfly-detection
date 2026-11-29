import argparse
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

from .schema import load_manifest, sha256_file, validate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/cache"))
    args = parser.parse_args()
    decision = json.loads(args.selection.read_text())
    if not decision.get("ready_for_exam"):
        parser.error("Selected configuration has unresolved errors or no pinned checkpoint")
    verification = decision.get("gold_verification", {})
    if (
        verification.get("verified") is not True
        or verification.get("photos") != 400
        or verification.get("gold_sha256") != decision.get("gold_sha256")
    ):
        parser.error("Selection lacks verified full human gold provenance")
    selected = decision["selected"]
    for package, expected in selected["versions"].items():
        if importlib.metadata.version(package) != expected:
            parser.error(
                "Package versions differ from the selected run; recreate its environment before exam"
            )
    for filename, expected in selected["code_sha256"].items():
        if sha256_file(Path(__file__).with_name(filename)) != expected:
            parser.error(
                "Inference source changed after evaluation; reevaluate the modified code before exam"
            )
    rows = load_manifest(args.manifest)
    if len(rows) != 400:
        parser.error("Official exam must contain exactly 400 unique photo IDs")
    parameters = selected["parameters"]
    if len(set(parameters.get("photo_ids", []))) != 400:
        parser.error("Selected comparison did not cover 400 team photo IDs")
    if {row["photo_id"] for row in rows} & set(parameters["photo_ids"]):
        parser.error("Official exam and team comparison photo IDs must be disjoint")
    command = [
        sys.executable,
        "-m",
        "models.run",
        "--model",
        selected["model"],
        "--manifest",
        str(args.manifest),
        "--output",
        str(args.output),
        "--revision",
        selected["checkpoint_commit"],
    ]
    command.extend(["--cache-dir", str(args.cache_dir)])
    if parameters.get("backend") == "mlx":
        command.extend(["--backend", "mlx"])
    for key in (
        "device",
        "dtype",
        "threshold",
        "text_threshold",
        "nms_threshold",
        "prompt",
        "max_side",
        "max_new_tokens",
        "seed",
        "threads",
    ):
        if parameters.get("backend") == "mlx" and key in ("device", "dtype"):
            continue
        if parameters.get(key) is not None:
            command.extend(["--" + key.replace("_", "-"), str(parameters[key])])
    if args.offline:
        command.append("--offline")
    if args.resume:
        command.append("--resume")
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
    validation = validate_predictions(args.output / "predictions.jsonl", [row["photo_id"] for row in rows])
    (args.output / "frozen_selection.json").write_text(
        json.dumps(
            {
                "selection_path": str(args.selection.resolve()),
                "selection_sha256": sha256_file(args.selection),
                "selected": selected["name"],
                "cache_dir": str(args.cache_dir.resolve()),
                "validation": validation,
                "predictions_sha256": sha256_file(args.output / "predictions.jsonl"),
                "automatic_predictions_only": True,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(validation))


if __name__ == "__main__":
    main()
