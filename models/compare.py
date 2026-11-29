import argparse
import json
from pathlib import Path

from .metrics import evaluate, runtime_summary
from .provenance import validate_gold_provenance
from .schema import load_manifest, read_jsonl, sha256_file


def comparison_entry(directory, gold, groups):
    predictions = read_jsonl(directory / "predictions.jsonl", allow_errors=True)
    metrics = evaluate(predictions, gold, groups)
    runtime = runtime_summary(directory / "raw_results.jsonl")
    if (directory / "config.json").exists():
        provenance = json.loads((directory / "config.json").read_text())
        parameters = dict(provenance["parameters"])
        selection_runtime = runtime["total_seconds"]
    else:
        experiment = json.loads((directory / "experiment.json").read_text())
        if experiment["factor"] != "detection_score_threshold":
            raise ValueError("Unrecognized experiment provenance")
        source = Path(experiment.get("baseline_relative", experiment["baseline"]))
        if not source.is_absolute():
            source = (directory / source).resolve()
        if (
            sha256_file(source / "config.json") != experiment["baseline_config_sha256"]
            or sha256_file(source / "predictions.jsonl") != experiment["baseline_predictions_sha256"]
        ):
            raise ValueError("Experiment baseline changed")
        provenance = json.loads((source / "config.json").read_text())
        parameters = dict(provenance["parameters"])
        parameters["threshold"] = experiment["new_value"]
        selection_runtime = runtime_summary(source / "raw_results.jsonl")["total_seconds"]
        runtime["shared_inference_total_seconds"] = selection_runtime
        runtime[
            "note"
        ] = "Only threshold postprocessing was rerun; tie-breaking uses baseline inference runtime"
    if set(parameters["photo_ids"]) != set(gold):
        raise ValueError("Run configuration IDs do not match gold")
    return {
        "name": directory.name,
        "directory": str(directory.resolve()),
        "model": parameters["model"],
        "metrics": metrics,
        "runtime": runtime,
        "selection_runtime_seconds": selection_runtime,
        "parameters": parameters,
        "checkpoint_commit": provenance["model_commit"],
        "versions": provenance["versions"],
        "code_sha256": provenance["code_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--gold-provenance", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--audit-events", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--group-column", default="source_taxon_group")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.gold.exists():
        parser.error(
            "Reviewed gold with disclosed provenance is not available; no leaderboard or choice was produced"
        )
    gold = read_jsonl(args.gold)
    manifest = load_manifest(args.manifest)
    if len(manifest) != 400:
        parser.error("The team comparison requires exactly 400 unique images")
    if set(gold) != {row["photo_id"] for row in manifest}:
        parser.error("Gold must cover the full team manifest exactly")
    try:
        verification = validate_gold_provenance(
            gold,
            args.gold,
            args.manifest,
            args.gold_provenance,
            args.audit_report,
            args.audit_events or args.gold_provenance.parent / "audit_events.json",
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    groups = None
    if args.group_column:
        if any(not row.get(args.group_column) for row in manifest):
            parser.error("Group metadata is incomplete")
        groups = {row["photo_id"]: row[args.group_column] for row in manifest}
    entries = [comparison_entry(directory, gold, groups) for directory in args.runs]
    if {entry["model"] for entry in entries} != {"dino", "owlv2", "qwen"}:
        parser.error("All three required models must be evaluated on the full dataset")
    entries.sort(
        key=lambda entry: (
            -entry["metrics"]["overall"]["0.5"]["f1"],
            entry["selection_runtime_seconds"],
            entry["name"],
        )
    )
    selected = entries[0]
    decision = {
        "gold_sha256": sha256_file(args.gold),
        "manifest_sha256": sha256_file(args.manifest),
        "gold_verification": verification,
        "selection_rule": "Maximum object F1@IoU0.50 on the full reviewed team dataset with disclosed provenance; lower total inference runtime breaks ties; name is a deterministic final tie-break",
        "selected": selected,
        "ready_for_exam": selected["metrics"]["overall"]["0.5"]["errors"] == 0
        and bool(selected["checkpoint_commit"]),
        "leaderboard": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "selected": selected["name"],
                "ready_for_exam": decision["ready_for_exam"],
                "f1": selected["metrics"]["overall"]["0.5"]["f1"],
            }
        )
    )


if __name__ == "__main__":
    main()
