import argparse
import json
import os
import time
from pathlib import Path

from .runners import nms
from .schema import normalize_xyxy, read_jsonl, sha256_file, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", required=True, type=float)
    args = parser.parse_args()
    baseline_config = json.loads((args.baseline / "config.json").read_text())
    parameters = baseline_config["parameters"]
    if parameters["model"] not in {"dino", "owlv2"}:
        parser.error("Threshold experiment is available for DINO or OWLv2")
    if not parameters["threshold"] < args.threshold <= 1:
        parser.error("Reusing saved selected candidates requires a strictly higher threshold <= 1")
    records = read_jsonl(args.baseline / "predictions.jsonl", allow_errors=True)
    if set(records) != set(parameters["photo_ids"]):
        parser.error("Baseline is incomplete")
    raws = [
        json.loads(line)
        for line in (args.baseline / "raw_results.jsonl").read_text().split("\n")
        if line.strip()
    ]
    if len(raws) != len(records) or {row["photo_id"] for row in raws} != set(records):
        parser.error("Raw outputs do not align with predictions")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    experiment = {
        "baseline": str(args.baseline.resolve()),
        "baseline_config_sha256": sha256_file(args.baseline / "config.json"),
        "baseline_predictions_sha256": sha256_file(args.baseline / "predictions.jsonl"),
        "factor": "detection_score_threshold",
        "old_value": parameters["threshold"],
        "new_value": args.threshold,
        "all_other_parameters": parameters,
        "method": "Reuse the same model outputs; filter candidates and rerun identical class-agnostic NMS",
        "runtime_note": "No second model inference was performed; recorded experiment runtime is postprocessing only",
        "quality_metrics": None,
        "quality_status": "Requires human-reviewed gold",
    }
    experiment["baseline_relative"] = os.path.relpath(args.baseline.resolve(), args.output.resolve())
    (args.output / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    with (args.output / "predictions.jsonl").open("w") as stream, (args.output / "raw_results.jsonl").open(
        "w"
    ) as raw_stream:
        for raw in raws:
            started = time.perf_counter()
            result = {**records[raw["photo_id"]]}
            if result.get("error") is None:
                output = raw["model_output"]
                width, height = raw["inference_size_pixels"]
                boxes, scores = [], []
                for xyxy, score in zip(output["selected_boxes_xyxy"], output["selected_scores"]):
                    if score <= args.threshold:
                        continue
                    try:
                        boxes.append(normalize_xyxy(xyxy, width, height))
                        scores.append(score)
                    except ValueError:
                        continue
                result["boxes"] = [boxes[index] for index in nms(boxes, scores, parameters["nms_threshold"])]
            validate_record(result, allow_errors=True)
            stream.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
            raw_stream.write(
                json.dumps(
                    {
                        "photo_id": result["photo_id"],
                        "runtime_seconds": time.perf_counter() - started,
                        "shared_baseline_runtime_seconds": raw["runtime_seconds"],
                        "error": result.get("error"),
                    }
                )
                + "\n"
            )
    print(json.dumps({"photos": len(records), "factor": "threshold", "threshold": args.threshold}))


if __name__ == "__main__":
    main()
