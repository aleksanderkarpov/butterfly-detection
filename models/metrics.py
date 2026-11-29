import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .schema import load_manifest, read_jsonl


def iou(a, b):
    width = max(0.0, min(a["left"] + a["width"], b["left"] + b["width"]) - max(a["left"], b["left"]))
    height = max(0.0, min(a["top"] + a["height"], b["top"] + b["height"]) - max(a["top"], b["top"]))
    intersection = width * height
    union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
    return intersection / union if union else 0.0


def maximum_matching(predictions, gold, threshold=0.5):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    edges = []
    for prediction in predictions:
        scores = [(iou(prediction, target), index) for index, target in enumerate(gold)]
        edges.append([index for score, index in sorted(scores, reverse=True) if score >= threshold])
    assigned = {}

    def augment(source, visited):
        for target in edges[source]:
            if target in visited:
                continue
            visited.add(target)
            if target not in assigned or augment(assigned[target], visited):
                assigned[target] = source
                return True
        return False

    for source in range(len(predictions)):
        augment(source, set())
    return sorted((source, target) for target, source in assigned.items())


def summarize(predictions, gold, ids, threshold):
    tp = fp = fn = errors = empty = fp_empty = empty_with_fp = 0
    for photo_id in ids:
        prediction, target = predictions[photo_id], gold[photo_id]
        boxes = prediction["boxes"]
        matched = len(maximum_matching(boxes, target["boxes"], threshold))
        tp += matched
        fp += len(boxes) - matched
        fn += len(target["boxes"]) - matched
        errors += prediction.get("error") is not None
        if not target["boxes"]:
            empty += 1
            fp_empty += len(boxes)
            empty_with_fp += bool(boxes)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"iou_threshold": threshold, "photos": len(ids), "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, "errors": errors, "empty_images": empty, "false_positives_on_empty": fp_empty, "empty_images_with_false_positives": empty_with_fp, "empty_image_false_positive_rate": empty_with_fp / empty if empty else None}


def evaluate(predictions, gold, groups=None):
    if not gold:
        raise ValueError("Human-reviewed gold is empty; quality scores cannot be computed")
    if predictions.keys() != gold.keys():
        raise ValueError("Predictions and human-reviewed gold must contain exactly the same IDs")
    ids = list(gold)
    report = {"overall": {str(t): summarize(predictions, gold, ids, t) for t in (0.5, 0.75)}, "matching": "maximum-cardinality bipartite matching independently per image", "zero_division": 0.0, "failures": "Failed images count as empty predictions and retain their false negatives"}
    if groups is not None:
        if set(groups) != set(ids):
            raise ValueError("Group metadata must cover exactly the evaluated image IDs")
        grouped = defaultdict(list)
        for photo_id, group in groups.items():
            grouped[str(group)].append(photo_id)
        report["groups"] = {group: {str(t): summarize(predictions, gold, group_ids, t) for t in (0.5, 0.75)} for group, group_ids in sorted(grouped.items())}
    return report


def runtime_summary(raw_path):
    rows = [json.loads(line) for line in Path(raw_path).read_text().split("\n") if line.strip()]
    times = [row["runtime_seconds"] for row in rows]
    return {"photos": len(rows), "errors": sum(row.get("error") is not None for row in rows), "total_seconds": sum(times), "mean_seconds": statistics.mean(times) if times else None, "median_seconds": statistics.median(times) if times else None, "max_seconds": max(times) if times else None, "includes": "image decoding, preprocessing, inference and postprocessing; excludes model load"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--group-column")
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if not args.gold.exists():
        parser.error("Human-reviewed gold is not available; no quality score was produced")
    groups = None
    if args.group_column:
        if not args.manifest:
            parser.error("--group-column requires --manifest")
        rows = load_manifest(args.manifest)
        if any(args.group_column not in row or not row[args.group_column] for row in rows):
            parser.error("Group column contains missing values")
        groups = {row["photo_id"]: row[args.group_column] for row in rows}
    result = evaluate(read_jsonl(args.predictions, allow_errors=True), read_jsonl(args.gold), groups)
    if args.raw:
        result["runtime"] = runtime_summary(args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
