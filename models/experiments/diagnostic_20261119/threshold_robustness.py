import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from models.metrics import evaluate, maximum_matching
from models.runners import nms
from models.schema import normalize_xyxy, read_jsonl, sha256_file


def totals(rows):
    rows = list(rows)
    tp, fp, fn = (sum(row[i] for row in rows) for i in range(3))
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def percentile(values, q):
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lower = int(x)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (x - lower)


def main():
    gold_path = ROOT / "crowd/results/annotations.jsonl"
    selection_path = ROOT / "models/selection.json"
    manifest_path = ROOT / "data/main_manifest.csv"
    protected = [gold_path, selection_path, manifest_path]
    raw_paths = {model: ROOT / f"models/runs/baseline/{model}/raw_results.jsonl" for model in ("dino", "owlv2")}
    protected.extend(raw_paths.values())
    before = {str(path.relative_to(ROOT)): sha256_file(path) for path in protected}
    gold = read_jsonl(gold_path)
    ids = sorted(gold)
    with manifest_path.open() as stream:
        groups = {int(row["photo_id"]): row["source_taxon_group"] for row in csv.DictReader(stream)}
    candidates = {}
    for model, path in raw_paths.items():
        candidates[model] = {}
        with path.open() as stream:
            for line in stream:
                raw = json.loads(line)
                assert raw.get("error") is None
                width, height = raw["inference_size_pixels"]
                boxes, scores = [], []
                for xyxy, score in zip(raw["model_output"]["selected_boxes_xyxy"], raw["model_output"]["selected_scores"]):
                    try:
                        boxes.append(normalize_xyxy(xyxy, width, height))
                        scores.append(score)
                    except ValueError:
                        pass
                candidates[model][raw["photo_id"]] = boxes, scores
        assert set(candidates[model]) == set(gold)
    grids = {"owlv2": [round(x / 100, 2) for x in range(10, 61, 5)], "dino": [.25, .275, .30, .325, .35, .375, .40, .45, .50]}
    records, per_photo, predictions = {}, {}, {}
    for model, thresholds in grids.items():
        for threshold in thresholds:
            name = f"{model}_threshold_{threshold:.3f}"
            output = {}
            for pid, (boxes, scores) in candidates[model].items():
                pairs = [(box, score) for box, score in zip(boxes, scores) if score > threshold]
                selected_boxes = [row[0] for row in pairs]
                selected_scores = [row[1] for row in pairs]
                output[pid] = {"photo_id": pid, "boxes": [selected_boxes[i] for i in nms(selected_boxes, selected_scores, .5)], "error": None}
            metrics = evaluate(output, gold, groups)
            records[name] = {"model": model, "threshold": threshold, "nms_threshold": .5, "metrics": metrics}
            predictions[name] = output
            per_photo[name] = {}
            for pid in ids:
                tp = len(maximum_matching(output[pid]["boxes"], gold[pid]["boxes"], .5))
                per_photo[name][pid] = (tp, len(output[pid]["boxes"]) - tp, len(gold[pid]["boxes"]) - tp)
            assert totals(per_photo[name][pid] for pid in ids) == {key: metrics["overall"]["0.5"][key] for key in ("tp", "fp", "fn", "f1")}
    for model, threshold in (("dino", .25), ("owlv2", .10)):
        name = f"{model}_threshold_{threshold:.3f}"
        original = read_jsonl(ROOT / f"models/runs/baseline/{model}/predictions.jsonl")
        assert predictions[name] == original
    official = json.loads(selection_path.read_text())
    assert records["dino_threshold_0.350"]["metrics"]["overall"]["0.5"] == next(row["metrics"]["overall"]["0.5"] for row in official["leaderboard"] if row["name"] == "dino_threshold_035")
    strata = defaultdict(list)
    for pid in ids:
        strata[(groups[pid], bool(gold[pid]["boxes"]))].append(pid)
    folds = [[] for _ in range(5)]
    randomizer = random.Random(20261119)
    for group_ids in strata.values():
        shuffled = group_ids[:]
        randomizer.shuffle(shuffled)
        for i, pid in enumerate(shuffled):
            folds[i % 5].append(pid)
    cv = {}
    for model in ("dino", "owlv2"):
        names = [name for name, row in records.items() if row["model"] == model]
        fold_results, out_of_fold = [], []
        for i, test_ids in enumerate(folds):
            training = set(ids) - set(test_ids)
            scored = {name: totals(per_photo[name][pid] for pid in training)["f1"] for name in names}
            winner = sorted(names, key=lambda name: (-scored[name], records[name]["threshold"]))[0]
            test_counts = totals(per_photo[winner][pid] for pid in test_ids)
            out_of_fold.extend(per_photo[winner][pid] for pid in test_ids)
            fold_results.append({"fold": i, "test_size": len(test_ids), "chosen": winner, "training_f1": scored[winner], "test": test_counts})
        cv[model] = {"folds": fold_results, "pooled_out_of_fold": totals(out_of_fold)}
    baseline, candidate = "dino_threshold_0.350", "owlv2_threshold_0.450"
    randomizer = random.Random(19011)
    differences, candidate_scores = [], []
    for _ in range(2000):
        sample = [pid for group_ids in strata.values() for pid in randomizer.choices(group_ids, k=len(group_ids))]
        candidate_f1 = totals(per_photo[candidate][pid] for pid in sample)["f1"]
        baseline_f1 = totals(per_photo[baseline][pid] for pid in sample)["f1"]
        candidate_scores.append(candidate_f1)
        differences.append(candidate_f1 - baseline_f1)
    bootstrap = {"replicates": 2000, "seed": 19011, "strata": "source_taxon_group x gold nonempty, fixed counts", "candidate": candidate, "baseline": baseline, "paired_f1_difference_95_percentile_interval": [percentile(differences, .025), percentile(differences, .975)], "candidate_f1_95_percentile_interval": [percentile(candidate_scores, .025), percentile(candidate_scores, .975)], "fraction_difference_positive": sum(x > 0 for x in differences) / len(differences), "limitation": "Conditional on this fixed gold and inspected dataset; does not include label uncertainty, author/scene dependence, or model/threshold selection uncertainty."}
    prevalence = []
    positive_ids = [pid for pid in ids if gold[pid]["boxes"]]
    negative_ids = [pid for pid in ids if not gold[pid]["boxes"]]
    for positive_fraction in [.25, .50, len(positive_ids) / len(ids), .90]:
        row = {"positive_image_fraction": positive_fraction, "models": {}}
        for name in (baseline, "owlv2_threshold_0.400", candidate, "owlv2_threshold_0.500"):
            positive = totals(per_photo[name][pid] for pid in positive_ids)
            negative = totals(per_photo[name][pid] for pid in negative_ids)
            tp = positive_fraction * positive["tp"] / len(positive_ids)
            fn = positive_fraction * positive["fn"] / len(positive_ids)
            fp = positive_fraction * positive["fp"] / len(positive_ids) + (1 - positive_fraction) * negative["fp"] / len(negative_ids)
            row["models"][name] = 2 * tp / (2 * tp + fp + fn)
        prevalence.append(row)
    after = {str(path.relative_to(ROOT)): sha256_file(path) for path in protected}
    assert before == after
    ranked = sorted(records, key=lambda name: (-records[name]["metrics"]["overall"]["0.5"]["f1"], name))
    report = {"schema_version": 1, "kind": "posthoc_main_only_threshold_diagnostic_not_production_selection", "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": before, "code_sha256": sha256_file(__file__), "main_photos": len(ids), "full_gold_retained_including_uncertainty": True, "exam_images_or_predictions_read": False, "gpu_used": False, "baseline_predictions_exactly_reconstructed": True, "production_sources_unchanged": True, "hypothesis": "Higher OWLv2 confidence removes many false positives while retaining much of the baseline 336/351 true-positive recall; DINO is less tolerant of higher confidence.", "scope": "Threshold only; NMS=0.5, all prompts, weights and image processing fixed. Reuses saved pre-NMS selected candidates, so thresholds never fall below the source baseline.", "leaderboard": [{"name": name, **records[name]} for name in ranked], "cross_validation": {"kind": "five-fold internal stratified threshold selection", "seed": 20261119, "fold_photo_ids": folds, "results": cv, "limitation": "Posthoc internal diagnostic after inspection of all 400 main labels; not an untouched external test. Nearby scenes/authors are not grouped."}, "paired_bootstrap": bootstrap, "class_prevalence_sensitivity": {"method": "Reweight observed positive-image and empty-image rates without using exam data; within-class difficulty held fixed.", "scenarios": prevalence}, "recommended_candidate": candidate, "recommendation_reason": "Large improvement versus submitted DINO.35, broad OWLv2 .40-.50 plateau, and unchanged inference/one-factor workflow. Confirm frozen parameters and validate automatic exam output before any new submission."}
    output = Path(__file__).with_name("threshold_robustness.json")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for name in (baseline, "owlv2_threshold_0.400", candidate, "owlv2_threshold_0.500"):
        print(name, records[name]["metrics"]["overall"])
    print("CV", json.dumps(cv))
    print("BOOTSTRAP", json.dumps(bootstrap))
    print("PREVALENCE", json.dumps(prevalence))
    print("REPORT", output, sha256_file(output))


if __name__ == "__main__":
    main()
