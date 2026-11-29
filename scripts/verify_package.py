import json
import math
import sys
from pathlib import Path, PurePosixPath

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.metrics import evaluate
from models.provenance import validate_gold_provenance
from models.schema import load_manifest, read_jsonl, sha256_file, unique_object, validate_predictions


RAW_CHECKED = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local(name):
    require(isinstance(name, str) and bool(name), "Invalid package path")
    value = PurePosixPath(name)
    require(
        not value.is_absolute() and ".." not in value.parts and "\\" not in name,
        "Unsafe package path: " + name,
    )
    path = ROOT.joinpath(*value.parts)
    require(
        path.resolve().is_relative_to(ROOT) and path.is_file(), "Missing or external package file: " + name
    )
    return path


def read(name):
    return json.loads(
        local(name).read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON number: " + value)),
    )


def same(actual, expected, where):
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and actual.keys() == expected.keys(), "Object fields differ: " + where
        )
        for key in expected:
            same(actual[key], expected[key], where + "." + str(key))
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), "List differs: " + where)
        for index, value in enumerate(expected):
            same(actual[index], value, where + "[" + str(index) + "]")
    elif isinstance(expected, float):
        require(
            type(actual) in (int, float)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
            "Number differs: " + where,
        )
    else:
        require(type(actual) is type(expected) and actual == expected, "Value differs: " + where)


def raw_check(directory, rows, fallback):
    if not (ROOT / directory / "raw_results.jsonl").is_file():
        return fallback
    RAW_CHECKED.append(directory)
    expected = {row["photo_id"]: row for row in rows}
    seen = set()
    elapsed = 0.0
    with local(directory + "/raw_results.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            require(bool(line.strip()), "Blank raw result line: " + directory)
            row = json.loads(line, object_pairs_hook=unique_object)
            pid = row.get("photo_id")
            require(
                type(pid) is int and pid in expected and pid not in seen,
                "Raw result ID mismatch: " + directory,
            )
            seen.add(pid)
            require(row.get("error") is None, "Raw inference error: " + directory + ":" + str(pid))
            require(
                row.get("image_sha256")
                == (expected[pid].get("sha256") or expected[pid].get("expected_sha256")),
                "Raw image SHA mismatch: " + directory + ":" + str(pid),
            )
            require(isinstance(row.get("model_output"), dict), "Missing raw model output: " + directory)
            seconds = row.get("runtime_seconds")
            require(
                type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
                "Invalid raw runtime: " + directory,
            )
            elapsed += seconds
    require(seen == set(expected), "Incomplete raw output: " + directory)
    return elapsed


def code_check(config, label):
    hashes = config.get("code_sha256")
    require(isinstance(hashes, dict) and hashes, "Missing inference source hashes: " + label)
    for name, value in hashes.items():
        require(PurePosixPath(name).name == name, "Invalid inference source filename")
        require(
            sha256_file(local("models/" + name)) == value, "Inference source differs: " + label + ":" + name
        )


def verify():
    report = {"status": "PASS", "network_used": False, "inference_run": False, "files_written": False}
    main_path = local("data/main_manifest.csv")
    exam_path = local("data/exam/manifest.csv")
    main_rows = load_manifest(main_path)
    exam_rows = load_manifest(exam_path)
    require(
        all(Path(row["resolved_path"]).resolve().is_relative_to(ROOT) for row in main_rows + exam_rows),
        "Dataset manifest resolves outside the package",
    )
    main_ids = {row["photo_id"] for row in main_rows}
    exam_ids = {row["photo_id"] for row in exam_rows}
    require(
        len(main_ids) == len(exam_ids) == 400 and not main_ids & exam_ids,
        "Main/exam must have 400 disjoint IDs each",
    )
    require(all(row.get("source_taxon_group") for row in main_rows), "Missing main group metadata")
    gold_path = local("crowd/results/annotations.jsonl")
    validate_predictions(gold_path, main_ids)
    gold = read_jsonl(gold_path)
    groups = {row["photo_id"]: row["source_taxon_group"] for row in main_rows}
    verification = validate_gold_provenance(
        gold,
        gold_path,
        main_path,
        local("crowd/results/final_with_provenance.json"),
        local("crowd/results/audit_queue.json"),
        local("crowd/results/audit_events.json"),
    )
    selections = {
        name: read(name) for name in ("models/selection.json", "models/selection_improved_20261119.json")
    }
    for name, selection in selections.items():
        same(verification, selection["gold_verification"], name + ".gold_verification")
        require(selection.get("ready_for_exam") is True, "Selection is not ready: " + name)
        require(
            selection["gold_sha256"] == sha256_file(gold_path)
            and selection["manifest_sha256"] == sha256_file(main_path),
            "Selection source hashes differ: " + name,
        )
    report["gold"] = {
        "photos": len(gold),
        "audited_images": verification["audited_images"],
        "review_modes": verification["review_modes"],
    }
    recorded_runtime = {
        row["name"]: row["selection_runtime_seconds"]
        for row in selections["models/selection_improved_20261119.json"]["leaderboard"]
    }
    configurations = {}
    runtimes = {}
    metrics = {}
    directories = {model: "models/runs/baseline/" + model for model in ("dino", "owlv2", "qwen")}
    directories.update(
        {
            "dino_threshold_035": "models/runs/dino_threshold_035",
            "owlv2_threshold_045_20261119": "models/runs/owlv2_threshold_045_20261119",
        }
    )
    for name, directory in directories.items():
        path = local(directory + "/predictions.jsonl")
        validate_predictions(path, main_ids)
        metrics[name] = evaluate(read_jsonl(path), gold, groups)
        if name in ("dino", "owlv2", "qwen"):
            config = read(directory + "/config.json")
            require(
                set(config["parameters"]["photo_ids"]) == main_ids
                and len(config["parameters"]["photo_ids"]) == 400,
                "Baseline config IDs differ: " + name,
            )
            require(
                config["parameters"]["manifest_sha256"] == sha256_file(local("models/baseline_manifest.csv")),
                "Baseline manifest SHA differs: " + name,
            )
            code_check(config, name)
            configurations[name] = config
            runtimes[name] = raw_check(directory, main_rows, recorded_runtime[name])
        else:
            experiment = read(directory + "/experiment.json")
            model = experiment["all_other_parameters"]["model"]
            require(
                model in ("dino", "owlv2") and experiment["factor"] == "detection_score_threshold",
                "Invalid threshold experiment",
            )
            base = directories[model]
            require(
                experiment["baseline_config_sha256"] == sha256_file(local(base + "/config.json"))
                and experiment["baseline_predictions_sha256"]
                == sha256_file(local(base + "/predictions.jsonl")),
                "Threshold source hashes differ: " + name,
            )
            same(
                experiment["all_other_parameters"],
                configurations[model]["parameters"],
                name + ".baseline_parameters",
            )
            require(
                experiment["old_value"] == configurations[model]["parameters"]["threshold"]
                and experiment["old_value"] < experiment["new_value"] <= 1,
                "Invalid experiment threshold",
            )
            configurations[name] = dict(
                configurations[model],
                parameters=dict(configurations[model]["parameters"], threshold=experiment["new_value"]),
            )
            runtimes[name] = runtimes[model]
    for selection_name, selection in selections.items():
        entries = selection["leaderboard"]
        expected_names = (
            set(directories)
            if "improved" in selection_name
            else set(directories) - {"owlv2_threshold_045_20261119"}
        )
        require(
            len(entries) == len(expected_names) and {row["name"] for row in entries} == expected_names,
            "Selection run list differs: " + selection_name,
        )
        for entry in entries:
            name = entry["name"]
            config = configurations[name]
            same(metrics[name], entry["metrics"], name + ".metrics")
            same(config["parameters"], entry["parameters"], name + ".parameters")
            same(config["versions"], entry["versions"], name + ".recorded_versions")
            same(config["code_sha256"], entry["code_sha256"], name + ".code_sha256")
            require(config["model_commit"] == entry["checkpoint_commit"], "Checkpoint differs: " + name)
            same(runtimes[name], entry["selection_runtime_seconds"], name + ".runtime")
        winner = sorted(
            entries,
            key=lambda entry: (
                -metrics[entry["name"]]["overall"]["0.5"]["f1"],
                runtimes[entry["name"]],
                entry["name"],
            ),
        )[0]
        same(winner, selection["selected"], selection_name + ".selected")
    report["main_metrics"] = {name: value["overall"]["0.5"]["f1"] for name, value in metrics.items()}
    report["exams"] = {}
    pairs = (
        ("models/runs/exam_selected", "models/selection.json"),
        ("models/runs/exam_owlv2_045_20261119", "models/selection_improved_20261119.json"),
    )
    for directory, selection_name in pairs:
        config = read(directory + "/config.json")
        frozen = read(directory + "/frozen_selection.json")
        selected = selections[selection_name]["selected"]
        predictions = local(directory + "/predictions.jsonl")
        validation = validate_predictions(predictions, exam_ids)
        same(validation, frozen["validation"], directory + ".validation")
        require(
            frozen["selection_sha256"] == sha256_file(local(selection_name))
            and frozen["predictions_sha256"] == sha256_file(predictions),
            "Frozen artifact SHA differs: " + directory,
        )
        require(
            frozen["automatic_predictions_only"] is True and frozen["selected"] == selected["name"],
            "Frozen selection differs: " + directory,
        )
        params = config["parameters"]
        require(
            set(params["photo_ids"]) == exam_ids
            and len(params["photo_ids"]) == 400
            and params["manifest_sha256"] == sha256_file(exam_path),
            "Exam config manifest differs",
        )
        require(
            config["model_commit"] == params["revision"] == selected["checkpoint_commit"],
            "Exam checkpoint differs",
        )
        for key in (
            "model",
            "model_id",
            "backend",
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
            same(params.get(key), selected["parameters"].get(key), directory + "." + key)
        same(config["versions"], selected["versions"], directory + ".recorded_versions")
        same(config["code_sha256"], selected["code_sha256"], directory + ".code_sha256")
        code_check(config, directory)
        raw_check(directory, exam_rows, None)
        report["exams"][Path(directory).name] = dict(validation, sha256=sha256_file(predictions))
    state = read("docs/contest_submissions.json")
    current = "models/runs/exam_owlv2_045_20261119/predictions.jsonl"
    require(
        state.get("best_score") == state.get("max_score") == 10
        and state.get("current_exam_predictions") == current,
        "Current submission is not the completed 10/10 result",
    )
    matches = [
        row for row in state["submissions"] if row.get("submission_uuid") == state.get("best_submission_uuid")
    ]
    require(len(matches) == 1, "Best submission is missing or duplicated")
    best = matches[0]
    require(
        best.get("score") == best.get("max_score") == 10
        and best.get("verdict") == "OK"
        and best.get("file") == current
        and best.get("sha256") == sha256_file(local(current)),
        "Submission proof does not match current exam file",
    )
    report["raw_outputs"] = (
        {"checked": RAW_CHECKED}
        if RAW_CHECKED
        else {
            "checked": [],
            "note": "raw_results.jsonl not present; download raw_model_outputs.zip from the GitHub release for the full check",
        }
    )
    report["contest"] = {
        "score": 10,
        "max_score": 10,
        "submission_uuid": best["submission_uuid"],
        "verification": "saved evidence only; no network",
    }
    return report


def main():
    try:
        result = verify()
    except Exception as error:
        print(
            json.dumps(
                {
                    "status": "FAIL",
                    "error_type": type(error).__name__,
                    "error": str(error)[:1500],
                    "files_written": False,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        raise SystemExit(1)
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
