import json

import pytest

from models.metrics import evaluate, iou, maximum_matching
from models.schema import normalize_xyxy, validate_predictions


def box(x=0.0, width=0.5):
    return {"left": x, "top": 0.0, "width": width, "height": 0.5}


def record(photo_id, boxes, error=None):
    return {"photo_id": photo_id, "boxes": boxes, "error": error}


def test_maximum_matching_repairs_greedy_failure():
    gold = [box(0.0, 0.4), box(0.2, 0.4)]
    predictions = [box(0.03, 0.5), box(0.0, 0.3)]
    pairs = maximum_matching(predictions, gold, 0.5)
    assert pairs == [(0, 1), (1, 0)]


def test_duplicate_prediction_is_false_positive():
    p = {1: record(1, [box(), box()])}
    g = {1: record(1, [box()])}
    result = evaluate(p, g)["overall"]["0.5"]
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["f1"] == pytest.approx(2 / 3)


def test_failed_images_not_dropped_and_empty_false_positives_counted():
    p = {1: record(1, [], "inference failed"), 2: record(2, [box()]), 3: record(3, [])}
    g = {1: record(1, [box()]), 2: record(2, []), 3: record(3, [])}
    result = evaluate(p, g, {1: "positive", 2: "empty", 3: "empty"})
    overall = result["overall"]["0.5"]
    assert (overall["fn"], overall["fp"], overall["errors"]) == (1, 1, 1)
    assert overall["empty_image_false_positive_rate"] == 0.5
    assert result["groups"]["positive"]["0.75"]["fn"] == 1


def test_empty_gold_dataset_fails_instead_of_fabricating_score():
    with pytest.raises(ValueError, match="gold is empty"):
        evaluate({}, {})


def test_iou_boundary_and_coordinate_conversion():
    converted = normalize_xyxy([10, 20, 60, 70], 100, 100)
    assert converted == pytest.approx({"left": 0.1, "top": 0.2, "width": 0.5, "height": 0.5})
    assert iou(box(), box(0.5)) == 0
    assert len(maximum_matching([box(0.0, 0.25)], [box()], 0.5)) == 1
    assert not maximum_matching([box(0.0, 0.25)], [box()], 0.75)


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "error", "nonfinite", "outside", "bool_id"])
def test_contest_validator_rejects_invalid_predictions(tmp_path, mutation):
    rows = [record(1, [box()]), record(2, [])]
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "missing":
        rows.pop()
    elif mutation == "error":
        rows[1]["error"] = "model crashed"
    elif mutation == "nonfinite":
        rows[0]["boxes"][0]["left"] = float("nan")
    elif mutation == "outside":
        rows[0]["boxes"][0]["left"] = 0.8
    elif mutation == "bool_id":
        rows[0]["photo_id"] = True
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        validate_predictions(path, [1, 2], expected_count=2)


def test_contest_validator_size_and_valid_empty_boxes(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(record(1, [])) + "\n")
    assert validate_predictions(path, [1], expected_count=1)["errors"] == 0
    with pytest.raises(ValueError, match="exceeds"):
        validate_predictions(path, [1], expected_count=1, max_bytes=1)


def test_duplicate_json_keys_and_extra_fields_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"photo_id":1,"photo_id":2,"boxes":[]}\n')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        validate_predictions(path, [2], expected_count=1)
    path.write_text('{"photo_id":1,"boxes":[],"score":0.5}\n')
    with pytest.raises(ValueError, match="Unexpected prediction fields"):
        validate_predictions(path, [1], expected_count=1)


def test_qwen_parser_empty_and_invalid_coordinates():
    from models.runners import parse_qwen

    assert parse_qwen("[]") == []
    assert parse_qwen('[{"bbox_2d":[0,0,1000,1000],"label":"adult moth"}]') == [
        {"left": 0.0, "top": 0.0, "width": 1.0, "height": 1.0}
    ]
    assert parse_qwen('[{"bbox_2d":[100,200,400,700]}]')[0] == pytest.approx(
        {"left": 0.1, "top": 0.2, "width": 0.3, "height": 0.5}
    )
    for value in [
        '{"boxes":[]}',
        '[{"bbox_2d":[0,0,1001,900]}]',
        '[{"bbox_2d":[400,0,100,900]}]',
        "There are no butterflies.",
    ]:
        with pytest.raises((ValueError, TypeError)):
            parse_qwen(value)
