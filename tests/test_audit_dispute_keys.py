import json
from pathlib import Path

import pytest

from scripts.make_audit_queue import dispute_provenance


def test_reserved_pool_keys_are_not_main_items(tmp_path):
    path = tmp_path / "events.json"
    path.write_text(
        json.dumps(
            [
                {"id": 1, "kind": "reservation", "data": {"key": "bbox:exam"}},
                {
                    "id": 2,
                    "kind": "manual_adjudication",
                    "data": {"key": "bbox:123:0", "method": "assistant"},
                },
            ]
        )
    )
    linked, ignored, count = dispute_provenance(path, {123})
    assert count == 2 and not ignored and linked[123][0]["event_id"] == 2


@pytest.mark.parametrize("key", ["bbox:exam", "bbox:123:broken", "bbox:999:0"])
def test_mandatory_bbox_references_remain_strict(tmp_path, key):
    path = tmp_path / "events.json"
    path.write_text(json.dumps([{"id": 1, "kind": "manual_adjudication", "data": {"key": key}}]))
    with pytest.raises(ValueError):
        dispute_provenance(path, {123})


def test_assisted_events_are_mandatory_without_claiming_human_review(tmp_path):
    path = tmp_path / "events.json"
    events = [
        {
            "id": number,
            "kind": kind,
            "data": {"key": "bbox:123:2", "method": "assistant", "independent_human_verification": False},
        }
        for number, kind in enumerate(("assisted_adjudication", "assisted_review_imported"), 1)
    ]
    path.write_text(json.dumps(events))
    linked, ignored, count = dispute_provenance(path, {123})
    assert count == 2 and not ignored
    assert [row["kind"] for row in linked[123]] == ["assisted_adjudication", "assisted_review_imported"]
    assert all(row["data"]["independent_human_verification"] is False for row in linked[123])


def test_all_images_queue_is_explicitly_pending_for_all400(tmp_path, monkeypatch):
    from scripts.make_audit_queue import main

    manifest = tmp_path / "main.csv"
    manifest.write_text("photo_id,local_path\n" + "".join(f"{pid},{pid}.jpg\n" for pid in range(400)))
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text(
        "".join(json.dumps({"photo_id": pid, "boxes": [], "error": None}) + "\n" for pid in range(400))
    )
    events = tmp_path / "events.json"
    events.write_text("[]")
    output = tmp_path / "queue.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "make_audit_queue",
            "--manifest",
            str(manifest),
            "--annotations",
            str(annotations),
            "--audit-events",
            str(events),
            "--output",
            str(output),
            "--all-images",
        ],
    )
    main()
    queue = json.loads(output.read_text())
    assert queue["full_dataset_audit"] is True
    assert queue["audited_images"] == 0 and len(queue["items"]) == 400
    assert all(
        row["verdict"] is None and "full_dataset_visual_audit" in row["selection_reasons"]
        for row in queue["items"]
    )
