import json

import pytest

from models.provenance import validate_gold_provenance
from models.schema import sha256_file


def gold_fixture(tmp_path):
    gold = {pid: {"photo_id": pid, "boxes": [], "error": None} for pid in range(3)}
    gold_path = tmp_path / "annotations.jsonl"
    gold_path.write_text("".join(json.dumps(row) + "\n" for row in gold.values()))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("photo_id,local_path\n0,0.jpg\n1,1.jpg\n2,2.jpg\n")
    detailed = tmp_path / "final_with_provenance.json"
    rows = []
    for pid in gold:
        key = f"bbox:{pid}:0"
        rows.append(
            {
                "pid": str(pid),
                "boxes": [],
                "provenance": {
                    "item_key": key,
                    "bbox_assignment_id": f"bbox-{pid}",
                    "author_user_id": "author",
                    "decision": "accept",
                    "manual_adjudications": [],
                    "review_votes": [
                        {
                            "item_key": key,
                            "worker": worker,
                            "assignment_id": f"review-{pid}-{worker}",
                            "decision": "accept",
                            "reason": "",
                        }
                        for worker in ("r1", "r2")
                    ],
                },
            }
        )
    detailed.write_text(json.dumps(rows))
    events = tmp_path / "audit_events.json"
    events.write_text("[]")
    audit = tmp_path / "audit_queue.json"
    audit.write_text(
        json.dumps(
            {
                "seed": 25,
                "annotation_file_sha256": sha256_file(gold_path),
                "manifest_file_sha256": sha256_file(manifest),
                "audit_events_file_sha256": sha256_file(events),
                "items": [
                    {
                        "photo_id": pid,
                        "reviewed_by": "assistant_visual_review",
                        "reviewer_kind": "assistant",
                        "verdict": "correct",
                        "boxes_before_audit": [],
                        "corrected_boxes": None,
                        "reason": "Checked image and accepted boxes",
                    }
                    for pid in gold
                ],
            }
        )
    )
    return gold, gold_path, manifest, detailed, audit, events


def test_human_crowd_gold_and_disclosed_assistant_sample_audit(tmp_path):
    result = validate_gold_provenance(*gold_fixture(tmp_path))
    assert result["verified"]
    assert result["human_verification"] == {"two_independent_crowd_reviews": 3}
    assert result["audit_reviewer_kinds"] == {"assistant": 3}


@pytest.mark.parametrize("fresh_votes", [True, False])
def test_assistant_candidate_requires_new_revision_reviews(tmp_path, fresh_votes):
    args = gold_fixture(tmp_path)
    path = args[3]
    rows = json.loads(path.read_text())
    p = rows[0]["provenance"]
    p["item_key"] = "bbox:0:1"
    p["author_user_id"] = "assistant:Codex"
    p["manual_adjudications"] = [
        {
            "id": 1,
            "data": {
                "key": "bbox:0:1",
                "source_item_key": "bbox:0:0",
                "method": "assistant",
                "decision": "correct",
                "reviewer": "Codex",
                "reason": "Corrected candidate",
                "requires_independent_review": True,
            },
        }
    ]
    if fresh_votes:
        for vote in p["review_votes"]:
            vote["item_key"] = "bbox:0:1"
    path.write_text(json.dumps(rows))
    if fresh_votes:
        result = validate_gold_provenance(*args)
        assert result["human_verification"]["assistant_corrected_then_dual_human_review"] == 1
    else:
        with pytest.raises(ValueError, match="no independent human"):
            validate_gold_provenance(*args)


@pytest.mark.parametrize(
    "mutation",
    [
        "self_review",
        "duplicate_reviewer",
        "missing_review",
        "wrong_revision",
        "gold_mismatch",
        "assistant_manual",
    ],
)
def test_unverified_final_gold_is_rejected(tmp_path, mutation):
    args = gold_fixture(tmp_path)
    path = args[3]
    rows = json.loads(path.read_text())
    p = rows[0]["provenance"]
    if mutation == "self_review":
        p["review_votes"][0]["worker"] = "author"
    elif mutation == "duplicate_reviewer":
        p["review_votes"][1]["worker"] = "r1"
    elif mutation == "missing_review":
        p["review_votes"].pop()
    elif mutation == "wrong_revision":
        p["review_votes"][0]["item_key"] = "bbox:0:1"
    elif mutation == "gold_mismatch":
        rows[0]["boxes"] = [{"left": 0.0, "top": 0.0, "width": 0.1, "height": 0.1}]
    else:
        p["decision"] = "manual_correct"
        p["manual_adjudications"] = [
            {
                "id": 1,
                "data": {
                    "key": "bbox:0:0",
                    "method": "assistant",
                    "decision": "correct",
                    "reviewer": "assistant",
                    "reason": "Changed boxes after votes",
                },
            }
        ]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        validate_gold_provenance(*args)


@pytest.mark.parametrize(
    "mutation", ["pending", "wrong_hash", "wrong_boxes", "uncorrected_error", "missing_sample"]
)
def test_unfinished_or_stale_audit_is_rejected(tmp_path, mutation):
    args = gold_fixture(tmp_path)
    path = args[4]
    audit = json.loads(path.read_text())
    if mutation == "pending":
        audit["items"][0]["reviewed_by"] = None
    elif mutation == "wrong_hash":
        audit["annotation_file_sha256"] = "old"
    elif mutation == "wrong_boxes":
        audit["items"][0]["corrected_boxes"] = [{"left": 0.0, "top": 0.0, "width": 0.1, "height": 0.1}]
    elif mutation == "uncorrected_error":
        audit["items"][0]["verdict"] = "missed_object"
    else:
        audit["items"].pop()
    path.write_text(json.dumps(audit))
    with pytest.raises(ValueError):
        validate_gold_provenance(*args)


def test_frozen_runner_blocks_team_images_before_inference(tmp_path, monkeypatch):
    from models import run_frozen

    manifest = tmp_path / "exam.csv"
    manifest.write_text("photo_id,local_path\n" + "".join(f"{pid},{pid}.jpg\n" for pid in range(400)))
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            {
                "ready_for_exam": True,
                "gold_sha256": "test",
                "gold_verification": {"verified": True, "photos": 400, "gold_sha256": "test"},
                "selected": {
                    "versions": {},
                    "code_sha256": {},
                    "parameters": {"photo_ids": list(range(400))},
                },
            }
        )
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
            str(tmp_path / "output"),
        ],
    )
    monkeypatch.setattr(
        run_frozen.subprocess, "run", lambda *args, **kwargs: pytest.fail("Inference must not start")
    )
    with pytest.raises(SystemExit):
        run_frozen.main()


def test_frozen_runner_blocks_unverified_selection_before_inference(tmp_path, monkeypatch):
    from models import run_frozen

    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"ready_for_exam": True}))
    monkeypatch.setattr(
        run_frozen.sys,
        "argv",
        [
            "run_frozen",
            "--selection",
            str(selection),
            "--manifest",
            "unused.csv",
            "--output",
            str(tmp_path / "output"),
        ],
    )
    monkeypatch.setattr(
        run_frozen.subprocess, "run", lambda *args, **kwargs: pytest.fail("Inference must not start")
    )
    with pytest.raises(SystemExit):
        run_frozen.main()
