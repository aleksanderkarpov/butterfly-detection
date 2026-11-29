import csv
import json
import random
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

from models.provenance import validate_ambiguous_audit, validate_gold_provenance, xyxy_boxes
from models.schema import sha256_file
from scripts.make_audit_queue import dispute_provenance
from scripts.merge_annotation_audit import merge
from scripts.snapshot_annotation_audit import box_hash, save_snapshot


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    return path


def merge_fixture(root):
    data = root / "data"
    data.mkdir()
    image = data / "fixture.jpg"
    image.write_bytes(b"offline test fixture only")
    manifest = data / "main_manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["photo_id", "local_path", "sha256"])
        writer.writeheader()
        writer.writerows(
            {"photo_id": pid, "local_path": "fixture.jpg", "sha256": sha256_file(image)} for pid in range(400)
        )
    boxes = [[0.1, 0.2, 0.4, 0.6]]
    annotations = root / "crowd/results/annotations.jsonl"
    annotations.parent.mkdir(parents=True)
    annotations.write_text(
        "".join(
            json.dumps({"photo_id": pid, "boxes": xyxy_boxes(boxes) if pid == 0 else [], "error": None})
            + "\n"
            for pid in range(400)
        )
    )
    provenance = write(
        annotations.with_name("final_with_provenance.json"),
        [
            {
                "pid": str(pid),
                "boxes": xyxy_boxes(boxes) if pid == 0 else [],
                "provenance": {"item_key": f"bbox:{pid}:0"},
            }
            for pid in range(400)
        ],
    )
    anchor = {"id": 1, "at": "2026-11-18T10:00:00+00:00", "kind": "assignment_processed"}
    events = write(annotations.with_name("audit_events.json"), [dict(anchor, data={"id": "fixture-answer"})])
    queued = set(random.Random(25).sample(list(range(400)), 40)) | {0}
    queue = write(
        root / "queue.json",
        {
            "seed": 25,
            "annotation_file_sha256": sha256_file(annotations),
            "manifest_file_sha256": sha256_file(manifest),
            "audit_events_file_sha256": sha256_file(events),
            "missing_dispute_provenance": False,
            "items": [
                {
                    "photo_id": pid,
                    "boxes_before_audit": xyxy_boxes(boxes) if pid == 0 else [],
                    "provenance_event_references": [],
                    "verdict": None,
                    "reviewed_by": None,
                    "reviewer_kind": None,
                    "corrected_boxes": None,
                    "reason": None,
                }
                for pid in sorted(queued)
            ],
        },
    )
    snapshot = {
        "assigned_to": "fixture reviewer",
        "manifest_sha256": sha256_file(manifest),
        "latest_local_event": anchor,
        "items": [
            {
                "photo_id": 0,
                "item_key": "bbox:0:0",
                "revision": 0,
                "source_sha256": sha256_file(image),
                "boxes_xyxy_sha256": box_hash(boxes),
                "boxes_xyxy_normalized": boxes,
                "annotation_ltwh": {"photo_id": 0, "boxes": xyxy_boxes(boxes), "error": None},
            }
        ],
    }
    batch = root / "docs/preview/batch"
    save_snapshot(snapshot, batch)
    results = json.loads((batch / "review_template.json").read_text())
    results.update(audit_performed=True, audited_images=1)
    results["items"][0].update(
        reviewed_by="Fixture assistant",
        reviewer_kind="assistant",
        verdict="correct",
        reason="Offline fixture visual verdict",
        source_or_overlay_viewed=True,
        visual_uncertainty=False,
    )
    review = write(batch / "review_results.json", results)
    args = [queue, annotations, manifest, provenance, events, [review], root / "docs/final/evidence"]
    return args, image


def test_existing_review_transfers_with_portable_evidence_and_pending_remainder(tmp_path):
    args, _ = merge_fixture(tmp_path)
    result = merge(*args)
    first = next(item for item in result["items"] if item["photo_id"] == 0)
    assert result["merge_counts"]["transferred"] == 1
    assert result["status"] == "PENDING_MANUAL_AUDIT"
    assert first["verdict"] == "correct"
    assert result["merge_performed_visual_review"] is False
    for ref in first["audit_evidence"]:
        assert not Path(ref["path"]).is_absolute()
        assert sha256_file(tmp_path / ref["path"]) == ref["sha256"]


@pytest.mark.parametrize(
    "change", ["revision", "source", "box_hash", "not_viewed", "template", "unresolved", "new_event"]
)
def test_stale_or_unfinished_findings_remain_pending(tmp_path, change):
    args, image = merge_fixture(tmp_path)
    review = args[5][0]
    result = json.loads(review.read_text())
    if change == "revision":
        detailed = json.loads(args[3].read_text())
        detailed[0]["provenance"]["item_key"] = "bbox:0:1"
        write(args[3], detailed)
    elif change == "source":
        image.write_bytes(b"changed fixture image")
    elif change == "box_hash":
        result["items"][0]["boxes_xyxy_sha256"] = "forged"
    elif change == "not_viewed":
        result["items"][0]["source_or_overlay_viewed"] = False
    elif change == "template":
        result["audit_performed"] = False
    elif change == "unresolved":
        result["items"][0].update(
            verdict="boundary",
            proposed_boxes_xyxy=[[0.1, 0.2, 0.3, 0.4]],
            resolution_status="PENDING_FRESH_REVIEW",
        )
    else:
        events = json.loads(args[4].read_text()) + [
            {
                "id": 2,
                "at": "2026-11-18T11:00:00+00:00",
                "kind": "manual_adjudication",
                "data": {"key": "bbox:0:0", "decision": "flag", "method": "assistant"},
            }
        ]
        write(args[4], events)
        queue = json.loads(args[0].read_text())
        queue["audit_events_file_sha256"] = sha256_file(args[4])
        mandatory, _, _ = dispute_provenance(args[4], set(range(400)))
        next(item for item in queue["items"] if item["photo_id"] == 0)[
            "provenance_event_references"
        ] = mandatory[0]
        write(args[0], queue)
    write(review, result)
    merged = merge(*args)
    first = next(item for item in merged["items"] if item["photo_id"] == 0)
    assert first["verdict"] is None
    assert first["audit_transfer_status"] == "PENDING"
    assert first["audit_transfer_observations"][0]["problems"]


def test_correct_with_explicit_fine_boundary_uncertainty_is_not_blanket_rejected(tmp_path):
    args, _ = merge_fixture(tmp_path)
    path = args[5][0]
    result = json.loads(path.read_text())
    result["items"][0]["visual_uncertainty"] = True
    write(path, result)
    merged = merge(*args)
    assert merged["merge_counts"]["transferred"] == 1
    assert next(item for item in merged["items"] if item["photo_id"] == 0)["visual_uncertainty"] is True


def test_correct_review_does_not_erase_a_conflicting_unresolved_finding(tmp_path):
    args, _ = merge_fixture(tmp_path)
    original = args[5][0]
    other = original.parent.with_name("second_batch")
    shutil.copytree(original.parent, other)
    result = json.loads((other / "review_results.json").read_text())
    result["items"][0].update(
        verdict="boundary",
        corrected_boxes=None,
        proposed_boxes_xyxy=[[0.1, 0.2, 0.3, 0.4]],
        reason="A separate fixture auditor found a boundary issue.",
    )
    write(other / "review_results.json", result)
    args[5].append(other / "review_results.json")
    merged = merge(*args)
    first = next(item for item in merged["items"] if item["photo_id"] == 0)
    assert first["verdict"] is None
    assert first["audit_pending_reason"] == "conflicting_or_unresolved_same_revision_findings"
    assert len(first["audit_transfer_observations"]) == 2


def test_missing_mandatory_photo_and_changed_immutable_snapshot_are_rejected(tmp_path):
    args, _ = merge_fixture(tmp_path)
    events = json.loads(args[4].read_text()) + [
        {"id": 2, "kind": "bbox_uncertain", "data": {"key": "bbox:399:0"}}
    ]
    write(args[4], events)
    queue = json.loads(args[0].read_text())
    queue["audit_events_file_sha256"] = sha256_file(args[4])
    queue["items"] = [item for item in queue["items"] if item["photo_id"] != 399]
    write(args[0], queue)
    with pytest.raises(ValueError, match="omitted"):
        merge(*args)
    write(args[4], events[:1])
    queue["audit_events_file_sha256"] = sha256_file(args[4])
    write(args[0], queue)
    snapshot = args[5][0].parent / "snapshot.json"
    snapshot.chmod(0o644)
    snapshot.write_text(snapshot.read_text() + " ")
    with pytest.raises(ValueError, match="immutable"):
        merge(*args)


def ambiguity_fixture(root):
    pid = 717180647
    keys = {revision: f"bbox:{pid}:{revision}" for revision in (1, 2, 3)}
    restored = [[0.1, 0.2, 0.4, 0.6]]
    candidate = restored + [[0.6, 0.7, 0.8, 0.9]]
    votes = {
        revision: [
            {
                "item_key": keys[revision],
                "worker": f"reviewer-{n}",
                "assignment_id": f"review-{revision}-{n}",
                "decision": "rework" if revision == 2 else "accept",
                "reason": "Extra box" if revision == 2 else "",
            }
            for n in (1, 2)
        ]
        for revision in (1, 2, 3)
    }
    correction = {
        "id": 30,
        "kind": "manual_adjudication",
        "data": {
            "key": keys[3],
            "source_item_key": keys[2],
            "restored_from_item_key": keys[1],
            "source_assignment_id": "bbox-1",
            "corrected_boxes": restored,
            "previous_boxes": candidate,
            "method": "assistant",
            "decision": "correct",
            "reviewer": "Codex",
            "reason": "Restore the independently reviewed human box",
            "requires_independent_review": True,
        },
    }
    events = [
        {
            "id": revision * 10 if revision < 3 else 40,
            "kind": "review_consensus",
            "data": {
                "key": keys[revision],
                "decision": "rework" if revision == 2 else "accept",
                "votes": votes[revision],
            },
        }
        for revision in (1, 2, 3)
    ]
    events += [
        correction,
        {
            "id": 31,
            "kind": "extra_review_round_authorized",
            "data": {
                "key": keys[2],
                "new_item_key": keys[3],
                "restore_from_item_key": keys[1],
                "method": "assistant",
                "decision": "correct",
                "historical_author": "bbox-author",
                "source_assignment_id": "bbox-1",
                "restored_boxes": restored,
                "historical_accept_votes": votes[1],
                "current_rework_votes": votes[2],
            },
        },
    ]
    events.sort(key=lambda event: event["id"])
    raw = [
        {
            "id": "bbox-1",
            "role": "bbox",
            "user_id": "bbox-author",
            "processed": 1,
            "body": {
                "id": "bbox-1",
                "user_id": "bbox-author",
                "status": "ACCEPTED",
                "tasks": [{"input_values": {"task_key": keys[1]}}],
                "solutions": [{"output_values": {"boxes": json.dumps(restored)}}],
            },
        }
    ]
    for revision in (1, 2, 3):
        for vote in votes[revision]:
            raw.append(
                {
                    "id": vote["assignment_id"],
                    "role": "review",
                    "user_id": vote["worker"],
                    "processed": 1,
                    "body": {
                        "id": vote["assignment_id"],
                        "user_id": vote["worker"],
                        "status": "ACCEPTED",
                        "tasks": [
                            {
                                "input_values": {
                                    "task_key": "review:" + keys[revision],
                                    "candidate_boxes": json.dumps(candidate if revision == 2 else restored),
                                }
                            }
                        ],
                        "solutions": [
                            {
                                "output_values": {
                                    "decision": vote["decision"],
                                    "reason": vote["reason"],
                                    "whole_image_checked": True,
                                }
                            }
                        ],
                    },
                }
            )
    raw_path = root / "raw.jsonl"
    raw_path.write_text("".join(json.dumps(row) + "\n" for row in raw))
    visual = write(
        root / "visual.json",
        {
            "photo_id": pid,
            "item_key": keys[3],
            "uncertainty_remains": True,
            "source_image_sha256": "fixture-source-hash",
            "boxes_xyxy_normalized": restored,
            "reasoning": "Source series remains visually ambiguous after the recorded human reviews.",
        },
    )
    series = write(
        root / "series.json",
        {
            "target_photo_id": pid,
            "photos": [
                {"photo_id": pid, "sha256": "fixture-source-hash"},
                {"photo_id": 717180699, "sha256": "adjacent-fixture"},
            ],
            "conclusion": "Adjacent frames do not fully reveal the suspected object.",
        },
    )

    def reference(path, kind=None):
        result = {"path": path.name, "sha256": sha256_file(path)}
        if kind:
            result["kind"] = kind
        return result

    accepted = {
        "pid": str(pid),
        "boxes": xyxy_boxes(restored),
        "provenance": {
            "item_key": keys[3],
            "bbox_assignment_id": "bbox-1",
            "author_user_id": "assistant:Codex",
            "decision": "accept",
            "review_votes": votes[3],
            "manual_adjudications": [correction],
        },
    }
    audit = {
        "photo_id": pid,
        "item_key": keys[3],
        "source_sha256": "fixture-source-hash",
        "verdict": "reviewed_ambiguous",
        "visual_uncertainty": True,
        "boxes_before_audit": accepted["boxes"],
        "corrected_boxes": None,
        "reviewed_by": "Codex",
        "reviewer_kind": "assistant",
        "reason": "Retain the exact historical human box after two rejections of the added candidate and two fresh accepts; visual ambiguity remains.",
        "additional_evidence_files": [
            reference(visual, "ambiguity_visual_audit"),
            reference(series, "source_series_review"),
        ],
        "ambiguity_resolution": {
            "outcome": "retained_after_independent_review",
            "accepted_item_key": keys[3],
            "rejected_candidate_item_key": keys[2],
            "restored_from_item_key": keys[1],
            "event_ids": [10, 20, 30, 31, 40],
            "raw_assignments_file": reference(raw_path),
        },
    }
    return audit, accepted, events, root


def test_completed_ambiguous_review_checks_actual_events_and_raw_answers(tmp_path):
    args = ambiguity_fixture(tmp_path)
    result = validate_ambiguous_audit(*args)
    assert result["visual_uncertainty"] is True
    assert result["item_key"] == "bbox:717180647:3"


def test_ambiguous_evidence_remains_valid_after_project_relocation(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    audit, accepted, events, _ = ambiguity_fixture(original)
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    result = validate_ambiguous_audit(audit, accepted, events, relocated)
    assert result["visual_uncertainty"] is True


@pytest.mark.parametrize(
    "change",
    [
        "missing_file",
        "forged_hash",
        "wrong_raw_vote",
        "missing_event",
        "changed_revision",
        "changed_boxes",
        "assistant_historical_author",
        "missing_final_vote",
        "self_review",
        "outside_path",
    ],
)
def test_ambiguous_review_cannot_bypass_evidence_or_human_acceptance(tmp_path, change):
    audit, accepted, events, root = ambiguity_fixture(tmp_path)
    if change == "missing_file":
        (root / "visual.json").unlink()
    elif change == "forged_hash":
        audit["additional_evidence_files"][0]["sha256"] = "forged"
    elif change == "wrong_raw_vote":
        path = root / "raw.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        next(row for row in rows if row["id"] == "review-2-1")["body"]["solutions"][0]["output_values"][
            "decision"
        ] = "accept"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        audit["ambiguity_resolution"]["raw_assignments_file"]["sha256"] = sha256_file(path)
    elif change == "missing_event":
        events[:] = [event for event in events if event["id"] != 20]
    elif change == "changed_revision":
        accepted["provenance"]["item_key"] = "bbox:717180647:4"
    elif change == "changed_boxes":
        accepted["boxes"] = []
    elif change == "assistant_historical_author":
        next(event for event in events if event["id"] == 31)["data"]["historical_author"] = "assistant:Codex"
    elif change == "missing_final_vote":
        accepted["provenance"]["review_votes"].pop()
    elif change == "self_review":
        accepted["provenance"]["review_votes"][0]["worker"] = "assistant:Codex"
    else:
        audit["additional_evidence_files"][0]["path"] = "../visual.json"
    with pytest.raises(ValueError):
        validate_ambiguous_audit(audit, accepted, events, root)


def test_full_provenance_gate_keeps_independent_acceptance_requirement(tmp_path):
    audit, accepted, events, root = ambiguity_fixture(tmp_path)
    manifest = root / "data/main_manifest.csv"
    manifest.parent.mkdir()
    manifest.write_text("photo_id,local_path,sha256\n717180647,image.jpg,fixture-source-hash\n")
    gold = {717180647: {"photo_id": 717180647, "boxes": accepted["boxes"], "error": None}}
    annotations = root / "annotations.jsonl"
    annotations.write_text(json.dumps(gold[717180647]) + "\n")
    detailed = write(root / "detailed.json", [accepted])
    event_path = write(root / "events.json", events)
    audit_path = write(
        root / "audit.json",
        {
            "seed": 25,
            "annotation_file_sha256": sha256_file(annotations),
            "manifest_file_sha256": sha256_file(manifest),
            "audit_events_file_sha256": sha256_file(event_path),
            "items": [audit],
        },
    )
    result = validate_gold_provenance(gold, annotations, manifest, detailed, audit_path, event_path)
    assert len(result["reviewed_ambiguous"]) == 1
    broken = deepcopy(accepted)
    broken["provenance"]["review_votes"] = []
    write(detailed, [broken])
    with pytest.raises(ValueError, match="no independent human"):
        validate_gold_provenance(gold, annotations, manifest, detailed, audit_path, event_path)
