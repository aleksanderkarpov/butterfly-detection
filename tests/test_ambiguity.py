import json
import shutil
from copy import deepcopy

import pytest

from models.ambiguity import event_links, geometry_hash
from models.provenance import validate_ambiguous_audit, validate_gold_provenance, xyxy_boxes
from models.schema import read_jsonl, sha256_file
from scripts.make_audit_queue import dispute_provenance
from scripts.merge_annotation_audit import merge
from scripts.snapshot_annotation_audit import save_snapshot
from test_merge_annotation_audit import merge_fixture, write


def v2_fixture(root):
    args, image = merge_fixture(root)
    old = [[0.1, 0.2, 0.4, 0.6]]
    value = [[0.1, 0.2, 0.45, 0.65]]
    current = "bbox:0:1"
    votes = [
        {
            "item_key": current,
            "worker": worker,
            "assignment_id": "review-" + worker,
            "decision": "accept",
            "reason": "",
        }
        for worker in ("b", "c")
    ]
    correction = {
        "id": 3,
        "at": "2026-11-18T10:02:00+00:00",
        "kind": "manual_adjudication",
        "data": {
            "key": current,
            "source_item_key": "bbox:0:0",
            "source_assignment_id": "original",
            "method": "assistant",
            "decision": "correct",
            "reviewer": "Codex",
            "reason": "Tighter visible boundary; occluded identity remains uncertain",
            "previous_boxes": old,
            "corrected_boxes": value,
            "requires_independent_review": True,
        },
    }
    events = [
        {
            "id": 1,
            "at": "2026-11-18T10:00:00+00:00",
            "kind": "assignment_processed",
            "data": {"id": "original"},
        },
        {
            "id": 2,
            "at": "2026-11-18T10:01:00+00:00",
            "kind": "manual_adjudication",
            "data": {
                "key": "bbox:0:0",
                "method": "assistant",
                "decision": "flag",
                "reason": "Occluded identity",
            },
        },
        correction,
        {
            "id": 5,
            "at": "2026-11-18T10:05:00+00:00",
            "kind": "review_consensus",
            "data": {"key": current, "decision": "accept", "votes": votes},
        },
        {"id": 6, "at": "2026-11-18T10:06:00+00:00", "kind": "assignment_processed", "data": {"id": "other"}},
    ]
    anchor = {key: events[-1][key] for key in ("id", "at", "kind")}
    raw = [
        {
            "id": "original",
            "role": "bbox",
            "user_id": "a",
            "processed": 1,
            "body": {
                "id": "original",
                "user_id": "a",
                "status": "ACCEPTED",
                "created": "2026-11-18T09:58:00",
                "submitted": "2026-11-18T09:59:00",
                "tasks": [{"input_values": {"pid": "0", "task_key": "bbox:0:0", "revision": 0}}],
                "solutions": [
                    {
                        "output_values": {
                            "boxes": json.dumps(old),
                            "image_status": "ok",
                            "whole_image_checked": True,
                        }
                    }
                ],
            },
        }
    ]
    for vote in votes:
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
                    "created": "2026-11-18T10:03:00",
                    "submitted": "2026-11-18T10:04:00",
                    "tasks": [
                        {
                            "input_values": {
                                "pid": "0",
                                "revision": 1,
                                "task_key": "review:" + current,
                                "source_assignment_id": "original",
                                "author_user_id": "assistant:Codex",
                                "candidate_boxes": json.dumps(value),
                                "candidate_status": "ok",
                            }
                        }
                    ],
                    "solutions": [{"output_values": {"decision": "accept", "whole_image_checked": True}}],
                },
            }
        )
    raw_path = root / "crowd/results/raw_assignments.jsonl"
    raw_path.write_text("".join(json.dumps(row) + "\n" for row in raw))
    records = read_jsonl(args[1])
    records[0]["boxes"] = xyxy_boxes(value)
    args[1].write_text("".join(json.dumps(row) + "\n" for row in records.values()))
    detailed = json.loads(args[3].read_text())
    for row in detailed:
        pid = int(row["pid"])
        row["provenance"] = {
            "item_key": f"bbox:{pid}:0",
            "author_user_id": "a",
            "bbox_assignment_id": f"original-{pid}",
            "decision": "accept",
            "review_votes": [
                {
                    "item_key": f"bbox:{pid}:0",
                    "worker": worker,
                    "assignment_id": f"review-{pid}-{worker}",
                    "decision": "accept",
                }
                for worker in ("b", "c")
            ],
            "manual_adjudications": [],
        }
    detailed[0] = {
        "pid": "0",
        "boxes": xyxy_boxes(value),
        "provenance": {
            "item_key": current,
            "author_user_id": "assistant:Codex",
            "bbox_assignment_id": "original",
            "decision": "accept",
            "review_votes": votes,
            "manual_adjudications": [correction],
        },
    }
    write(args[3], detailed)
    write(args[4], events)
    queue = json.loads(args[0].read_text())
    queue.update(annotation_file_sha256=sha256_file(args[1]), audit_events_file_sha256=sha256_file(args[4]))
    mandatory, _, _ = dispute_provenance(args[4], set(range(400)))
    item = next(row for row in queue["items"] if row["photo_id"] == 0)
    item.update(boxes_before_audit=xyxy_boxes(value), provenance_event_references=mandatory[0])
    write(args[0], queue)
    batch = root / "docs/preview/uncertain_current"
    frozen = {
        "photo_id": 0,
        "item_key": current,
        "revision": 1,
        "source_sha256": sha256_file(image),
        "boxes_xyxy_sha256": geometry_hash(value),
        "boxes_xyxy_normalized": value,
        "annotation_ltwh": records[0],
    }
    save_snapshot(
        {
            "manifest_sha256": sha256_file(args[2]),
            "assigned_to": "root",
            "latest_local_event": anchor,
            "items": [frozen],
        },
        batch,
    )
    review = json.loads((batch / "review_template.json").read_text())
    review.update(audit_performed=True, audited_images=1)
    review["items"][0].update(
        reviewed_by="Actual fixture visual reviewer",
        reviewer_kind="assistant",
        verdict="needs_review",
        reason="The occluded insect cannot be classified confidently at this resolution.",
        visual_uncertainty=True,
        source_or_overlay_viewed=True,
    )
    report = write(batch / "review_results.json", review)

    def reference(path):
        return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}

    note = {
        "schema_version": 2,
        "kind": "ambiguity_resolution",
        "photo_id": 0,
        "item_key": current,
        "revision": 1,
        "source_sha256": sha256_file(image),
        "boxes_xyxy_sha256": geometry_hash(value),
        "boxes_xyxy_normalized": value,
        "recorded_by": "Codex root fixture",
        "reviewer_kind": "assistant",
        "recorded_at_utc": "2026-11-18T10:07:00+00:00",
        "decision": "retain_current_boxes_with_remaining_uncertainty",
        "confirmed_error_remains": False,
        "reason": "Keep exactly the independently accepted candidate and disclose unresolved classification; no confirmed error is being waived.",
        "unresolved_question": "Whether the occluded insect belongs to the target class remains visually unresolved.",
        "uncertainty_type": "class",
        "final_consensus_event_id": 5,
        "history_anchor": anchor,
        "history_event_ids": [event["id"] for event in events if event_links(event, 0)],
        "raw_assignments_file": reference(raw_path),
        "visual_report_files": [reference(report)],
    }
    note_path = write(root / "docs/final/resolution0.json", note)
    audit = dict(
        review["items"][0],
        verdict="reviewed_ambiguous",
        reason=note["reason"],
        reviewed_by=note["recorded_by"],
        ambiguity_resolution={
            "schema_version": 2,
            "outcome": "reviewed_with_remaining_uncertainty",
            "accepted_item_key": current,
            "root_resolution_file": reference(note_path),
            "raw_assignments_file": reference(raw_path),
            "visual_report_files": [reference(report)],
        },
    )
    args[5] = [report]
    return args, audit, detailed[0], events, note_path, raw_path


def refresh_note(root, audit, note_path, note):
    write(note_path, note)
    audit["ambiguity_resolution"]["root_resolution_file"]["sha256"] = sha256_file(note_path)


def test_generic_uncertainty_merges_without_changing_coverage_or_original_finding(tmp_path):
    args, audit, accepted, events, note, raw = v2_fixture(tmp_path)
    result = validate_ambiguous_audit(audit, accepted, events, tmp_path)
    assert result["photo_id"] == 0
    assert result["established_correctness"] is False
    output = merge(*args, ambiguity_resolutions=[note])
    item = next(row for row in output["items"] if row["photo_id"] == 0)
    assert item["verdict"] == "reviewed_ambiguous"
    assert item["corrected_boxes"] is None
    assert output["uncertainty_manifest"]["coverage_exclusion"] is False
    assert len(read_jsonl(args[1])) == 400
    assert item["audit_transfer_observations"][0]["review"]["verdict"] == "needs_review"
    assert item["audit_transfer_observations"][0]["considered_with_remaining_uncertainty"]
    assert output["merge_counts"]["reviewed_ambiguous"] == 1
    assert validate_ambiguous_audit(item, accepted, events, tmp_path)["visual_uncertainty"] is True


@pytest.mark.parametrize(
    "change",
    [
        "missing_root_record",
        "forged_root_hash",
        "before_acceptance",
        "missing_raw",
        "raw_reject",
        "raw_self_review",
        "missing_accept",
        "wrong_revision",
        "wrong_source",
        "wrong_geometry",
        "wrong_chain",
        "old_review",
        "omitted_history",
        "later_flag",
        "blocked_reviewer",
        "unresolved_error",
        "unviewed_report",
        "changed_snapshot",
        "no_uncertainty",
        "pending_candidate",
    ],
)
def test_generic_resolution_rejects_forged_or_unresolved_evidence(tmp_path, change):
    args, audit, accepted, events, note_path, raw_path = v2_fixture(tmp_path)
    note = json.loads(note_path.read_text())
    report = args[5][0]
    if change == "missing_root_record":
        note_path.unlink()
    elif change == "forged_root_hash":
        audit["ambiguity_resolution"]["root_resolution_file"]["sha256"] = "forged"
    elif change == "before_acceptance":
        note["recorded_at_utc"] = "2026-11-18T10:04:59+00:00"
        refresh_note(tmp_path, audit, note_path, note)
    elif change == "missing_raw":
        raw_path.unlink()
    elif change in {"raw_reject", "raw_self_review", "old_review"}:
        rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
        if change == "raw_reject":
            rows[1]["body"]["solutions"][0]["output_values"]["decision"] = "rework"
        elif change == "raw_self_review":
            rows[1]["user_id"] = rows[1]["body"]["user_id"] = "a"
        else:
            rows[1]["body"]["created"] = "2026-11-18T10:01:00"
        raw_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        note["raw_assignments_file"]["sha256"] = sha256_file(raw_path)
        audit["ambiguity_resolution"]["raw_assignments_file"]["sha256"] = sha256_file(raw_path)
        refresh_note(tmp_path, audit, note_path, note)
    elif change == "missing_accept":
        accepted["provenance"]["review_votes"].pop()
    elif change == "wrong_revision":
        accepted["provenance"]["item_key"] = "bbox:0:2"
    elif change == "wrong_source":
        audit["source_sha256"] = "different"
    elif change == "wrong_geometry":
        accepted["boxes"] = []
    elif change == "wrong_chain":
        next(event for event in events if event["id"] == 3)["data"]["previous_boxes"] = []
    elif change == "omitted_history":
        note["history_event_ids"] = [3, 5]
        refresh_note(tmp_path, audit, note_path, note)
    elif change == "later_flag":
        events.append(
            {
                "id": 7,
                "at": "2026-11-18T10:06:30+00:00",
                "kind": "manual_adjudication",
                "data": {"key": "bbox:0:1", "decision": "flag"},
            }
        )
    elif change == "blocked_reviewer":
        events.insert(
            0,
            {
                "id": 0,
                "at": "2026-11-18T09:59:00+00:00",
                "kind": "worker_control_block",
                "data": {"worker": "b", "related_items": []},
            },
        )
    elif change == "changed_snapshot":
        path = report.parent / "snapshot.json"
        path.chmod(0o644)
        path.write_text(path.read_text() + " ")
    else:
        document = json.loads(report.read_text())
        row = document["items"][0]
        if change == "unresolved_error":
            row["verdict"] = "missed_object"
        elif change == "unviewed_report":
            row["source_or_overlay_viewed"] = False
        elif change == "no_uncertainty":
            row.update(verdict="correct", visual_uncertainty=False)
        else:
            row["proposed_boxes_xyxy"] = [[0.1, 0.1, 0.2, 0.2]]
        write(report, document)
        note["visual_report_files"][0]["sha256"] = sha256_file(report)
        audit["ambiguity_resolution"]["visual_report_files"][0]["sha256"] = sha256_file(report)
        refresh_note(tmp_path, audit, note_path, note)
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_ambiguous_audit(audit, accepted, events, tmp_path)


def test_unlisted_confirmed_error_cannot_be_silenced_by_generic_resolution(tmp_path):
    args, _, _, _, note, _ = v2_fixture(tmp_path)
    other = args[5][0].parent.with_name("new_error")
    shutil.copytree(args[5][0].parent, other)
    report = json.loads((other / "review_results.json").read_text())
    report["items"][0].update(
        verdict="boundary",
        reason="A concrete omitted wing crosses the current boundary",
        corrected_boxes=None,
        proposed_boxes_xyxy=[[0.1, 0.2, 0.8, 0.9]],
    )
    write(other / "review_results.json", report)
    args[5].append(other / "review_results.json")
    output = merge(*args, ambiguity_resolutions=[note])
    item = next(row for row in output["items"] if row["photo_id"] == 0)
    assert item["verdict"] is None
    assert item["audit_transfer_status"] == "PENDING"
    assert len(item["audit_transfer_observations"]) == 3


def test_new_version_or_missing_resolution_keeps_uncertain_pending(tmp_path):
    args, _, _, _, _, _ = v2_fixture(tmp_path)
    output = merge(*args)
    assert next(row for row in output["items"] if row["photo_id"] == 0)["verdict"] is None
    assert output["merge_counts"]["reviewed_ambiguous"] == 0


def test_generic_evidence_relocates_and_full_gold_gate_still_requires_every_human_acceptance(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    args, audit, accepted, events, note, _ = v2_fixture(original)
    output = merge(*args, ambiguity_resolutions=[note])
    chosen = next(row for row in output["items"] if row["photo_id"] == 0)
    for row in output["items"]:
        if row["photo_id"] != 0:
            row.update(
                verdict="correct",
                reviewer_kind="assistant",
                reviewed_by="Fixture",
                reason="Fixture completed audit",
                corrected_boxes=None,
            )
    audit_path = write(original / "crowd/results/audit_queue.json", output)
    gold = read_jsonl(args[1])
    result = validate_gold_provenance(gold, args[1], args[2], args[3], audit_path, args[4])
    assert result["photos"] == 400
    assert result["reviewed_ambiguous"][0]["established_correctness"] is False
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    assert validate_ambiguous_audit(chosen, accepted, events, relocated)["visual_uncertainty"] is True
    detailed = json.loads(args[3].read_text())
    detailed[1]["provenance"]["review_votes"].pop()
    write(args[3], detailed)
    with pytest.raises(ValueError, match="lacks two"):
        validate_gold_provenance(gold, args[1], args[2], args[3], audit_path, args[4])


def replacement_fixture(root):
    args, audit, accepted, events, note_path, raw_path = v2_fixture(root)
    note = json.loads(note_path.read_text())
    old_votes = deepcopy(accepted["provenance"]["review_votes"])
    retained, invalidated = [old_votes[0]], [old_votes[1]]
    current = "bbox:0:1"
    new_vote = {
        "item_key": current,
        "worker": "d",
        "assignment_id": "replacement-d",
        "decision": "accept",
        "reason": "",
    }
    task_key = "review:" + current + ":replacement:7"
    events += [
        {
            "id": 7,
            "at": "2026-11-18T10:08:00+00:00",
            "kind": "worker_control_block",
            "data": {"worker": "c", "related_items": [current]},
        },
        {
            "id": 8,
            "at": "2026-11-18T10:09:00+00:00",
            "kind": "review_replacement_enqueued",
            "data": {
                "key": current,
                "replacement_task_key": task_key,
                "source_control_block_event_id": 7,
                "source_assignment_id": "original",
                "candidate_boxes_sha256": note["boxes_xyxy_sha256"],
                "candidate_boxes": note["boxes_xyxy_normalized"],
                "retained_review_votes": retained,
                "invalidated_review_votes": invalidated,
            },
        },
        {
            "id": 10,
            "at": "2026-11-18T10:12:00+00:00",
            "kind": "review_replacement_completed",
            "data": {
                "key": current,
                "replacement_task_key": task_key,
                "replacement_assignment_id": "replacement-d",
                "worker": "d",
                "decision": "accept",
                "retained_assignment_ids": ["review-b"],
                "invalidated_assignment_ids": ["review-c"],
                "candidate_boxes_sha256": note["boxes_xyxy_sha256"],
            },
        },
        {
            "id": 11,
            "at": "2026-11-18T10:12:01+00:00",
            "kind": "review_consensus",
            "data": {"key": current, "decision": "accept", "votes": retained + [new_vote]},
        },
        {
            "id": 12,
            "at": "2026-11-18T10:13:00+00:00",
            "kind": "assignment_processed",
            "data": {"id": "unrelated"},
        },
    ]
    accepted["provenance"]["review_votes"] = retained + [new_vote]
    next(event for event in events if event["id"] == 8)["data"]["source_invalidation_event_ids"] = [7]
    next(event for event in events if event["id"] == 10)["data"].update(
        enqueued_event_id=8, source_assignment_id="original", source_control_block_event_id=7
    )
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    replacement = deepcopy(raw[1])
    replacement.update(id="replacement-d", user_id="d")
    replacement["body"].update(
        id="replacement-d", user_id="d", created="2026-11-18T10:10:00", submitted="2026-11-18T10:11:00"
    )
    replacement["body"]["tasks"][0]["input_values"]["task_key"] = task_key
    raw.append(replacement)
    raw_path.write_text("".join(json.dumps(row) + "\n" for row in raw))
    anchor = {key: events[-1][key] for key in ("id", "at", "kind")}
    batch = root / "docs/preview/replacement_final"
    snapshot = json.loads((args[5][0].parent / "snapshot.json").read_text())
    snapshot["latest_local_event"] = anchor
    save_snapshot(snapshot, batch)
    report = json.loads(args[5][0].read_text())
    report["snapshot_sha256"] = sha256_file(batch / "snapshot.json")
    report_path = write(batch / "review_results.json", report)
    reference = {"path": report_path.relative_to(root).as_posix(), "sha256": sha256_file(report_path)}
    note.update(
        recorded_at_utc="2026-11-18T10:14:00+00:00",
        final_consensus_event_id=11,
        history_anchor=anchor,
        history_event_ids=[event["id"] for event in events if event_links(event, 0)],
        visual_report_files=[reference],
    )
    note["raw_assignments_file"]["sha256"] = sha256_file(raw_path)
    audit["ambiguity_resolution"].update(
        visual_report_files=[reference], raw_assignments_file=deepcopy(note["raw_assignments_file"])
    )
    refresh_note(root, audit, note_path, note)
    return audit, accepted, events, root


def test_verified_replacement_retains_one_valid_old_vote_and_one_new_raw_accept(tmp_path):
    args = replacement_fixture(tmp_path)
    result = validate_ambiguous_audit(*args)
    assert result["final_consensus_event_id"] == 11
    events = write(tmp_path / "replacement_events.json", args[2])
    mandatory, _, _ = dispute_provenance(events, {0})
    assert {"review_replacement_enqueued", "review_replacement_completed"} <= {
        reference["kind"] for reference in mandatory[0]
    }


@pytest.mark.parametrize(
    "change", ["missing_authorization", "wrong_geometry", "wrong_retained", "missing_invalidated_raw"]
)
def test_replacement_suffix_is_not_an_unchecked_review_bypass(tmp_path, change):
    audit, accepted, events, root = replacement_fixture(tmp_path)
    note_path = root / audit["ambiguity_resolution"]["root_resolution_file"]["path"]
    note = json.loads(note_path.read_text())
    if change == "missing_authorization":
        events[:] = [event for event in events if event["id"] != 8]
        note["history_event_ids"].remove(8)
    elif change == "wrong_geometry":
        next(event for event in events if event["id"] == 8)["data"]["candidate_boxes"] = []
    elif change == "wrong_retained":
        next(event for event in events if event["id"] == 8)["data"]["retained_review_votes"] = []
    else:
        raw_path = root / audit["ambiguity_resolution"]["raw_assignments_file"]["path"]
        rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
        raw_path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["id"] != "review-c"))
        note["raw_assignments_file"]["sha256"] = sha256_file(raw_path)
        audit["ambiguity_resolution"]["raw_assignments_file"]["sha256"] = sha256_file(raw_path)
    refresh_note(root, audit, note_path, note)
    with pytest.raises(ValueError):
        validate_ambiguous_audit(audit, accepted, events, root)


@pytest.mark.parametrize("invalid_link", [False, True])
def test_late_inflight_invalidation_requires_actual_raw_vote_link(tmp_path, invalid_link):
    audit, accepted, events, root = replacement_fixture(tmp_path)
    block = next(event for event in events if event["id"] == 7)
    block["data"]["related_items"] = []
    enqueued = next(event for event in events if event["id"] == 8)
    enqueued["id"] = 9
    enqueued["data"]["source_invalidation_event_ids"] = [8]
    next(event for event in events if event["id"] == 10)["data"]["enqueued_event_id"] = 9
    events.append(
        {
            "id": 8,
            "at": "2026-11-18T10:08:30+00:00",
            "kind": "control_failure_audit",
            "data": {"key": "bbox:0:1", "review_assignments": ["unrelated" if invalid_link else "review-c"]},
        }
    )
    events.sort(key=lambda event: event["id"])
    note_path = root / audit["ambiguity_resolution"]["root_resolution_file"]["path"]
    note = json.loads(note_path.read_text())
    note["history_event_ids"] = [event["id"] for event in events if event_links(event, 0)]
    refresh_note(root, audit, note_path, note)
    if invalid_link:
        with pytest.raises(ValueError, match="invalidation"):
            validate_ambiguous_audit(audit, accepted, events, root)
    else:
        assert validate_ambiguous_audit(audit, accepted, events, root)["human_acceptance_preserved"] is True


def test_valid_v2_considers_exact_legacy_ambiguous_report_without_dropping_it(tmp_path):
    args, _, _, _, note_path, _ = v2_fixture(tmp_path)
    report_path = args[5][0]
    report = json.loads(report_path.read_text())
    report["items"][0]["verdict"] = "reviewed_ambiguous"
    write(report_path, report)
    note = json.loads(note_path.read_text())
    note["visual_report_files"][0]["sha256"] = sha256_file(report_path)
    write(note_path, note)
    output = merge(*args, ambiguity_resolutions=[note_path])
    item = next(row for row in output["items"] if row["photo_id"] == 0)
    assert item["verdict"] == "reviewed_ambiguous"
    old = item["audit_transfer_observations"][0]
    assert old["review"]["verdict"] == "reviewed_ambiguous"
    assert old["problems"][0].startswith("ambiguity_evidence_invalid:")
    assert old["considered_with_remaining_uncertainty"]
