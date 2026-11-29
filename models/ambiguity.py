import hashlib
import json
from datetime import datetime, timezone

from .schema import sha256_file, unique_object


def geometry_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def event_links(event, pid):
    data = event.get("data", {})
    keys = [
        data.get(name)
        for name in ("key", "previous", "new", "source_item_key", "new_item_key", "restored_from_item_key")
    ]
    keys.extend(data.get("related_items", []))
    return any(isinstance(key, str) and key.startswith(f"bbox:{pid}:") for key in keys)


def timestamp(value, raw_api=False):
    if not isinstance(value, str):
        raise ValueError("Ambiguity evidence requires recorded timestamps")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        if not raw_api:
            raise ValueError("Resolution and event timestamps must include their timezone")
        result = result.replace(tzinfo=timezone.utc)
    return result.astimezone(timezone.utc)


def validate_visual_report(path, note):
    from .provenance import has_text, load_json, same_boxes, xyxy_boxes

    document = load_json(path)
    snapshot = load_json(path.parent / "snapshot.json")
    checksums = load_json(path.parent / "checksums.json")
    for name in ("snapshot.json", "annotations.jsonl", "review_template.json"):
        if sha256_file(path.parent / name) != checksums.get(name):
            raise ValueError("Ambiguity visual snapshot changed")
    if document.get("audit_performed") is not True or document.get("snapshot_sha256") != sha256_file(
        path.parent / "snapshot.json"
    ):
        raise ValueError("Ambiguity report does not record a real bound visual audit")
    matches = [row for row in document.get("items", []) if row.get("photo_id") == note["photo_id"]]
    frozen = [row for row in snapshot.get("items", []) if row.get("photo_id") == note["photo_id"]]
    if len(matches) != 1 or len(frozen) != 1:
        raise ValueError("Ambiguity visual report has missing or duplicate photo evidence")
    row, frozen = matches[0], frozen[0]
    for name in ("photo_id", "item_key", "revision", "source_sha256", "boxes_xyxy_sha256"):
        if row.get(name) != note.get(name) or frozen.get(name) != note.get(name):
            raise ValueError("Ambiguity visual report is not bound to the exact final source/revision")
    value = note["boxes_xyxy_normalized"]
    if (
        geometry_hash(frozen.get("boxes_xyxy_normalized")) != note["boxes_xyxy_sha256"]
        or not same_boxes(row.get("boxes_before_audit"), xyxy_boxes(value))
        or not same_boxes(frozen.get("annotation_ltwh", {}).get("boxes"), xyxy_boxes(value))
    ):
        raise ValueError("Ambiguity visual report geometry differs")
    if (
        row.get("source_or_overlay_viewed") is not True
        or row.get("reviewer_kind") not in {"human", "assistant"}
        or not has_text(row.get("reviewed_by"))
        or not has_text(row.get("reason"))
    ):
        raise ValueError("Ambiguity visual report lacks actual reviewer provenance")
    if (
        row.get("verdict") not in {"needs_review", "reviewed_ambiguous", "correct"}
        or row.get("corrected_boxes") is not None
        or row.get("proposed_boxes_xyxy") is not None
        or row.get("confirmed_error_remains") is True
    ):
        raise ValueError("A confirmed or proposed geometry error cannot be closed as visual ambiguity")
    if row.get("verdict") != "correct" and row.get("visual_uncertainty") is not True:
        raise ValueError(
            "An unfinished report without explicit visual uncertainty is not a completed ambiguity review"
        )
    return row, snapshot


def validate_ambiguous_v2(item, accepted, events, root):
    from .provenance import evidence_file, has_text, independent_votes, load_json, same_boxes, xyxy_boxes

    pid, current = item.get("photo_id"), item.get("item_key")
    provenance = accepted.get("provenance", {})
    resolution = item.get("ambiguity_resolution", {})
    note_path = evidence_file(resolution.get("root_resolution_file"), root)
    note = load_json(note_path)
    if (
        type(pid) is not int
        or not isinstance(current, str)
        or current != f"bbox:{pid}:{item.get('revision')}"
        or provenance.get("item_key") != current
        or resolution.get("schema_version") != 2
        or resolution.get("outcome") != "reviewed_with_remaining_uncertainty"
        or resolution.get("accepted_item_key") != current
    ):
        raise ValueError("Generic ambiguous review has inconsistent photo or revision bindings")
    if (
        item.get("verdict") != "reviewed_ambiguous"
        or item.get("visual_uncertainty") is not True
        or item.get("corrected_boxes") is not None
        or item.get("source_or_overlay_viewed") is not True
        or not same_boxes(item.get("boxes_before_audit"), accepted.get("boxes"))
    ):
        raise ValueError("Ambiguity must retain the unchanged final boxes and explicit uncertainty")
    if (
        note.get("schema_version") != 2
        or note.get("kind") != "ambiguity_resolution"
        or note.get("decision") != "retain_current_boxes_with_remaining_uncertainty"
        or note.get("confirmed_error_remains") is not False
    ):
        raise ValueError(
            "An explicit root resolution must retain uncertainty without an unresolved confirmed error"
        )
    for name in ("photo_id", "item_key", "revision", "source_sha256", "boxes_xyxy_sha256"):
        if note.get(name) != item.get(name):
            raise ValueError("Root resolution is not bound to the final audit item")
    if (
        note.get("reviewer_kind") not in {"human", "assistant"}
        or item.get("reviewer_kind") != note.get("reviewer_kind")
        or item.get("reviewed_by") != note.get("recorded_by")
        or not has_text(note.get("recorded_by"))
        or item.get("reason") != note.get("reason")
        or not has_text(note.get("reason"))
        or not has_text(note.get("unresolved_question"))
        or note.get("uncertainty_type") not in {"class", "instance_count", "occlusion", "boundary", "mixed"}
    ):
        raise ValueError("Root resolution must state who retains which specific uncertainty and why")
    value = note.get("boxes_xyxy_normalized")
    if geometry_hash(value) != note.get("boxes_xyxy_sha256") or not same_boxes(
        xyxy_boxes(value), accepted["boxes"]
    ):
        raise ValueError("Root resolution geometry changed")
    event_map = {}
    for event in events:
        if type(event.get("id")) is not int or event["id"] in event_map:
            raise ValueError("Ambiguity event history has malformed or duplicate IDs")
        event_map[event["id"]] = event
    anchor = note.get("history_anchor", {})
    if anchor.get("id") not in event_map or any(
        anchor.get(name) != event_map[anchor["id"]].get(name) for name in ("id", "at", "kind")
    ):
        raise ValueError("Root resolution history anchor is missing or changed")
    related = sorted((event for event in events if event_links(event, pid)), key=lambda event: event["id"])
    if note.get("history_event_ids") != [event["id"] for event in related] or any(
        event["id"] > anchor["id"] for event in related
    ):
        raise ValueError("Root resolution omitted history or a later dispute/revision exists")
    final = event_map.get(note.get("final_consensus_event_id"), {})
    if (
        final.get("kind") != "review_consensus"
        or final.get("data", {}).get("key") != current
        or final["data"].get("decision") != "accept"
        or not independent_votes(provenance, current, provenance.get("author_user_id"))
        or len(provenance.get("review_votes", [])) != 2
    ):
        raise ValueError("Ambiguous review still requires two actual independent final accepts")
    votes = provenance["review_votes"]
    if sorted(final["data"].get("votes", []), key=lambda row: row["assignment_id"]) != sorted(
        votes, key=lambda row: row["assignment_id"]
    ):
        raise ValueError("Final accepted votes differ from their actual consensus event")
    for event in related:
        if event["id"] > final["id"] and event.get("kind") in {
            "manual_adjudication",
            "bbox_uncertain",
            "control_failure_audit",
            "worker_control_block",
            "rework_created",
            "rework_budget_manual",
            "review_consensus",
            "review_replacement_enqueued",
            "review_replacement_completed",
        }:
            raise ValueError("A new dispute or manual action followed the final acceptance")
    recorded = timestamp(note.get("recorded_at_utc"))
    if recorded < timestamp(final.get("at")) or recorded < timestamp(anchor.get("at")):
        raise ValueError(
            "Root resolution must be recorded after the final human acceptance and history snapshot"
        )
    raw_reference = resolution.get("raw_assignments_file")
    if not isinstance(raw_reference, dict) or raw_reference.get("sha256") != note.get(
        "raw_assignments_file", {}
    ).get("sha256"):
        raise ValueError("Raw assignment evidence differs from the root resolution")
    raw = {}
    for line in evidence_file(raw_reference, root).read_text().splitlines():
        row = json.loads(line, object_pairs_hook=unique_object)
        if not isinstance(row, dict) or not has_text(row.get("id")) or row["id"] in raw:
            raise ValueError("Ambiguity raw assignments are malformed or duplicated")
        raw[row["id"]] = row

    def answer(ident, role, worker=None, task_key=None):
        row = raw.get(ident, {})
        body = row.get("body", {})
        user = row.get("user_id")
        if (
            row.get("role") != role
            or row.get("processed") != 1
            or not has_text(user)
            or user.startswith("assistant:")
            or body.get("id") != ident
            or body.get("user_id") != user
            or worker is not None
            and user != worker
            or body.get("status") not in {"ACCEPTED", "SUBMITTED"}
            or not isinstance(body.get("tasks"), list)
            or not isinstance(body.get("solutions"), list)
            or len(body["tasks"]) != len(body["solutions"])
        ):
            raise ValueError("Ambiguous review lacks completed original human assignment evidence")
        matches = [
            (task.get("input_values", {}), solution.get("output_values", {}))
            for task, solution in zip(body["tasks"], body["solutions"])
            if str(task.get("input_values", {}).get("pid")) == str(pid)
            and (task_key is None or task.get("input_values", {}).get("task_key") == task_key)
        ]
        if len(matches) != 1:
            raise ValueError("Raw assignment does not contain the exact source photo/revision")
        return user, body, matches[0][0], matches[0][1]

    original_id = provenance.get("bbox_assignment_id")
    original_author, original_body, original_input, original_output = answer(original_id, "bbox")
    original_key = original_input.get("task_key")
    if (
        not isinstance(original_key, str)
        or not original_key.startswith(f"bbox:{pid}:")
        or original_output.get("whole_image_checked") is not True
    ):
        raise ValueError("Original human bbox provenance is incomplete")
    original_boxes = original_output.get("boxes")
    original_boxes = json.loads(original_boxes) if isinstance(original_boxes, str) else original_boxes
    original_boxes = xyxy_boxes(original_boxes)
    chain_key, chain_boxes = current, accepted["boxes"]
    created_at = timestamp(original_body.get("submitted"), True)
    chain_ids = []
    while chain_key != original_key:
        matches = [
            event
            for event in related
            if event["kind"] == "manual_adjudication"
            and event["data"].get("key") == chain_key
            and event["data"].get("decision") == "correct"
        ]
        if len(matches) != 1:
            raise ValueError("Assistant geometry lacks its full original-source correction chain")
        correction = matches[0]
        data = correction["data"]
        previous = data.get("source_item_key", "")
        if (
            data.get("method") != "assistant"
            or data.get("requires_independent_review") is not True
            or data.get("source_assignment_id") != original_id
            or not has_text(data.get("reviewer"))
            or not previous.startswith(f"bbox:{pid}:")
            or not previous.rsplit(":", 1)[-1].isdigit()
            or int(previous.rsplit(":", 1)[-1]) >= int(chain_key.rsplit(":", 1)[-1])
            or not same_boxes(xyxy_boxes(data.get("corrected_boxes")), chain_boxes)
            or correction["id"] >= final["id"]
        ):
            raise ValueError(
                "Assistant correction chain does not match accepted geometry or chronological provenance"
            )
        if not chain_ids:
            if provenance.get("author_user_id") != "assistant:" + data[
                "reviewer"
            ] or correction not in provenance.get("manual_adjudications", []):
                raise ValueError("Final assistant author/manual provenance differs from actual history")
            created_at = timestamp(correction.get("at"))
        elif correction["id"] >= chain_ids[-1]:
            raise ValueError("Assistant correction chain is not chronological")
        chain_ids.append(correction["id"])
        chain_key, chain_boxes = previous, xyxy_boxes(data.get("previous_boxes"))
    if (
        not same_boxes(chain_boxes, original_boxes)
        or not chain_ids
        and provenance.get("author_user_id") != original_author
    ):
        raise ValueError("Final candidate is not traceable to its original human source answer")
    prior_assignments = {
        vote.get("assignment_id")
        for event in related
        if event["kind"] == "review_consensus" and event["data"].get("key") != current
        for vote in event["data"].get("votes", [])
    }
    blocked_workers = {
        event.get("data", {}).get("worker") for event in events if event.get("kind") == "worker_control_block"
    }
    for vote in votes:
        worker = vote["worker"]
        if (
            worker in {original_author, provenance.get("author_user_id")}
            or worker in blocked_workers
            or vote["assignment_id"] in prior_assignments
        ):
            raise ValueError("Final reviews must be independent of the author and fresh for this revision")
        task_key = "review:" + current
        earliest_review = created_at
        replacements = [
            event
            for event in related
            if event["kind"] == "review_replacement_completed"
            and event["data"].get("replacement_assignment_id") == vote["assignment_id"]
        ]
        if replacements:
            if len(replacements) != 1:
                raise ValueError("Replacement review has duplicate completion events")
            completion = replacements[0]
            data = completion["data"]
            task_key = data.get("replacement_task_key")
            enqueued = [
                event
                for event in related
                if event["kind"] == "review_replacement_enqueued"
                and event["data"].get("replacement_task_key") == task_key
            ]
            if len(enqueued) != 1:
                raise ValueError("Replacement review lacks its unique authorization event")
            enqueued = enqueued[0]
            plan = enqueued["data"]
            if (
                data.get("enqueued_event_id") != enqueued["id"]
                or data.get("source_assignment_id") != original_id
                or data.get("source_control_block_event_id") != plan.get("source_control_block_event_id")
            ):
                raise ValueError("Replacement completion differs from its precise source authorization")
            blocked = event_map.get(plan.get("source_control_block_event_id"), {})
            retained = plan.get("retained_review_votes", [])
            invalidated = plan.get("invalidated_review_votes", [])
            other_votes = [other for other in votes if other["assignment_id"] != vote["assignment_id"]]
            if (
                blocked.get("kind") != "worker_control_block"
                or task_key != "review:" + current + ":replacement:" + str(blocked.get("id"))
                or plan.get("key") != current
                or data.get("key") != current
                or data.get("worker") != worker
                or data.get("decision") != "accept"
                or plan.get("source_assignment_id") != original_id
                or plan.get("candidate_boxes_sha256") != geometry_hash(value)
                or data.get("candidate_boxes_sha256") != geometry_hash(value)
                or not same_boxes(xyxy_boxes(plan.get("candidate_boxes")), accepted["boxes"])
                or retained != other_votes
                or data.get("retained_assignment_ids") != [other["assignment_id"] for other in other_votes]
                or not invalidated
                or data.get("invalidated_assignment_ids") != [old["assignment_id"] for old in invalidated]
                or any(
                    old.get("item_key") != current or old.get("worker") not in blocked_workers
                    for old in invalidated
                )
                or not blocked["id"] < enqueued["id"] < completion["id"] < final["id"]
            ):
                raise ValueError(
                    "Replacement review does not preserve its exact valid/invalidated votes and QC chronology"
                )
            source_invalid = {
                old["assignment_id"]
                for old in invalidated
                if old.get("worker") == blocked.get("data", {}).get("worker")
            }
            expected_invalidations = (
                [blocked["id"]] if current in blocked["data"].get("related_items", []) else []
            ) + [
                event["id"]
                for event in sorted(related, key=lambda row: row["id"])
                if blocked["id"] < event["id"] < enqueued["id"]
                and event["kind"] == "control_failure_audit"
                and event["data"].get("key") == current
                and source_invalid.intersection(event["data"].get("review_assignments", []))
            ]
            if (
                not source_invalid
                or not expected_invalidations
                or plan.get("source_invalidation_event_ids") != expected_invalidations
            ):
                raise ValueError(
                    "Replacement lacks its actual direct or later inflight QC-invalidation evidence"
                )
            for old in invalidated:
                _, _, old_input, old_output = answer(
                    old["assignment_id"], "review", old["worker"], "review:" + current
                )
                old_boxes = old_input.get("candidate_boxes")
                old_boxes = json.loads(old_boxes) if isinstance(old_boxes, str) else old_boxes
                if (
                    not same_boxes(xyxy_boxes(old_boxes), accepted["boxes"])
                    or old_input.get("source_assignment_id") != original_id
                    or old_input.get("author_user_id") != provenance.get("author_user_id")
                    or old_output.get("decision") != old.get("decision")
                    or old_output.get("whole_image_checked") is not True
                ):
                    raise ValueError("Invalidated replacement vote is missing its preserved raw answer")
            earliest_review = max(earliest_review, timestamp(enqueued.get("at")))
        _, body, inp, out = answer(vote["assignment_id"], "review", worker, task_key)
        candidate = inp.get("candidate_boxes")
        candidate = json.loads(candidate) if isinstance(candidate, str) else candidate
        if (
            inp.get("source_assignment_id") != original_id
            or inp.get("author_user_id") != provenance.get("author_user_id")
            or int(inp.get("revision", -1)) != item["revision"]
            or not same_boxes(xyxy_boxes(candidate), accepted["boxes"])
            or inp.get("candidate_status") != ("ok" if accepted["boxes"] else "empty")
            or out.get("decision") != "accept"
            or out.get("whole_image_checked") is not True
            or timestamp(body.get("created"), True) < earliest_review
            or timestamp(body.get("submitted"), True) < timestamp(body.get("created"), True)
            or timestamp(body.get("submitted"), True) > timestamp(final.get("at"))
        ):
            raise ValueError(
                "Fresh raw human review does not accept the exact final candidate after its creation"
            )
    references = resolution.get("visual_report_files")
    declared = note.get("visual_report_files")
    if (
        not isinstance(references, list)
        or not references
        or not isinstance(declared, list)
        or sorted(ref.get("sha256", "") for ref in references)
        != sorted(ref.get("sha256", "") for ref in declared)
        or len({ref.get("sha256") for ref in references}) != len(references)
    ):
        raise ValueError("Root resolution must list every actual visual report it considered")
    uncertain = False
    for reference in references:
        row, snapshot = validate_visual_report(evidence_file(reference, root), note)
        snapshot_anchor = snapshot.get("latest_local_event", {})
        if (
            snapshot_anchor.get("id") not in event_map
            or any(
                snapshot_anchor.get(name) != event_map[snapshot_anchor["id"]].get(name)
                for name in ("id", "at", "kind")
            )
            or snapshot_anchor["id"] < final["id"]
            or snapshot_anchor["id"] > anchor["id"]
        ):
            raise ValueError(
                "Visual audit snapshot must follow final acceptance and precede the root resolution"
            )
        uncertain = (
            uncertain
            or row.get("visual_uncertainty") is True
            and row.get("verdict") in {"needs_review", "reviewed_ambiguous"}
        )
    if not uncertain:
        raise ValueError("A generic ambiguity resolution needs an actual report of remaining uncertainty")
    return {
        "photo_id": pid,
        "item_key": current,
        "visual_uncertainty": True,
        "uncertainty_type": note["uncertainty_type"],
        "unresolved_question": note["unresolved_question"],
        "reason": note["reason"],
        "event_ids": note["history_event_ids"],
        "final_consensus_event_id": final["id"],
        "root_resolution_file": resolution["root_resolution_file"],
        "visual_report_files": references,
        "human_acceptance_preserved": True,
        "established_correctness": False,
    }
