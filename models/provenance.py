import json
import random
from collections import Counter
from pathlib import Path

from .schema import load_manifest, sha256_file, unique_object, validate_box


def load_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def same_boxes(left, right):
    if not isinstance(left, list) or not isinstance(right, list):
        return False
    for box in left + right:
        validate_box(box)
    key = lambda box: tuple(box[name] for name in ("left", "top", "width", "height"))
    return sorted(map(key, left)) == sorted(map(key, right))


def independent_votes(provenance, item_key, author):
    votes = provenance.get("review_votes", [])
    workers = [vote.get("worker") for vote in votes]
    assignments = [vote.get("assignment_id") for vote in votes]
    return (
        provenance.get("decision") == "accept"
        and len(votes) >= 2
        and len(set(workers)) == len(votes)
        and len(set(assignments)) == len(votes)
        and all(worker and worker != author for worker in workers)
        and all(assignments)
        and all(vote.get("decision") == "accept" and vote.get("item_key") == item_key for vote in votes)
    )


def evidence_file(reference, root):
    if (
        not isinstance(reference, dict)
        or not has_text(reference.get("path"))
        or Path(reference["path"]).is_absolute()
    ):
        raise ValueError("Audit evidence requires a portable project-relative path")
    path = (Path(root) / reference["path"]).resolve()
    if (
        not path.is_relative_to(Path(root).resolve())
        or not path.is_file()
        or sha256_file(path) != reference.get("sha256")
    ):
        raise ValueError("Audit evidence is missing, changed, or outside the project")
    return path


def xyxy_boxes(value):
    if not isinstance(value, list) or any(not isinstance(box, list) or len(box) != 4 for box in value):
        raise ValueError("Invalid audit xyxy boxes")
    result = [
        {"left": box[0], "top": box[1], "width": box[2] - box[0], "height": box[3] - box[1]} for box in value
    ]
    for box in result:
        validate_box(box)
    return result


def original_bbox_assignments(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line, object_pairs_hook=unique_object)
        if not isinstance(row, dict) or not has_text(row.get("id")) or row["id"] in result:
            raise ValueError("Malformed or duplicated raw assignment evidence")
        result[row["id"]] = row
    return result


def validate_original_bbox(provenance, pid, assignments, independent_reviewer=None):
    raw = assignments.get(provenance.get("bbox_assignment_id"), {})
    body = raw.get("body", {})
    if (
        not isinstance(body, dict)
        or raw.get("role") != "bbox"
        or raw.get("processed") != 1
        or body.get("status") not in {"SUBMITTED", "ACCEPTED"}
        or body.get("id") != raw.get("id")
        or not has_text(raw.get("user_id"))
        or body.get("user_id") != raw["user_id"]
        or independent_reviewer is not None
        and raw["user_id"] == independent_reviewer
    ):
        raise ValueError("Adjudication lacks completed original raw bbox evidence or required independence")
    tasks = body.get("tasks")
    if not isinstance(tasks, list) or any(
        not isinstance(task, dict) or not isinstance(task.get("input_values"), dict) for task in tasks
    ):
        raise ValueError("Adjudication original raw tasks are malformed")
    keys = [task["input_values"].get("task_key") for task in tasks]
    matches = [
        key
        for key in keys
        if isinstance(key, str)
        and len(key.split(":")) == 3
        and key.startswith(f"bbox:{pid}:")
        and key.rsplit(":", 1)[-1].isascii()
        and key.rsplit(":", 1)[-1].isdigit()
    ]
    if len(matches) != 1:
        raise ValueError("Adjudication original raw task belongs to another photo")
    return raw


def validate_assisted_raw(provenance, pid, assignments, checked):
    original = validate_original_bbox(provenance, pid, assignments)
    references = checked.get("proof", {}).get("historical_review_assignments")
    if not isinstance(references, list) or not references:
        raise ValueError("Assisted result lacks its original independent crowd-review stage")
    seen = set()
    for reference in references:
        if not isinstance(reference, dict) or any(
            not has_text(reference.get(key)) for key in ("assignment_id", "user_id", "task_key")
        ):
            raise ValueError("Malformed assisted historical-review reference")
        identity = tuple(reference[key] for key in ("assignment_id", "user_id", "task_key"))
        parts = reference["task_key"].split(":")
        if (
            identity in seen
            or len(parts) not in {4, 6}
            or parts[:3] != ["review", "bbox", str(pid)]
            or not parts[3].isascii()
            or not parts[3].isdigit()
            or len(parts) == 6
            and (parts[4] != "replacement" or not parts[5].isascii() or not parts[5].isdigit())
        ):
            raise ValueError("Historical review is duplicated or belongs to another photo")
        seen.add(identity)
        raw = assignments.get(reference["assignment_id"], {})
        body = raw.get("body", {})
        if (
            not isinstance(body, dict)
            or raw.get("role") != "review"
            or raw.get("processed") != 1
            or raw.get("user_id") != reference["user_id"]
            or body.get("user_id") != raw.get("user_id")
            or body.get("id") != raw.get("id")
            or body.get("status") not in {"SUBMITTED", "ACCEPTED"}
            or reference["user_id"] == original["user_id"]
        ):
            raise ValueError("Historical crowd review is incomplete, mismatched or a self-review")
        tasks = body.get("tasks")
        if not isinstance(tasks, list) or any(
            not isinstance(task, dict) or not isinstance(task.get("input_values"), dict) for task in tasks
        ):
            raise ValueError("Historical raw review task is malformed")
        if sum(task["input_values"].get("task_key") == reference["task_key"] for task in tasks) != 1:
            raise ValueError("Historical raw review lacks the exact referenced task")
    return references


def validate_ambiguous_audit(item, accepted, events, root):
    if item.get("ambiguity_resolution", {}).get("schema_version") == 2:
        from .ambiguity import validate_ambiguous_v2

        return validate_ambiguous_v2(item, accepted, events, root)
    pid = item.get("photo_id")
    current, rejected, restored = "bbox:717180647:3", "bbox:717180647:2", "bbox:717180647:1"
    provenance = accepted["provenance"]
    resolution = item.get("ambiguity_resolution", {})
    if (
        pid != 717180647
        or item.get("item_key") != current
        or provenance.get("item_key") != current
        or item.get("visual_uncertainty") is not True
        or item.get("corrected_boxes") is not None
        or not has_text(item.get("reason"))
        or not same_boxes(item.get("boxes_before_audit"), accepted["boxes"])
    ):
        raise ValueError("Ambiguous audit is restricted to the unchanged reviewed 717180647 revision 3")
    if (
        resolution.get("outcome") != "retained_after_independent_review"
        or resolution.get("accepted_item_key") != current
        or resolution.get("rejected_candidate_item_key") != rejected
        or resolution.get("restored_from_item_key") != restored
    ):
        raise ValueError("Ambiguous audit lacks its explicit historical resolution")
    ids = resolution.get("event_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != 5
        or any(type(value) is not int for value in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Ambiguous audit requires five distinct actual event references")
    by_id = {event["id"]: event for event in events}
    if not set(ids) <= set(by_id):
        raise ValueError("Ambiguous audit references missing events")
    selected = [by_id[ident] for ident in ids]

    def one(kind, key, decision=None):
        matches = [
            event
            for event in selected
            if event["kind"] == kind
            and event["data"].get("key") == key
            and (decision is None or event["data"].get("decision") == decision)
        ]
        if len(matches) != 1:
            raise ValueError("Ambiguous audit event history does not match the claimed resolution")
        return matches[0]

    historical = one("review_consensus", restored, "accept")
    declined = one("review_consensus", rejected, "rework")
    correction = one("manual_adjudication", current, "correct")
    authorization = one("extra_review_round_authorized", rejected, "correct")
    final = one("review_consensus", current, "accept")
    data, plan = correction["data"], authorization["data"]
    if (
        not historical["id"] < declined["id"] < correction["id"] < authorization["id"] < final["id"]
        or data.get("method") != "assistant"
        or data.get("source_item_key") != rejected
        or data.get("restored_from_item_key") != restored
        or data.get("requires_independent_review") is not True
        or plan.get("method") != "assistant"
        or plan.get("new_item_key") != current
        or plan.get("restore_from_item_key") != restored
    ):
        raise ValueError("Ambiguous audit is not bound to the actual assistant restoration sequence")
    if (
        not same_boxes(xyxy_boxes(data.get("corrected_boxes")), accepted["boxes"])
        or not same_boxes(xyxy_boxes(plan.get("restored_boxes")), accepted["boxes"])
        or plan.get("source_assignment_id") != provenance.get("bbox_assignment_id")
        or data.get("source_assignment_id") != provenance.get("bbox_assignment_id")
    ):
        raise ValueError("Ambiguous audit restored geometry or source assignment differs")
    if plan.get("historical_accept_votes") != historical["data"].get("votes") or plan.get(
        "current_rework_votes"
    ) != declined["data"].get("votes"):
        raise ValueError("Ambiguous audit plan votes differ from actual consensus events")
    current_votes = final["data"].get("votes")
    if (
        not isinstance(current_votes, list)
        or sorted(current_votes, key=lambda v: v["assignment_id"])
        != sorted(provenance.get("review_votes", []), key=lambda v: v["assignment_id"])
        or not independent_votes(provenance, current, provenance.get("author_user_id"))
    ):
        raise ValueError("Ambiguous audit requires the same independently accepted final revision")
    raw_path = evidence_file(resolution.get("raw_assignments_file"), root)
    raw = {}
    for line in raw_path.read_text().splitlines():
        row = json.loads(line, object_pairs_hook=unique_object)
        if not isinstance(row, dict) or not has_text(row.get("id")) or row["id"] in raw:
            raise ValueError("Ambiguous audit raw assignments are malformed or duplicated")
        raw[row["id"]] = row

    def answer(ident, role, worker, task_key):
        row = raw.get(ident, {})
        body = row.get("body", {})
        if (
            row.get("role") != role
            or row.get("processed") != 1
            or row.get("user_id") != worker
            or body.get("user_id") != worker
            or body.get("id") != ident
            or body.get("status") not in {"ACCEPTED", "SUBMITTED"}
            or not isinstance(body.get("tasks"), list)
            or not isinstance(body.get("solutions"), list)
            or len(body["tasks"]) != len(body["solutions"])
        ):
            raise ValueError("Ambiguous audit lacks completed raw assignment evidence")
        matches = [
            (task, solution.get("output_values", {}))
            for task, solution in zip(body["tasks"], body["solutions"])
            if task.get("input_values", {}).get("task_key") == task_key
        ]
        if len(matches) != 1:
            raise ValueError("Ambiguous audit raw assignment does not contain the exact revision")
        return matches[0]

    author = plan.get("historical_author")
    if not has_text(author) or author.startswith("assistant:"):
        raise ValueError("Ambiguous audit restoration must originate from a human bbox author")
    _, original = answer(provenance["bbox_assignment_id"], "bbox", author, restored)
    original_boxes = original.get("boxes")
    original_boxes = json.loads(original_boxes) if isinstance(original_boxes, str) else original_boxes
    if not same_boxes(xyxy_boxes(original_boxes), accepted["boxes"]):
        raise ValueError("Ambiguous audit does not exactly restore the original human boxes")
    assignment_sets = []
    for event, key, decision, candidate in (
        (historical, restored, "accept", plan["restored_boxes"]),
        (declined, rejected, "rework", data["previous_boxes"]),
        (final, current, "accept", data["corrected_boxes"]),
    ):
        votes = event["data"].get("votes", [])
        workers = [vote.get("worker") for vote in votes]
        assignments = [vote.get("assignment_id") for vote in votes]
        if (
            len(votes) != 2
            or len(set(workers)) != 2
            or len(set(assignments)) != 2
            or any(not worker or worker in {author, provenance.get("author_user_id")} for worker in workers)
        ):
            raise ValueError("Ambiguous audit consensus lacks two independent reviewers")
        assignment_sets.append(set(assignments))
        for vote in votes:
            task, output = answer(vote["assignment_id"], "review", vote["worker"], "review:" + key)
            candidate_boxes = task["input_values"].get("candidate_boxes")
            candidate_boxes = (
                json.loads(candidate_boxes) if isinstance(candidate_boxes, str) else candidate_boxes
            )
            if (
                vote.get("item_key") != key
                or vote.get("decision") != decision
                or output.get("decision") != decision
                or output.get("whole_image_checked") is not True
                or not same_boxes(xyxy_boxes(candidate_boxes), xyxy_boxes(candidate))
                or decision == "rework"
                and (not has_text(vote.get("reason")) or output.get("reason") != vote["reason"])
            ):
                raise ValueError("Ambiguous audit recorded votes differ from raw answers")
    if any(assignment_sets[a] & assignment_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Ambiguous audit requires fresh review assignments for each revision")
    references = item.get("additional_evidence_files", [])
    if (
        not isinstance(references, list)
        or {reference.get("kind") for reference in references}
        != {"ambiguity_visual_audit", "source_series_review"}
        or len(references) != 2
    ):
        raise ValueError("Ambiguous audit requires both visual and source-series evidence")
    documents = {reference["kind"]: load_json(evidence_file(reference, root)) for reference in references}
    visual, series = documents["ambiguity_visual_audit"], documents["source_series_review"]
    if (
        visual.get("photo_id") != pid
        or visual.get("item_key") != current
        or visual.get("uncertainty_remains") is not True
        or not has_text(visual.get("reasoning"))
        or visual.get("source_image_sha256") != item.get("source_sha256")
        or not same_boxes(xyxy_boxes(visual.get("boxes_xyxy_normalized")), accepted["boxes"])
    ):
        raise ValueError("Ambiguity visual evidence differs from the final source or revision")
    if (
        series.get("target_photo_id") != pid
        or not has_text(series.get("conclusion"))
        or len(series.get("photos", [])) < 2
        or not any(
            photo.get("photo_id") == pid and photo.get("sha256") == item.get("source_sha256")
            for photo in series["photos"]
        )
    ):
        raise ValueError("Ambiguity source-series evidence is missing or mismatched")
    return {"photo_id": pid, "item_key": current, "visual_uncertainty": True, "event_ids": ids}


def validate_gold_provenance(gold, gold_path, manifest_path, provenance_path, audit_path, events_path):
    from scripts.make_audit_queue import dispute_provenance

    exported = load_json(provenance_path)
    events = load_json(events_path)
    if not isinstance(exported, list):
        raise ValueError("Accepted provenance export must be a JSON array")
    by_id = {}
    review_modes = Counter()
    human_checks = {}
    assisted_checks = {}
    raw_assignments = None
    for row in exported:
        if (
            not isinstance(row, dict)
            or not str(row.get("pid", "")).isascii()
            or not str(row.get("pid", "")).isdigit()
        ):
            raise ValueError("Invalid photo ID in accepted provenance export")
        pid = int(row["pid"])
        if pid in by_id or pid not in gold:
            raise ValueError("Duplicate or unexpected photo ID in accepted provenance export")
        by_id[pid] = row
        if not same_boxes(row.get("boxes"), gold[pid]["boxes"]):
            raise ValueError(f"Gold differs from accepted provenance for photo {pid}")
        provenance = row.get("provenance", {})
        item_key = provenance.get("item_key", "")
        if not item_key.startswith(f"bbox:{pid}:") or not item_key.rsplit(":", 1)[-1].isdigit():
            raise ValueError(f"Invalid accepted revision key for photo {pid}")
        author = provenance.get("author_user_id")
        if not author or not provenance.get("bbox_assignment_id"):
            raise ValueError(f"Missing original human bbox provenance for photo {pid}")
        manual = provenance.get("manual_adjudications", [])
        if not isinstance(manual, list):
            raise ValueError(f"Invalid manual adjudication history for photo {pid}")
        if provenance.get("decision") in {"assisted_accept", "assisted_correct"}:
            from crowd.assisted_review import validated_assisted_export

            checked, bundle, answer, selected = validated_assisted_export(
                provenance, row["boxes"], events, manifest_path, Path(manifest_path).resolve().parent.parent
            )
            if (
                checked.get("verified") is not True
                or checked.get("method") != "assistant"
                or checked.get("independent_human_verification") is not False
            ):
                raise ValueError("Assisted adjudication must disclose its non-independent model provenance")
            if raw_assignments is None:
                raw_assignments = original_bbox_assignments(
                    Path(provenance_path).parent / "raw_assignments.jsonl"
                )
            validate_assisted_raw(provenance, pid, raw_assignments, checked)
            assisted_checks[pid] = dict(
                checked,
                uncertainty_remains=answer["uncertainty_remains"],
                uncertainty_note=answer.get("uncertainty_note"),
            )
            review_modes["team_assisted_adjudication"] += 1
            continue
        if manual:
            latest = max(manual, key=lambda event: event["id"])
            data = latest.get("data", {})
            source_key = data.get("source_item_key", "")
            assistant_revision = (
                data.get("key") == item_key
                and data.get("method") == "assistant"
                and data.get("decision") == "correct"
                and data.get("requires_independent_review") is True
                and source_key.startswith(f"bbox:{pid}:")
                and source_key.rsplit(":", 1)[-1].isdigit()
                and int(source_key.rsplit(":", 1)[-1]) < int(item_key.rsplit(":", 1)[-1])
                and author == "assistant:" + data.get("reviewer", "")
            )
            if assistant_revision and independent_votes(provenance, item_key, author):
                review_modes["assistant_corrected_then_dual_human_review"] += 1
                continue
            if (
                data.get("key") != item_key
                or data.get("method") != "human"
                or data.get("decision") not in {"accept", "correct"}
                or not has_text(data.get("reviewer"))
                or not has_text(data.get("reason"))
                or data["reviewer"] == author
            ):
                raise ValueError(f"Photo {pid} has no independent human verification after its manual change")
            if provenance.get("decision") not in {"manual_accept", "manual_correct"}:
                raise ValueError(f"Manual decision mismatch for photo {pid}")
            from crowd.human_review import validated_human_export

            checked, bundle, answer, selected = validated_human_export(
                provenance, row["boxes"], events, manifest_path, Path(manifest_path).resolve().parent.parent
            )
            if raw_assignments is None:
                raw_assignments = original_bbox_assignments(
                    Path(provenance_path).parent / "raw_assignments.jsonl"
                )
            validate_original_bbox(provenance, pid, raw_assignments, checked["reviewer"])
            human_checks[pid] = checked
            review_modes["human_adjudication"] += 1
        else:
            if not independent_votes(provenance, item_key, author):
                raise ValueError(f"Photo {pid} lacks two distinct independent accepting human reviews")
            review_modes["two_independent_crowd_reviews"] += 1
    if set(by_id) != set(gold):
        raise ValueError("Accepted provenance must cover every gold photo exactly")
    audit = load_json(audit_path)
    gold_hash = sha256_file(gold_path)
    events_hash = sha256_file(events_path)
    if audit.get("final_annotation_file_sha256", audit.get("annotation_file_sha256")) != gold_hash:
        raise ValueError("Audit is not bound to the final gold file")
    if audit.get("manifest_file_sha256") != sha256_file(manifest_path):
        raise ValueError("Audit manifest checksum differs")
    if audit.get("final_audit_events_file_sha256", audit.get("audit_events_file_sha256")) != events_hash:
        raise ValueError("Audit is not bound to the final event history")
    items = audit.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("A completed sample audit is required")
    audited = set()
    audit_kinds = Counter()
    ambiguous = []
    events = load_json(events_path)
    manifest_rows = {row["photo_id"]: row for row in load_manifest(manifest_path)}
    for item in items:
        pid = item.get("photo_id")
        if type(pid) is not int or pid not in gold or pid in audited:
            raise ValueError("Audit contains duplicate or unexpected photo IDs")
        audited.add(pid)
        kind = item.get("reviewer_kind")
        if (
            kind not in {"human", "assistant"}
            or not has_text(item.get("reviewed_by"))
            or not has_text(item.get("reason"))
        ):
            raise ValueError(f"Audit for photo {pid} lacks explicit reviewer provenance")
        if item.get("human_review_import_key") is not None:
            checked = human_checks.get(pid, {})
            if (
                item["human_review_import_key"] != checked.get("proof", {}).get("import_key")
                or kind != "human"
                or item.get("reviewed_by") != checked.get("reviewer")
                or item.get("source_or_overlay_viewed") is not True
                or item.get("verdict") != "correct"
            ):
                raise ValueError("Transferred human visual audit differs from actual received answer")
        if pid in assisted_checks:
            checked = assisted_checks[pid]
            if (
                item.get("assisted_review_import_key") != checked.get("proof", {}).get("import_key")
                or kind != "assistant"
                or item.get("reviewed_by") != checked.get("reviewer")
                or item.get("source_or_overlay_viewed") is not True
                or item.get("independent_human_verification") is not False
                or item.get("verdict") != "correct"
                or item.get("item_key") != checked.get("item_key")
                or item.get("source_sha256") != checked.get("source_sha256")
                or item.get("boxes_xyxy_sha256") != checked.get("after_boxes_sha256")
                or item.get("visual_uncertainty") is not checked["uncertainty_remains"]
                or item.get("uncertainty_note") != checked["uncertainty_note"]
            ):
                raise ValueError(
                    "Assisted visual audit is missing, mislabeled, or differs from its verified proof"
                )
        elif item.get("assisted_review_import_key") is not None:
            raise ValueError("Assisted audit cannot stand in for another verification mode")
        if item.get("verdict") == "reviewed_ambiguous":
            if item.get("source_sha256") != (
                manifest_rows[pid].get("sha256") or manifest_rows[pid].get("expected_sha256")
            ):
                raise ValueError("Ambiguous audit source differs from the final manifest")
            ambiguous.append(
                validate_ambiguous_audit(
                    item, by_id[pid], events, Path(manifest_path).resolve().parent.parent
                )
            )
        elif item.get("verdict") not in {"correct", "missed_object", "extra_box", "boundary"}:
            raise ValueError(f"Audit for photo {pid} is unfinished or has an unresolved technical problem")
        checked_boxes = item.get("corrected_boxes")
        if checked_boxes is None:
            if item["verdict"] not in {"correct", "reviewed_ambiguous"}:
                raise ValueError(f"Audit correction for photo {pid} has no verified final boxes")
            checked_boxes = item.get("boxes_before_audit")
        if not same_boxes(checked_boxes, gold[pid]["boxes"]):
            raise ValueError(f"Audit boxes differ from final accepted gold for photo {pid}")
        audit_kinds[kind] += 1
    mandatory, ignored, event_count = dispute_provenance(Path(events_path), set(gold))
    sample_size = min(40, len(gold))
    sample = set(random.Random(audit.get("seed", 25)).sample(sorted(gold), sample_size))
    if not sample <= audited or not set(mandatory) <= audited:
        raise ValueError("Audit must cover the random sample and every disputed or corrected photo")
    if not set(assisted_checks) <= audited:
        raise ValueError("Every assisted adjudication requires its actual bound final audit")
    if (assisted_checks or audit.get("full_dataset_audit") is True) and (
        audited != set(gold) or set(gold) != set(manifest_rows)
    ):
        raise ValueError("Full-dataset source audit must cover every gold photo without exclusions")
    human_modes = {key: value for key, value in review_modes.items() if key != "team_assisted_adjudication"}
    assisted = {
        "photos": len(assisted_checks),
        "photo_ids": sorted(assisted_checks),
        "independent_human_verification": False,
        "remaining_uncertainty_photo_ids": sorted(
            pid for pid, checked in assisted_checks.items() if checked["uncertainty_remains"]
        ),
    }
    note = (
        "Team-assisted final adjudications are model corrections, not independent human verification. Original crowd answers and verification histories are preserved."
        if assisted_checks
        else "Assistant audit and completed ambiguous review are disclosed separately; every final annotation has independent human review or human adjudication."
    )
    return {
        "verified": True,
        "photos": len(gold),
        "gold_sha256": gold_hash,
        "accepted_export_sha256": sha256_file(provenance_path),
        "audit_sha256": sha256_file(audit_path),
        "audit_events_sha256": events_hash,
        "review_modes": dict(review_modes),
        "human_verification": human_modes,
        "team_assisted_adjudication": assisted,
        "all_annotations_independently_human_verified": not assisted_checks,
        "audited_images": len(audited),
        "audit_reviewer_kinds": dict(audit_kinds),
        "reviewed_ambiguous": ambiguous,
        "mandatory_disputed_images": len(mandatory),
        "audit_events": event_count,
        "ignored_non_main_event_references": len(ignored),
        "note": note,
    }
