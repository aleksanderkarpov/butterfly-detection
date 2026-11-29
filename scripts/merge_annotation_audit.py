import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.provenance import (
    evidence_file,
    has_text,
    load_json,
    same_boxes,
    validate_ambiguous_audit,
    xyxy_boxes,
)
from models.schema import load_manifest, read_jsonl, sha256_file
from scripts.make_audit_queue import dispute_provenance
from scripts.snapshot_annotation_audit import box_hash


class EvidenceStore:
    def __init__(self, root, directory):
        self.root = Path(root).resolve()
        self.directory = Path(directory).resolve()
        if not self.directory.is_relative_to(self.root / "docs/final") or self.directory.exists():
            raise ValueError("Choose a new evidence directory under docs/final")
        self.directory.mkdir(parents=True, exist_ok=False)

    def copy(self, source, group=None, kind=None):
        source = Path(source).resolve()
        if not source.is_relative_to(self.root) or source.suffix not in {".json", ".jsonl"}:
            raise ValueError("Audit evidence must be an explicit project JSON/JSONL file")
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        destination = self.directory / (group or digest) / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != content:
                raise ValueError("Audit evidence copy collision")
        else:
            with destination.open("xb") as stream:
                stream.write(content)
            destination.chmod(0o444)
        result = {"path": destination.relative_to(self.root).as_posix(), "sha256": digest}
        if kind:
            result["kind"] = kind
        return result


def rows_by_id(rows, field="photo_id"):
    result = {}
    if not isinstance(rows, list):
        raise ValueError("Expected an audit item list")
    for row in rows:
        if not isinstance(row, dict) or type(row.get(field)) is not int or row[field] in result:
            raise ValueError("Audit photo IDs must be unique integers")
        result[row[field]] = row
    return result


def batch_candidates(path, store):
    path = Path(path)
    if path.name != "review_results.json":
        raise ValueError("Use actual review_results.json, not an unreviewed template")
    result = load_json(path)
    snapshot_path = path.parent / "snapshot.json"
    snapshot = load_json(snapshot_path)
    checksums = load_json(path.parent / "checksums.json")
    for name in ("snapshot.json", "annotations.jsonl", "review_template.json"):
        if sha256_file(path.parent / name) != checksums.get(name):
            raise ValueError("An immutable audit batch file changed: " + name)
    if result.get("snapshot_sha256") != sha256_file(snapshot_path):
        raise ValueError("Review results do not match their immutable snapshot")
    frozen = rows_by_id(snapshot.get("items"))
    reviewed = rows_by_id(result.get("items"))
    if not set(reviewed) <= set(frozen):
        raise ValueError("Review results include photos outside the assigned snapshot")
    group = sha256_file(path)
    references = [store.copy(path, group)] + [
        store.copy(path.parent / name, group)
        for name in ("snapshot.json", "annotations.jsonl", "review_template.json", "checksums.json")
    ]
    candidates = []
    for pid, row in reviewed.items():
        item = frozen[pid]
        problems = []
        for key in ("photo_id", "item_key", "revision", "source_sha256", "boxes_xyxy_sha256"):
            if row.get(key) != item.get(key):
                problems.append("batch_binding_changed:" + key)
        frozen_boxes = item.get("boxes_xyxy_normalized")
        if (
            box_hash(frozen_boxes) != item.get("boxes_xyxy_sha256")
            or not same_boxes(xyxy_boxes(frozen_boxes), item.get("annotation_ltwh", {}).get("boxes"))
            or not same_boxes(row.get("boxes_before_audit"), item.get("annotation_ltwh", {}).get("boxes"))
        ):
            problems.append("batch_geometry_changed")
        if result.get("audit_performed") is not True or row.get("source_or_overlay_viewed") is not True:
            problems.append("no_recorded_visual_review")
        candidates.append(
            dict(
                row,
                transfer_problems=problems,
                snapshot_manifest_sha256=snapshot.get("manifest_sha256"),
                history_anchor=snapshot.get("latest_local_event"),
                audit_evidence=references,
                original_review=dict(row),
                original_report_sha256=group,
            )
        )
    return candidates


def pilot_candidates(path, store, raw_assignments, ambiguity_series, events):
    path = Path(path)
    report = load_json(path)
    if report.get("audit_kind") != "consolidation_of_assistant_visual_audits_and_observed_human_review_votes":
        raise ValueError("Unsupported pilot audit format")
    snapshot_path = path.parent / report["source_snapshot"]
    if sha256_file(snapshot_path) != report.get("source_snapshot_sha256"):
        raise ValueError("Pilot snapshot checksum differs")
    snapshot = load_json(snapshot_path)
    frozen = {int(row["pid"]): row for row in snapshot["items"]}
    group = sha256_file(path)
    references = [store.copy(path, group), store.copy(snapshot_path, group)]
    for name, digest in report["source_reports"].items():
        if Path(name).name != name or sha256_file(path.parent / name) != digest:
            raise ValueError("Pilot supporting report changed")
        references.append(store.copy(path.parent / name, group))
    candidates = []
    for pid, row in rows_by_id(report["items"]).items():
        item = frozen[pid]
        problems = []
        if (
            row.get("item_key") != item["key"]
            or row.get("boxes") != item["boxes"]
            or row.get("boxes_sha256") != box_hash(item["boxes"])
        ):
            problems.append("pilot_snapshot_binding_changed")
        evidence_name = row.get("evidence_report")
        if evidence_name not in report["source_reports"]:
            problems.append("pilot_actual_visual_report_missing")
        else:
            source = load_json(path.parent / evidence_name)
            if isinstance(source.get("items"), list):
                source = rows_by_id(source["items"]).get(pid, {})
            source_item = source.get("latest_item", source)
            source_key = source_item.get("item_key", source_item.get("key"))
            source_boxes = source_item.get("boxes", source_item.get("boxes_xyxy_normalized"))
            if (
                source_key != item["key"]
                or source_boxes != item["boxes"]
                or not has_text(source.get("verdict"))
            ):
                problems.append("pilot_actual_visual_report_binding_changed")
        verdict = row.get("verdict")
        if verdict in {
            "correct_after_boundary_correction",
            "correct_after_boundary_correction_and_fresh_review",
        }:
            verdict = "correct"
        ambiguous = (
            pid == 717180647 and verdict == "human_accepted_with_remaining_assistant_visual_uncertainty"
        )
        candidate = {
            "photo_id": pid,
            "item_key": item["key"],
            "revision": item["revision"],
            "source_sha256": row.get("source_sha256"),
            "boxes_xyxy_sha256": row.get("boxes_sha256"),
            "boxes_before_audit": xyxy_boxes(item["boxes"]),
            "corrected_boxes": None,
            "reviewed_by": report.get("reviewed_by"),
            "reviewer_kind": row.get("reviewer_kind"),
            "verdict": "reviewed_ambiguous" if ambiguous else verdict,
            "reason": row.get("reasoning"),
            "visual_uncertainty": row.get("remaining_visual_uncertainty"),
            "source_or_overlay_viewed": True,
            "transfer_problems": problems,
            "snapshot_manifest_sha256": None,
            "history_anchor": snapshot.get("latest_local_event"),
            "audit_evidence": references,
            "original_review": dict(row),
        }
        if ambiguous:
            if raw_assignments is None or ambiguity_series is None:
                problems.append("ambiguity_supporting_evidence_missing")
            else:
                relevant = [
                    event["id"]
                    for event in events
                    if event["kind"] == "review_consensus"
                    and event["data"].get("key")
                    in {"bbox:717180647:1", "bbox:717180647:2", "bbox:717180647:3"}
                    or event["kind"] == "manual_adjudication"
                    and event["data"].get("key") == "bbox:717180647:3"
                    or event["kind"] == "extra_review_round_authorized"
                    and event["data"].get("new_item_key") == "bbox:717180647:3"
                ]
                candidate["ambiguity_resolution"] = {
                    "outcome": "retained_after_independent_review",
                    "accepted_item_key": item["key"],
                    "rejected_candidate_item_key": "bbox:717180647:2",
                    "restored_from_item_key": "bbox:717180647:1",
                    "event_ids": relevant,
                    "raw_assignments_file": store.copy(raw_assignments),
                }
                candidate["additional_evidence_files"] = [
                    store.copy(path.parent / "717180647_rev3_audit.json", group, "ambiguity_visual_audit"),
                    store.copy(ambiguity_series, kind="source_series_review"),
                ]
        candidates.append(candidate)
    return candidates


def ambiguity_candidates(path, store):
    path = Path(path)
    note = load_json(path)
    if (
        note.get("schema_version") != 2
        or note.get("kind") != "ambiguity_resolution"
        or type(note.get("photo_id")) is not int
    ):
        raise ValueError("Use an explicit version2 root ambiguity-resolution record")
    references, visual, snapshots, problems = [], [], [], []
    for reference in note.get("visual_report_files", []):
        source = evidence_file(reference, store.root)
        candidates = [
            candidate
            for candidate in batch_candidates(source, store)
            if candidate["photo_id"] == note["photo_id"]
        ]
        if len(candidates) != 1:
            raise ValueError("Root ambiguity resolution references a missing visual finding")
        candidate = candidates[0]
        references.extend(candidate["audit_evidence"])
        visual.append(candidate["audit_evidence"][0])
        snapshots.append(candidate.get("snapshot_manifest_sha256"))
        problems.extend(candidate["transfer_problems"])
    if not visual or len(set(snapshots)) != 1:
        raise ValueError("Root ambiguity resolution needs actual reports of one unchanged manifest")
    raw = store.copy(evidence_file(note.get("raw_assignments_file"), store.root))
    root_record = store.copy(path)
    references.extend([raw, root_record])
    resolution = {
        "schema_version": 2,
        "outcome": "reviewed_with_remaining_uncertainty",
        "accepted_item_key": note.get("item_key"),
        "root_resolution_file": root_record,
        "raw_assignments_file": raw,
        "visual_report_files": visual,
    }
    return [
        {
            "photo_id": note["photo_id"],
            "item_key": note.get("item_key"),
            "revision": note.get("revision"),
            "source_sha256": note.get("source_sha256"),
            "boxes_xyxy_sha256": note.get("boxes_xyxy_sha256"),
            "boxes_before_audit": xyxy_boxes(note.get("boxes_xyxy_normalized")),
            "corrected_boxes": None,
            "reviewed_by": note.get("recorded_by"),
            "reviewer_kind": note.get("reviewer_kind"),
            "verdict": "reviewed_ambiguous",
            "reason": note.get("reason"),
            "visual_uncertainty": True,
            "source_or_overlay_viewed": True,
            "transfer_problems": problems,
            "snapshot_manifest_sha256": snapshots[0],
            "history_anchor": note.get("history_anchor"),
            "audit_evidence": references,
            "original_review": dict(note),
            "original_report_sha256": sha256_file(path),
            "ambiguity_resolution": resolution,
            "resolved_visual_report_sha256": [reference["sha256"] for reference in visual],
        }
    ]


def merge(
    queue_path,
    annotations_path,
    manifest_path,
    provenance_path,
    events_path,
    reviews,
    evidence_dir,
    pilot_report=None,
    raw_assignments=None,
    ambiguity_series=None,
    ambiguity_resolutions=None,
):
    root = Path(manifest_path).resolve().parent.parent
    queue = load_json(queue_path)
    annotations = read_jsonl(annotations_path)
    manifest = {row["photo_id"]: row for row in load_manifest(manifest_path)}
    if len(annotations) != 400 or set(annotations) != set(manifest):
        raise ValueError("Final audit merge requires the complete 400-image export and manifest")
    hashes = {
        "annotation_file_sha256": sha256_file(annotations_path),
        "manifest_file_sha256": sha256_file(manifest_path),
        "audit_events_file_sha256": sha256_file(events_path),
    }
    if (
        any(queue.get(key) != digest for key, digest in hashes.items())
        or queue.get("missing_dispute_provenance") is not False
    ):
        raise ValueError("Audit queue hashes or complete event provenance differ from the final inputs")
    items = rows_by_id(queue.get("items"))
    if not set(items) <= set(annotations) or any(item.get("verdict") is not None for item in items.values()):
        raise ValueError("Use an unmodified pending final audit queue")
    mandatory, ignored, event_count = dispute_provenance(Path(events_path), set(annotations))
    required = set(random.Random(queue.get("seed", 25)).sample(sorted(annotations), 40)) | set(mandatory)
    if queue.get("full_dataset_audit") is True:
        required = set(annotations)
    if not required <= set(items):
        raise ValueError("Final audit queue omitted random or mandatory disputed photos")
    events = load_json(events_path)
    event_map = {event["id"]: event for event in events}
    accepted = {}
    for row in load_json(provenance_path):
        pid = int(row["pid"])
        if (
            pid in accepted
            or pid not in annotations
            or not same_boxes(row.get("boxes"), annotations[pid]["boxes"])
        ):
            raise ValueError("Final accepted provenance IDs or geometry differ")
        key = row.get("provenance", {}).get("item_key", "")
        if not key.startswith(f"bbox:{pid}:") or not key.rsplit(":", 1)[-1].isdigit():
            raise ValueError("Final accepted revision key is invalid")
        accepted[pid] = row
    if set(accepted) != set(annotations):
        raise ValueError("Final accepted provenance must cover all 400 photos")
    for pid, item in items.items():
        if not same_boxes(item.get("boxes_before_audit"), annotations[pid]["boxes"]) or item.get(
            "provenance_event_references", []
        ) != mandatory.get(pid, []):
            raise ValueError("Final queue geometry or mandatory event references changed")
    store = EvidenceStore(root, evidence_dir)
    candidates = defaultdict(list)
    for path in reviews:
        for candidate in batch_candidates(path, store):
            candidates[candidate["photo_id"]].append(candidate)
    if pilot_report is not None:
        for candidate in pilot_candidates(pilot_report, store, raw_assignments, ambiguity_series, events):
            candidates[candidate["photo_id"]].append(candidate)
    for path in ambiguity_resolutions or []:
        for candidate in ambiguity_candidates(path, store):
            candidates[candidate["photo_id"]].append(candidate)
    from crowd.human_review import human_audit_candidates

    for candidate in human_audit_candidates(accepted, events, manifest_path, root):
        candidate["audit_evidence"] = [
            store.copy(evidence_file(reference, root)) for reference in candidate["audit_evidence"]
        ]
        candidates[candidate["photo_id"]].append(candidate)
    if any(
        row["provenance"].get("decision") in {"assisted_accept", "assisted_correct"}
        for row in accepted.values()
    ):
        from crowd.assisted_review import assisted_audit_candidates

        for candidate in assisted_audit_candidates(accepted, events, manifest_path, root):
            candidate["audit_evidence"] = [
                store.copy(evidence_file(reference, root)) for reference in candidate["audit_evidence"]
            ]
            candidates[candidate["photo_id"]].append(candidate)
    if not set(candidates) <= set(annotations):
        raise ValueError("Review evidence contains an unexpected photo ID")
    counts = {"transferred": 0, "pending": 0, "reviewed_ambiguous": 0, "team_assisted_adjudication": 0}
    uncertainties = []
    assisted_uncertainties = []
    for pid, item in items.items():
        good = []
        observations = []
        source_sha = manifest[pid].get("sha256") or manifest[pid].get("expected_sha256")
        source_matches = bool(source_sha) and sha256_file(manifest[pid]["resolved_path"]) == source_sha
        assisted_mode = accepted[pid]["provenance"].get("decision") in {"assisted_accept", "assisted_correct"}
        for candidate in candidates.get(pid, []):
            problems = list(candidate["transfer_problems"])
            if not source_matches or candidate.get("source_sha256") != source_sha:
                problems.append("source_sha256_changed")
            if candidate.get("snapshot_manifest_sha256") not in {None, hashes["manifest_file_sha256"]}:
                problems.append("manifest_changed_since_snapshot")
            if candidate.get("item_key") != accepted[pid]["provenance"]["item_key"] or not same_boxes(
                candidate.get("boxes_before_audit"), annotations[pid]["boxes"]
            ):
                problems.append("accepted_revision_or_geometry_changed")
            anchor = candidate.get("history_anchor")
            if (
                not isinstance(anchor, dict)
                or anchor.get("id") not in event_map
                or any(anchor.get(key) != event_map[anchor["id"]].get(key) for key in ("id", "at", "kind"))
            ):
                problems.append("snapshot_event_anchor_missing_or_changed")
            elif any(reference["event_id"] > anchor["id"] for reference in mandatory.get(pid, [])):
                problems.append("new_mandatory_event_after_snapshot")
            if (
                not has_text(candidate.get("reviewed_by"))
                or candidate.get("reviewer_kind") not in {"human", "assistant"}
                or not has_text(candidate.get("reason"))
                or candidate.get("source_or_overlay_viewed") is not True
            ):
                problems.append("visual_review_provenance_incomplete")
            verdict = candidate.get("verdict")
            if verdict not in {"correct", "missed_object", "extra_box", "boundary", "reviewed_ambiguous"}:
                problems.append("review_unfinished_or_technical_problem")
            elif verdict in {"missed_object", "extra_box", "boundary"} and (
                candidate.get("corrected_boxes") is None
                or not same_boxes(candidate["corrected_boxes"], annotations[pid]["boxes"])
            ):
                problems.append("finding_requires_resolution_and_fresh_review")
            elif candidate.get("corrected_boxes") is not None and not same_boxes(
                candidate["corrected_boxes"], annotations[pid]["boxes"]
            ):
                problems.append("proposed_correction_is_not_final_gold")
            if verdict == "reviewed_ambiguous" and not problems:
                try:
                    candidate["validated_uncertainty"] = validate_ambiguous_audit(
                        candidate, accepted[pid], events, root
                    )
                except (ValueError, KeyError, TypeError, OSError) as error:
                    problems.append("ambiguity_evidence_invalid:" + str(error))
            if candidate.get("assisted_review_import_key") is not None:
                if (
                    not assisted_mode
                    or candidate.get("reviewer_kind") != "assistant"
                    or candidate.get("independent_human_verification") is not False
                    or type(candidate.get("visual_uncertainty")) is not bool
                ):
                    problems.append("assisted_adjudication_disclosure_invalid")
            elif assisted_mode:
                problems.append("final_assisted_adjudication_requires_bound_assisted_audit")
            observations.append(
                {
                    "problems": problems,
                    "review": candidate["original_review"],
                    "evidence": candidate["audit_evidence"],
                    "review_file_sha256": candidate.get("original_report_sha256"),
                }
            )
            if not problems:
                good.append(candidate)
        assisted_resolutions = [
            candidate for candidate in good if candidate.get("assisted_review_import_key") is not None
        ]
        if len(assisted_resolutions) == 1:
            resolution = assisted_resolutions[0]
            considered = set(resolution.get("resolved_visual_report_sha256", []))
            for observation in observations:
                if observation["review_file_sha256"] in considered:
                    observation["considered_by_assisted_adjudication"] = {
                        "import_key": resolution["assisted_review_import_key"],
                        "independent_human_verification": False,
                    }
        resolved = [
            candidate
            for candidate in good
            if candidate.get("ambiguity_resolution", {}).get("schema_version") == 2
        ]
        if len(resolved) == 1:
            resolution = resolved[0]
            considered = set(resolution["resolved_visual_report_sha256"])
            for observation in observations:
                legacy_ambiguity = (
                    observation["review"].get("verdict") == "reviewed_ambiguous"
                    and not observation["review"].get("ambiguity_resolution")
                    and all(
                        problem.startswith("ambiguity_evidence_invalid:Ambiguous audit is restricted")
                        for problem in observation["problems"]
                    )
                )
                pending_uncertainty = observation["review"].get("verdict") == "needs_review" and set(
                    observation["problems"]
                ) <= {"review_unfinished_or_technical_problem"}
                if observation["review_file_sha256"] in considered and (
                    pending_uncertainty or legacy_ambiguity
                ):
                    observation["considered_with_remaining_uncertainty"] = resolution["ambiguity_resolution"][
                        "root_resolution_file"
                    ]
            if all(
                candidate is resolution or candidate.get("original_report_sha256") in considered
                for candidate in good
            ):
                good = [resolution]
        signatures = {
            json.dumps(
                {key: candidate.get(key) for key in ("verdict", "corrected_boxes", "visual_uncertainty")},
                sort_keys=True,
            )
            for candidate in good
        }
        stale_findings = {"accepted_revision_or_geometry_changed", "source_sha256_changed"} | (
            set() if assisted_mode else {"new_mandatory_event_after_snapshot"}
        )
        unresolved_same_revision = any(
            not observation.get("considered_with_remaining_uncertainty")
            and not observation.get("considered_by_assisted_adjudication")
            and any(
                problem
                in {
                    "finding_requires_resolution_and_fresh_review",
                    "proposed_correction_is_not_final_gold",
                    "ambiguity_supporting_evidence_missing",
                }
                or problem.startswith("ambiguity_evidence_invalid:")
                or problem == "review_unfinished_or_technical_problem"
                and has_text(observation["review"].get("verdict"))
                and observation["review"].get("source_or_overlay_viewed") is True
                for problem in observation["problems"]
            )
            and not any(problem in stale_findings for problem in observation["problems"])
            for observation in observations
        )
        item["audit_transfer_observations"] = observations
        if good and len(signatures) == 1 and not unresolved_same_revision:
            chosen = good[0]
            for key in (
                "reviewed_by",
                "reviewer_kind",
                "verdict",
                "corrected_boxes",
                "reason",
                "visual_uncertainty",
                "item_key",
                "revision",
                "source_sha256",
                "boxes_xyxy_sha256",
                "source_or_overlay_viewed",
                "additional_evidence_files",
                "ambiguity_resolution",
                "prior_reported_uncertainty",
                "human_review_import_key",
                "assisted_review_import_key",
                "independent_human_verification",
                "uncertainty_note",
                "actual_user_selection",
            ):
                if key in chosen:
                    item[key] = deepcopy(chosen[key])
            item["audit_evidence"] = chosen["audit_evidence"]
            item["audit_transfer_status"] = "TRANSFERRED_EXISTING_REVIEW"
            counts["transferred"] += 1
            counts["reviewed_ambiguous"] += chosen["verdict"] == "reviewed_ambiguous"
            counts["team_assisted_adjudication"] += chosen.get("assisted_review_import_key") is not None
            if chosen.get("assisted_review_import_key") is not None and chosen.get("visual_uncertainty"):
                assisted_uncertainties.append(
                    {
                        "photo_id": pid,
                        "item_key": chosen["item_key"],
                        "reason": chosen["reason"],
                        "uncertainty_note": chosen.get("uncertainty_note"),
                        "assisted_review_import_key": chosen["assisted_review_import_key"],
                        "independent_human_verification": False,
                    }
                )
            if chosen["verdict"] == "reviewed_ambiguous":
                uncertainties.append(chosen["validated_uncertainty"])
        else:
            item["audit_transfer_status"] = "PENDING"
            item["audit_pending_reason"] = (
                "conflicting_or_unresolved_same_revision_findings"
                if len(signatures) > 1 or unresolved_same_revision
                else "no_current_matching_completed_review"
            )
            counts["pending"] += 1
    output = deepcopy(queue)
    output.update(
        status="COMPLETED_VISUAL_AUDIT" if not counts["pending"] else "PENDING_MANUAL_AUDIT",
        audited_images=counts["transferred"],
        items=list(items.values()),
        merge_created_at_utc=datetime.now(timezone.utc).isoformat(),
        merge_counts=counts,
        final_annotation_file_sha256=hashes["annotation_file_sha256"],
        final_audit_events_file_sha256=hashes["audit_events_file_sha256"],
        accepted_provenance_file_sha256=sha256_file(provenance_path),
        merge_input_queue_sha256=sha256_file(queue_path),
        audit_event_count=event_count,
        ignored_non_main_event_references=ignored,
        unused_review_photo_ids=sorted(set(candidates) - set(items)),
        requires_final_gold_provenance_validation=True,
        merge_performed_visual_review=False,
        annotations_modified=False,
        database_modified=False,
    )
    output["allowed_verdicts"] = [
        "correct",
        "missed_object",
        "extra_box",
        "boundary",
        "technical_problem",
        "reviewed_ambiguous",
    ]
    output["uncertainty_manifest"] = {
        "items": uncertainties,
        "team_assisted_items": assisted_uncertainties,
        "coverage_exclusion": False,
        "interpretation": "These photos remain in all400 metrics. Disclosed visual uncertainty remains; team-assisted adjudications are model corrections, not independent human verification.",
    }
    return output


def main():
    parser = argparse.ArgumentParser()
    for name in ("queue", "annotations", "manifest", "provenance", "events", "evidence-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reviews", nargs="*", type=Path, default=[])
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--raw-assignments", type=Path)
    parser.add_argument("--ambiguity-series", type=Path)
    parser.add_argument("--ambiguity-resolutions", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new output file; existing audits are never overwritten")
        result = merge(
            args.queue,
            args.annotations,
            args.manifest,
            args.provenance,
            args.events,
            args.reviews,
            args.evidence_dir,
            args.pilot_report,
            args.raw_assignments,
            args.ambiguity_series,
            args.ambiguity_resolutions,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(
            json.dumps(
                {"path": str(args.output), "status": result["status"], **result["merge_counts"]},
                ensure_ascii=False,
            )
        )
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
