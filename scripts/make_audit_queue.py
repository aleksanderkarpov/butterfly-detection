import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.schema import load_manifest, read_jsonl


def main_photo_id(key, main_ids):
    if not isinstance(key, str) or not key.startswith("bbox:"):
        return None
    parts = key.split(":")
    if (
        len(parts) != 3
        or not parts[1].isascii()
        or not parts[1].isdigit()
        or not parts[2].isascii()
        or not parts[2].isdigit()
    ):
        raise ValueError(f"Malformed bbox item key: {key}")
    photo_id = int(parts[1])
    if photo_id not in main_ids:
        raise ValueError(f"Unexpected main bbox photo ID in audit events: {photo_id}")
    return photo_id


def dispute_provenance(path, main_ids):
    if path is None:
        return {}, [], None
    events = json.loads(path.read_text())
    if not isinstance(events, list):
        raise ValueError("Audit events must be an exported JSON array")
    result = {}
    ignored = []
    event_ids = set()
    single_key_kinds = {
        "manual_adjudication",
        "assisted_adjudication",
        "assisted_review_imported",
        "bbox_uncertain",
        "control_failure_audit",
        "rework_budget_manual",
        "review_replacement_enqueued",
        "review_replacement_completed",
    }
    for index, event in enumerate(events):
        if (
            not isinstance(event, dict)
            or type(event.get("id")) is not int
            or event["id"] in event_ids
            or not isinstance(event.get("kind"), str)
            or not isinstance(event.get("data"), dict)
        ):
            raise ValueError("Invalid or duplicate audit event ID, kind, or data")
        event_ids.add(event["id"])
        kind, data = event["kind"], event["data"]
        if (
            kind in single_key_kinds
            or kind == "review_consensus"
            and data.get("decision") in {"manual", "rework"}
        ):
            keys = [data.get("key")]
        elif kind == "worker_control_block":
            keys = data.get("related_items")
            if not isinstance(keys, list):
                raise ValueError("worker_control_block requires a related_items list")
        elif kind == "rework_created":
            keys = [data.get("previous"), data.get("new")]
        else:
            continue
        linked = {}
        for key in keys:
            if not isinstance(key, str):
                raise ValueError("Dispute event item references must be strings")
            photo_id = main_photo_id(key, main_ids)
            if photo_id is None:
                ignored.append({"event_id": event["id"], "item_key": key})
                continue
            linked.setdefault(photo_id, []).append(key)
        for photo_id, item_keys in linked.items():
            reference = {
                "event_id": event["id"],
                "event_index": index,
                "kind": kind,
                "at": event.get("at"),
                "item_keys": sorted(set(item_keys)),
                "data": data,
            }
            result.setdefault(photo_id, []).append(reference)
    return result, ignored, len(events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tags", type=Path)
    parser.add_argument("--audit-events", type=Path)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--all-images", action="store_true")
    args = parser.parse_args()
    rows = load_manifest(args.manifest)
    by_id = {r["photo_id"]: r for r in rows}
    annotations = read_jsonl(args.annotations)
    if len(by_id) != 400 or by_id.keys() != annotations.keys():
        parser.error("A complete 400-image accepted annotation export is required")
    try:
        mandatory, ignored_references, event_count = dispute_provenance(args.audit_events, set(by_id))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    rng = random.Random(args.seed)
    ids = sorted(by_id)
    random_ids = rng.sample(ids, 40)
    selected = {pid: ["random_40"] for pid in random_ids}
    groups = {
        "confirmed_empty": [pid for pid in ids if not annotations[pid]["boxes"]],
        "multiple_objects": [pid for pid in ids if len(annotations[pid]["boxes"]) > 1],
        "small_object": [
            pid for pid in ids if any(b["width"] * b["height"] < 0.01 for b in annotations[pid]["boxes"])
        ],
        "other_lepidoptera_source": [
            pid for pid in ids if by_id[pid].get("source_taxon_group") == "Lepidoptera_other"
        ],
    }
    tags = {}
    if args.tags:
        tags = json.loads(args.tags.read_text())
        if not isinstance(tags, dict) or set(tags) - {"occluded", "truncated"}:
            parser.error("Tags must be an object with optional occluded and truncated lists")
        for group, members in tags.items():
            if not isinstance(members, list) or any(type(pid) is not int for pid in members):
                parser.error("Each tag must contain a list of integer photo IDs")
            values = sorted(set(members))
            if not set(values) <= set(ids):
                parser.error("Tag file contains unknown photo IDs")
            groups[group] = values
    for group, members in sorted(groups.items()):
        pool = sorted(set(members))
        already = [pid for pid in pool if pid in selected]
        for pid in already:
            selected[pid].append(group)
        remaining = [pid for pid in pool if pid not in selected]
        for pid in rng.sample(remaining, min(max(0, 5 - len(already)), len(remaining))):
            selected[pid] = [group]
    for pid, references in mandatory.items():
        reasons = selected.setdefault(pid, [])
        for reference in references:
            reason = "mandatory_event:" + reference["kind"]
            if reason not in reasons:
                reasons.append(reason)
    if args.all_images:
        for pid in ids:
            selected.setdefault(pid, []).append("full_dataset_visual_audit")
    items = []
    for pid in sorted(selected):
        references = mandatory.get(pid, [])
        assistant_event_ids = [
            r["event_id"]
            for r in references
            if r["kind"] == "manual_adjudication" and r["data"].get("method") == "assistant"
        ]
        items.append(
            {
                "photo_id": pid,
                "selection_reasons": selected[pid],
                "photo_url": by_id[pid].get("photo_url"),
                "boxes_before_audit": annotations[pid]["boxes"],
                "provenance_event_references": references,
                "has_assistant_correction": bool(assistant_event_ids),
                "assistant_correction_event_ids": assistant_event_ids,
                "reviewed_by": None,
                "reviewer_kind": None,
                "verdict": None,
                "corrected_boxes": None,
                "reason": None,
                "needs_independent_review": True if assistant_event_ids else None,
            }
        )
    report = {
        "status": "PENDING_MANUAL_AUDIT",
        "seed": args.seed,
        "random_sample_size": 40,
        "full_dataset_audit": args.all_images,
        "annotation_file_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
        "manifest_file_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "audit_events_file_sha256": hashlib.sha256(args.audit_events.read_bytes()).hexdigest()
        if args.audit_events
        else None,
        "audit_events_path": str(args.audit_events.resolve()) if args.audit_events else None,
        "dispute_provenance_status": "ALL_RELEVANT_PROVIDED_EVENTS_INCLUDED"
        if args.audit_events
        else "INCOMPLETE_NO_AUDIT_EVENTS",
        "missing_dispute_provenance": args.audit_events is None,
        "audit_event_count": event_count,
        "mandatory_dispute_photo_ids": sorted(mandatory),
        "ignored_non_main_event_references": ignored_references,
        "audited_images": 0,
        "stratum_sizes": {k: len(v) for k, v in groups.items()},
        "missing_stratum_metadata": [group for group in ("occluded", "truncated") if group not in tags],
        "allowed_verdicts": ["correct", "missed_object", "extra_box", "boundary", "technical_problem"],
        "items": items,
    }
    if args.output.exists():
        parser.error("Output exists; preserve previous audit and choose another filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "queued_images": len(selected), "audited_images": 0}))


if __name__ == "__main__":
    main()
