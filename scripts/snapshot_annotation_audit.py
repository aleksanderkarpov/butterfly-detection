import argparse
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.schema import load_manifest, sha256_file, unique_object, validate_record
from crowd.replacement import effective_votes, replacement_event


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def box_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_ids(value):
    if (
        not isinstance(value, list)
        or not value
        or any(type(pid) is not int or pid < 0 for pid in value)
        or len(value) != len(set(value))
    ):
        raise ValueError("Expected a nonempty list of unique integer photo IDs assigned by root")
    return value


def contest_record(pid, boxes):
    if not isinstance(boxes, list) or any(
        not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box)
        for box in boxes
    ):
        raise ValueError(f"Malformed normalized xyxy boxes for {pid}")
    result = {
        "photo_id": pid,
        "boxes": [{"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1} for x1, y1, x2, y2 in boxes],
        "error": None,
    }
    validate_record(result)
    return result


def assignment_evidence(connection, assignment_id, role, worker=None):
    row = connection.execute(
        "SELECT id,role,user_id,processed,body FROM assignments WHERE id=?", (assignment_id,)
    ).fetchone()
    if not row:
        raise ValueError(f"Missing {role} assignment evidence")
    body = json.loads(row["body"], object_pairs_hook=unique_object)
    if (
        row["role"] != role
        or row["processed"] != 1
        or body.get("status") not in {"SUBMITTED", "ACCEPTED"}
        or worker is not None
        and row["user_id"] != worker
    ):
        raise ValueError(f"Invalid completed {role} assignment evidence")
    return {
        "assignment_id": row["id"],
        "role": row["role"],
        "worker": row["user_id"],
        "processed": True,
        "status": body["status"],
    }


def take_snapshot(database, manifest, pilot_ids, assigned_ids, assigned_to):
    assigned_ids = validate_ids(assigned_ids)
    pilot = set(validate_ids(read_json(pilot_ids)))
    if not isinstance(assigned_to, str) or not assigned_to.strip():
        raise ValueError("An explicit batch owner is required")
    if set(assigned_ids) & pilot:
        raise ValueError("Pilot IDs cannot enter a main streaming audit batch")
    rows = {row["photo_id"]: row for row in load_manifest(manifest)}
    if not set(assigned_ids) <= set(rows):
        raise ValueError("Assigned IDs are absent from the main manifest")
    connection = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    selected = []
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        events = [
            dict(row, data=json.loads(row["data"]))
            for row in connection.execute("SELECT * FROM events ORDER BY id")
        ]
        for pid in assigned_ids:
            raw = connection.execute(
                "SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (str(pid),)
            ).fetchone()
            if not raw:
                raise ValueError(f"No annotation for photo {pid}")
            item = dict(raw)
            if (
                item["phase"] != "main"
                or item["state"] != "accepted"
                or item["decision"] not in {"accept", "manual_accept", "manual_correct"}
            ):
                raise ValueError(f"Photo {pid} is not a latest independently accepted main annotation")
            if type(item["revision"]) is not int or item["key"] != f"bbox:{pid}:{item['revision']}":
                raise ValueError(f"Revision key mismatch for photo {pid}")
            item["boxes"] = json.loads(item["boxes"], object_pairs_hook=unique_object)
            record = contest_record(pid, item["boxes"])
            human_proof = None
            if item["decision"].startswith("manual_"):
                from crowd.human_review import validate_human_acceptance

                manual = [
                    e
                    for e in events
                    if e["kind"] == "manual_adjudication" and e["data"].get("key") == item["key"]
                ]
                if not manual:
                    raise ValueError("Human snapshot lacks actual received response evidence")
                human_proof = validate_human_acceptance(
                    item["key"],
                    item["boxes"],
                    item["decision"],
                    manual[-1],
                    events,
                    manifest,
                    Path(manifest).resolve().parent.parent,
                )
            if item["status"] != ("ok" if item["boxes"] else "empty"):
                raise ValueError(f"Annotation status mismatch for photo {pid}")
            audit_state = SimpleNamespace(db=connection)
            all_votes = [
                dict(v)
                for v in connection.execute(
                    "SELECT * FROM votes WHERE item_key=? ORDER BY worker", (item["key"],)
                )
            ]
            votes = (
                [
                    v
                    for v in all_votes
                    if not connection.execute(
                        "SELECT 1 FROM qc_blocks WHERE user_id=?", (v["worker"],)
                    ).fetchone()
                ]
                if human_proof
                else effective_votes(audit_state, item)
            )
            invalidated_votes = [v for v in all_votes if v not in votes]
            replacement = None if human_proof else replacement_event(audit_state, item)
            if not human_proof and (
                not item["author"]
                or len(votes) != 2
                or len({v["worker"] for v in votes}) != 2
                or len({v["assignment_id"] for v in votes}) != 2
                or any(not v["worker"] or v["decision"] != "accept" for v in votes)
            ):
                raise ValueError(f"Photo {pid} lacks exactly two current independent accepting votes")
            source_assignment = assignment_evidence(connection, item["assignment_id"], "bbox")
            if human_proof and human_proof["reviewer"] in {item["author"], source_assignment["worker"]}:
                raise ValueError("Human adjudicator cannot be a source annotator")
            for vote in [] if human_proof else votes:
                if connection.execute(
                    "SELECT 1 FROM qc_blocks WHERE user_id=?", (vote["worker"],)
                ).fetchone():
                    raise ValueError(f"QC-blocked review cannot enter final snapshot for photo {pid}")
                if vote["worker"] in {item["author"], source_assignment["worker"]}:
                    raise ValueError(f"Self review for photo {pid}")
                vote["completed_assignment"] = assignment_evidence(
                    connection, vote["assignment_id"], "review", vote["worker"]
                )
            selected.append(
                {
                    "photo_id": pid,
                    "item_key": item["key"],
                    "revision": item["revision"],
                    "phase": item["phase"],
                    "state": item["state"],
                    "decision": item["decision"],
                    "author_user_id": item["author"],
                    "bbox_assignment": source_assignment,
                    "boxes_xyxy_normalized": item["boxes"],
                    "boxes_xyxy_sha256": box_hash(item["boxes"]),
                    "annotation_ltwh": record,
                    "human_votes": votes,
                    "invalidated_review_votes": invalidated_votes,
                    "replacement_enqueued_evidence": replacement,
                }
            )
            if human_proof:
                selected[-1].update(
                    human_votes=[],
                    historical_review_votes=votes,
                    human_review_acceptance=human_proof,
                    historical_replacement_events=[
                        e
                        for e in events
                        if e["kind"] in {"review_replacement_enqueued", "review_replacement_completed"}
                        and e["data"].get("key") == item["key"]
                    ],
                )
        last = connection.execute("SELECT id,at,kind FROM events ORDER BY id DESC LIMIT 1").fetchone()
        snapshot_time = datetime.now(timezone.utc).isoformat()
        latest_event = dict(last) if last else None
    finally:
        connection.rollback()
        connection.close()
    for item in selected:
        row = rows[item["photo_id"]]
        source = Path(row["resolved_path"])
        expected = row.get("sha256") or row.get("expected_sha256")
        if not expected or sha256_file(source) != expected:
            raise ValueError(f"Image SHA256 absent or mismatched for photo {item['photo_id']}")
        item.update(
            source_path=str(source), source_sha256=expected, source_taxon_group=row.get("source_taxon_group")
        )
    return {
        "snapshot_at_utc": snapshot_time,
        "database_access": "mode=ro; query_only; single read transaction; no WAL checkpoint",
        "database_path": str(Path(database).resolve()),
        "latest_local_event": latest_event,
        "manifest_path": str(Path(manifest).resolve()),
        "manifest_sha256": sha256_file(manifest),
        "pilot_ids_path": str(Path(pilot_ids).resolve()),
        "pilot_ids_sha256": sha256_file(pilot_ids),
        "scope": "explicit root-assigned main photo IDs only; pilot excluded",
        "assigned_to": assigned_to.strip(),
        "assigned_photo_ids": assigned_ids,
        "audit_performed": False,
        "model_predictions_used": False,
        "annotations_modified": False,
        "database_modified": False,
        "items": selected,
    }


def save_snapshot(snapshot, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; use a new immutable batch directory")
    payload = json_bytes(snapshot)
    snapshot_hash = hashlib.sha256(payload).hexdigest()
    annotations = "".join(
        json.dumps(item["annotation_ltwh"], ensure_ascii=False, allow_nan=False) + "\n"
        for item in snapshot["items"]
    ).encode()
    template = {
        "status": "PENDING_VISUAL_AUDIT",
        "snapshot_sha256": snapshot_hash,
        "assigned_to": snapshot["assigned_to"],
        "audited_images": 0,
        "audit_performed": False,
        "instruction": "Save actual findings to a separate review_results.json after viewing. Keep all binding fields. Do not infer verdicts from rendering or human votes.",
        "items": [
            {
                "photo_id": item["photo_id"],
                "item_key": item["item_key"],
                "revision": item["revision"],
                "source_sha256": item["source_sha256"],
                "boxes_xyxy_sha256": item["boxes_xyxy_sha256"],
                "boxes_before_audit": item["annotation_ltwh"]["boxes"],
                "reviewed_by": None,
                "reviewer_kind": None,
                "verdict": None,
                "corrected_boxes": None,
                "reason": None,
                "visual_uncertainty": None,
                "source_or_overlay_viewed": False,
            }
            for item in snapshot["items"]
        ],
    }
    files = {
        "snapshot.json": payload,
        "annotations.jsonl": annotations,
        "review_template.json": json_bytes(template),
    }
    files["checksums.json"] = json_bytes(
        {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        path = output / name
        with path.open("xb") as stream:
            stream.write(content)
        path.chmod(0o444)
    return snapshot_hash


def check_snapshot(path, database, manifest, pilot_ids):
    path = Path(path)
    if path.name != "snapshot.json":
        raise ValueError("Use the immutable batch snapshot.json")
    checksums = read_json(path.parent / "checksums.json")
    for name in ("snapshot.json", "annotations.jsonl", "review_template.json"):
        if sha256_file(path.parent / name) != checksums.get(name):
            raise ValueError(f"Immutable batch file was changed: {name}")
    before = read_json(path)
    current = take_snapshot(
        database, manifest, pilot_ids, before["assigned_photo_ids"], before["assigned_to"]
    )
    if (
        before["manifest_sha256"] != current["manifest_sha256"]
        or before["pilot_ids_sha256"] != current["pilot_ids_sha256"]
    ):
        raise ValueError("Manifest or pilot list changed since batch creation")
    fields = ("photo_id", "item_key", "revision", "source_sha256", "boxes_xyxy_sha256")
    previous = {row["photo_id"]: row for row in before["items"]}
    changed = [
        row["photo_id"]
        for row in current["items"]
        if any(previous[row["photo_id"]][field] != row[field] for field in fields)
    ]
    if changed:
        raise ValueError(f"Audit batch is stale; re-audit current revisions for photos {changed}")
    return {
        "snapshot_sha256": sha256_file(path),
        "current_bindings_match": True,
        "checked_photos": len(current["items"]),
        "audit_performed": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--pilot-ids", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--ids", nargs="+", type=int)
    selection.add_argument("--ids-file", type=Path)
    selection.add_argument("--check-snapshot", type=Path)
    parser.add_argument("--assigned-to")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.check_snapshot:
            if args.output or args.assigned_to:
                raise ValueError("Checking an existing batch requires no output or new owner")
            result = check_snapshot(args.check_snapshot, args.database, args.manifest, args.pilot_ids)
        else:
            if args.output is None:
                raise ValueError("A new output directory is required")
            ids = read_json(args.ids_file) if args.ids_file else args.ids
            snapshot = take_snapshot(args.database, args.manifest, args.pilot_ids, ids, args.assigned_to)
            digest = save_snapshot(snapshot, args.output)
            result = {
                "output": str(args.output),
                "snapshot_sha256": digest,
                "photos": len(snapshot["items"]),
                "audit_performed": False,
            }
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
