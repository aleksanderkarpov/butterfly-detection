import argparse
import hashlib
import json
import math
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.schema import load_manifest, sha256_file, unique_object


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def timestamp(value):
    if not text(value):
        raise ValueError("Missing evidence timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Evidence timestamp needs a timezone")
    return result


def geometry(value):
    if not isinstance(value, list) or len(value) > 500:
        raise ValueError("Invalid review geometry")
    for box in value:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in box)
            or not 0 <= box[0] < box[2] <= 1
            or not 0 <= box[1] < box[3] <= 1
        ):
            raise ValueError("Invalid normalized review box")
    return value


def reference(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Human evidence must be a project file")
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def resolve(reference_value, root):
    if (
        not isinstance(reference_value, dict)
        or not text(reference_value.get("path"))
        or Path(reference_value["path"]).is_absolute()
    ):
        raise ValueError("Human evidence requires a portable relative path")
    path = (Path(root) / reference_value["path"]).resolve()
    if reference(path, root) != reference_value:
        raise ValueError("Human evidence checksum changed")
    return path


def load_bundle(packet_path, responses_path, receipt_path, manifest_path, root=ROOT, archived_reports=None):
    root = Path(root).resolve()
    packet, response, receipt = map(read, (packet_path, responses_path, receipt_path))
    packet_hash = digest({key: value for key, value in packet.items() if key != "packet_sha256"})
    if (
        packet.get("schema_version") != 1
        or packet.get("kind") != "human_review_packet"
        or packet.get("packet_sha256") != packet_hash
    ):
        raise ValueError("Invalid human packet schema or canonical digest")
    uuid.UUID(packet.get("packet_id", ""))
    if packet.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Human packet manifest changed")
    sources = {row["photo_id"]: row for row in load_manifest(manifest_path)}
    created = timestamp(packet.get("created_at_utc"))
    items = {}
    report_paths = {}
    if not isinstance(packet.get("items"), list) or not packet["items"]:
        raise ValueError("Empty human packet")
    for item in packet["items"]:
        pid = item.get("photo_id")
        if (
            type(pid) is not int
            or pid not in sources
            or pid in items
            or type(item.get("revision")) is not int
            or item["revision"] < 0
            or item.get("item_key") != f"bbox:{pid}:{item['revision']}"
        ):
            raise ValueError("Invalid or duplicate human packet item")
        for name in ("current", "proposed"):
            if digest(geometry(item.get(name + "_boxes"))) != item.get(name + "_boxes_sha256"):
                raise ValueError("Human packet geometry checksum changed")
        source = sources[pid]
        image = Path(source["resolved_path"]).resolve()
        source_hash = source.get("sha256") or source.get("expected_sha256")
        if item.get("source_sha256") != source_hash or sha256_file(image) != source_hash:
            raise ValueError("Human packet source image changed")
        if (
            not text(item.get("image_url"))
            or ":" in item["image_url"]
            or Path(item["image_url"]).is_absolute()
        ):
            raise ValueError("Human packet image URL must be relative")
        if archived_reports is None:
            displayed = (Path(packet_path).parent / item["image_url"]).resolve()
            if (
                not displayed.is_relative_to(root)
                or not displayed.is_file()
                or sha256_file(displayed) != source_hash
            ):
                raise ValueError("Human packet displays another source image")
        if (
            not text(item.get("reason"))
            or item.get("uncertainty") is not None
            and not text(item["uncertainty"])
        ):
            raise ValueError("Human packet explanation is missing")
        refs = item.get("report_evidence")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Human packet lacks actual visual reports")
        for ref in refs:
            actual_ref = (archived_reports or {}).get(ref.get("sha256"), ref)
            path = resolve(actual_ref, root)
            if sha256_file(path) != ref.get("sha256"):
                raise ValueError("Archived source report differs")
            report = read(path)
            matches = [
                r
                for r in report.get("items", [])
                if r.get("photo_id") == pid and r.get("item_key") == item["item_key"]
            ]
            if (
                report.get("audit_performed") is not True
                or len(matches) != 1
                or matches[0].get("source_or_overlay_viewed") is not True
                or matches[0].get("source_sha256") != source_hash
                or matches[0].get("boxes_xyxy_sha256") != item["current_boxes_sha256"]
            ):
                raise ValueError("Human packet report is not an actual matching visual review")
            report_paths[ref["sha256"]] = path
        items[pid] = item
    if (
        response.get("schema_version") != 1
        or response.get("kind") != "human_review_responses"
        or response.get("packet_id") != packet["packet_id"]
        or response.get("packet_sha256") != packet_hash
        or response.get("reviewer_kind") != "human"
        or not text(response.get("reviewer"))
    ):
        raise ValueError("Human response does not match the packet")
    reviewer = response["reviewer"].strip()
    if reviewer != response["reviewer"] or any(
        word in reviewer.casefold() for word in ("codex", "assistant", "chatgpt", "ассистент")
    ):
        raise ValueError("Assistant identity cannot be imported as human")
    response_hash = sha256_file(responses_path)
    if (
        receipt.get("schema_version") != 1
        or receipt.get("kind") != "human_review_receipt"
        or receipt.get("packet_sha256") != packet_hash
        or receipt.get("response_file_sha256") != response_hash
        or receipt.get("reviewer") != reviewer
        or receipt.get("actual_human_response_received") is not True
        or receipt.get("independent_from_source_annotators") is not True
        or receipt.get("received_via") not in {"user_uploaded_file", "explicit_user_message"}
        or not text(receipt.get("receipt_reference"))
        or not text(receipt.get("confirmed_by"))
    ):
        raise ValueError("Actual independent human response receipt is required")
    exported, received = timestamp(response.get("exported_at_utc")), timestamp(receipt.get("received_at_utc"))
    if not created <= exported <= received <= datetime.now(timezone.utc):
        raise ValueError("Human response receipt chronology is invalid")
    answers = {}
    if not isinstance(response.get("answers"), list) or not response["answers"]:
        raise ValueError("Human response contains no answers")
    for answer in response["answers"]:
        pid = answer.get("photo_id")
        if type(pid) is not int or pid not in items or pid in answers:
            raise ValueError("Unexpected or duplicate human answer")
        item = items[pid]
        if (
            any(
                answer.get(key) != item.get(key)
                for key in ("item_key", "source_sha256", "current_boxes_sha256", "proposed_boxes_sha256")
            )
            or answer.get("source_or_overlay_viewed") is not True
        ):
            raise ValueError("Human answer source/revision/view confirmation differs")
        if answer.get("decision") not in {
            "accept_proposed",
            "keep_current",
            "reject",
            "uncertain",
        } or not isinstance(answer.get("comment"), str):
            raise ValueError("Human answer has an unsupported decision")
        if (item["uncertainty"] or answer["decision"] in {"reject", "uncertain"}) and not text(
            answer["comment"]
        ):
            raise ValueError("Human must explain uncertainty or rejection")
        if not created <= timestamp(answer.get("recorded_at_utc")) <= exported:
            raise ValueError("Human answer chronology is invalid")
        answers[pid] = answer
    return {
        "packet": packet,
        "response": response,
        "receipt": receipt,
        "items": items,
        "answers": answers,
        "packet_path": Path(packet_path),
        "response_path": Path(responses_path),
        "receipt_path": Path(receipt_path),
        "manifest_path": Path(manifest_path),
        "root": root,
        "report_paths": report_paths,
        "response_sha256": response_hash,
    }


def import_key(bundle, answer):
    return digest({"response_sha256": bundle["response_sha256"], "answer": answer})


def plan_import(connection, bundle):
    events = [dict(row) for row in connection.execute("SELECT * FROM events ORDER BY id")]
    for event in events:
        event["data"] = json.loads(event["data"])
    actions, replayed = [], []
    for pid, answer in sorted(bundle["answers"].items()):
        expected = bundle["items"][pid]
        item = connection.execute(
            "SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (str(pid),)
        ).fetchone()
        selected = (
            expected["proposed_boxes"]
            if answer["decision"] == "accept_proposed"
            else expected["current_boxes"]
        )
        action = (
            "correct"
            if answer["decision"] == "accept_proposed" and selected != expected["current_boxes"]
            else "accept"
            if answer["decision"] in {"accept_proposed", "keep_current"}
            else "flag"
        )
        ident = import_key(bundle, answer)
        prior = [
            e for e in events if e["kind"] == "human_review_imported" and e["data"].get("import_key") == ident
        ]
        if len(prior) > 1:
            raise ValueError("Duplicate human import journal events")
        if not item or item["key"] != expected["item_key"] or item["revision"] != expected["revision"]:
            raise ValueError(f"Human response is stale for photo {pid}")
        current = geometry(json.loads(item["boxes"] or "[]"))
        if prior:
            final_state = "manual" if action == "flag" else "accepted"
            if current != selected or item["state"] != final_state or item["decision"] != "manual_" + action:
                raise ValueError("Previously imported human response was superseded")
            replayed.append(pid)
        else:
            if item["state"] not in {"manual", "accepted"} or current != expected["current_boxes"]:
                raise ValueError(f"Human current geometry/state changed for photo {pid}")
            for pending in connection.execute("SELECT processed,body FROM assignments WHERE role='review'"):
                body = json.loads(pending["body"])
                targets = [task.get("input_values", {}).get("task_key", "") for task in body.get("tasks", [])]
                if any(
                    key == "review:" + item["key"]
                    or key.startswith("review:" + item["key"] + ":replacement:")
                    for key in targets
                ) and (
                    body.get("status") == "ACTIVE"
                    or body.get("status") in {"SUBMITTED", "ACCEPTED"}
                    and not pending["processed"]
                ):
                    raise ValueError("Current review assignments must settle locally before human import")
            if bundle["response"]["reviewer"] == item["author"]:
                raise ValueError("Human adjudicator cannot be the bbox author")
            assignment = connection.execute(
                "SELECT role,user_id,processed,body FROM assignments WHERE id=?", (item["assignment_id"],)
            ).fetchone()
            if (
                not assignment
                or assignment["role"] != "bbox"
                or assignment["processed"] != 1
                or json.loads(assignment["body"]).get("status") not in {"SUBMITTED", "ACCEPTED"}
                or assignment["user_id"] == bundle["response"]["reviewer"]
            ):
                raise ValueError("Human import lacks an independent completed source assignment")
            for event in events:
                data = event["data"]
                keys = [data.get(k) for k in ("key", "previous", "new")] + data.get("related_items", [])
                affected = any(isinstance(k, str) and k.startswith(f"bbox:{pid}:") for k in keys)
                relevant = (
                    event["kind"]
                    in {
                        "manual_adjudication",
                        "bbox_uncertain",
                        "control_failure_audit",
                        "worker_control_block",
                        "rework_created",
                        "rework_budget_manual",
                        "review_replacement_enqueued",
                        "review_replacement_completed",
                    }
                    or event["kind"] == "review_consensus"
                    and data.get("decision") != "accept"
                )
                if (
                    affected
                    and relevant
                    and timestamp(event["at"]) > timestamp(bundle["packet"]["created_at_utc"])
                ):
                    raise ValueError(f"A new dispute occurred after the human packet for {pid}")
        actions.append(
            {
                "photo_id": pid,
                "item_key": item["key"],
                "import_key": ident,
                "human_decision": answer["decision"],
                "action": action,
                "before_boxes": expected["current_boxes"],
                "after_boxes": selected,
                "before_boxes_sha256": expected["current_boxes_sha256"],
                "after_boxes_sha256": digest(selected),
                "source_assignment_id": item["assignment_id"],
                "original_author": item["author"],
                "phase": item["phase"],
            }
        )
    run = connection.execute("SELECT value FROM meta WHERE key='run_id'").fetchone()
    config = connection.execute("SELECT value FROM meta WHERE key='config_hash'").fetchone()
    if not run or not config:
        raise ValueError("An existing bound crowd journal is required")
    plan = {
        "schema_version": 1,
        "kind": "human_review_import_plan",
        "run_id": json.loads(run[0]),
        "config_hash": json.loads(config[0]),
        "packet_sha256": bundle["packet"]["packet_sha256"],
        "response_sha256": bundle["response_sha256"],
        "receipt_sha256": sha256_file(bundle["receipt_path"]),
        "reviewer": bundle["response"]["reviewer"],
        "manifest_sha256": bundle["packet"]["manifest_sha256"],
        "actions": actions,
        "additional_spending_kopecks": 0,
    }
    return {
        "plan": plan,
        "plan_sha256": digest(plan),
        "already_imported_photo_ids": replayed,
        "applied": False,
    }


def archive_bundle(bundle):
    directory = bundle["root"] / "docs/final/human_review_evidence" / bundle["response_sha256"]
    directory.mkdir(parents=True, exist_ok=True)

    def copy(source, name):
        target = directory / name
        payload = Path(source).read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise ValueError("Immutable human evidence copy changed")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)
            target.chmod(0o444)
        return reference(target, bundle["root"])

    result = {
        "packet_file": copy(bundle["packet_path"], "packet.json"),
        "response_file": copy(bundle["response_path"], "responses.json"),
        "receipt_file": copy(bundle["receipt_path"], "receipt.json"),
        "source_report_files": {
            sha: copy(path, "reports/" + sha + ".json") for sha, path in bundle["report_paths"].items()
        },
    }
    return result


def apply_import(state, bundle, plan_sha256):
    preview = plan_import(state.db, bundle)
    if not text(plan_sha256) or plan_sha256 != preview["plan_sha256"]:
        raise ValueError("Apply requires the exact reviewed human-import plan SHA256")
    evidence = archive_bundle(bundle)
    with state.transaction():
        preview = plan_import(state.db, bundle)
        if preview["plan_sha256"] != plan_sha256:
            raise ValueError("Human import plan changed before application")
        before_reserve = state.spent_bound()
        for action in preview["plan"]["actions"]:
            pid, key = action["photo_id"], action["item_key"]
            if pid in preview["already_imported_photo_ids"]:
                continue
            answer = bundle["answers"][pid]
            proof = dict(
                evidence,
                schema_version=1,
                import_key=action["import_key"],
                plan_sha256=plan_sha256,
                photo_id=pid,
                item_key=key,
                source_assignment_id=action["source_assignment_id"],
                original_author=action["original_author"],
                source_sha256=bundle["items"][pid]["source_sha256"],
                before_boxes_sha256=action["before_boxes_sha256"],
                after_boxes_sha256=action["after_boxes_sha256"],
                human_decision=answer["decision"],
                manifest_sha256=bundle["packet"]["manifest_sha256"],
            )
            reason = (
                answer["comment"].strip()
                or "Human selected "
                + answer["decision"]
                + " after inspecting the full image and both geometries."
            )
            current = state.db.execute("SELECT status FROM items WHERE key=?", (key,)).fetchone()
            if action["action"] == "flag":
                state.db.execute("UPDATE items SET state='manual',decision='manual_flag' WHERE key=?", (key,))
            else:
                state.db.execute(
                    "UPDATE items SET state='accepted',decision=?,boxes=?,status=? WHERE key=?",
                    (
                        "manual_" + action["action"],
                        canonical(action["after_boxes"]),
                        "ok" if action["after_boxes"] else "empty",
                        key,
                    ),
                )
            event = {
                "key": key,
                "decision": action["action"],
                "reviewer": bundle["response"]["reviewer"],
                "method": "human",
                "reason": reason,
                "previous_status": current["status"],
                "previous_boxes": action["before_boxes"],
                "corrected_boxes": action["after_boxes"] if action["action"] == "correct" else None,
                "human_review_proof": proof,
            }
            state.event("manual_adjudication", event)
            manual_id = state.db.execute("SELECT last_insert_rowid()").fetchone()[0]
            state.event(
                "human_review_imported",
                dict(
                    proof,
                    manual_adjudication_event_id=manual_id,
                    final_decision="manual_" + action["action"],
                    reviewer=bundle["response"]["reviewer"],
                ),
            )
            if action["phase"] == "pilot" and state.get("pilot_approved"):
                state.set("pilot_approved", None)
                state.event(
                    "pilot_approval_invalidated",
                    {
                        "key": key,
                        "decision": action["action"],
                        "reviewer": bundle["response"]["reviewer"],
                        "method": "human",
                        "import_key": action["import_key"],
                    },
                )
        if state.spent_bound() != before_reserve:
            raise ValueError("Human import must not alter spending reservations")
    return dict(preview, applied=True, evidence=evidence)


def validate_human_acceptance(
    item_key, final_boxes, decision, manual_event, events, manifest_path, root=ROOT
):
    data = manual_event.get("data", {})
    proof = data.get("human_review_proof", {})
    event_map = {event["id"]: event for event in events}
    if (
        manual_event.get("id") not in event_map
        or event_map[manual_event["id"]] != manual_event
        or manual_event.get("kind") != "manual_adjudication"
        or data.get("method") != "human"
        or data.get("key") != item_key
        or data.get("decision") not in {"accept", "correct"}
        or decision != "manual_" + data["decision"]
    ):
        raise ValueError("Human acceptance is not an actual matching journal event")
    bundle = load_bundle(
        resolve(proof.get("packet_file"), root),
        resolve(proof.get("response_file"), root),
        resolve(proof.get("receipt_file"), root),
        manifest_path,
        root,
        proof.get("source_report_files", {}),
    )
    pid = proof.get("photo_id")
    if (
        pid not in bundle["answers"]
        or proof.get("item_key") != item_key
        or proof.get("manifest_sha256") != bundle["packet"]["manifest_sha256"]
    ):
        raise ValueError("Human acceptance item binding differs")
    answer, source = bundle["answers"][pid], bundle["items"][pid]
    selected = (
        source["proposed_boxes"] if answer["decision"] == "accept_proposed" else source["current_boxes"]
    )
    expected_action = (
        "correct"
        if answer["decision"] == "accept_proposed" and selected != source["current_boxes"]
        else "accept"
    )
    if (
        answer["decision"] not in {"accept_proposed", "keep_current"}
        or source["item_key"] != item_key
        or data.get("decision") != expected_action
        or geometry(final_boxes) != selected
        or data.get("previous_boxes") != source["current_boxes"]
        or (data.get("corrected_boxes") if expected_action == "correct" else selected) != selected
        or data.get("reviewer") != bundle["response"]["reviewer"]
        or proof.get("import_key") != import_key(bundle, answer)
        or proof.get("before_boxes_sha256") != source["current_boxes_sha256"]
        or proof.get("after_boxes_sha256") != digest(selected)
        or proof.get("source_sha256") != source["source_sha256"]
    ):
        raise ValueError("Human acceptance contradicts the received decision or geometry")
    imports = [
        e
        for e in events
        if e["kind"] == "human_review_imported" and e["data"].get("import_key") == proof["import_key"]
    ]
    if (
        len(imports) != 1
        or imports[0]["id"] <= manual_event["id"]
        or imports[0]["data"].get("manual_adjudication_event_id") != manual_event["id"]
        or any(imports[0]["data"].get(k) != v for k, v in proof.items())
    ):
        raise ValueError("Human acceptance import proof is absent or forged")
    if timestamp(manual_event["at"]) < timestamp(bundle["receipt"]["received_at_utc"]):
        raise ValueError("Human decision predates receipt of the actual response")
    later = [
        e
        for e in events
        if e["id"] > imports[0]["id"]
        and e["kind"]
        in {
            "manual_adjudication",
            "bbox_uncertain",
            "control_failure_audit",
            "worker_control_block",
            "rework_created",
            "rework_budget_manual",
            "review_replacement_enqueued",
            "review_replacement_completed",
        }
        and (
            any(e["data"].get(k) == item_key for k in ("key", "previous", "new"))
            or item_key in e["data"].get("related_items", [])
        )
    ]
    if later:
        raise ValueError("Human acceptance was superseded by a later dispute")
    return {
        "verified": True,
        "photo_id": pid,
        "item_key": item_key,
        "manual_event_id": manual_event["id"],
        "import_event_id": imports[0]["id"],
        "reviewer": data["reviewer"],
        "proof": proof,
    }


def validated_human_export(provenance, final_ltwh, events, manifest_path, root=ROOT):
    manual = provenance.get("manual_adjudications", [])
    if not manual:
        raise ValueError("Human acceptance lacks an actual manual event")
    latest = max(manual, key=lambda event: event["id"])
    proof = latest.get("data", {}).get("human_review_proof", {})
    bundle = load_bundle(
        resolve(proof.get("packet_file"), root),
        resolve(proof.get("response_file"), root),
        resolve(proof.get("receipt_file"), root),
        manifest_path,
        root,
        proof.get("source_report_files", {}),
    )
    pid = proof.get("photo_id")
    answer, source = bundle["answers"][pid], bundle["items"][pid]
    selected = (
        source["proposed_boxes"] if answer["decision"] == "accept_proposed" else source["current_boxes"]
    )
    expected = [{"left": b[0], "top": b[1], "width": b[2] - b[0], "height": b[3] - b[1]} for b in selected]
    if (
        expected != final_ltwh
        or provenance.get("author_user_id") == bundle["response"]["reviewer"]
        or not provenance.get("bbox_assignment_id")
        or proof.get("source_assignment_id") != provenance.get("bbox_assignment_id")
        or proof.get("original_author") != provenance.get("author_user_id")
    ):
        raise ValueError("Human export geometry or independence differs")
    checked = validate_human_acceptance(
        provenance.get("item_key"), selected, provenance.get("decision"), latest, events, manifest_path, root
    )
    return checked, bundle, answer, selected


def human_audit_candidates(accepted, events, manifest_path, root=ROOT):
    result = []
    by_event = {event["id"]: event for event in events}
    for pid, exported in accepted.items():
        provenance = exported.get("provenance", {})
        if provenance.get("decision") not in {"manual_accept", "manual_correct"}:
            continue
        checked, bundle, answer, selected = validated_human_export(
            provenance, exported["boxes"], events, manifest_path, root
        )
        proof = checked["proof"]
        source = bundle["items"][pid]
        anchor = by_event[checked["import_event_id"]]
        references = [proof[key] for key in ("packet_file", "response_file", "receipt_file")] + list(
            proof["source_report_files"].values()
        )
        reason = (
            answer["comment"].strip()
            or "Human selected "
            + answer["decision"]
            + " after inspecting the full image and both geometries."
        )
        result.append(
            {
                "photo_id": pid,
                "item_key": source["item_key"],
                "revision": source["revision"],
                "source_sha256": source["source_sha256"],
                "boxes_xyxy_sha256": digest(selected),
                "boxes_before_audit": exported["boxes"],
                "corrected_boxes": None,
                "reviewed_by": checked["reviewer"],
                "reviewer_kind": "human",
                "verdict": "correct",
                "reason": reason,
                "visual_uncertainty": bool(source["uncertainty"]),
                "source_or_overlay_viewed": True,
                "prior_reported_uncertainty": source["uncertainty"],
                "human_review_import_key": proof["import_key"],
                "transfer_problems": [],
                "snapshot_manifest_sha256": bundle["packet"]["manifest_sha256"],
                "history_anchor": {key: anchor[key] for key in ("id", "at", "kind")},
                "audit_evidence": references,
                "original_review": dict(answer, prior_reported_uncertainty=source["uncertainty"]),
                "original_report_sha256": bundle["response_sha256"],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/main_manifest.csv")
    parser.add_argument("--database", type=Path, default=ROOT / "crowd/run/state.sqlite")
    parser.add_argument("--config", type=Path, default=ROOT / "crowd/config.json")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--plan-sha256")
    args = parser.parse_args()
    bundle = load_bundle(args.packet, args.responses, args.receipt, args.manifest)
    if args.apply:
        from .workflow import State

        state = State(args.database, read(args.config))
        try:
            result = apply_import(state, bundle, args.plan_sha256)
        finally:
            state.close()
    else:
        connection = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
            result = plan_import(connection, bundle)
        finally:
            connection.rollback()
            connection.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
