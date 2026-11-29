import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .human_review import canonical, digest, geometry, read, reference, resolve, text, timestamp
from models.schema import load_manifest, sha256_file

ROOT = Path(__file__).resolve().parents[1]
FRESH_SYNC_SECONDS = 900
DECISIONS = {"accept_proposed", "keep_current", "reject", "uncertain"}
DISPUTE_KINDS = {
    "manual_adjudication",
    "assisted_adjudication",
    "bbox_uncertain",
    "control_failure_audit",
    "worker_control_block",
    "rework_created",
    "rework_budget_manual",
    "review_replacement_enqueued",
    "review_replacement_completed",
}


def assignment_snapshot(connection):
    return digest(
        [
            dict(row)
            for row in connection.execute(
                "SELECT id,role,user_id,processed,body FROM assignments ORDER BY id"
            )
        ]
    )


def load_bundle(
    packet_path,
    draft_path,
    verdicts_path,
    receipt_path,
    manifest_path,
    root=ROOT,
    archived_reports=None,
    photo_ids=None,
):
    root = Path(root).resolve()
    packet, draft, verdicts, receipt = map(read, (packet_path, draft_path, verdicts_path, receipt_path))
    packet_hash = digest({k: v for k, v in packet.items() if k != "packet_sha256"})
    if (
        packet.get("schema_version") != 1
        or packet.get("kind") != "human_review_packet"
        or packet.get("packet_sha256") != packet_hash
    ):
        raise ValueError("Invalid source packet schema or checksum")
    uuid.UUID(packet.get("packet_id", ""))
    if packet.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Assisted manifest changed")
    sources = {row["photo_id"]: row for row in load_manifest(manifest_path)}
    created = timestamp(packet.get("created_at_utc"))
    items, report_paths = {}, {}
    if not isinstance(packet.get("items"), list) or not packet["items"]:
        raise ValueError("Empty source packet")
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
            raise ValueError("Invalid source packet identity")
        for name in ("current", "proposed"):
            if digest(geometry(item.get(name + "_boxes"))) != item.get(name + "_boxes_sha256"):
                raise ValueError("Source packet geometry changed")
        source = sources[pid]
        source_hash = source.get("sha256") or source.get("expected_sha256")
        if item.get("source_sha256") != source_hash:
            raise ValueError("Source packet image binding differs")
        if (
            not text(item.get("image_url"))
            or ":" in item["image_url"]
            or Path(item["image_url"]).is_absolute()
        ):
            raise ValueError("Source packet image URL must be relative")
        if (
            not text(item.get("reason"))
            or item.get("uncertainty") is not None
            and not text(item["uncertainty"])
        ):
            raise ValueError("Source packet explanation missing")
        if not isinstance(item.get("report_evidence"), list) or not item["report_evidence"]:
            raise ValueError("Source packet lacks visual evidence")
        if photo_ids is None or pid in photo_ids:
            if sha256_file(Path(source["resolved_path"])) != source_hash:
                raise ValueError("Source image changed")
            if archived_reports is None:
                displayed = (Path(packet_path).parent / item["image_url"]).resolve()
                if (
                    not displayed.is_relative_to(root)
                    or not displayed.is_file()
                    or sha256_file(displayed) != source_hash
                ):
                    raise ValueError("Source packet displays another image")
        items[pid] = item
    if (
        draft.get("schema_version") != 1
        or draft.get("kind") != "human_review_draft"
        or draft.get("packet_id") != packet["packet_id"]
        or draft.get("packet_sha256") != packet_hash
        or draft.get("reviewer_kind") != "human"
        or not text(draft.get("reviewer"))
    ):
        raise ValueError("User draft does not match source packet")
    if any(
        word in draft["reviewer"].casefold()
        for word in ("codex", "assistant", "chatgpt", "ассистент", "synthetic", "fixture")
    ):
        raise ValueError("Assistant or synthetic draft is not actual user evidence")
    exported = timestamp(draft.get("exported_at_utc"))
    if not created <= exported <= datetime.now(timezone.utc):
        raise ValueError("User draft chronology is invalid")
    answers = {}
    if not isinstance(draft.get("answers"), list) or not draft["answers"]:
        raise ValueError("Actual user draft contains no choices")
    for answer in draft["answers"]:
        pid = answer.get("photo_id")
        if type(pid) is not int or pid not in items or pid in answers:
            raise ValueError("Unexpected or duplicate user draft choice")
        item = items[pid]
        if (
            any(
                answer.get(k) != item.get(k)
                for k in ("item_key", "source_sha256", "current_boxes_sha256", "proposed_boxes_sha256")
            )
            or type(answer.get("source_or_overlay_viewed")) is not bool
            or answer.get("decision") not in DECISIONS
            or not isinstance(answer.get("comment"), str)
        ):
            raise ValueError("User draft source, geometry or choice differs")
        if not created <= timestamp(answer.get("recorded_at_utc")) <= exported:
            raise ValueError("User draft answer chronology is invalid")
        answers[pid] = answer
    draft_hash, verdicts_hash = sha256_file(draft_path), sha256_file(verdicts_path)
    if (
        verdicts.get("schema_version") != 1
        or verdicts.get("kind") != "assistant_team_adjudication"
        or verdicts.get("packet_id") != packet["packet_id"]
        or verdicts.get("packet_sha256") != packet_hash
        or verdicts.get("draft_file_sha256") != draft_hash
        or verdicts.get("reviewer_kind") != "assistant"
        or verdicts.get("independent_human_verification") is not False
        or not text(verdicts.get("reviewer"))
    ):
        raise ValueError("Assisted verdicts lack explicit bound assistant provenance")
    reviewed = timestamp(verdicts.get("created_at_utc"))
    if not exported <= reviewed <= datetime.now(timezone.utc):
        raise ValueError("Assisted verdict chronology is invalid")
    rows = {}
    if not isinstance(verdicts.get("items"), list):
        raise ValueError("Assisted verdicts lack items")
    for row in verdicts["items"]:
        pid = row.get("photo_id")
        if type(pid) is not int or pid not in items or pid in rows:
            raise ValueError("Unexpected or duplicate assisted verdict")
        item = items[pid]
        if any(
            row.get(k) != item.get(k)
            for k in ("item_key", "source_sha256", "current_boxes_sha256", "proposed_boxes_sha256")
        ):
            raise ValueError("Assisted verdict source or geometry binding differs")
        geometry(row.get("final_boxes"))
        if (
            not text(row.get("reason"))
            or row.get("source_or_overlay_viewed") is not True
            or type(row.get("uncertainty_remains")) is not bool
            or row["uncertainty_remains"]
            and not text(row.get("uncertainty_note"))
            or not row["uncertainty_remains"]
            and row.get("uncertainty_note") is not None
        ):
            raise ValueError("Assisted verdict requires actual visual reasoning and explicit uncertainty")
        if row.get("user_selection") != answers.get(pid):
            raise ValueError("Actual user choice was altered or invented")
        refs = row.get("visual_evidence")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Assisted verdict lacks visual evidence")
        if photo_ids is None or pid in photo_ids:
            for ref in item["report_evidence"] + refs:
                if not isinstance(ref, dict) or not text(ref.get("sha256")):
                    raise ValueError("Invalid visual evidence reference")
                actual = (archived_reports or {}).get(ref["sha256"], ref)
                path = resolve(actual, root)
                if sha256_file(path) != ref["sha256"]:
                    raise ValueError("Archived assisted visual evidence differs")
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
                    or matches[0].get("source_sha256") != item["source_sha256"]
                    or matches[0].get("boxes_xyxy_sha256") != item["current_boxes_sha256"]
                ):
                    raise ValueError("Assisted visual report is not an actual matching source review")
                report_paths[ref["sha256"]] = path
        rows[pid] = row
    if set(rows) != set(items):
        raise ValueError("Assisted verdicts must cover every packet image")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("kind") != "assistant_team_adjudication_receipt"
        or receipt.get("packet_sha256") != packet_hash
        or receipt.get("draft_file_sha256") != draft_hash
        or receipt.get("verdicts_file_sha256") != verdicts_hash
        or receipt.get("received_via") not in {"browser_download", "user_uploaded_file"}
        or receipt.get("actual_user_draft_received") is not True
        or receipt.get("user_authorized_assistant_adjudication") is not True
        or receipt.get("independent_human_verification") is not False
        or any(
            not text(receipt.get(k))
            for k in ("authorization_reference", "authorization_quote", "confirmed_by")
        )
    ):
        raise ValueError("Actual draft receipt and explicit assistant authorization required")
    if not reviewed <= timestamp(receipt.get("received_at_utc")) <= datetime.now(timezone.utc):
        raise ValueError("Assisted receipt chronology is invalid")
    return {
        "packet": packet,
        "draft": draft,
        "verdicts": verdicts,
        "receipt": receipt,
        "items": items,
        "answers": answers,
        "rows": rows,
        "packet_path": Path(packet_path),
        "draft_path": Path(draft_path),
        "verdicts_path": Path(verdicts_path),
        "receipt_path": Path(receipt_path),
        "manifest_path": Path(manifest_path),
        "root": root,
        "report_paths": report_paths,
        "draft_sha256": draft_hash,
        "verdicts_sha256": verdicts_hash,
    }


def import_key(bundle, row):
    return digest(
        {"draft_sha256": bundle["draft_sha256"], "verdicts_sha256": bundle["verdicts_sha256"], "verdict": row}
    )


def affects(data, item_key):
    return any(
        data.get(k) == item_key for k in ("key", "previous", "new", "item_key")
    ) or item_key in data.get("related_items", [])


def plan_import(connection, bundle):
    events = [
        dict(r, data=json.loads(r["data"])) for r in connection.execute("SELECT * FROM events ORDER BY id")
    ]
    actions, replayed, previous_sync = [], [], None
    for pid, row in sorted(bundle["rows"].items()):
        source = bundle["items"][pid]
        item = connection.execute(
            "SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (str(pid),)
        ).fetchone()
        if not item or item["key"] != source["item_key"] or item["revision"] != source["revision"]:
            raise ValueError(f"Assisted source revision is stale for {pid}")
        action = "correct" if row["final_boxes"] != source["current_boxes"] else "accept"
        ident = import_key(bundle, row)
        prior = [
            e
            for e in events
            if e["kind"] == "assisted_review_imported" and e["data"].get("import_key") == ident
        ]
        if len(prior) > 1:
            raise ValueError("Duplicate assisted import events")
        if prior:
            if (
                item["state"] != "accepted"
                or item["decision"] != "assisted_" + action
                or geometry(json.loads(item["boxes"])) != row["final_boxes"]
            ):
                raise ValueError("Previously imported assisted result was superseded")
            if any(
                e["id"] > prior[0]["id"] and e["kind"] in DISPUTE_KINDS and affects(e["data"], item["key"])
                for e in events
            ):
                raise ValueError("A later dispute superseded assisted result")
            previous_sync = prior[0]["data"]["sync_snapshot"] if previous_sync is None else previous_sync
            if previous_sync != prior[0]["data"]["sync_snapshot"]:
                raise ValueError("Assisted replay has inconsistent synchronization proof")
            replayed.append(pid)
        else:
            if (
                item["state"] not in {"manual", "accepted"}
                or geometry(json.loads(item["boxes"] or "[]")) != source["current_boxes"]
            ):
                raise ValueError(f"Assisted current state or geometry changed for {pid}")
            for pending in connection.execute("SELECT processed,body FROM assignments WHERE role='review'"):
                body = json.loads(pending["body"])
                keys = [t.get("input_values", {}).get("task_key", "") for t in body.get("tasks", [])]
                if any(
                    k == "review:" + item["key"] or k.startswith("review:" + item["key"] + ":replacement:")
                    for k in keys
                ) and (
                    body.get("status") == "ACTIVE"
                    or body.get("status") in {"SUBMITTED", "ACCEPTED"}
                    and not pending["processed"]
                ):
                    raise ValueError(
                        "Current review assignments must be ingested before assisted finalization"
                    )
            if any(
                e["kind"] in DISPUTE_KINDS
                and affects(e["data"], item["key"])
                and timestamp(e["at"]) > timestamp(bundle["verdicts"]["created_at_utc"])
                for e in events
            ):
                raise ValueError("New dispute occurred after assisted verdict")
        assignment = connection.execute(
            "SELECT role,user_id,processed,body FROM assignments WHERE id=?", (item["assignment_id"],)
        ).fetchone()
        if (
            not assignment
            or assignment["role"] != "bbox"
            or assignment["processed"] != 1
            or json.loads(assignment["body"]).get("status") not in {"SUBMITTED", "ACCEPTED"}
            or not text(assignment["user_id"])
            or not text(item["author"])
        ):
            raise ValueError("Assisted verdict lacks completed original bbox evidence")
        historical_reviews = []
        for review in connection.execute(
            "SELECT id,user_id,processed,body FROM assignments WHERE role='review' ORDER BY id"
        ):
            body = json.loads(review["body"])
            if (
                review["processed"] != 1
                or body.get("status") not in {"SUBMITTED", "ACCEPTED"}
                or not text(review["user_id"])
                or review["user_id"] == assignment["user_id"]
            ):
                continue
            for task in body.get("tasks", []):
                task_key = task.get("input_values", {}).get("task_key", "")
                if task_key.startswith(f"review:bbox:{pid}:"):
                    historical_reviews.append(
                        {"assignment_id": review["id"], "user_id": review["user_id"], "task_key": task_key}
                    )
        historical_reviews.sort(key=lambda r: (r["assignment_id"], r["task_key"]))
        if not historical_reviews:
            raise ValueError("Assisted finalization requires prior independent platform review evidence")
        if prior and historical_reviews != prior[0]["data"].get("historical_review_assignments"):
            raise ValueError("Historical review evidence changed after assisted finalization")
        actions.append(
            {
                "photo_id": pid,
                "item_key": item["key"],
                "import_key": ident,
                "action": action,
                "before_boxes": source["current_boxes"],
                "after_boxes": row["final_boxes"],
                "before_boxes_sha256": source["current_boxes_sha256"],
                "after_boxes_sha256": digest(row["final_boxes"]),
                "source_assignment_id": item["assignment_id"],
                "original_author": item["author"],
                "historical_review_assignments": historical_reviews,
                "phase": item["phase"],
            }
        )
    if replayed and len(replayed) != len(actions):
        raise ValueError("Partial assisted replay requires a separate explicit bundle")
    sync_row = connection.execute("SELECT value FROM meta WHERE key='last_sync_completed'").fetchone()
    sync_snapshot = previous_sync if replayed else json.loads(sync_row[0]) if sync_row else None
    if not replayed:
        if (
            not isinstance(sync_snapshot, dict)
            or not 0
            <= (datetime.now(timezone.utc) - timestamp(sync_snapshot.get("at"))).total_seconds()
            <= FRESH_SYNC_SECONDS
            or timestamp(sync_snapshot["at"]) < timestamp(bundle["draft"]["exported_at_utc"])
            or sync_snapshot.get("assignment_state_sha256") != assignment_snapshot(connection)
        ):
            raise ValueError("Assisted finalization requires a fresh complete sync within15minutes")
        if not any(e["kind"] == "sync_completed" and e["data"] == sync_snapshot for e in events):
            raise ValueError("Assisted synchronization must be recorded in the journal")
    run = connection.execute("SELECT value FROM meta WHERE key='run_id'").fetchone()
    config = connection.execute("SELECT value FROM meta WHERE key='config_hash'").fetchone()
    if not run or not config:
        raise ValueError("An existing bound journal is required")
    plan = {
        "schema_version": 1,
        "kind": "assisted_review_import_plan",
        "run_id": json.loads(run[0]),
        "config_hash": json.loads(config[0]),
        "packet_sha256": bundle["packet"]["packet_sha256"],
        "draft_sha256": bundle["draft_sha256"],
        "verdicts_sha256": bundle["verdicts_sha256"],
        "receipt_sha256": sha256_file(bundle["receipt_path"]),
        "reviewer": bundle["verdicts"]["reviewer"],
        "method": "assistant",
        "independent_human_verification": False,
        "manifest_sha256": bundle["packet"]["manifest_sha256"],
        "sync_snapshot": sync_snapshot,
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
    directory = bundle["root"] / "docs/final/assisted_review_evidence" / bundle["verdicts_sha256"]
    directory.mkdir(parents=True, exist_ok=True)

    def copy(source, name):
        target, payload = directory / name, Path(source).read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise ValueError("Immutable assisted evidence changed")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)
            target.chmod(0o444)
        return reference(target, bundle["root"])

    return {
        "packet_file": copy(bundle["packet_path"], "packet.json"),
        "draft_file": copy(bundle["draft_path"], "draft.json"),
        "verdicts_file": copy(bundle["verdicts_path"], "verdicts.json"),
        "receipt_file": copy(bundle["receipt_path"], "receipt.json"),
        "source_report_files": {
            sha: copy(path, "reports/" + sha + ".json") for sha, path in bundle["report_paths"].items()
        },
    }


def apply_import(state, bundle, plan_sha256):
    checked_bundle = load_bundle(
        bundle["packet_path"],
        bundle["draft_path"],
        bundle["verdicts_path"],
        bundle["receipt_path"],
        bundle["manifest_path"],
        bundle["root"],
    )
    if (
        checked_bundle["draft_sha256"] != bundle["draft_sha256"]
        or checked_bundle["verdicts_sha256"] != bundle["verdicts_sha256"]
    ):
        raise ValueError("Assisted source files changed after dry-run")
    bundle = checked_bundle
    preview = plan_import(state.db, bundle)
    if not text(plan_sha256) or plan_sha256 != preview["plan_sha256"]:
        raise ValueError("Apply requires the exact reviewed assisted-import plan SHA256")
    evidence = archive_bundle(bundle)
    bundle = load_bundle(
        resolve(evidence["packet_file"], bundle["root"]),
        resolve(evidence["draft_file"], bundle["root"]),
        resolve(evidence["verdicts_file"], bundle["root"]),
        resolve(evidence["receipt_file"], bundle["root"]),
        bundle["manifest_path"],
        bundle["root"],
        evidence["source_report_files"],
    )
    with state.transaction():
        preview = plan_import(state.db, bundle)
        if preview["plan_sha256"] != plan_sha256:
            raise ValueError("Assisted plan changed before application")
        reserve = state.spent_bound()
        for action in preview["plan"]["actions"]:
            pid, key = action["photo_id"], action["item_key"]
            if pid in preview["already_imported_photo_ids"]:
                continue
            row = bundle["rows"][pid]
            proof = dict(
                evidence,
                schema_version=1,
                import_key=action["import_key"],
                plan_sha256=plan_sha256,
                photo_id=pid,
                item_key=key,
                source_assignment_id=action["source_assignment_id"],
                original_author=action["original_author"],
                historical_review_assignments=action["historical_review_assignments"],
                source_sha256=row["source_sha256"],
                before_boxes_sha256=action["before_boxes_sha256"],
                after_boxes_sha256=action["after_boxes_sha256"],
                manifest_sha256=bundle["packet"]["manifest_sha256"],
                sync_snapshot=preview["plan"]["sync_snapshot"],
            )
            old = state.db.execute("SELECT status FROM items WHERE key=?", (key,)).fetchone()
            state.db.execute(
                "UPDATE items SET state='accepted',decision=?,boxes=?,status=? WHERE key=?",
                (
                    "assisted_" + action["action"],
                    canonical(row["final_boxes"]),
                    "ok" if row["final_boxes"] else "empty",
                    key,
                ),
            )
            state.event(
                "assisted_adjudication",
                {
                    "key": key,
                    "decision": action["action"],
                    "reviewer": bundle["verdicts"]["reviewer"],
                    "method": "assistant",
                    "independent_human_verification": False,
                    "reason": row["reason"],
                    "previous_status": old["status"],
                    "previous_boxes": action["before_boxes"],
                    "final_boxes": row["final_boxes"],
                    "actual_user_selection": row["user_selection"],
                    "uncertainty_remains": row["uncertainty_remains"],
                    "uncertainty_note": row["uncertainty_note"],
                    "assisted_review_proof": proof,
                },
            )
            event_id = state.db.execute("SELECT last_insert_rowid()").fetchone()[0]
            state.event(
                "assisted_review_imported",
                dict(
                    proof,
                    key=key,
                    adjudication_event_id=event_id,
                    final_decision="assisted_" + action["action"],
                    reviewer=bundle["verdicts"]["reviewer"],
                    method="assistant",
                    independent_human_verification=False,
                ),
            )
            if action["phase"] == "pilot" and state.get("pilot_approved"):
                state.set("pilot_approved", None)
                state.event(
                    "pilot_approval_invalidated",
                    {"key": key, "method": "assistant", "import_key": action["import_key"]},
                )
        if state.spent_bound() != reserve:
            raise ValueError("Assisted finalization must not change reservations")
    return dict(preview, applied=True, evidence=evidence)


def validate_assisted_acceptance(
    item_key, final_boxes, decision, adjudication_event, events, manifest_path, root=ROOT
):
    data = adjudication_event.get("data", {})
    proof = data.get("assisted_review_proof", {})
    event_map = {e["id"]: e for e in events}
    if (
        event_map.get(adjudication_event.get("id")) != adjudication_event
        or adjudication_event.get("kind") != "assisted_adjudication"
        or data.get("method") != "assistant"
        or data.get("independent_human_verification") is not False
        or data.get("key") != item_key
        or data.get("decision") not in {"accept", "correct"}
        or decision != "assisted_" + data["decision"]
    ):
        raise ValueError("Assisted acceptance is not an actual matching journal event")
    pid = proof.get("photo_id")
    bundle = load_bundle(
        resolve(proof.get("packet_file"), root),
        resolve(proof.get("draft_file"), root),
        resolve(proof.get("verdicts_file"), root),
        resolve(proof.get("receipt_file"), root),
        manifest_path,
        root,
        proof.get("source_report_files", {}),
        {pid},
    )
    if (
        pid not in bundle["rows"]
        or proof.get("item_key") != item_key
        or proof.get("manifest_sha256") != bundle["packet"]["manifest_sha256"]
    ):
        raise ValueError("Assisted acceptance item binding differs")
    row, source = bundle["rows"][pid], bundle["items"][pid]
    selected = row["final_boxes"]
    action = "correct" if selected != source["current_boxes"] else "accept"
    if (
        source["item_key"] != item_key
        or data.get("decision") != action
        or geometry(final_boxes) != selected
        or data.get("previous_boxes") != source["current_boxes"]
        or data.get("final_boxes") != selected
        or data.get("actual_user_selection") != row["user_selection"]
        or data.get("reason") != row["reason"]
        or data.get("uncertainty_remains") != row["uncertainty_remains"]
        or data.get("uncertainty_note") != row["uncertainty_note"]
        or data.get("reviewer") != bundle["verdicts"]["reviewer"]
        or proof.get("import_key") != import_key(bundle, row)
        or proof.get("before_boxes_sha256") != source["current_boxes_sha256"]
        or proof.get("after_boxes_sha256") != digest(selected)
        or proof.get("source_sha256") != source["source_sha256"]
    ):
        raise ValueError("Assisted acceptance contradicts archived evidence")
    imports = [
        e
        for e in events
        if e["kind"] == "assisted_review_imported" and e["data"].get("import_key") == proof["import_key"]
    ]
    if (
        len(imports) != 1
        or imports[0]["id"] <= adjudication_event["id"]
        or imports[0]["data"].get("adjudication_event_id") != adjudication_event["id"]
        or imports[0]["data"].get("method") != "assistant"
        or imports[0]["data"].get("independent_human_verification") is not False
        or any(imports[0]["data"].get(k) != v for k, v in proof.items())
    ):
        raise ValueError("Assisted import proof is absent or forged")
    if timestamp(adjudication_event["at"]) < timestamp(bundle["receipt"]["received_at_utc"]):
        raise ValueError("Assisted decision predates actual authorization receipt")
    sync_snapshot = proof.get("sync_snapshot")
    if (
        not isinstance(sync_snapshot, dict)
        or not 0
        <= (timestamp(adjudication_event["at"]) - timestamp(sync_snapshot.get("at"))).total_seconds()
        <= FRESH_SYNC_SECONDS
        or not any(
            e["kind"] == "sync_completed"
            and e["id"] < adjudication_event["id"]
            and e["data"] == sync_snapshot
            for e in events
        )
    ):
        raise ValueError("Assisted proof lacks its actual fresh synchronization")
    history = proof.get("historical_review_assignments")
    if (
        not isinstance(history, list)
        or not history
        or any(
            not isinstance(ref, dict)
            or any(not text(ref.get(k)) for k in ("assignment_id", "user_id", "task_key"))
            or not ref["task_key"].startswith(f"review:bbox:{pid}:")
            for ref in history
        )
        or len({(r["assignment_id"], r["task_key"]) for r in history}) != len(history)
    ):
        raise ValueError("Assisted proof lacks historical independent platform review")
    if any(
        e["id"] > imports[0]["id"] and e["kind"] in DISPUTE_KINDS and affects(e["data"], item_key)
        for e in events
    ):
        raise ValueError("Assisted acceptance was superseded by a later dispute")
    return {
        "verified": True,
        "method": "assistant",
        "independent_human_verification": False,
        "photo_id": pid,
        "item_key": item_key,
        "source_sha256": source["source_sha256"],
        "before_boxes_sha256": source["current_boxes_sha256"],
        "after_boxes_sha256": digest(selected),
        "adjudication_event_id": adjudication_event["id"],
        "import_event_id": imports[0]["id"],
        "reviewer": bundle["verdicts"]["reviewer"],
        "proof": proof,
    }


def validated_assisted_export(provenance, final_contest_boxes, events, manifest_path, root=ROOT):
    history = provenance.get("assisted_adjudications", [])
    if (
        not history
        or provenance.get("independent_human_verification") is not False
        or provenance.get("review_votes")
    ):
        raise ValueError("Assisted export requires explicit non-human provenance and historical-only votes")
    latest = max(history, key=lambda e: e["id"])
    proof = latest.get("data", {}).get("assisted_review_proof", {})
    pid = proof.get("photo_id")
    bundle = load_bundle(
        resolve(proof.get("packet_file"), root),
        resolve(proof.get("draft_file"), root),
        resolve(proof.get("verdicts_file"), root),
        resolve(proof.get("receipt_file"), root),
        manifest_path,
        root,
        proof.get("source_report_files", {}),
        {pid},
    )
    row = bundle["rows"][pid]
    selected = row["final_boxes"]
    expected = [{"left": b[0], "top": b[1], "width": b[2] - b[0], "height": b[3] - b[1]} for b in selected]
    if (
        final_contest_boxes != expected
        or not provenance.get("bbox_assignment_id")
        or proof.get("source_assignment_id") != provenance.get("bbox_assignment_id")
        or proof.get("original_author") != provenance.get("author_user_id")
    ):
        raise ValueError("Assisted export geometry or original author differs")
    checked = validate_assisted_acceptance(
        provenance.get("item_key"), selected, provenance.get("decision"), latest, events, manifest_path, root
    )
    return checked, bundle, row, selected


def assisted_audit_candidates(export_rows, events, manifest_path, root=ROOT):
    result = []
    rows = export_rows.values() if isinstance(export_rows, dict) else export_rows
    by_event = {e["id"]: e for e in events}
    for exported in rows:
        provenance = exported.get("provenance", {})
        if provenance.get("decision") not in {"assisted_accept", "assisted_correct"}:
            continue
        checked, bundle, row, selected = validated_assisted_export(
            provenance, exported["boxes"], events, manifest_path, root
        )
        proof = checked["proof"]
        source = bundle["items"][row["photo_id"]]
        anchor = by_event[checked["import_event_id"]]
        refs = [proof[k] for k in ("packet_file", "draft_file", "verdicts_file", "receipt_file")] + list(
            proof["source_report_files"].values()
        )
        resolved_reports = sorted(
            {ref["sha256"] for ref in source["report_evidence"] + row["visual_evidence"]}
        )
        result.append(
            {
                "photo_id": row["photo_id"],
                "item_key": source["item_key"],
                "revision": source["revision"],
                "source_sha256": source["source_sha256"],
                "boxes_xyxy_sha256": digest(selected),
                "boxes_before_audit": exported["boxes"],
                "corrected_boxes": None,
                "reviewed_by": checked["reviewer"],
                "reviewer_kind": "assistant",
                "independent_human_verification": False,
                "verdict": "correct",
                "reason": row["reason"],
                "visual_uncertainty": row["uncertainty_remains"],
                "uncertainty_note": row["uncertainty_note"],
                "prior_reported_uncertainty": source["uncertainty"],
                "source_or_overlay_viewed": True,
                "assisted_review_import_key": proof["import_key"],
                "resolved_visual_report_sha256": resolved_reports,
                "actual_user_selection": row["user_selection"],
                "transfer_problems": [],
                "snapshot_manifest_sha256": bundle["packet"]["manifest_sha256"],
                "history_anchor": {k: anchor[k] for k in ("id", "at", "kind")},
                "audit_evidence": refs,
                "original_review": row,
                "original_report_sha256": bundle["verdicts_sha256"],
            }
        )
    return result
