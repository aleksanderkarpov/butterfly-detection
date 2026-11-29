import argparse
import json
import sys
import time
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .api import APIError, Client, Error, pages, subset
from .budget import (
    base_revision_limit,
    forward_budget,
    replan_assistant_revisions,
    replan_revisions,
    revision_limit,
)
from .replacement import effective_votes, replace_qc_reviews
from .templates import (
    drafts,
    launch,
    pool,
    prepare,
    refresh_projects,
    restore_review_worker,
    restrict_bbox_worker,
    review_speed_calibration,
)
from .workflow import (
    MAX_CONTROL_PAGES,
    ROOT,
    BudgetError,
    State,
    account,
    adjudicate,
    annotation,
    approve_pilot,
    bind,
    boxes,
    digest,
    encode,
    export,
    gold_data,
    ingest,
    inventory,
    load_metadata,
    money,
    queue_reviews,
    reconcile,
    stage,
    stage_exams,
    status,
    sync,
    task_input,
    upload,
)

_HTTP_NEXT_START = globals().get("_HTTP_NEXT_START", 0.0)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "config.json")
    p.add_argument("--state", type=Path, default=ROOT / "run/state.sqlite")
    subs = p.add_subparsers(dest="command", required=True)
    c = subs.add_parser("prepare")
    c.add_argument("--metadata", type=Path)
    c.add_argument("--output", type=Path, default=ROOT / "prepared")
    c = subs.add_parser("status")
    c.add_argument("--remote", action="store_true")
    c.add_argument("--validate", action="store_true")
    c.add_argument("--worker-id")
    c.add_argument("--reload-runtime", action="store_true")
    subs.add_parser("probe")
    subs.add_parser("inventory")
    c = subs.add_parser("bind")
    c.add_argument("--requester-id", required=True)
    c.add_argument("--login", required=True)
    c.add_argument("--group", required=True)
    c.add_argument("--identity-and-projects-reviewed", action="store_true")
    c = subs.add_parser("drafts")
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("refresh-projects")
    c.add_argument("--apply", action="store_true")
    c.add_argument("--payload-sha256")
    c.add_argument("--instructions-file", type=Path)
    c.add_argument("--review-speed-seconds", type=int, choices=[3])
    c.add_argument("--restore-review-worker")
    c.add_argument("--block-bbox-worker")
    c.add_argument("--qc-evidence", type=Path)
    c.add_argument("--revision-limit", type=int, choices=[100])
    c.add_argument("--assistant-revision-slots", type=int, nargs="?", const=50)
    c.add_argument("--validation-sha256")
    subs.add_parser("reconcile")
    subs.add_parser("stage-exams")
    c = subs.add_parser("stage")
    c.add_argument("phase", choices=["pilot", "main"])
    c.add_argument("--photo-ids", type=Path)
    c = subs.add_parser("upload")
    c.add_argument("--apply", action="store_true")
    c.add_argument("--retry-missing", action="store_true")
    c.add_argument("--early-review-controls", type=int, choices=range(1, 6))
    c.add_argument("--early-controls-sha256")
    c = subs.add_parser("sync")
    c.add_argument("--apply", action="store_true")
    c.add_argument("--flush-review-tail", action="store_true")
    c = subs.add_parser("watch")
    c.add_argument("--apply", action="store_true")
    c.add_argument("--reopen-approved-pools", action="store_true")
    c.add_argument("--interval-seconds", type=int, default=30)
    c.add_argument("--cycles", type=int, default=120)
    c.add_argument("--flush-review-tail", action="store_true")
    c = subs.add_parser("ingest-fixture")
    c.add_argument("role", choices=["bbox", "review", "bbox_exam", "review_exam"])
    c.add_argument("path", type=Path)
    c.add_argument("--flush-review-tail", action="store_true")
    c = subs.add_parser("adjudicate")
    c.add_argument("item_key")
    c.add_argument("decision", choices=["accept", "rework", "correct", "flag"])
    c.add_argument("--reviewer", required=True)
    c.add_argument("--reason", required=True)
    c.add_argument("--method", choices=["human", "assistant"], required=True)
    c.add_argument("--boxes-file", type=Path)
    c.add_argument("--one-extra-review", action="store_true")
    extra_source = c.add_mutually_exclusive_group()
    extra_source.add_argument("--restore-from-item-key")
    extra_source.add_argument("--repeat-current-boxes", action="store_true")
    c.add_argument("--extra-review-sha256")
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("replace-qc-reviews")
    c.add_argument("--block-event-id", type=int, required=True)
    c.add_argument("--reviewer", required=True)
    c.add_argument("--reason", required=True)
    c.add_argument("--photo-ids", type=Path)
    c.add_argument("--payload-sha256")
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("approve-pilot")
    c.add_argument("--reviewer", required=True)
    c.add_argument("--reason", required=True)
    c = subs.add_parser("import-human-reviews")
    c.add_argument("--packet", type=Path, required=True)
    c.add_argument("--responses", type=Path, required=True)
    c.add_argument("--receipt", type=Path, required=True)
    c.add_argument("--manifest", type=Path, default=ROOT.parent / "data/main_manifest.csv")
    c.add_argument("--plan-sha256")
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("import-assisted-reviews")
    c.add_argument("--packet", type=Path, required=True)
    c.add_argument("--draft", type=Path, required=True)
    c.add_argument("--verdicts", type=Path, required=True)
    c.add_argument("--receipt", type=Path, required=True)
    c.add_argument("--manifest", type=Path, default=ROOT.parent / "data/main_manifest.csv")
    c.add_argument("--plan-sha256")
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("validate")
    c.add_argument("role", choices=["bbox", "review", "bbox_exam", "review_exam"])
    c = subs.add_parser("launch")
    c.add_argument("role", choices=["bbox", "review", "bbox_exam", "review_exam"])
    c.add_argument("action", choices=["moderate", "open"])
    c.add_argument("--confirm-spending", action="store_true")
    c.add_argument("--commission-verified", action="store_true")
    c.add_argument("--validation-sha256", required=True)
    c = subs.add_parser("close")
    c.add_argument("role", choices=["bbox", "review", "bbox_exam", "review_exam"])
    c.add_argument("--apply", action="store_true")
    c = subs.add_parser("settle")
    c.add_argument("--apply", action="store_true")
    c.add_argument("--include-superseded", action="store_true")
    c = subs.add_parser("export")
    c.add_argument("path", type=Path)
    c.add_argument("--jsonl-output", type=Path)
    return p


def live_worker_status(client, state, worker):
    if not worker or len(worker) > 200 or any(char.isspace() for char in worker):
        raise Error("Worker ID must be a single bounded identifier")
    cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (worker,)).fetchone()
    if not cohort:
        raise Error("Worker diagnostic is restricted to an existing local cohort member")
    requester = account(client, state)
    blocked = state.db.execute("SELECT * FROM qc_blocks WHERE user_id=?", (worker,)).fetchone()
    local_block = dict(blocked) if blocked else None
    if local_block:
        local_block["evidence"] = json.loads(local_block["evidence"])
    skills = {}
    for name in ("cohort", "review", "bbox"):
        skill = state.resource(name + "_skill")
        rows = pages(client, "/user-skills", user_id=worker, skill_id=skill)
        skills[name] = {
            "skill_id": skill,
            "record_count": len(rows),
            "records": [
                {
                    key: row[key]
                    for key in ("id", "skill_id", "value", "exact_value", "created", "modified")
                    if key in row
                }
                for row in rows
            ],
        }
    return {
        "worker_id": worker,
        "requester_id": requester["id"],
        "account_binding_verified": True,
        "local": {"cohort": dict(cohort), "qc_block": local_block},
        "remote_skills": skills,
        "note": "Read-only current skill values; these values alone do not establish the reason for a skill change",
    }


def live_status(client, state, validate=False):
    requester = account(client, state)
    result = {
        "requester": {key: requester.get(key) for key in ("id", "public_name", "balance")},
        "pools": [],
        "local": status(state),
    }
    for role in ("bbox_exam", "review_exam", "bbox", "review"):
        ident = state.resource(role + "_pool")
        current = client.request("GET", "/pools/" + ident)
        counts = {}
        for assignment in pages(client, "/assignments", pool_id=ident):
            name = str(assignment.get("status", "UNKNOWN"))
            counts[name] = counts.get(name, 0) + 1
        item = {
            key: current.get(key)
            for key in (
                "id",
                "project_id",
                "status",
                "last_close_reason",
                "last_started",
                "last_stopped",
                "last_closed",
            )
        }
        item.update(
            role=role,
            assignment_status_counts=counts,
            assignment_count=sum(counts.values()),
            identity_matches=str(current.get("id")) == ident
            and str(current.get("project_id")) == state.resource(role.removesuffix("_exam") + "_project")
            and current.get("private_name") == state.marker(role + "_pool"),
            configured_settings_match=subset(pool(state, role), current),
        )
        if validate:
            diagnostic = client.request("GET", f"/api/new/requester/pools/{ident}/validate")
            item.update(validation=diagnostic, validation_sha256=digest(diagnostic))
        result["pools"].append(item)
    return result


def early_review_controls(state, target, apply=False, review_hash=None):
    if type(target) is not int or not 1 <= target <= 5:
        raise Error("Early controls require a target of1..5 existing gold pages")
    gold = gold_data(state)
    gold_hash = digest(gold)
    if state.get("gold_hash") != gold_hash:
        raise Error("Control gold changed or was not staged unchanged")
    existing = {
        row["key"]: row for row in state.db.execute("SELECT * FROM outbox WHERE key LIKE 'control:review:%'")
    }
    if len(existing) > MAX_CONTROL_PAGES:
        raise Error("Existing controls exceed the reviewed maximum")
    expected_keys = {
        f"control:review:{number}:{gold['review'][number % len(gold['review'])]['key']}"
        for number in range(len(existing))
    }
    if set(existing) != expected_keys:
        raise Error("Existing control numbering or gold order differs from the canonical sequence")
    payloads = {}
    controls = []
    for number in range(max(target, len(existing))):
        g = gold["review"][number % len(gold["review"])]
        key = f"control:review:{number}:{g['key']}"
        candidate = {
            "candidate_boxes": encode(g["candidate_boxes"]),
            "candidate_status": g["candidate_status"],
        }
        task = {
            "input_values": task_input(dict(g, pid=g["key"]), key, candidate=candidate),
            "known_solutions": [
                {
                    "output_values": {"decision": g["expected_decision"], "whole_image_checked": True},
                    "correctness_weight": 1,
                }
            ],
        }
        payload = [{"pool_id": state.resource("review_pool"), "overlap": 2, "tasks": [task]}]
        if key in existing and (
            existing[key]["role"] != "review" or json.loads(existing[key]["payload"]) != payload
        ):
            raise Error("Existing control key has a different payload")
        payloads[key] = payload
        controls.append(
            {
                "key": key,
                "gold_key": g["key"],
                "expected_decision": g["expected_decision"],
                "already_exists": key in existing,
                "status": existing[key]["status"] if key in existing else "not_staged",
                "payload_sha256": digest(payload),
            }
        )
    fee = Decimal(1) + Decimal(str(state.config["commission_pct"])) / 100
    added = (len(payloads) - len(existing)) * 2 * money(Decimal(str(state.config["review_reward_rub"])) * fee)
    committed = state.spent_bound()
    if committed + added > money(state.config["budget_cap_rub"]):
        raise BudgetError("Early controls exceed the reserved gross budget cap")
    plan = {
        "target_first_controls": target,
        "maximum_control_pages": MAX_CONTROL_PAGES,
        "gold_sha256": gold_hash,
        "config_sha256": state.get("config_hash"),
        "existing_control_pages": len(existing),
        "new_control_pages": len(payloads) - len(existing),
        "additional_gross_rub": str(Decimal(added) / 100),
        "gross_committed_before_rub": str(Decimal(committed) / 100),
        "gross_committed_after_rub": str(Decimal(committed + added) / 100),
        "controls": controls,
    }
    fingerprint = digest(plan)
    staged = []
    if apply:
        if review_hash != fingerprint:
            raise Error(
                "Run upload --early-review-controls dry-run first and provide its unchanged --early-controls-sha256"
            )
        normal_pages = state.db.execute(
            "SELECT COUNT(*) FROM outbox WHERE role='review' AND key NOT LIKE 'control:review:%'"
        ).fetchone()[0]
        with state.transaction():
            for entry in controls:
                key = entry["key"]
                if state.reserve(key, "review", payloads[key]):
                    state.event(
                        "control_enqueued",
                        {
                            "key": key,
                            "gold_key": entry["gold_key"],
                            "regular_pages": normal_pages,
                            "early": True,
                            "reviewed_plan_sha256": fingerprint,
                        },
                    )
                    staged.append(key)
    return dict(
        plan,
        sha256=fingerprint,
        apply=apply,
        newly_staged=staged,
        note="Early allocation from the same maximum14 controls; no new gold and no pool opening. Automatic controls count these pages.",
    )


def extra_review_votes(state, item, decision):
    votes = [
        dict(row)
        for row in state.db.execute("SELECT * FROM votes WHERE item_key=? ORDER BY worker", (item["key"],))
    ]
    if (
        len(votes) < 2
        or len({vote["worker"] for vote in votes}) != len(votes)
        or len({vote["assignment_id"] for vote in votes}) != len(votes)
    ):
        raise Error("Extra review requires two distinct completed reviews on each referenced revision")
    if decision == "mixed" and (
        len(votes) != 2 or {vote["decision"] for vote in votes} != {"accept", "rework"}
    ):
        raise Error("Repeating current boxes requires exactly two conflicting accept/rework votes")
    for vote in votes:
        expected_decision = vote["decision"] if decision == "mixed" else decision
        worker = vote["worker"]
        cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (worker,)).fetchone()
        answer = state.db.execute("SELECT * FROM assignments WHERE id=?", (vote["assignment_id"],)).fetchone()
        if (
            vote["decision"] != expected_decision
            or worker == item["author"]
            or not cohort
            or cohort["role"] != "review"
            or not cohort["synced"]
            or cohort["score"] < float(state.config["exam_pass_fraction"])
        ):
            raise Error("Extra review has a conflicting vote or invalid independent reviewer admission")
        if state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (worker,)).fetchone():
            raise Error("Extra review cannot rely on a QC-blocked reviewer")
        if not answer or not answer["processed"] or answer["role"] != "review" or answer["user_id"] != worker:
            raise Error("Extra review lacks processed original review evidence")
        body = json.loads(answer["body"])
        matches = [
            (t["input_values"], s["output_values"])
            for t, s in zip(body.get("tasks", []), body.get("solutions", []))
            if t.get("input_values", {}).get("task_key") == "review:" + item["key"]
        ]
        if body.get("status") not in {"SUBMITTED", "ACCEPTED"} or len(matches) != 1:
            raise Error("Extra review requires completed assignment evidence")
        inp, out = matches[0]
        if (
            inp.get("source_assignment_id") != item["assignment_id"]
            or inp.get("author_user_id") != item["author"]
            or boxes(inp.get("candidate_boxes")) != boxes(item["boxes"])
            or inp.get("candidate_status") != item["status"]
            or out.get("decision") != expected_decision
            or out.get("whole_image_checked") is not True
            or expected_decision == "rework"
            and (not str(out.get("reason", "")).strip() or not str(vote.get("reason", "")).strip())
        ):
            raise Error("Extra review evidence does not match the exact candidate and decision")
    return votes


def extra_review(
    state,
    key,
    restore_key,
    reviewer,
    reason,
    decision="correct",
    method="assistant",
    apply=False,
    review_hash=None,
    repeat_current=False,
):
    if (
        decision != "correct"
        or method != "assistant"
        or not reviewer.strip()
        or not reason.strip()
        or bool(restore_key) == bool(repeat_current)
    ):
        raise Error(
            "One extra review requires correct/assistant, exactly one historical/current source mode, reviewer and reason"
        )
    current = state.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()
    source = (
        current
        if repeat_current
        else state.db.execute("SELECT * FROM items WHERE key=?", (restore_key,)).fetchone()
    )
    if (
        not current
        or not source
        or source["pid"] != current["pid"]
        or not repeat_current
        and source["revision"] >= current["revision"]
    ):
        raise Error("Extra review source must be an earlier revision of the same photo")
    request = {
        "key": key,
        "restore_from_item_key": restore_key,
        "reviewer": reviewer,
        "reason": reason,
        "decision": decision,
        "method": method,
    }
    if repeat_current:
        request["repeat_current_boxes"] = True
    request_hash = digest(request)
    marker_key = "extra_review_used:" + current["pid"]
    marker = state.get(marker_key)
    if marker:
        if marker.get("request_sha256") != request_hash or apply and review_hash != marker.get("sha256"):
            raise Error("One extra review was already used for this photo with a different request")
        plan = marker["plan"]
        existing = state.db.execute("SELECT * FROM items WHERE key=?", (plan["new_item_key"],)).fetchone()
        outbox = state.db.execute("SELECT * FROM outbox WHERE key=?", (plan["review_outbox_key"],)).fetchone()
        if (
            not existing
            or not outbox
            or boxes(existing["boxes"]) != plan["restored_boxes"]
            or existing["assignment_id"] != plan["source_assignment_id"]
            or existing["author"] != "assistant:" + reviewer
            or digest(json.loads(outbox["payload"])) != plan["payload_sha256"]
        ):
            raise Error("Applied extra review differs from its durable evidence; reconcile manually")
        return dict(plan, sha256=marker["sha256"], apply=apply, already_applied=True, newly_reserved_rub="0")
    if (
        current["revision"] != state.config["max_revisions"] - 1
        or current["state"] not in {"manual", "rework"}
        or state.db.execute(
            "SELECT 1 FROM items WHERE pid=? AND revision>?", (current["pid"], current["revision"])
        ).fetchone()
    ):
        raise Error("Extra review requires the unresolved latest revision at the ordinary limit")
    for row in state.db.execute("SELECT body FROM assignments WHERE role='review'"):
        body = json.loads(row[0])
        if body.get("status") == "ACTIVE" and any(
            t.get("input_values", {}).get("task_key") == "review:" + key for t in body.get("tasks", [])
        ):
            raise Error("A review of the current revision is still ACTIVE")
    if repeat_current and current["state"] != "manual":
        raise Error("Repeating current boxes requires an unresolved manual conflict")
    current_votes = extra_review_votes(state, current, "mixed" if repeat_current else "rework")
    historical_votes = [] if repeat_current else extra_review_votes(state, source, "accept")
    original = state.db.execute("SELECT * FROM assignments WHERE id=?", (source["assignment_id"],)).fetchone()
    if (
        not source["author"]
        or not original
        or original["role"] != "bbox"
        or not original["processed"]
        or not repeat_current
        and (source["author"].startswith("assistant:") or original["user_id"] != source["author"])
    ):
        raise Error("Restored revision must originate from a processed human bbox assignment")
    body = json.loads(original["body"])
    outputs = (
        [
            s["output_values"]
            for t, s in zip(body.get("tasks", []), body.get("solutions", []))
            if str(t.get("input_values", {}).get("pid")) == current["pid"]
        ]
        if repeat_current
        else [
            s["output_values"]
            for t, s in zip(body.get("tasks", []), body.get("solutions", []))
            if t.get("input_values", {}).get("task_key") == restore_key
        ]
    )
    if body.get("status") not in {"SUBMITTED", "ACCEPTED"} or len(outputs) != 1:
        raise Error("Original human bbox evidence is incomplete")
    original_status, original_boxes = annotation(outputs[0])
    source_status, restored = (
        (source["status"], boxes(source["boxes"])) if repeat_current else (original_status, original_boxes)
    )
    if (
        source_status not in {"ok", "empty"}
        or source_status == "ok"
        and not restored
        or source_status == "empty"
        and restored
        or not repeat_current
        and (source_status != source["status"] or restored != boxes(source["boxes"]))
    ):
        raise Error("Historical boxes differ from the original human answer")
    used = state.db.execute("SELECT COUNT(*) FROM items WHERE revision>0").fetchone()[0]
    if used >= base_revision_limit(state):
        raise Error("Global rework limit remains binding for extra review")
    gold_hash = digest(gold_data(state))
    if state.get("gold_hash") != gold_hash:
        raise Error("Verified gold changed or was not staged")
    new_key = f"bbox:{current['pid']}:{current['revision'] + 1}"
    review_key = "review:" + digest([new_key])[:24]
    data = json.loads(
        state.db.execute("SELECT data FROM source WHERE pid=?", (current["pid"],)).fetchone()[0]
    )
    candidate = {
        "candidate_boxes": encode(restored),
        "candidate_status": source_status,
        "author_user_id": "assistant:" + reviewer,
        "source_assignment_id": source["assignment_id"],
    }
    payload = [
        {
            "pool_id": state.resource("review_pool"),
            "overlap": 2,
            "tasks": [
                {"input_values": task_input(data, "review:" + new_key, current["revision"] + 1, candidate)}
            ],
        }
    ]
    fee = Decimal(1) + Decimal(str(state.config["commission_pct"])) / 100
    cost = 2 * money(Decimal(str(state.config["review_reward_rub"])) * fee)
    committed = state.spent_bound()
    if committed + cost > money(state.config["budget_cap_rub"]):
        raise BudgetError("Extra review exceeds the unchanged gross budget cap")
    if state.db.execute("SELECT 1 FROM outbox WHERE key=?", (review_key,)).fetchone():
        raise Error("Extra review outbox exists without its authorization marker")
    plan = dict(
        request,
        pid=current["pid"],
        new_item_key=new_key,
        review_outbox_key=review_key,
        source_assignment_id=source["assignment_id"],
        historical_author=source["author"],
        restored_boxes=restored,
        restored_status=source_status,
        current_rework_votes=current_votes,
        historical_accept_votes=historical_votes,
        original_max_revisions=state.config["max_revisions"],
        global_reworks_before=used,
        global_reworks_after=used + 1,
        global_reworks_max=revision_limit(state),
        additional_gross_rub=str(Decimal(cost) / 100),
        gross_committed_before_rub=str(Decimal(committed) / 100),
        gross_committed_after_rub=str(Decimal(committed + cost) / 100),
        config_sha256=state.get("config_hash"),
        gold_sha256=gold_hash,
        payload_sha256=digest(payload),
    )
    if repeat_current:
        plan["current_mixed_votes"] = plan.pop("current_rework_votes")
        plan["candidate_author"] = plan.pop("historical_author")
        plan["coordinates_unchanged"] = True
    fingerprint = digest(plan)
    if apply:
        if review_hash != fingerprint:
            raise Error("Review the extra-review dry-run and supply its unchanged --extra-review-sha256")
        with state.transaction():
            if not state.reserve(review_key, "review", payload):
                raise Error("Extra review reservation already exists without its marker")
            state.db.execute(
                "UPDATE items SET state='rework',decision='assistant_corrected' WHERE key=?", (key,)
            )
            state.db.execute(
                "INSERT INTO items(key,pid,revision,phase,state,assignment_id,author,boxes,status,decision) VALUES(?,?,?,?,'in_review',?,?,?,?,'assistant_correct_pending_review')",
                (
                    new_key,
                    current["pid"],
                    current["revision"] + 1,
                    current["phase"],
                    source["assignment_id"],
                    "assistant:" + reviewer,
                    encode(restored),
                    source_status,
                ),
            )
            evidence = {
                "key": new_key,
                "source_item_key": key,
                "restored_from_item_key": restore_key,
                "source_assignment_id": source["assignment_id"],
                "decision": "correct",
                "reviewer": reviewer,
                "method": "assistant",
                "reason": reason,
                "previous_status": current["status"],
                "previous_boxes": boxes(current["boxes"]),
                "corrected_boxes": restored,
                "requires_independent_review": True,
                "one_extra_review": True,
            }
            if repeat_current:
                evidence.pop("restored_from_item_key")
                evidence["repeat_current_boxes"] = True
            state.event("manual_adjudication", evidence)
            state.event("extra_review_round_authorized", dict(plan, reviewed_plan_sha256=fingerprint))
            state.event(
                "review_enqueued",
                {
                    "key": review_key,
                    "source_assignments": [source["assignment_id"]],
                    "bbox_pool_can_still_be_open": True,
                    "extra_review_item_key": new_key,
                },
            )
            state.set(marker_key, {"request_sha256": request_hash, "sha256": fingerprint, "plan": plan})
            if current["phase"] == "pilot" and state.get("pilot_approved"):
                state.set("pilot_approved", None)
                state.event(
                    "pilot_approval_invalidated",
                    {
                        "key": key,
                        "decision": "correct",
                        "method": "assistant",
                        "reviewer": reviewer,
                        "one_extra_review": True,
                    },
                )
    return dict(
        plan,
        sha256=fingerprint,
        apply=apply,
        already_applied=False,
        newly_reserved_rub=str(Decimal(cost) / 100) if apply else "0",
    )


def settlement_reviewers(state, item):
    if item["state"] != "accepted":
        return [], "latest_revision_unresolved"
    if item["decision"] in {"assisted_accept", "assisted_correct"}:
        from .assisted_review import validated_assisted_export
        from models.provenance import validate_assisted_raw

        try:
            events = [
                dict(row, data=json.loads(row["data"]))
                for row in state.db.execute("SELECT * FROM events ORDER BY id")
            ]
            adjudications = [
                event
                for event in events
                if event["kind"] == "assisted_adjudication" and event["data"].get("key") == item["key"]
            ]
            provenance = {
                "item_key": item["key"],
                "bbox_assignment_id": item["assignment_id"],
                "author_user_id": item["author"],
                "decision": item["decision"],
                "review_votes": [],
                "assisted_adjudications": adjudications,
                "independent_human_verification": False,
            }
            final_boxes = [
                {"left": b[0], "top": b[1], "width": b[2] - b[0], "height": b[3] - b[1]}
                for b in boxes(item["boxes"])
            ]
            checked, bundle, row, selected = validated_assisted_export(
                provenance, final_boxes, events, ROOT.parent / "data/main_manifest.csv", ROOT.parent
            )
            if (
                checked.get("verified") is not True
                or checked.get("method") != "assistant"
                or checked.get("independent_human_verification") is not False
            ):
                return [], "latest_assisted_adjudication_unverified"
            source = state.db.execute(
                "SELECT * FROM assignments WHERE id=?", (item["assignment_id"],)
            ).fetchone()
            if not source:
                return [], "latest_assisted_adjudication_unverified"
            assignments = {source["id"]: dict(source, body=json.loads(source["body"]))}
            references = checked.get("proof", {}).get("historical_review_assignments", [])
            if not isinstance(references, list) or any(
                not isinstance(reference, dict) for reference in references
            ):
                return [], "latest_assisted_adjudication_unverified"
            for reference in references:
                raw = state.db.execute(
                    "SELECT * FROM assignments WHERE id=?", (reference.get("assignment_id"),)
                ).fetchone()
                if raw:
                    assignments[raw["id"]] = dict(raw, body=json.loads(raw["body"]))
            validate_assisted_raw(provenance, int(item["pid"]), assignments, checked)
            return [], None
        except (ValueError, OSError, KeyError, TypeError, Error):
            return [], "latest_assisted_adjudication_unverified"
    if item["decision"] in {"manual_accept", "manual_correct"}:
        from .human_review import validate_human_acceptance

        try:
            events = [
                dict(row, data=json.loads(row["data"]))
                for row in state.db.execute("SELECT * FROM events ORDER BY id")
            ]
            manual = [
                event
                for event in events
                if event["kind"] == "manual_adjudication" and event["data"].get("key") == item["key"]
            ]
            if not manual:
                return [], "latest_human_adjudication_unverified"
            manifest = ROOT.parent / "data/main_manifest.csv"
            checked = validate_human_acceptance(
                item["key"], boxes(item["boxes"]), item["decision"], manual[-1], events, manifest, ROOT.parent
            )
            source = state.db.execute(
                "SELECT user_id,role,processed,body FROM assignments WHERE id=?", (item["assignment_id"],)
            ).fetchone()
            if (
                checked["proof"].get("source_assignment_id") != item["assignment_id"]
                or checked["proof"].get("original_author") != item["author"]
                or checked["reviewer"] == item["author"]
                or not source
                or source["role"] != "bbox"
                or source["processed"] != 1
                or json.loads(source["body"]).get("status") not in {"SUBMITTED", "ACCEPTED"}
                or checked["reviewer"] == source["user_id"]
            ):
                return [], "latest_human_adjudication_unverified"
            return [], None
        except (ValueError, OSError, KeyError, TypeError, Error):
            return [], "latest_human_adjudication_unverified"
    votes = effective_votes(state, item)
    workers = [v["worker"] for v in votes]
    if (
        item["decision"] != "accept"
        or len(votes) < 2
        or len(set(workers)) != len(votes)
        or len({v["assignment_id"] for v in votes}) != len(votes)
    ):
        return [], "latest_independent_reviews_incomplete"
    for vote in votes:
        worker = vote["worker"]
        cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (worker,)).fetchone()
        answer = state.db.execute("SELECT * FROM assignments WHERE id=?", (vote["assignment_id"],)).fetchone()
        if (
            not worker
            or worker == item["author"]
            or vote["decision"] != "accept"
            or not cohort
            or cohort["role"] != "review"
            or not cohort["synced"]
            or cohort["score"] < float(state.config["exam_pass_fraction"])
        ):
            return [], "latest_reviewer_admission_invalid"
        if (
            not answer
            or not answer["processed"]
            or answer["role"] != "review"
            or answer["user_id"] != worker
            or json.loads(answer["body"]).get("status") not in {"SUBMITTED", "ACCEPTED"}
        ):
            return [], "latest_review_assignment_invalid"
        if state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (worker,)).fetchone():
            return [], "latest_reviewer_control_blocked"
    return workers, None


def settlement_remote_admission(client, state, worker):
    for key, minimum, exact in (
        ("cohort_skill", 2, True),
        ("review_skill", float(state.config["exam_pass_fraction"]) * 100, False),
    ):
        skills = pages(client, "/user-skills", user_id=worker, skill_id=state.resource(key))
        if len(skills) != 1:
            return False
        try:
            value = Decimal(str(skills[0].get("exact_value", skills[0].get("value"))))
            if not value.is_finite() or (value != minimum if exact else value < minimum):
                return False
        except (InvalidOperation, ValueError, TypeError):
            return False
    return True


class RateLimitedClient:
    def __init__(self, client):
        self.client = client

    def request(self, method, path, payload=None, params=None):
        global _HTTP_NEXT_START
        delay = _HTTP_NEXT_START - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _HTTP_NEXT_START = time.monotonic() + 1.2
        return self.client.request(method, path, payload, params)


class UploadSnapshotClient:
    def __init__(self, client):
        self.client = client
        self.snapshots = {}

    def request(self, method, path, payload=None, params=None):
        if method == "POST" and path == "/task-suites" or method == "GET" and path == "/requester":
            self.snapshots.clear()
        if method == "GET" and path == "/task-suites":
            key = encode({"params": params, "payload": payload})
            if key not in self.snapshots:
                self.snapshots[key] = deepcopy(self.client.request(method, path, payload, params))
            return deepcopy(self.snapshots[key])
        return self.client.request(method, path, payload, params)


class CohortSnapshotClient:
    def __init__(self, client, skill_id):
        self.client = client
        self.skill_id = str(skill_id)
        self.snapshot = None

    def load(self):
        rows = []
        seen = set()
        cursor = None
        for _ in range(10000):
            params = {"skill_id": self.skill_id, "sort": "id", "limit": 100}
            if cursor is not None:
                params["id_gt"] = cursor
            body = self.client.request("GET", "/user-skills", params=params)
            if (
                not isinstance(body, dict)
                or not isinstance(body.get("items"), list)
                or type(body.get("has_more")) is not bool
            ):
                raise Error("Invalid cohort snapshot pagination response")
            batch = body["items"]
            for row in batch:
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("id"), str)
                    or not row["id"]
                    or not isinstance(row.get("user_id"), str)
                    or not row["user_id"]
                    or str(row.get("skill_id", "")) != self.skill_id
                ):
                    raise Error("Invalid cohort snapshot skill record")
                if row["id"] in seen or cursor is not None and row["id"] <= cursor:
                    raise Error("Duplicate/nonadvancing cohort snapshot pagination")
                seen.add(row["id"])
                rows.append(deepcopy(row))
                cursor = row["id"]
            if not body["has_more"]:
                self.snapshot = rows
                return
            if not batch:
                raise Error("Nonadvancing cohort snapshot pagination")
        raise Error("Cohort snapshot pagination limit exceeded")

    def request(self, method, path, payload=None, params=None):
        if method == "PUT" and path == "/user-skills" or method == "GET" and path == "/requester":
            self.snapshot = None
        params = params or {}
        eligible = (
            method == "GET"
            and path == "/user-skills"
            and payload is None
            and str(params.get("skill_id", "")) == self.skill_id
            and isinstance(params.get("user_id"), str)
            and bool(params["user_id"])
            and set(params) <= {"skill_id", "user_id", "sort", "limit", "id_gt"}
            and params.get("sort") == "id"
            and type(params.get("limit")) is int
            and params["limit"] > 0
            and ("id_gt" not in params or isinstance(params["id_gt"], str))
        )
        if eligible:
            if self.snapshot is None:
                self.load()
            matches = [
                row
                for row in self.snapshot
                if row["user_id"] == params["user_id"] and row["id"] > params.get("id_gt", "")
            ]
            return {"items": deepcopy(matches[: params["limit"]]), "has_more": len(matches) > params["limit"]}
        return self.client.request(method, path, payload, params)


class SettlementClient:
    def __init__(self, client):
        self.client = client

    def request(self, method, path, payload=None, params=None):
        for attempt in range(3 if method == "GET" else 1):
            try:
                return self.client.request(method, path, payload, params)
            except APIError as error:
                if method != "GET" or error.status not in {503, 504} or attempt == 2:
                    raise
                time.sleep((2, 5)[attempt])


def settle_assignment(client, state, ident, evidence, reconcile_only=False):
    path = "/assignments/" + ident
    current = client.request("GET", path)
    if current.get("status") == "ACCEPTED":
        previous = state.db.execute(
            "SELECT kind FROM events WHERE kind IN ('payment_patch_uncertain','payment_accepted','payment_reconciled') AND json_extract(data,'$.assignment_id')=? ORDER BY id DESC LIMIT 1",
            (ident,),
        ).fetchone()
        if previous and previous[0] == "payment_patch_uncertain":
            state.event(
                "payment_reconciled",
                {
                    "assignment_id": ident,
                    "superseded": evidence,
                    "observed_status": "ACCEPTED",
                    "after": "previous_patch_transient",
                },
            )
            return "reconciled"
        return "already_accepted"
    if reconcile_only:
        raise Error("Locally ACCEPTED payment has inconsistent remote status; reconciliation is GET-only")
    if current.get("status") != "SUBMITTED":
        raise Error("Settlement state changed; inspect before accepting")
    for attempt in range(3):
        try:
            client.request("PATCH", path, {"status": "ACCEPTED"})
        except APIError as error:
            if error.status not in {503, 504}:
                raise
            state.event(
                "payment_patch_uncertain",
                {"assignment_id": ident, "attempt": attempt + 1, "http_status": error.status},
            )
            current = client.request("GET", path)
            if current.get("status") == "ACCEPTED":
                state.event(
                    "payment_reconciled",
                    {
                        "assignment_id": ident,
                        "superseded": evidence,
                        "observed_status": "ACCEPTED",
                        "after": f"patch_{error.status}_readback",
                    },
                )
                return "reconciled"
            if current.get("status") != "SUBMITTED":
                raise Error(
                    f"Settlement readback state changed after PATCH{error.status}; inspect before retrying"
                )
            if attempt == 2:
                raise Error(f"Settlement PATCH{error.status} exhausted3 attempts; readback remains SUBMITTED")
            time.sleep((2, 5)[attempt])
        else:
            state.event("payment_accepted", {"assignment_id": ident, "superseded": evidence})
            return "applied"


def settle(client, state, apply, include_superseded=False):
    ready = []
    reconcile_only = set()
    deferred = []
    superseded = []
    remote_admissions = {}
    if apply:
        client = SettlementClient(client)
        account(client, state)
    for r in state.db.execute("SELECT * FROM assignments WHERE processed=1 ORDER BY id"):
        a = json.loads(r["body"])
        if a["status"] == "ACCEPTED":
            previous = state.db.execute(
                "SELECT kind FROM events WHERE kind IN ('payment_patch_uncertain','payment_accepted','payment_reconciled') AND json_extract(data,'$.assignment_id')=? ORDER BY id DESC LIMIT 1",
                (r["id"],),
            ).fetchone()
            if previous and previous[0] == "payment_patch_uncertain":
                ready.append(r["id"])
                reconcile_only.add(r["id"])
            continue
        entry = {"assignment_id": r["id"], "role": r["role"]}
        if a.get("status") != "SUBMITTED":
            deferred.append(dict(entry, reason="assignment_not_submitted", status=a.get("status")))
            continue
        if r["role"] == "bbox":
            sources = state.db.execute(
                "SELECT * FROM items WHERE assignment_id=? ORDER BY revision", (r["id"],)
            ).fetchall()
            if not sources or len({row["pid"] for row in sources}) != 1:
                deferred.append(dict(entry, reason="bbox_source_missing_or_ambiguous"))
                continue
            latest = state.db.execute(
                "SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (sources[0]["pid"],)
            ).fetchone()
            entry.update(
                pid=latest["pid"],
                source_item_keys=[row["key"] for row in sources],
                latest_item_key=latest["key"],
                latest_state=latest["state"],
            )
            if latest["assignment_id"] == r["id"]:
                if latest["state"] != "accepted":
                    deferred.append(dict(entry, reason="latest_revision_unresolved"))
                    continue
                if latest["decision"] in {
                    "manual_accept",
                    "manual_correct",
                    "assisted_accept",
                    "assisted_correct",
                }:
                    _, reason = settlement_reviewers(state, latest)
                    if reason:
                        deferred.append(dict(entry, reason=reason))
                        continue
            else:
                workers, reason = settlement_reviewers(state, latest)
                if not reason and include_superseded and apply:
                    for worker in workers:
                        if worker not in remote_admissions:
                            remote_admissions[worker] = settlement_remote_admission(client, state, worker)
                        if not remote_admissions[worker]:
                            reason = "latest_reviewer_remote_admission_invalid"
                            break
                selected = include_superseded and reason is None
                superseded.append(
                    dict(
                        entry,
                        eligible=reason is None,
                        selected=selected,
                        reason=reason,
                        remote_admission_checked=apply and include_superseded and bool(workers),
                    )
                )
                if not selected:
                    deferred.append(dict(entry, reason=reason or "include_superseded_required"))
                    continue
        ready.append(r["id"])
    applied = []
    reconciled = []
    already_accepted = []
    if apply:
        for index, ident in enumerate(ready):
            evidence = next((entry for entry in superseded if entry["assignment_id"] == ident), None)
            try:
                outcome = settle_assignment(client, state, ident, evidence, ident in reconcile_only)
            except Error as error:
                progress = {
                    "failed_assignment_id": ident,
                    "applied": len(applied),
                    "reconciled": len(reconciled),
                    "already_accepted": len(already_accepted),
                    "remaining_including_failed": len(ready) - index,
                }
                raise Error(
                    "Settlement stopped; earlier payments remain committed. "
                    + json.dumps(progress, ensure_ascii=False)
                    + "; "
                    + str(error)
                    + ". Re-run dry-run and settlement to reconcile; no automatic rejection occurred"
                ) from None
            {"applied": applied, "reconciled": reconciled, "already_accepted": already_accepted}[
                outcome
            ].append(ident)
    return {
        "apply": apply,
        "include_superseded": include_superseded,
        "accept_assignment_ids": ready,
        "reconciliation_only_assignment_ids": sorted(reconcile_only),
        "deferred": deferred,
        "superseded": superseded,
        "applied_assignment_ids": applied,
        "reconciled_assignment_ids": reconciled,
        "already_accepted_remotely": already_accepted,
        "note": "Dry-run admission checks use local evidence; apply rechecks unique superseded reviewers remotely. Payment does not change annotations. No rejection or bonus; all potential payments were reserved at upload",
    }


def run(args):
    if args.command == "status" and args.reload_runtime:
        if args.remote or args.validate or args.worker_id:
            raise Error("Runtime reload is an isolated local operation")
        import importlib
        from . import api, replacement, budget, human_review, assisted_review, workflow, templates, stream

        original_client, original_error = api.Client, api.Error
        importlib.invalidate_caches()
        for module in (replacement, budget, human_review, assisted_review, workflow, templates, stream):
            importlib.reload(module)
        importlib.reload(sys.modules[__name__])
        session_name = __package__ + ".session"
        updated_sessions = []
        for module_name, session_module in list(sys.modules.items()):
            if (
                module_name == session_name
                or getattr(getattr(session_module, "__spec__", None), "name", None) == session_name
            ):
                if not isinstance(getattr(session_module, "COMMANDS", None), set) or not isinstance(
                    getattr(session_module, "DRY_COMMANDS", None), set
                ):
                    raise Error("Loaded authenticated session has an unexpected command guard")
                session_module.COMMANDS.update(
                    {"replace-qc-reviews", "import-human-reviews", "import-assisted-reviews"}
                )
                session_module.DRY_COMMANDS.update(
                    {"replace-qc-reviews", "import-human-reviews", "import-assisted-reviews"}
                )
                updated_sessions.append(module_name)
        if api.Client is not original_client or api.Error is not original_error:
            raise Error("API identity changed during local runtime reload")
        return {
            "reloaded": [
                "replacement",
                "budget",
                "human_review",
                "assisted_review",
                "workflow",
                "templates",
                "stream",
                "__main__",
            ],
            "session_command_guards_updated": sorted(updated_sessions),
            "api_and_client_preserved": True,
            "network_called": False,
            "state_opened": False,
        }
    state = State(args.state, json.loads(args.config.read_text()))
    command = args.command
    if command == "import-assisted-reviews":
        from .assisted_review import apply_import, load_bundle, plan_import

        try:
            bundle = load_bundle(
                args.packet,
                args.draft,
                args.verdicts,
                args.receipt,
                args.manifest,
                args.manifest.resolve().parent.parent,
            )
            return (
                apply_import(state, bundle, args.plan_sha256) if args.apply else plan_import(state.db, bundle)
            )
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise Error("Assisted review import refused: " + str(error)) from None
    if command == "import-human-reviews":
        from .human_review import apply_import, load_bundle, plan_import

        try:
            bundle = load_bundle(
                args.packet,
                args.responses,
                args.receipt,
                args.manifest,
                args.manifest.resolve().parent.parent,
            )
            return (
                apply_import(state, bundle, args.plan_sha256) if args.apply else plan_import(state.db, bundle)
            )
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise Error("Human review import refused: " + str(error)) from None
    if command == "replace-qc-reviews":
        photo_ids = json.loads(args.photo_ids.read_text()) if args.photo_ids else None
        return replace_qc_reviews(
            state, args.block_event_id, args.reviewer, args.reason, photo_ids, args.apply, args.payload_sha256
        )
    if command == "prepare":
        if args.metadata:
            load_metadata(state, args.metadata)
        return prepare(state, args.output)
    if command == "status" and args.validate and not args.remote:
        raise Error("status --validate requires --remote")
    if command == "status" and args.worker_id and (not args.remote or args.validate):
        raise Error("status --worker-id requires --remote and cannot be combined with --validate")
    if command == "status" and not args.remote:
        result = status(state)
        if state.get("revision_budget_replan"):
            result["revision_budget"] = forward_budget(state)
        return result
    if command == "stage-exams":
        stage_exams(state)
        return status(state)
    if command == "stage":
        photo_ids = json.loads(args.photo_ids.read_text()) if args.photo_ids else None
        return stage(state, args.phase, photo_ids)
    if command == "export":
        return export(state, args.path, args.jsonl_output)
    if command == "adjudicate":
        if args.one_extra_review:
            if args.boxes_file:
                raise Error("Extra review uses exact existing boxes; --boxes-file is forbidden")
            return extra_review(
                state,
                args.item_key,
                args.restore_from_item_key,
                args.reviewer,
                args.reason,
                args.decision,
                args.method,
                args.apply,
                args.extra_review_sha256,
                args.repeat_current_boxes,
            )
        if args.restore_from_item_key or args.repeat_current_boxes or args.extra_review_sha256 or args.apply:
            raise Error("Extra-review options require --one-extra-review")
        corrected = json.loads(args.boxes_file.read_text()) if args.boxes_file else None
        adjudicate(state, args.item_key, args.decision, args.reviewer, args.reason, corrected, args.method)
        return status(state)
    if command == "approve-pilot":
        approve_pilot(state, args.reviewer, args.reason)
        return status(state)
    if command == "ingest-fixture":
        if state.get("binding"):
            raise Error("Fixture import is forbidden in a live-bound journal")
        ingest(state, args.role, json.loads(args.path.read_text()))
        queue_reviews(state, args.flush_review_tail)
        return status(state)
    if command == "drafts" and not args.apply:
        return prepare(state, ROOT / "prepared")
    if command == "upload" and not args.apply:
        if args.early_controls_sha256 and args.early_review_controls is None:
            raise Error("--early-controls-sha256 requires --early-review-controls")
        result = {
            "dry_run": True,
            "queued": [
                dict(r) for r in state.db.execute("SELECT key,role,operation_id,status,reserved FROM outbox")
            ],
            "budget": status(state)["gross_committed_rub"],
        }
        if args.early_review_controls is not None:
            result["early_review_controls"] = early_review_controls(state, args.early_review_controls)
        return result
    if command == "settle" and not args.apply:
        return settle(None, state, False, args.include_superseded)
    if command == "close" and not args.apply:
        return {
            "dry_run": True,
            "method": "POST",
            "path": "/pools/" + state.resource(args.role + "_pool") + "/close",
        }
    client = RateLimitedClient(Client())
    if command == "status":
        if args.worker_id:
            return live_worker_status(client, state, args.worker_id)
        return live_status(client, state, args.validate)
    if command == "probe":
        r = client.request("GET", "/requester")
        return {k: r.get(k) for k in ("id", "public_name", "balance")}
    if command == "inventory":
        return inventory(client, state)
    if command == "bind":
        return bind(
            client, state, args.requester_id, args.login, args.group, args.identity_and_projects_reviewed
        )
    if command == "drafts":
        return drafts(client, state)
    if command == "refresh-projects":
        if (
            sum(
                bool(value)
                for value in (
                    args.instructions_file,
                    args.review_speed_seconds,
                    args.restore_review_worker,
                    args.block_bbox_worker,
                    args.revision_limit,
                )
            )
            + (args.assistant_revision_slots is not None)
            > 1
        ):
            raise Error(
                "Project refresh, calibration, restoration, bbox restriction and budget replan are separate reviewed actions"
            )
        if args.qc_evidence and not args.block_bbox_worker:
            raise Error("--qc-evidence is only used for the audited bbox restriction")
        if args.validation_sha256 and not args.restore_review_worker:
            raise Error("--validation-sha256 is only used for the audited worker restoration")
        if args.review_speed_seconds is not None:
            return review_speed_calibration(
                client, state, args.review_speed_seconds, args.apply, args.payload_sha256
            )
        if args.restore_review_worker:
            return restore_review_worker(
                client,
                state,
                args.restore_review_worker,
                args.apply,
                args.payload_sha256,
                args.validation_sha256,
            )
        if args.block_bbox_worker:
            return restrict_bbox_worker(
                client, state, args.block_bbox_worker, args.qc_evidence, args.apply, args.payload_sha256
            )
        if args.revision_limit:
            account(client, state)
            return replan_revisions(state, args.revision_limit, args.apply, args.payload_sha256)
        if args.assistant_revision_slots is not None:
            account(client, state)
            return replan_assistant_revisions(
                state, args.assistant_revision_slots, args.apply, args.payload_sha256
            )
        return refresh_projects(client, state, args.apply, args.payload_sha256, args.instructions_file)
    if command == "reconcile":
        account(client, state)
        return reconcile(client, state)
    if command == "upload":
        if args.early_controls_sha256 and args.early_review_controls is None:
            raise Error("--early-controls-sha256 requires --early-review-controls")
        client = UploadSnapshotClient(client)
        if args.early_review_controls is not None:
            account(client, state)
            early = early_review_controls(state, args.early_review_controls, True, args.early_controls_sha256)
            return {"early_review_controls": early, "upload": upload(client, state, args.retry_missing)}
        return upload(client, state, args.retry_missing)
    if command == "sync":
        return sync(
            CohortSnapshotClient(UploadSnapshotClient(client), state.resource("cohort_skill")),
            state,
            args.apply,
            args.flush_review_tail,
        )
    if command == "watch":
        from . import stream

        stream.pool = pool
        return stream.watch(
            CohortSnapshotClient(UploadSnapshotClient(client), state.resource("cohort_skill")),
            state,
            args.apply,
            args.reopen_approved_pools,
            args.interval_seconds,
            args.cycles,
            args.flush_review_tail,
        )
    if command == "validate":
        account(client, state)
        value = client.request(
            "GET", f"/api/new/requester/pools/{state.resource(args.role + '_pool')}/validate"
        )
        return {
            "validation": value,
            "sha256": digest(value),
            "note": "Inspect every diagnostic; hash is not automatic approval",
        }
    if command == "launch":
        return launch(
            client,
            state,
            args.role,
            args.action,
            args.confirm_spending,
            args.commission_verified,
            args.validation_sha256,
        )
    if command == "close":
        account(client, state)
        return client.request("POST", "/pools/" + state.resource(args.role + "_pool") + "/close")
    if command == "settle":
        return settle(client, state, True, args.include_superseded)
    raise Error("Unknown command")


def main():
    try:
        print(json.dumps(run(parser().parse_args()), ensure_ascii=False, indent=2))
    except (Error, KeyError, ValueError) as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
