import json
import math
import difflib
import hashlib
import uuid
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from .api import APIError, Error
from .workflow import (
    CONTROL_INTERVAL,
    MAX_CONTROL_PAGES,
    ROOT,
    account,
    create_resource,
    digest,
    encode,
    gold_data,
    grade_exam,
    inventory,
    main_ready,
    money,
    pages,
    status,
    subset,
)


def project(state, role):
    fields = {
        name: {
            "type": kind,
            "required": True,
            "hidden": name not in {"photo_url", "width", "height", "candidate_boxes", "candidate_status"},
        }
        for name, kind in {
            "pid": "string",
            "photo_url": "url",
            "width": "integer",
            "height": "integer",
            "task_key": "string",
            "revision": "integer",
            "candidate_boxes": "string",
            "candidate_status": "string",
            "author_user_id": "string",
            "source_assignment_id": "string",
        }.items()
    }
    output = {"whole_image_checked": {"type": "boolean", "required": True}}
    if role == "bbox":
        output.update(
            image_status={
                "type": "string",
                "required": True,
                "allowed_values": ["ok", "empty", "uncertain", "load_error"],
            },
            boxes={"type": "string", "required": True},
            reason={"type": "string", "required": False},
        )
    else:
        output.update(
            decision={
                "type": "string",
                "required": True,
                "allowed_values": ["accept", "rework", "uncertain", "load_error"],
            },
            reason={"type": "string", "required": False},
        )
    return {
        "public_name": "Разметка бабочек" if role == "bbox" else "Проверка рамок бабочек",
        "public_description": "Отметьте всех взрослых дневных и ночных бабочек на всей фотографии."
        if role == "bbox"
        else "Проверьте чужие рамки и отсутствие пропущенных бабочек на всей фотографии.",
        "public_instructions": (ROOT / "instructions.html")
        .read_text()
        .removeprefix('<meta charset="utf-8">'),
        "private_comment": state.marker(role + "_project"),
        "assignments_issuing_type": "AUTOMATED",
        "assignments_automerge_enabled": False,
        "task_spec": {
            "input_spec": fields,
            "output_spec": output,
            "view_spec": {
                "type": "classic",
                "assets": {"script_urls": ["$TOLOKA_ASSETS/js/toloka-handlebars-templates.js"]},
                "markup": (ROOT / "assets/task.html").read_text(),
                "script": (ROOT / "assets/task.js").read_text().replace("__ROLE__", role),
                "styles": (ROOT / "assets/task.css").read_text(),
                "settings": {
                    "showSkip": True,
                    "showTimer": True,
                    "showTitle": True,
                    "showSubmit": True,
                    "showFullscreen": True,
                    "showInstructions": True,
                    "showFinish": True,
                    "showReward": True,
                },
            },
        },
    }


def pool(state, role, resolve=True):
    plain = role.removesuffix("_exam")
    exam = role.endswith("_exam")
    ref = state.resource if resolve else lambda key: "__" + key.upper() + "__"
    cohort = ref("cohort_skill")
    qualify = ref(plain + "_skill")
    filters = [{"category": "profile", "key": "languages", "operator": "IN", "value": "RU"}]
    if exam:
        filters += [
            {
                "or": [
                    {"category": "skill", "key": cohort, "operator": "EQ"},
                    {
                        "category": "skill",
                        "key": cohort,
                        "operator": "EQ",
                        "value": 1 if plain == "bbox" else 2,
                    },
                ]
            },
            {"category": "skill", "key": qualify, "operator": "EQ"},
        ]
    else:
        filters += [
            {"category": "skill", "key": cohort, "operator": "EQ", "value": 1 if plain == "bbox" else 2},
            {
                "category": "skill",
                "key": qualify,
                "operator": "GTE",
                "value": float(Decimal(str(state.config["exam_pass_fraction"])) * 100),
            },
        ]
    result = {
        "project_id": ref(plain + "_project"),
        "private_name": state.marker(role + "_pool"),
        "may_contain_adult_content": False,
        "will_expire": state.config["will_expire"],
        "reward_per_assignment": float(
            state.config["exam_reward_rub"] if exam else state.config[role + "_reward_rub"]
        ),
        "assignment_max_duration_seconds": 1800 if exam else 900,
        "auto_accept_solutions": False,
        "auto_accept_period_day": 7,
        "auto_close_after_complete_delay_seconds": 300,
        "defaults": {
            "default_overlap_for_new_task_suites": state.config["exam_workers_per_role"]
            if exam
            else (2 if role == "review" else 1)
        },
        "filter": {"and": filters},
    }
    if not exam:
        result["quality_control"] = {
            "configs": [
                {
                    "collector_config": {
                        "type": "ASSIGNMENT_SUBMIT_TIME",
                        "parameters": {"history_size": 10, "fast_submit_threshold_seconds": 8},
                    },
                    "rules": [
                        {
                            "conditions": [
                                {"key": "total_submitted_count", "operator": "GTE", "value": 3},
                                {"key": "fast_submitted_count", "operator": "GTE", "value": 2},
                            ],
                            "action": {
                                "type": "SET_SKILL",
                                "parameters": {"skill_id": qualify, "skill_value": 0},
                            },
                        }
                    ],
                }
            ]
        }
        calibration = state.get("review_speed_calibration") if role == "review" else None
        if calibration and calibration.get("state") == "verified":
            collector = result["quality_control"]["configs"][0]["collector_config"]
            collector["parameters"]["fast_submit_threshold_seconds"] = 3
            collector["uuid"] = calibration["new_collector_uuid"]
    return result


def prepare(state, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for role in ("bbox", "review"):
        (directory / (role + "_project.json")).write_text(
            json.dumps(project(state, role), ensure_ascii=False, indent=2) + "\n"
        )
    for role in ("bbox", "review", "bbox_exam", "review_exam"):
        (directory / (role + "_pool.json")).write_text(
            json.dumps(pool(state, role, False), ensure_ascii=False, indent=2) + "\n"
        )
    plan = {
        "offline_only": True,
        "projects": 2,
        "main_pools_created_upfront": ["bbox", "review"],
        "exam_pools": 2,
        "streaming": "Every 3 completed bbox images -> review suite with overlap2 while bbox remains open. Explicit flush for tails.",
        "budget": {
            "cap_rub": state.config["budget_cap_rub"],
            "commission_pct": state.config["commission_pct"],
            "main_images": state.config["expected_images"],
            "bbox_page_rub": state.config["bbox_reward_rub"],
            "review_page_rub": state.config["review_reward_rub"],
            "review_images_per_page": 3,
            "review_overlap": 2,
            "max_reworks": state.config["max_reworks"],
            "max_exam_assignments": 2 * state.config["exam_workers_per_role"],
            "exam_images_per_page": 5,
            "note": "Reserve exact gross page costs before upload; partial review pages still cost0.60; unknown/rejected outcomes never release reservations automatically.",
        },
        "gates": [
            "Team login/group requester binding and existing project inventory review",
            "Verified five-image gold for each role",
            "Pilot/UI/QC/commission review",
            "Explicit launch; moderation READY can start spending",
            "Pilot approval before main expansion",
        ],
        "api_not_live_validated": True,
    }
    cfg = state.config
    fee = Decimal(1) + Decimal(str(cfg["commission_pct"])) / 100
    review_pages = (
        math.ceil(cfg["pilot_images"] / 3)
        + math.ceil((cfg["expected_images"] - cfg["pilot_images"]) / 3)
        + math.ceil(cfg["max_reworks"] / 3)
    )
    control_pages = min(MAX_CONTROL_PAGES, review_pages // CONTROL_INTERVAL)
    control_cost = control_pages * 2 * money(Decimal(str(cfg["review_reward_rub"])) * fee)
    planned_cost = (
        (cfg["expected_images"] + cfg["max_reworks"]) * money(Decimal(str(cfg["bbox_reward_rub"])) * fee)
        + review_pages * 2 * money(Decimal(str(cfg["review_reward_rub"])) * fee)
        + cfg["exam_workers_per_role"] * 2 * money(Decimal(str(cfg["exam_reward_rub"])) * fee)
        + control_cost
    )
    plan["ongoing_controls"] = {
        "role": "review",
        "separate_from_main_export": True,
        "every_regular_review_pages": CONTROL_INTERVAL,
        "max_pages": MAX_CONTROL_PAGES,
        "planned_pages": control_pages,
        "overlap": 2,
        "max_gross_rub": str(Decimal(control_cost) / 100),
        "planned_total_gross_rub": str(Decimal(planned_cost) / 100),
        "failure_action": "qualification0 plus manual audit of related automatic decisions",
    }
    (directory / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    return plan


def drafts(client, state):
    account(client, state)
    if inventory(client, state)["fingerprint"] != state.get("binding")["inventory_fingerprint"]:
        raise Error(
            "Existing projects changed: coordinate with teammate and repeat inventory review before creating drafts"
        )
    for role in ("bbox", "review"):
        create_resource(client, state, role + "_project", "/projects", project(state, role))
    for role in ("cohort", "bbox", "review"):
        create_resource(
            client, state, role + "_skill", "/skills", {"name": state.marker(role + "_skill"), "hidden": True}
        )
    for role in ("bbox", "review", "bbox_exam", "review_exam"):
        create_resource(client, state, role + "_pool", "/pools", pool(state, role))
    return status(state)


def project_difference(expected, actual, limit=5):
    result = []

    def short(value, path):
        if any(word in path.lower() for word in ("password", "token", "authorization", "cookie", "secret")):
            return "[REDACTED]"
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return value if len(value) <= 150 else value[:147] + "..."

    def walk(want, got, path):
        if len(result) >= limit or subset(want, got):
            return
        if isinstance(want, dict) and isinstance(got, dict):
            for key, value in want.items():
                if key in got:
                    walk(value, got[key], path + "." + key)
                elif len(result) < limit:
                    result.append(
                        {
                            "path": (path + "." + key)[:160],
                            "expected": short(value, path + "." + key),
                            "actual": "[MISSING]",
                        }
                    )
        elif isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
            for index, (a, b) in enumerate(zip(want, got)):
                walk(a, b, path + "[" + str(index) + "]")
        elif (
            isinstance(want, str)
            and isinstance(got, str)
            and not any(
                word in path.lower() for word in ("password", "token", "authorization", "cookie", "secret")
            )
        ):
            edits = []
            for kind, start_w, end_w, start_a, end_a in difflib.SequenceMatcher(
                None, want, got, autojunk=False
            ).get_opcodes():
                if kind == "equal":
                    continue
                edits.append(
                    {
                        "op": kind,
                        "expected_range": [start_w, end_w],
                        "actual_range": [start_a, end_a],
                        "expected": short(want[max(0, start_w - 40) : min(len(want), end_w + 40)], path),
                        "actual": short(got[max(0, start_a - 40) : min(len(got), end_a + 40)], path),
                    }
                )
                if len(edits) >= 8:
                    break
            result.append(
                {
                    "path": path[:160],
                    "expected_length": len(want),
                    "actual_length": len(got),
                    "first_difference": [edits[0]["expected_range"][0], edits[0]["actual_range"][0]],
                    "edits": edits,
                }
            )
        else:
            result.append({"path": path[:160], "expected": short(want, path), "actual": short(got, path)})

    walk(expected, actual, "$")
    return result


def load_project_instructions(path):
    path = Path(path).resolve(strict=True)
    root = ROOT.resolve()
    if path != root / "instructions.html" and not path.is_relative_to(root / "assets/instruction_images"):
        raise Error(
            "Instruction file must be crowd/instructions.html or inside crowd/assets/instruction_images"
        )
    if path.suffix.lower() != ".html" or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise Error("Instruction candidate must be an HTML file of at most 8 MiB")
    value = path.read_text(encoding="utf-8").removeprefix('<meta charset="utf-8">')
    if not value.strip():
        raise Error("Instruction candidate is empty")
    return value


def refresh_projects(client, state, apply=False, payload_sha256=None, instructions_file=None):
    instructions = load_project_instructions(instructions_file) if instructions_file is not None else None
    account(client, state)
    ids = {role: state.resource(role + "_project") for role in ("bbox", "review")}
    if len(set(ids.values())) != 2:
        raise Error("The two bound project IDs must be distinct")

    def closed_pools():
        for role in ("bbox", "review", "bbox_exam", "review_exam"):
            value = client.request("GET", "/pools/" + state.resource(role + "_pool"))
            if (
                value.get("status") != "CLOSED"
                or str(value.get("project_id")) != ids[role.removesuffix("_exam")]
            ):
                raise Error("Project refresh requires all four bound pools CLOSED and correctly linked")

    closed_pools()
    plans = []
    extras = {
        "max_active_assignments_count",
        "quality_control",
        "localization_config",
        "assignments_issuing_view_config",
    }
    for role, ident in ids.items():
        key = role + "_project"
        row = state.db.execute(
            "SELECT payload FROM resources WHERE key=? AND status='complete'", (key,)
        ).fetchone()
        previous = json.loads(row["payload"])
        actual = client.request("GET", "/projects/" + ident)
        if (
            str(actual.get("id")) != ident
            or actual.get("private_comment") != state.marker(key)
            or actual.get("status") == "ARCHIVED"
        ):
            raise Error("Bound project identity or status differs from the journal")
        if not isinstance(actual.get("public_instructions"), str):
            raise Error("Remote project has no string public_instructions; inspect before updating")
        previous["public_instructions"] = actual["public_instructions"]
        wanted = {k: actual[k] for k in extras if k in actual}
        wanted.update(project(state, role))
        wanted["public_instructions"] = (
            actual["public_instructions"] if instructions is None else instructions
        )
        pending = state.get("refresh_" + key)
        if pending and pending.get("state") == "unknown" and pending.get("readback_mismatch"):
            raise Error(
                "Previous project readback mismatch requires review; no repeated PUT: "
                + json.dumps(pending["readback_mismatch"], ensure_ascii=False, separators=(",", ":"))
            )
        if (
            pending
            and pending.get("state") == "unknown"
            and (pending.get("id") != ident or pending.get("target_sha256") != digest(wanted))
        ):
            raise Error("Resolve the previous project refresh before changing its payload")
        known_sanitized = bool(
            pending
            and pending.get("state") == "verified_sanitized"
            and pending.get("target_sha256") == digest(wanted)
        )
        if known_sanitized and not subset(pending["accepted_payload"], actual):
            raise Error("Previously sanitized project changed remotely; inspect before another update")
        if not subset(previous, actual) and not subset(wanted, actual):
            detail = {
                "project": ident,
                "saved": project_difference(previous, actual, 3),
                "intended": project_difference(wanted, actual, 2),
            }
            raise Error(
                "Remote project differs from both saved and intended payload: "
                + json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
            )
        plans.append(
            {
                "key": key,
                "id": ident,
                "previous": previous,
                "payload": wanted,
                "already_current": subset(wanted, actual),
                "known_sanitized": known_sanitized,
            }
        )
    plan_hash = digest([{k: p[k] for k in ("key", "id", "payload")} for p in plans])
    note = (
        "public_instructions preserved from remote; platform sanitization observed"
        if instructions is None
        else "public_instructions explicitly replaced from reviewed local HTML; readback reports sanitization; no UI approval implied"
    )
    result = {
        "apply": apply,
        "payload_sha256": plan_hash,
        "note": note,
        "projects": [
            {
                "key": p["key"],
                "id": p["id"],
                "already_current": p["already_current"],
                "known_sanitized": p["known_sanitized"],
                "target_sha256": digest(p["payload"]),
                "changed_fields": [
                    k
                    for k in sorted(set(p["previous"]) | set(p["payload"]))
                    if p["previous"].get(k) != p["payload"].get(k)
                ],
            }
            for p in plans
        ],
    }
    if not apply:
        return result
    if payload_sha256 != plan_hash:
        raise Error("Review refresh-projects dry-run and supply its --payload-sha256 before applying")
    result["instructions_exact"] = True
    for index, p in enumerate(plans):
        account(client, state)
        closed_pools()
        actual = client.request("GET", "/projects/" + p["id"])
        if str(actual.get("id")) != p["id"] or actual.get("private_comment") != state.marker(p["key"]):
            raise Error("Project identity changed during refresh")
        if not subset(p["previous"], actual) and not subset(p["payload"], actual):
            raise Error("Project changed during refresh; no overwrite")
        intent = {
            "state": "unknown",
            "id": p["id"],
            "target_sha256": digest(p["payload"]),
            "payload": p["payload"],
        }
        state.set("refresh_" + p["key"], intent)
        state.event(
            "project_refresh_intent",
            {
                "key": p["key"],
                "id": p["id"],
                "previous_sha256": digest(p["previous"]),
                "target_sha256": intent["target_sha256"],
            },
        )
        if not subset(p["payload"], actual) and not p["known_sanitized"]:
            client.request("PUT", "/projects/" + p["id"], p["payload"])
        verified = client.request("GET", "/projects/" + p["id"])
        accepted = dict(p["payload"])
        instructions_exact = p["payload"]["public_instructions"] == verified.get("public_instructions")
        sanitized_only = (
            instructions is not None
            and str(verified.get("id")) == p["id"]
            and isinstance(verified.get("public_instructions"), str)
            and subset({k: v for k, v in p["payload"].items() if k != "public_instructions"}, verified)
        )
        if not instructions_exact and sanitized_only:
            accepted["public_instructions"] = verified["public_instructions"]
            differences = project_difference(
                {"public_instructions": p["payload"]["public_instructions"]}, verified, 1
            )
            intent.update(
                state="verified_sanitized",
                accepted_payload=accepted,
                observed_payload=verified,
                instruction_differences=differences,
            )
            result["instructions_exact"] = False
            result["projects"][index].update(instructions_exact=False, instruction_differences=differences)
        if str(verified.get("id")) != p["id"] or not subset(accepted, verified):
            differences = project_difference(p["payload"], verified, 3)
            if str(verified.get("id")) != p["id"]:
                differences.insert(
                    0, {"path": "$.id", "expected": p["id"], "actual": str(verified.get("id"))[:150]}
                )
            intent["readback_mismatch"] = differences
            intent["observed_payload"] = verified
            state.set("refresh_" + p["key"], intent)
            state.event(
                "project_refresh_readback_mismatch",
                {
                    "key": p["key"],
                    "id": p["id"],
                    "target_sha256": intent["target_sha256"],
                    "differences": differences,
                },
            )
            raise Error(
                "Project update readback differs; intent preserved; no repeated PUT: "
                + json.dumps(differences, ensure_ascii=False, separators=(",", ":"))
            )
        with state.transaction():
            state.db.execute(
                "UPDATE resources SET payload=? WHERE key=? AND id=?",
                (
                    json.dumps(accepted, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    p["key"],
                    p["id"],
                ),
            )
            if intent["state"] != "verified_sanitized":
                intent["state"] = "verified"
            state.set("refresh_" + p["key"], intent)
            state.event(
                "project_refresh_verified",
                {
                    "key": p["key"],
                    "id": p["id"],
                    "target_sha256": intent["target_sha256"],
                    "accepted_sha256": digest(accepted),
                    "state": intent["state"],
                    "instructions_exact": instructions_exact,
                },
            )
    result["verified"] = result["instructions_exact"]
    result["update_completed"] = True
    result["note"] += "; no pool was opened; repeat platform UI preview and pool validation before launch"
    return result


def speed_pool_settings(value):
    volatile = {"status", "last_started", "last_stopped", "last_closed", "last_close_reason", "modified"}
    return {key: deepcopy(item) for key, item in value.items() if key not in volatile}


def active_diagnostics(value):
    result = []
    if isinstance(value, dict):
        if value.get("active") is True:
            result.append(
                {
                    key: value[key]
                    for key in (
                        "code",
                        "type",
                        "active",
                        "blocker",
                        "severity",
                        "level",
                        "status",
                        "parameters",
                    )
                    if key in value
                }
            )
        for child in value.values():
            result.extend(active_diagnostics(child))
    elif isinstance(value, list):
        for child in value:
            result.extend(active_diagnostics(child))
    return result


def validation_has_flags(value):
    if isinstance(value, dict):
        return type(value.get("active")) is bool or any(
            validation_has_flags(child) for child in value.values()
        )
    return isinstance(value, list) and any(validation_has_flags(child) for child in value)


def blocking_diagnostics(value):
    blocked = []
    for item in active_diagnostics(value):
        severity = str(item.get("severity", item.get("level", ""))).upper()
        required = item.get("type", item.get("code")) == "MUST_PASS_MODERATION"
        warning = (
            item.get("blocker") is False
            and severity in {"", "WARNING", "WARN"}
            or "blocker" not in item
            and severity in {"WARNING", "WARN"}
        )
        if required or item.get("blocker") is True or not warning:
            blocked.append(item)
    return blocked


def review_speed_calibration(client, state, seconds, apply=False, payload_sha256=None):
    if seconds != 3:
        raise Error("Only the reviewed review-pool calibration8 to3 seconds is permitted")
    account(client, state)
    ident = state.resource("review_pool")
    actual = client.request("GET", "/pools/" + ident)
    if (
        str(actual.get("id")) != ident
        or str(actual.get("project_id")) != state.resource("review_project")
        or actual.get("private_name") != state.marker("review_pool")
        or actual.get("status") not in {"OPEN", "CLOSED"}
    ):
        raise Error("Review pool identity or editable status mismatch")
    intent = state.get("review_speed_calibration")
    if intent:
        if intent.get("id") != ident:
            raise Error("Calibration intent belongs to another pool")
        previous, wanted = intent["previous"], intent["payload"]
        old_uuid, new_uuid = intent["old_collector_uuid"], intent["new_collector_uuid"]
    else:
        if not subset(pool(state, "review"), actual):
            raise Error("Review pool differs from the reviewed original settings")
        previous = deepcopy(actual)
        wanted = deepcopy(actual)
        collector = wanted["quality_control"]["configs"][0]["collector_config"]
        if collector.get("type") != "ASSIGNMENT_SUBMIT_TIME" or collector.get("parameters") != {
            "history_size": 10,
            "fast_submit_threshold_seconds": 8,
        }:
            raise Error("Unexpected speed collector semantics")
        old_uuid = str(uuid.UUID(collector["uuid"]))
        new_uuid = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"hw5:{state.get('run_id')}:{ident}:review-speed3:{old_uuid}")
        )
        collector["uuid"] = new_uuid
        collector["parameters"]["fast_submit_threshold_seconds"] = 3
    original_settings, target_settings = speed_pool_settings(previous), speed_pool_settings(wanted)
    observed = speed_pool_settings(actual)
    already_target = observed == target_settings
    if observed not in (original_settings, target_settings):
        raise Error("Review pool changed outside the exact speed calibration; no overwrite")
    if intent and intent.get("state") == "verified" and not already_target:
        raise Error("Verified calibration changed remotely; independent review required")
    plan = {
        "pool_id": ident,
        "old_threshold_seconds": 8,
        "new_threshold_seconds": 3,
        "old_collector_uuid": old_uuid,
        "new_collector_uuid": new_uuid,
        "history_size": 10,
        "conditions_unchanged": True,
        "financial_and_other_settings_unchanged": True,
        "previous_settings_sha256": digest(original_settings),
        "target_settings_sha256": digest(target_settings),
        "config_sha256": state.get("config_hash"),
    }
    fingerprint = digest(plan)
    result = dict(
        plan,
        apply=apply,
        payload_sha256=fingerprint,
        already_current=already_target,
        observed_pool_status=actual["status"],
        note="A distinct collector UUID isolates the3s collector from the old8s collector. An OPEN pool may become CLOSED; no automatic reopen or worker-skill change.",
    )
    if not apply:
        return result
    if payload_sha256 != fingerprint:
        raise Error("Review the calibration dry-run and supply its unchanged --payload-sha256")
    if intent and intent.get("state") == "unknown" and not already_target:
        raise Error("Previous pool PUT outcome remains unresolved; no repeated PUT")
    if not already_target:
        intent = dict(plan, state="unknown", id=ident, previous=previous, payload=wanted)
        state.set("review_speed_calibration", intent)
        state.event("review_speed_calibration_intent", dict(plan, reviewed_plan_sha256=fingerprint))
        try:
            client.request("PUT", "/pools/" + ident, wanted)
        except APIError as error:
            if error.status in {400, 401, 403, 404, 409, 422}:
                intent["state"] = "rejected"
                state.set("review_speed_calibration", intent)
                state.event(
                    "review_speed_calibration_rejected", {"pool_id": ident, "http_status": error.status}
                )
            raise
    verified = client.request("GET", "/pools/" + ident)
    if speed_pool_settings(verified) != target_settings or verified.get("status") not in {"OPEN", "CLOSED"}:
        raise Error("Calibration readback differs; intent retained and no automatic repeated PUT")
    intent = dict(
        intent or plan,
        state="verified",
        id=ident,
        previous=previous,
        payload=wanted,
        old_collector_uuid=old_uuid,
        new_collector_uuid=new_uuid,
        reviewed_plan_sha256=fingerprint,
    )
    with state.transaction():
        state.set("review_speed_calibration", intent)
        state.db.execute(
            "UPDATE resources SET payload=? WHERE key='review_pool' AND id=?",
            (encode(pool(state, "review")), ident),
        )
        state.event(
            "review_speed_calibration_verified",
            dict(plan, observed_pool_status=verified["status"], reconciled=already_target),
        )
    validation = client.request("GET", f"/api/new/requester/pools/{ident}/validate")
    return dict(
        result,
        verified=True,
        observed_pool_status=verified["status"],
        validation=validation,
        validation_sha256=digest(validation),
        active_diagnostics=active_diagnostics(validation),
        blocking_diagnostics=blocking_diagnostics(validation),
    )


def restore_review_worker(client, state, worker, apply=False, payload_sha256=None, validation_sha256=None):
    if worker != "e74cf7275dbe324e912e267f824dabb5":
        raise Error("Restoration is restricted to the independently audited reviewer")
    account(client, state)
    calibration = state.get("review_speed_calibration")
    if not calibration or calibration.get("state") != "verified":
        raise Error("Worker restoration requires verified review-only speed calibration first")
    ident = state.resource("review_pool")
    actual = client.request("GET", "/pools/" + ident)
    if speed_pool_settings(actual) != speed_pool_settings(calibration["payload"]):
        raise Error("Calibrated pool changed before worker restoration")
    validation = client.request("GET", f"/api/new/requester/pools/{ident}/validate")
    if not validation_has_flags(validation) or blocking_diagnostics(validation):
        raise Error(
            "Pool validation has active blocking or unknown-severity diagnostics; worker restoration refused"
        )
    cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (worker,)).fetchone()
    if (
        not cohort
        or cohort["role"] != "review"
        or not cohort["synced"]
        or cohort["score"] != 1.0
        or state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (worker,)).fetchone()
    ):
        raise Error("Reviewer lacks full exam admission or has a genuine control block")
    exam = state.db.execute("SELECT * FROM assignments WHERE id=?", (cohort["evidence"],)).fetchone()
    if (
        not exam
        or exam["role"] != "review_exam"
        or exam["user_id"] != worker
        or not exam["processed"]
        or json.loads(exam["body"]).get("status") not in {"SUBMITTED", "ACCEPTED"}
        or grade_exam(state, "review", json.loads(exam["body"])) != 1.0
    ):
        raise Error("Verified five-correct exam evidence is missing")
    gold = {row["key"]: row for row in gold_data(state)["review"]}
    controls = []
    for row in state.db.execute(
        "SELECT * FROM assignments WHERE role='review' AND user_id=? AND processed=1 ORDER BY id", (worker,)
    ):
        answer = json.loads(row["body"])
        for task, solution in zip(answer.get("tasks", []), answer.get("solutions", [])):
            inp, out = task["input_values"], solution["output_values"]
            if not inp["task_key"].startswith("control:review:"):
                continue
            if (
                answer.get("status") not in {"SUBMITTED", "ACCEPTED"}
                or inp["pid"] not in gold
                or out.get("decision") != gold[inp["pid"]]["expected_decision"]
                or out.get("whole_image_checked") is not True
            ):
                raise Error("Reviewer has a wrong or unverified control answer")
            elapsed = (
                datetime.fromisoformat(answer["submitted"].replace("Z", "+00:00"))
                - datetime.fromisoformat(answer["created"].replace("Z", "+00:00"))
            ).total_seconds()
            controls.append(
                {
                    "assignment_id": row["id"],
                    "task_key": inp["task_key"],
                    "seconds": elapsed,
                    "single_image": len(answer["tasks"]) == 1,
                }
            )
    if (
        len({row["task_key"] for row in controls}) < 4
        or sum(row["single_image"] and 3 <= row["seconds"] < 8 for row in controls) < 2
    ):
        raise Error("Four correct controls including two correct3..8s single-image controls are required")
    role_skills = pages(client, "/user-skills", user_id=worker, skill_id=state.resource("cohort_skill"))
    skill_id = state.resource("review_skill")
    qualifications = pages(client, "/user-skills", user_id=worker, skill_id=skill_id)
    if (
        len(role_skills) != 1
        or Decimal(str(role_skills[0].get("exact_value", role_skills[0].get("value")))) != 2
        or len(qualifications) != 1
    ):
        raise Error("Remote cohort or review skill is missing or inconsistent")
    value = Decimal(str(qualifications[0].get("exact_value", qualifications[0].get("value"))))
    if value not in {0, 100}:
        raise Error("Unexpected current qualification; no overwrite")
    marker_key = "review_skill_restoration:" + worker
    pending = state.get(marker_key)
    if pending and pending.get("state") == "verified" and value != 100:
        raise Error("Reviewer was blocked again after restoration; no automatic second restoration")
    payload = {"skill_id": skill_id, "user_id": worker, "value": 100}
    plan = {
        "worker_id": worker,
        "skill_id": skill_id,
        "target_value": 100,
        "exam_assignment_id": exam["id"],
        "controls": controls,
        "calibration_sha256": calibration["reviewed_plan_sha256"],
        "validation_sha256": digest(validation),
        "payload": payload,
    }
    fingerprint = digest(plan)
    result = dict(
        plan,
        payload_sha256=fingerprint,
        apply=apply,
        observed_value=str(value),
        already_current=value == 100,
        validation_warnings=active_diagnostics(validation),
    )
    if not apply:
        return result
    if payload_sha256 != fingerprint or validation_sha256 != plan["validation_sha256"]:
        raise Error("Review restoration evidence and validation; supply both unchanged hashes")
    if pending and pending.get("state") == "unknown" and value != 100:
        raise Error("Previous skill PUT outcome unresolved; no repeated PUT")
    if value != 100:
        state.set(marker_key, {"state": "unknown", "plan": plan, "sha256": fingerprint})
        state.event("review_skill_restoration_intent", dict(plan, previous_value=str(value)))
        client.request("PUT", "/user-skills", payload)
    readback = pages(client, "/user-skills", user_id=worker, skill_id=skill_id)
    if len(readback) != 1 or Decimal(str(readback[0].get("exact_value", readback[0].get("value")))) != 100:
        raise Error("Restored skill readback failed; intent retained")
    state.set(marker_key, {"state": "verified", "plan": plan, "sha256": fingerprint})
    state.event(
        "review_skill_restoration_verified",
        {
            "worker_id": worker,
            "skill_id": skill_id,
            "value": 100,
            "plan_sha256": fingerprint,
            "reconciled": value == 100,
        },
    )
    return dict(result, verified=True)


BBOX_QUALITY_WORKER = "dcf8790f083cff78824248cc5248a4ec"
BBOX_CORRECTION_PHOTOS = {"444166487", "705011854", "692725537", "757235844", "751596760"}
BBOX_REWORK_PHOTOS = {"732157139", "742423476", "706966436", "695191581"}


def bbox_quality_facts(state, evidence):
    if (
        evidence.get("worker_id") != BBOX_QUALITY_WORKER
        or not isinstance(evidence.get("rationale"), str)
        or not evidence["rationale"].strip()
    ):
        raise Error("Bbox restriction evidence must name the exact audited worker and rationale")

    def completed(ident, role, worker, key):
        row = state.db.execute("SELECT * FROM assignments WHERE id=?", (ident,)).fetchone()
        if not row or row["role"] != role or row["user_id"] != worker or not row["processed"]:
            raise Error("Bbox QC evidence lacks a processed assignment with the expected author")
        body = json.loads(row["body"])
        if (
            body.get("id") != ident
            or body.get("user_id") != worker
            or body.get("status") not in {"SUBMITTED", "ACCEPTED"}
            or len(body.get("tasks", [])) != len(body.get("solutions", []))
        ):
            raise Error("Bbox QC assignment is not a completed matching response")
        pairs = [
            (task["input_values"], solution["output_values"])
            for task, solution in zip(body["tasks"], body["solutions"])
            if task.get("input_values", {}).get("task_key") == key
        ]
        if len(pairs) != 1:
            raise Error("Bbox QC response does not contain the exact task revision")
        return pairs[0], {
            "id": ident,
            "worker": worker,
            "sha256": digest(
                {
                    key: body.get(key)
                    for key in ("id", "user_id", "pool_id", "task_suite_id", "tasks", "solutions")
                }
            ),
        }

    def parsed(value):
        return json.loads(value) if isinstance(value, str) else value

    def reviewers(key, votes, decision, candidate, source_assignment, author):
        if (
            not isinstance(votes, list)
            or len(votes) != 2
            or len({vote.get("worker") for vote in votes}) != 2
            or len({vote.get("assignment_id") for vote in votes}) != 2
        ):
            raise Error("Bbox QC requires two distinct actual review assignments")
        results = []
        for vote in votes:
            user = vote.get("worker")
            admission = state.db.execute(
                "SELECT role,synced FROM cohorts WHERE user_id=?", (user,)
            ).fetchone()
            if (
                user in {BBOX_QUALITY_WORKER, author}
                or vote.get("item_key") != key
                or vote.get("decision") != decision
                or not admission
                or admission["role"] != "review"
                or not admission["synced"]
                or state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (user,)).fetchone()
            ):
                raise Error("Bbox QC review provenance or independent admission is invalid")
            (inp, out), proof = completed(vote["assignment_id"], "review", user, "review:" + key)
            if (
                inp.get("source_assignment_id") != source_assignment
                or parsed(inp.get("candidate_boxes")) != candidate
                or out.get("decision") != decision
                or out.get("whole_image_checked") is not True
                or decision == "rework"
                and (not vote.get("reason", "").strip() or out.get("reason") != vote["reason"])
            ):
                raise Error("Bbox QC votes differ from raw candidate or answers")
            results.append(proof)
        return sorted(results, key=lambda proof: proof["id"])

    result = {"confirmed_corrections": [], "double_geometry_rework": []}
    for category, expected in (
        ("confirmed_corrections", BBOX_CORRECTION_PHOTOS),
        ("double_geometry_rework", BBOX_REWORK_PHOTOS),
    ):
        entries = evidence.get(category)
        if (
            not isinstance(entries, list)
            or len(entries) != len(expected)
            or {str(entry.get("photo_id")) for entry in entries} != expected
        ):
            raise Error(
                "Bbox QC must contain the exact five confirmed corrections and four geometric reworks"
            )
        for entry in sorted(entries, key=lambda entry: str(entry["photo_id"])):
            row = state.db.execute("SELECT * FROM events WHERE id=?", (entry.get("event_id"),)).fetchone()
            if not row:
                raise Error("Bbox QC event is missing")
            event = dict(row, data=json.loads(row["data"]))
            data = event["data"]
            pid = str(entry["photo_id"])
            original_key = f"bbox:{pid}:0"
            original = state.db.execute("SELECT * FROM items WHERE key=?", (original_key,)).fetchone()
            if not original or original["author"] != BBOX_QUALITY_WORKER:
                raise Error("Bbox QC original item belongs to another author")
            (_, output), source = completed(
                original["assignment_id"], "bbox", BBOX_QUALITY_WORKER, original_key
            )
            original_boxes = json.loads(original["boxes"])
            if parsed(output.get("boxes")) != original_boxes:
                raise Error("Bbox QC original geometry differs from its raw answer")
            fact = {
                "photo_id": int(pid),
                "event_id": event["id"],
                "event_sha256": digest(event),
                "source_assignment": source,
            }
            if category == "confirmed_corrections":
                key = f"bbox:{pid}:1"
                item = state.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()
                if (
                    event["kind"] != "manual_adjudication"
                    or data.get("key") != key
                    or data.get("source_item_key") != original_key
                    or data.get("source_assignment_id") != source["id"]
                    or data.get("method") != "assistant"
                    or data.get("decision") != "correct"
                    or data.get("requires_independent_review") is not True
                    or data.get("previous_boxes") != original_boxes
                    or data.get("corrected_boxes") == original_boxes
                    or not item
                    or item["state"] != "accepted"
                    or item["decision"] != "accept"
                    or json.loads(item["boxes"]) != data.get("corrected_boxes")
                ):
                    raise Error(
                        "Bbox QC correction lacks the expected current independently accepted changed revision"
                    )
                votes = [
                    dict(vote)
                    for vote in state.db.execute(
                        "SELECT * FROM votes WHERE item_key=? ORDER BY worker", (key,)
                    )
                ]
                fact["review_assignments"] = reviewers(
                    key, votes, "accept", data["corrected_boxes"], source["id"], item["author"]
                )
                fact.update(item_key=key, corrected_boxes_sha256=digest(data["corrected_boxes"]))
                path = (ROOT.parent / str(entry.get("visual_report_path", ""))).resolve()
                if (
                    not path.is_relative_to(ROOT.parent.resolve())
                    or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("visual_report_sha256")
                ):
                    raise Error("Bbox QC visual report is missing or changed")
                findings = [
                    finding
                    for finding in json.loads(path.read_text()).get("items", [])
                    if finding.get("photo_id") == int(pid)
                    and finding.get("item_key") == original_key
                    and finding.get("verdict") == "boundary"
                    and finding.get("reason")
                ]
                if len(findings) != 1:
                    raise Error("Bbox QC visual report does not contain the original boundary finding")
                fact["visual_report_sha256"] = entry["visual_report_sha256"]
            else:
                if (
                    event["kind"] != "review_consensus"
                    or data.get("key") != original_key
                    or data.get("decision") != "rework"
                ):
                    raise Error("Bbox QC rework event differs from the expected original task")
                fact["review_assignments"] = reviewers(
                    original_key,
                    data.get("votes"),
                    "rework",
                    original_boxes,
                    source["id"],
                    BBOX_QUALITY_WORKER,
                )
                fact["reasons"] = [vote["reason"] for vote in data["votes"]]
            result[category].append(fact)
    return result


def restrict_bbox_worker(client, state, worker, evidence_path, apply=False, payload_sha256=None):
    if (
        worker != BBOX_QUALITY_WORKER
        or evidence_path is None
        or state.resource("bbox_skill") != "21557"
        or state.resource("cohort_skill") != "21556"
        or state.resource("bbox_pool") != "6868395"
        or state.config.get("expected_login") != "yandex-team-21247.503704"
        or str(state.config.get("expected_group")) != "25"
    ):
        raise Error("Bbox restriction is limited to the audited team, pool, skill and exact worker")
    path = Path(evidence_path).resolve()
    if not path.is_relative_to(ROOT.parent.resolve()):
        raise Error("Bbox QC evidence must be a reviewed file inside HW5")
    evidence_raw = path.read_bytes()
    evidence = json.loads(evidence_raw)
    facts = bbox_quality_facts(state, evidence)
    if facts != evidence.get("verified_local_facts"):
        raise Error("Bbox QC evidence facts changed; prepare and review a new evidence report")
    cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (worker,)).fetchone()
    if not cohort or cohort["role"] != "bbox" or not cohort["synced"]:
        raise Error("Bbox restriction requires the existing immutable bbox admission")
    previous_block = state.db.execute("SELECT role FROM qc_blocks WHERE user_id=?", (worker,)).fetchone()
    if previous_block and previous_block["role"] != "bbox":
        raise Error("Existing QC restriction has a conflicting role")
    cap = Decimal(str(state.config["budget_cap_rub"]))
    if cap > 850 or Decimal(str(state.config["commission_pct"])) != 40 or state.spent_bound() > money(cap):
        raise Error("Bbox restriction budget/account configuration is inconsistent")
    requester = account(client, state)
    remote_pool = client.request("GET", "/pools/" + state.resource("bbox_pool"))
    if not subset(pool(state, "bbox"), remote_pool):
        raise Error("Bbox pool settings differ; restriction target filter was not verified")
    role_values = pages(client, "/user-skills", user_id=worker, skill_id="21556")
    qualification = pages(client, "/user-skills", user_id=worker, skill_id="21557")
    if (
        len(role_values) != 1
        or Decimal(str(role_values[0].get("exact_value", role_values[0].get("value")))) != 1
        or len(qualification) != 1
    ):
        raise Error("Remote bbox cohort or qualification is missing or inconsistent")
    value = Decimal(str(qualification[0].get("exact_value", qualification[0].get("value"))))
    if value not in {Decimal(0), Decimal(round(cohort["score"] * 100))}:
        raise Error("Unexpected bbox qualification value; no overwrite")
    marker = "bbox_worker_restriction:" + worker
    previous = state.get(marker)
    if previous and previous.get("state") == "verified" and value != 0:
        raise Error("Bbox qualification changed after restriction; no automatic second restriction")
    payload = {"skill_id": "21557", "user_id": worker, "value": 0}
    plan = {
        "requester_id": str(requester["id"]),
        "worker_id": worker,
        "pool_id": "6868395",
        "payload": payload,
        "config_sha256": state.get("config_hash"),
        "evidence_sha256": hashlib.sha256(evidence_raw).hexdigest(),
        "facts_sha256": digest(facts),
        "confirmed_corrections": len(facts["confirmed_corrections"]),
        "double_geometry_reworks": len(facts["double_geometry_rework"]),
        "additional_cost_rub": "0.00",
        "rationale": evidence["rationale"],
    }
    fingerprint = digest(plan)
    result = dict(
        plan,
        apply=apply,
        payload_sha256=fingerprint,
        observed_value=str(value),
        already_current=value == 0,
        current_reserved_rub=str(Decimal(state.spent_bound()) / 100),
        note="Only future bbox eligibility is restricted. Active/submitted assignments, reviews, payment decisions and existing annotations are unchanged.",
    )
    if not apply:
        return result
    if payload_sha256 != fingerprint:
        raise Error("Review bbox restriction dry-run and supply its unchanged --payload-sha256")
    if previous and previous.get("state") == "unknown" and value != 0:
        raise Error("Previous skill PUT outcome unresolved; no repeated PUT")
    if value != 0:
        state.set(marker, {"state": "unknown", "plan": plan, "sha256": fingerprint})
        state.event("bbox_worker_restriction_intent", dict(plan, previous_value=str(value)))
        client.request("PUT", "/user-skills", payload)
    verified = pages(client, "/user-skills", user_id=worker, skill_id="21557")
    if len(verified) != 1 or Decimal(str(verified[0].get("exact_value", verified[0].get("value")))) != 0:
        raise Error("Bbox restriction readback failed; intent retained")
    with state.transaction():
        state.set(marker, {"state": "verified", "plan": plan, "sha256": fingerprint})
        state.db.execute(
            "INSERT INTO qc_blocks(user_id,role,evidence,synced) VALUES(?,'bbox',?,1) ON CONFLICT(user_id) DO UPDATE SET synced=1",
            (
                worker,
                encode(
                    {
                        "kind": "targeted_bbox_quality_restriction",
                        "evidence_sha256": plan["evidence_sha256"],
                        "facts_sha256": plan["facts_sha256"],
                    }
                ),
            ),
        )
        if not previous or previous.get("state") != "verified":
            state.event("bbox_worker_restriction_verified", dict(plan, reconciled=value == 0))
    return dict(result, verified=True)


def launch(client, state, role, action, confirmed, commission_verified, validation_hash):
    account(client, state)
    main_ready(state)
    if (
        not confirmed
        or not commission_verified
        or not state.config.get("quality_plan_verified")
        or not state.config.get("offline_ui_verified")
        or not state.config.get("platform_ui_verified")
    ):
        raise Error("Launch requires spending confirmation and verified fee, interface, and QC plan")
    gold = gold_data(state)
    if state.get("gold_hash") != digest(gold):
        raise Error("Verified exam gold must be staged unchanged before launch")
    if state.db.execute("SELECT 1 FROM outbox WHERE status!='complete'").fetchone():
        raise Error("All staged uploads must be verified before launch")
    pool_id = state.resource(role + "_pool")
    actual = client.request("GET", "/pools/" + pool_id)
    if not subset(pool(state, role), actual):
        raise Error("Remote pool settings differ from reviewed configuration")
    if not role.endswith("_exam"):
        count = state.db.execute(
            "SELECT COUNT(*) FROM cohorts WHERE role=? AND synced=1", (role,)
        ).fetchone()[0]
        if count < (2 if role == "review" else 1):
            raise Error("Not enough independently admitted workers")
        if not state.db.execute(
            "SELECT 1 FROM outbox WHERE role=? AND status='complete'", (role,)
        ).fetchone():
            raise Error("Pool has no verified uploaded tasks")
    validation = client.request("GET", f"/api/new/requester/pools/{pool_id}/validate")
    state.set("validation_" + role, validation)
    if digest(validation) != validation_hash:
        raise Error("Pool validation changed or was not reviewed")
    if action not in {"moderate", "open"}:
        raise Error("Invalid launch action")
    if action == "open" and actual.get("status") == "OPEN":
        state.set(
            "spending_authorization_" + role,
            {
                "pool_id": pool_id,
                "config_hash": state.get("config_hash"),
                "gold_hash": state.get("gold_hash"),
            },
        )
        state.set("observed_open_" + role, pool_id)
        return {"already_open": role}
    key = "launch_" + role + "_" + action
    if state.get(key) and state.get(key).get("state") == "unknown":
        raise Error("Previous launch outcome unknown; inspect remotely before repeating")
    state.set(key, {"state": "unknown", "at": __import__("datetime").datetime.now().isoformat()})
    result = (
        client.request("PUT", f"/api/new/requester/poolModeration/{pool_id}", {"status": "READY"})
        if action == "moderate"
        else client.request("POST", f"/pools/{pool_id}/open")
    )
    state.set(key, {"state": "requested", "response": result})
    state.set(
        "spending_authorization_" + role,
        {"pool_id": pool_id, "config_hash": state.get("config_hash"), "gold_hash": state.get("gold_hash")},
    )
    state.event("paid_launch_requested", {"role": role, "action": action})
    return {
        "role": role,
        "action": action,
        "warning": "May start spending immediately; sync never reopens pools automatically",
    }
