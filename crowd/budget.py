import json
import math
from decimal import Decimal, ROUND_CEILING

from .api import Error
from .replacement import item_key_from_review


MARKER = "revision_budget_replan"
ASSISTANT_MARKER = "assistant_revision_allowance"


def base_revision_limit(state):
    original = state.config["max_reworks"]
    marker = state.get(MARKER)
    if marker is None:
        return original
    from .workflow import digest

    plan = marker.get("plan", {})
    event = state.db.execute("SELECT kind,data FROM events WHERE id=?", (marker.get("event_id"),)).fetchone()
    if (
        original != 80
        or marker.get("state") != "applied"
        or plan.get("original_max_reworks") != 80
        or plan.get("new_max_reworks") != 100
        or plan.get("config_sha256") != state.get("config_hash")
        or plan.get("gold_sha256") != state.get("gold_hash")
        or plan.get("metadata_sha256") != state.get("metadata_hash")
        or marker.get("sha256") != digest(plan)
        or not event
        or event["kind"] != "revision_budget_replan_authorized"
        or json.loads(event["data"]) != dict(plan, reviewed_plan_sha256=marker["sha256"])
    ):
        raise Error("Revision budget override lacks matching immutable authorization evidence")
    return 100


def assistant_allowance(state):
    marker = state.get(ASSISTANT_MARKER)
    if marker is None:
        return 0
    from .workflow import digest

    plan = marker.get("plan", {})
    count = plan.get("additional_assistant_only_revisions")
    baseline = plan.get("baseline_revision_keys")
    event = state.db.execute("SELECT kind,data FROM events WHERE id=?", (marker.get("event_id"),)).fetchone()
    if (
        base_revision_limit(state) != 100
        or marker.get("state") != "applied"
        or type(count) is not int
        or not 1 <= count <= 100
        or plan.get("base_replan_sha256") != state.get(MARKER, {}).get("sha256")
        or plan.get("config_sha256") != state.get("config_hash")
        or plan.get("gold_sha256") != state.get("gold_hash")
        or plan.get("metadata_sha256") != state.get("metadata_hash")
        or not isinstance(baseline, list)
        or len(baseline) != 100
        or len(set(baseline)) != 100
        or marker.get("sha256") != digest(plan)
        or not event
        or event["kind"] != "assistant_revision_allowance_authorized"
        or json.loads(event["data"]) != dict(plan, reviewed_plan_sha256=marker["sha256"])
    ):
        raise Error("Assistant-only allowance lacks matching immutable authorization evidence")
    current = {
        row["key"]: row for row in state.db.execute("SELECT key,revision,author FROM items WHERE revision>0")
    }
    if not set(baseline) <= set(current):
        raise Error("The frozen baseline revision history disappeared")
    added = set(current) - set(baseline)
    if len(added) > count:
        raise Error("Assistant-only revision allowance exceeded")
    for key in added:
        row = current[key]
        evidence = state.db.execute(
            "SELECT data FROM events WHERE kind='manual_adjudication' AND json_extract(data,'$.key')=? AND json_extract(data,'$.decision')='correct' AND json_extract(data,'$.method')='assistant'",
            (key,),
        ).fetchall()
        if (
            row["revision"] >= state.config["max_revisions"]
            or not str(row["author"]).startswith("assistant:")
            or len(evidence) != 1
        ):
            raise Error("A post-baseline revision is not an ordinary assistant correction")
        data = json.loads(evidence[0]["data"])
        if (
            data.get("method") != "assistant"
            or data.get("requires_independent_review") is not True
            or row["author"] != "assistant:" + data.get("reviewer", "")
        ):
            raise Error("Assistant-only allowance cannot authorize a human or unreviewed revision")
    return count


def revision_limit(state):
    return base_revision_limit(state) + assistant_allowance(state)


def forward_budget(state, limit=None, candidate=None, assistant_slots=None):
    from .workflow import boxes, digest

    base = base_revision_limit(state)
    extra_slots = assistant_allowance(state) if assistant_slots is None else assistant_slots
    if type(extra_slots) is not int or not 0 <= extra_slots <= 100:
        raise Error("Invalid bounded assistant-only allowance")
    limit = base + extra_slots if limit is None else limit
    if type(limit) is not int or limit < 0:
        raise Error("Invalid effective revision limit")
    fee = Decimal(1) + Decimal(str(state.config["commission_pct"])) / 100
    kopecks = lambda value: int((value * 100).to_integral_value(rounding=ROUND_CEILING))
    bbox_price = kopecks(Decimal(str(state.config["bbox_reward_rub"])) * fee)
    review_price = (
        kopecks(Decimal(str(state.config["review_reward_rub"])) * fee) * state.config["review_overlap"]
    )
    items = {
        r["key"]: dict(r)
        for r in state.db.execute(
            "SELECT key,pid,revision,state,author,assignment_id,boxes,status FROM items"
        )
    }
    outbox = [
        {"key": r["key"], "role": r["role"], "payload": json.loads(r["payload"]), "reserved": r["reserved"]}
        for r in state.db.execute("SELECT key,role,payload,reserved FROM outbox ORDER BY key")
    ]
    if candidate:
        role, payload, reserved = candidate
        outbox.append({"key": "pending_reservation", "role": role, "payload": payload, "reserved": reserved})
        if role in {"bbox", "review"}:
            for suite in payload:
                for task in suite["tasks"]:
                    inp = task["input_values"]
                    key = inp["task_key"]
                    if key.startswith("control:review:"):
                        continue
                    if ":replacement:" in key:
                        task_base, suffix = key.split(":replacement:", 1)
                        existing = items.get(task_base.removeprefix("review:"))
                        if (
                            role != "review"
                            or suite.get("overlap") != 1
                            or not key.startswith("review:")
                            or not suffix.isascii()
                            or not suffix.isdigit()
                            or not existing
                            or inp.get("source_assignment_id") != existing["assignment_id"]
                            or inp.get("author_user_id") != existing["author"]
                            or inp.get("candidate_status") != existing["status"]
                            or boxes(inp.get("candidate_boxes")) != boxes(existing["boxes"])
                            or state.db.execute(
                                "SELECT 1 FROM items WHERE pid=? AND revision>?",
                                (existing["pid"], existing["revision"]),
                            ).fetchone()
                        ):
                            raise Error(
                                "Replacement budget candidate must preserve one existing latest geometry/source with overlap1"
                            )
                    key = item_key_from_review(key)
                    pid, revision = str(inp["pid"]), int(inp["revision"])
                    if (
                        key != f"bbox:{pid}:{revision}"
                        or revision < 0
                        or not state.db.execute("SELECT 1 FROM source WHERE pid=?", (pid,)).fetchone()
                    ):
                        raise Error("Future-budget candidate does not identify a source revision")
                    if (
                        extra_slots
                        and key not in items
                        and (role == "bbox" or revision >= state.config["max_revisions"])
                    ):
                        raise Error(
                            "Assistant-only allowance cannot reserve a new human bbox or per-photo exception"
                        )
                    items.setdefault(
                        key,
                        {
                            "key": key,
                            "pid": pid,
                            "revision": revision,
                            "state": "queued",
                            "author": None if role == "bbox" else "assistant:pending",
                        },
                    )
    reviewed = set()
    controls = 0
    for entry in outbox:
        if entry["role"] != "review":
            continue
        for suite in entry["payload"]:
            keys = [task["input_values"]["task_key"] for task in suite["tasks"]]
            flags = [key.startswith("control:review:") for key in keys]
            if not keys or any(flags) and not all(flags):
                raise Error("Future-budget review page has invalid mixed controls")
            if all(flags):
                controls += 1
            else:
                reviewed.update(item_key_from_review(key) for key in keys)
    if controls > 14:
        raise Error("Ongoing control limit exceeded")
    latest = {}
    for item in items.values():
        if item["pid"] not in latest or item["revision"] > latest[item["pid"]]["revision"]:
            latest[item["pid"]] = item
    used = sum(item["revision"] > 0 for item in items.values())
    if used > limit:
        raise Error("Effective revision limit exceeded")
    pending = sorted(
        item["key"] for item in latest.values() if item["state"] != "accepted" and item["key"] not in reviewed
    )
    remaining = max(0, (base if extra_slots else limit) - used)
    assistant_remaining = extra_slots - max(0, used - base)
    if assistant_remaining < 0:
        raise Error("Assistant-only revision allowance exceeded")
    future_pages = math.ceil(
        (len(pending) + remaining + assistant_remaining) / state.config["review_batch_size"]
    )
    committed = sum(entry["reserved"] for entry in outbox)
    review_cost = future_pages * review_price
    bbox_cost = remaining * bbox_price
    control_cost = (14 - controls) * review_price
    projected = committed + review_cost + bbox_cost + control_cost
    cap = kopecks(Decimal(str(state.config["budget_cap_rub"])))
    return {
        "effective_revision_limit": limit,
        "used_revisions": used,
        "human_bbox_revisions": sum(
            item["revision"] > 0 and not str(item["author"]).startswith("assistant:")
            for item in items.values()
        ),
        "assistant_revisions": sum(
            item["revision"] > 0 and str(item["author"]).startswith("assistant:") for item in items.values()
        ),
        "remaining_revision_slots_assumed_human": remaining,
        "remaining_assistant_only_slots": assistant_remaining,
        "unreserved_current_review_candidates": len(pending),
        "unreserved_review_candidates_sha256": digest(pending),
        "future_grouped_review_pages": future_pages,
        "reserved_control_pages": controls,
        "future_control_pages": 14 - controls,
        "committed_kopecks": committed,
        "future_bbox_kopecks": bbox_cost,
        "future_review_kopecks": review_cost,
        "future_controls_kopecks": control_cost,
        "projected_upper_kopecks": projected,
        "cap_kopecks": cap,
        "headroom_kopecks": cap - projected,
        "outbox_sha256": digest(outbox),
        "note": "Existing reservations are never released. Ordinary unused slots include human bbox plus two reviews; separately authorized assistant-only slots include two reviews. Future reviews are packed three per page; every actual partial page is rechecked.",
    }


def guard_forward_budget(state, candidate=None):
    if state.get(MARKER) is None:
        return None
    from .workflow import BudgetError

    result = forward_budget(state, candidate=candidate)
    if result["projected_upper_kopecks"] > result["cap_kopecks"]:
        raise BudgetError(
            "Reservation would consume protected future review/control/revision budget: "
            + json.dumps(result, ensure_ascii=False)
        )
    return result


def replan_revisions(state, limit=100, apply=False, review_hash=None):
    from .workflow import BudgetError, digest, gold_data

    if limit != 100 or state.config["max_reworks"] != 80:
        raise Error("Only the explicitly reviewed revision limit80 to100 is allowed")
    expected = {
        "expected_login": "yandex-team-21247.503704",
        "expected_group": "25",
        "budget_cap_rub": "850.00",
        "commission_pct": "40",
        "bbox_reward_rub": "0.75",
        "review_reward_rub": "0.60",
        "review_batch_size": 3,
        "review_overlap": 2,
        "max_revisions": 3,
        "expected_images": 400,
        "exam_reward_rub": "0.50",
        "exam_workers_per_role": 30,
    }
    if any(state.config.get(key) != value for key, value in expected.items()):
        raise Error("Replan requires unchanged reviewed group25 financial and per-photo settings")
    gold_hash = digest(gold_data(state))
    if (
        state.get("gold_hash") != gold_hash
        or state.db.execute("SELECT COUNT(*) FROM source").fetchone()[0] != 400
        or state.db.execute("SELECT COUNT(*) FROM items WHERE revision=0").fetchone()[0] != 400
    ):
        raise Error("Stage all400 original images and unchanged verified gold before replanning")
    initial_keys = {r[0] for r in state.db.execute("SELECT key FROM items WHERE revision=0")}
    reserved_bbox = set()
    exam_reserves = {"bbox_exam": 0, "review_exam": 0}
    for row in state.db.execute("SELECT role,payload,reserved FROM outbox"):
        if row["role"] == "bbox":
            reserved_bbox.update(
                task["input_values"]["task_key"]
                for suite in json.loads(row["payload"])
                for task in suite["tasks"]
            )
        if row["role"] in exam_reserves:
            exam_reserves[row["role"]] += row["reserved"]
    if not initial_keys <= reserved_bbox or exam_reserves != {"bbox_exam": 2100, "review_exam": 2100}:
        raise Error("All original bbox and both bounded exam commitments must already be reserved")
    marker = state.get(MARKER)
    if marker:
        revision_limit(state)
        if apply and review_hash != marker["sha256"]:
            raise Error("Applied replan has a different reviewed hash")
        return dict(
            marker["plan"],
            sha256=marker["sha256"],
            apply=apply,
            already_applied=True,
            current_projection=guard_forward_budget(state),
        )
    projection = forward_budget(state, limit)
    if projection["used_revisions"] > 80 or projection["projected_upper_kopecks"] > projection["cap_kopecks"]:
        raise BudgetError(
            "Replan cannot protect remaining reviews, controls and all proposed revision slots within850RUB"
        )
    plan = {
        "original_max_reworks": 80,
        "new_max_reworks": 100,
        "config_sha256": state.get("config_hash"),
        "gold_sha256": gold_hash,
        "metadata_sha256": state.get("metadata_hash"),
        "per_photo_max_revisions": 3,
        "budget_cap_rub": "850.00",
        "financial_settings_unchanged": True,
        "projection": projection,
        "rationale": "Separate already paid bbox rerequests from assistant corrections; extend only the bounded revision count while protecting every remaining independent review and control within the existing850RUB authorization",
    }
    fingerprint = digest(plan)
    if apply:
        if review_hash != fingerprint:
            raise Error("Review the revision-limit dry-run and supply its unchanged --payload-sha256")
        with state.transaction():
            state.event("revision_budget_replan_authorized", dict(plan, reviewed_plan_sha256=fingerprint))
            event_id = state.db.execute("SELECT last_insert_rowid()").fetchone()[0]
            state.set(MARKER, {"state": "applied", "plan": plan, "sha256": fingerprint, "event_id": event_id})
    return dict(plan, sha256=fingerprint, apply=apply, already_applied=False, additional_reserved_kopecks=0)


def replan_assistant_revisions(state, count=50, apply=False, review_hash=None):
    from .workflow import BudgetError, digest, gold_data

    if type(count) is not int or not 1 <= count <= 100 or base_revision_limit(state) != 100:
        raise Error("Assistant-only allowance requires the reviewed100 baseline and1..100 extra slots")
    gold_hash = digest(gold_data(state))
    if (
        state.get("gold_hash") != gold_hash
        or state.config["max_revisions"] != 3
        or state.config["budget_cap_rub"] != "850.00"
    ):
        raise Error("Unchanged gold, per-photo limit and850RUB cap are required")
    marker = state.get(ASSISTANT_MARKER)
    if marker:
        actual = assistant_allowance(state)
        if count != actual or apply and review_hash != marker["sha256"]:
            raise Error("A different assistant-only allowance is already authorized")
        return dict(
            marker["plan"],
            sha256=marker["sha256"],
            apply=apply,
            already_applied=True,
            current_projection=guard_forward_budget(state),
        )
    baseline = sorted(row[0] for row in state.db.execute("SELECT key FROM items WHERE revision>0"))
    if len(baseline) != 100:
        raise Error("Freeze exactly the completed100-revision allocation before an assistant-only extension")
    projection = forward_budget(state, limit=100 + count, assistant_slots=count)
    if projection["projected_upper_kopecks"] > projection["cap_kopecks"]:
        raise BudgetError(
            "Assistant-only extension exceeds850RUB including all protected future reviews and controls"
        )
    plan = {
        "base_max_reworks": 100,
        "additional_assistant_only_revisions": count,
        "effective_revision_limit": 100 + count,
        "baseline_revision_keys": baseline,
        "base_replan_sha256": state.get(MARKER)["sha256"],
        "config_sha256": state.get("config_hash"),
        "gold_sha256": gold_hash,
        "metadata_sha256": state.get("metadata_hash"),
        "per_photo_max_revisions": 3,
        "human_rerequests_after_baseline": False,
        "budget_cap_rub": "850.00",
        "financial_settings_unchanged": True,
        "projection": projection,
        "rationale": "Bounded assistant corrections only after the frozen100 revisions; every new candidate still needs two independent human reviews, with unchanged per-photo limit and no additional human bbox issuance",
    }
    fingerprint = digest(plan)
    if apply:
        if review_hash != fingerprint:
            raise Error("Review the assistant-only dry-run and supply its unchanged --payload-sha256")
        with state.transaction():
            state.event(
                "assistant_revision_allowance_authorized", dict(plan, reviewed_plan_sha256=fingerprint)
            )
            event_id = state.db.execute("SELECT last_insert_rowid()").fetchone()[0]
            state.set(
                ASSISTANT_MARKER,
                {"state": "applied", "plan": plan, "sha256": fingerprint, "event_id": event_id},
            )
    return dict(plan, sha256=fingerprint, apply=apply, already_applied=False, additional_reserved_kopecks=0)
