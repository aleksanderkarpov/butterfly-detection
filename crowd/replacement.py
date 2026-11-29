import json
from decimal import Decimal

from .api import Error


def item_key_from_review(task_key):
    return task_key.removeprefix("review:").split(":replacement:", 1)[0]


def replacement_event(state, item):
    from .workflow import boxes, digest

    row = state.db.execute(
        "SELECT id,data FROM events WHERE kind='review_replacement_enqueued' AND json_extract(data,'$.key')=? ORDER BY id DESC LIMIT 1",
        (item["key"],),
    ).fetchone()
    if not row:
        return None
    data = json.loads(row["data"])
    if (
        data["candidate_boxes_sha256"] != digest(boxes(item["boxes"]))
        or data["source_assignment_id"] != item["assignment_id"]
        or data["candidate_boxes"] != boxes(item["boxes"])
    ):
        raise Error("Replacement evidence no longer matches unchanged candidate geometry")
    return dict(data, event_id=row["id"])


def effective_votes(state, item):
    votes = [
        dict(r)
        for r in state.db.execute("SELECT * FROM votes WHERE item_key=? ORDER BY worker", (item["key"],))
    ]
    if not replacement_event(state, item):
        return votes
    return [
        v
        for v in votes
        if not state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (v["worker"],)).fetchone()
    ]


def validate_retained_vote(state, item, vote, retained=True):
    from .workflow import boxes

    cohort = state.db.execute("SELECT * FROM cohorts WHERE user_id=?", (vote["worker"],)).fetchone()
    assignment = state.db.execute("SELECT * FROM assignments WHERE id=?", (vote["assignment_id"],)).fetchone()
    if (
        vote["worker"] == item["author"]
        or not cohort
        or cohort["role"] != "review"
        or retained
        and (
            vote["decision"] != "accept"
            or not cohort["synced"]
            or cohort["score"] < float(state.config["exam_pass_fraction"])
        )
    ):
        raise Error("Retained vote lacks independent qualified reviewer admission")
    if (
        not assignment
        or not assignment["processed"]
        or assignment["role"] != "review"
        or assignment["user_id"] != vote["worker"]
    ):
        raise Error("Retained vote lacks processed raw assignment")
    body = json.loads(assignment["body"])
    pairs = [
        (t["input_values"], s["output_values"])
        for t, s in zip(body.get("tasks", []), body.get("solutions", []))
        if t.get("input_values", {}).get("task_key") == "review:" + item["key"]
    ]
    if body.get("status") not in {"SUBMITTED", "ACCEPTED"} or len(pairs) != 1:
        raise Error("Retained vote lacks exactly one completed source task")
    inp, out = pairs[0]
    if (
        inp.get("author_user_id") != item["author"]
        or inp.get("source_assignment_id") != item["assignment_id"]
        or boxes(inp.get("candidate_boxes")) != boxes(item["boxes"])
        or inp.get("candidate_status") != item["status"]
        or out.get("decision") != vote["decision"]
        or out.get("whole_image_checked") is not True
    ):
        raise Error("Retained raw vote does not match unchanged candidate")


def replace_qc_reviews(
    state, block_event_id, reviewer, reason, photo_ids=None, apply=False, review_hash=None
):
    from .workflow import BudgetError, boxes, digest, encode, gold_data, money, task_input
    from .budget import forward_budget

    if type(block_event_id) is not int or not reviewer.strip() or not reason.strip():
        raise Error("Replacement requires block event, reviewer and reason")
    requested = None if photo_ids is None else sorted(set(map(str, photo_ids)))
    request = {
        "block_event_id": block_event_id,
        "reviewer": reviewer,
        "reason": reason,
        "photo_ids": requested,
    }
    marker_key = "review_replacement_plan:" + digest(request)
    marker = state.get(marker_key)
    if marker:
        if apply and review_hash != marker["sha256"]:
            raise Error("Replacement replay hash differs")
        for page in marker["plan"]["pages"]:
            row = state.db.execute("SELECT payload FROM outbox WHERE key=?", (page["outbox_key"],)).fetchone()
            if not row or json.loads(row["payload"]) != [page["suite"]]:
                raise Error("Applied replacement payload differs from journal")
        return dict(marker["plan"], sha256=marker["sha256"], apply=apply, already_applied=True)
    block = state.db.execute("SELECT kind,data FROM events WHERE id=?", (block_event_id,)).fetchone()
    if not block or block["kind"] != "worker_control_block":
        raise Error("Replacement requires an actual worker_control_block event")
    block = json.loads(block["data"])
    blocked_worker = block["worker"]
    if not state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (blocked_worker,)).fetchone():
        raise Error("Source worker is not QC blocked")
    if state.get("gold_hash") != digest(gold_data(state)):
        raise Error("Verified gold changed")
    blocked = {r[0] for r in state.db.execute("SELECT user_id FROM qc_blocks")}
    active_keys = set()
    for row in state.db.execute("SELECT body FROM assignments WHERE role='review'"):
        body = json.loads(row["body"])
        if body.get("status") == "ACTIVE":
            active_keys.update(
                item_key_from_review(t.get("input_values", {}).get("task_key", ""))
                for t in body.get("tasks", [])
            )
    eligible, skipped = [], []
    original_related = set(block.get("related_items", []))
    later = [
        dict(r, data=json.loads(r["data"]))
        for r in state.db.execute(
            "SELECT id,data FROM events WHERE id>? AND kind='control_failure_audit'", (block_event_id,)
        )
    ]
    related = sorted(
        original_related
        | {
            r[0]
            for r in state.db.execute(
                "SELECT DISTINCT i.key FROM items i JOIN votes v ON v.item_key=i.key WHERE i.state='manual' AND i.decision='control_failure_audit' AND v.worker=? AND NOT EXISTS(SELECT 1 FROM items newer WHERE newer.pid=i.pid AND newer.revision>i.revision)",
                (blocked_worker,),
            )
        }
    )
    if requested is not None:
        related = [key for key in related if key.split(":")[1] in requested]
        if {key.split(":")[1] for key in related} != set(requested):
            raise Error("Requested photos are not in the source invalidation event")
    for key in related:
        item = state.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()
        try:
            if (
                not item
                or item["state"] != "manual"
                or item["decision"] != "control_failure_audit"
                or state.db.execute(
                    "SELECT 1 FROM items WHERE pid=? AND revision>?", (item["pid"], item["revision"])
                ).fetchone()
            ):
                raise Error("Not latest unresolved control-failure item")
            if key in active_keys:
                raise Error("Active review still exists")
            if replacement_event(state, item):
                raise Error("Replacement already exists; resolve it before another attempt")
            votes = [
                dict(r)
                for r in state.db.execute("SELECT * FROM votes WHERE item_key=? ORDER BY worker", (key,))
            ]
            invalid = [v for v in votes if v["worker"] in blocked]
            retained = [v for v in votes if v["worker"] not in blocked]
            if len(retained) != 1 or not invalid or blocked_worker not in {v["worker"] for v in invalid}:
                raise Error("Exactly one retained vote and a blocked source vote are required")
            validate_retained_vote(state, item, retained[0])
            for invalid_vote in invalid:
                validate_retained_vote(state, item, invalid_vote, False)
            source_invalid_ids = {v["assignment_id"] for v in invalid if v["worker"] == blocked_worker}
            invalidation_ids = ([block_event_id] if key in original_related else []) + [
                e["id"]
                for e in later
                if e["data"].get("key") == key
                and source_invalid_ids.intersection(e["data"].get("review_assignments", []))
            ]
            if not invalidation_ids:
                raise Error(
                    "Later blocked vote lacks matching control_failure_audit event and raw assignment link"
                )
            author_assignment = state.db.execute(
                "SELECT user_id,role,processed FROM assignments WHERE id=?", (item["assignment_id"],)
            ).fetchone()
            if (
                not author_assignment
                or author_assignment["role"] != "bbox"
                or not author_assignment["processed"]
            ):
                raise Error("Original bbox author evidence is missing")
            source_author = author_assignment["user_id"]
            if retained[0]["worker"] == source_author:
                raise Error("Retained reviewer is the original bbox author")
            data = json.loads(
                state.db.execute("SELECT data FROM source WHERE pid=?", (item["pid"],)).fetchone()[0]
            )
            task_key = "review:" + key + ":replacement:" + str(block_event_id)
            candidate = {
                "candidate_boxes": item["boxes"],
                "candidate_status": item["status"],
                "author_user_id": item["author"],
                "source_assignment_id": item["assignment_id"],
            }
            eligible.append(
                {
                    "key": key,
                    "photo_id": item["pid"],
                    "revision": item["revision"],
                    "replacement_task_key": task_key,
                    "source_control_block_event_id": block_event_id,
                    "source_invalidation_event_ids": invalidation_ids,
                    "source_assignment_id": item["assignment_id"],
                    "candidate_boxes_sha256": digest(boxes(item["boxes"])),
                    "candidate_boxes": boxes(item["boxes"]),
                    "retained_review_votes": retained,
                    "invalidated_review_votes": invalid,
                    "excluded_workers": sorted(blocked | {v["worker"] for v in votes} | {source_author}),
                    "task": {"input_values": task_input(data, task_key, item["revision"], candidate)},
                }
            )
        except Error as exc:
            skipped.append({"key": key, "reason": str(exc)})
    eligible.sort(key=lambda x: (x["retained_review_votes"][0]["worker"], x["key"]))
    pages = []
    qualified = {
        r["user_id"]
        for r in state.db.execute(
            "SELECT * FROM cohorts WHERE role='review' AND synced=1 AND score>=?",
            (float(state.config["exam_pass_fraction"]),),
        )
    } - blocked
    for i in range(0, len(eligible), state.config["review_batch_size"]):
        chunk = eligible[i : i + state.config["review_batch_size"]]
        excluded = sorted({w for item in chunk for w in item["excluded_workers"]})
        if not qualified - set(excluded):
            raise Error("No locally qualified distinct replacement reviewer remains for a page")
        suite = {
            "pool_id": state.resource("review_pool"),
            "overlap": 1,
            "unavailable_for": excluded,
            "tasks": [item["task"] for item in chunk],
        }
        key = "review:replacement:" + digest([item["replacement_task_key"] for item in chunk])[:24]
        pages.append(
            {"outbox_key": key, "suite": suite, "eligible_distinct_reviewers": len(qualified - set(excluded))}
        )
        for item in chunk:
            item["review_outbox_key"] = key
    fee = Decimal(1) + Decimal(str(state.config["commission_pct"])) / 100
    cost = len(pages) * money(Decimal(str(state.config["review_reward_rub"])) * fee)
    projection = forward_budget(state, candidate=("review", [p["suite"] for p in pages], cost))
    if (
        state.spent_bound() + cost > money(state.config["budget_cap_rub"])
        or projection["headroom_kopecks"] < 0
    ):
        raise BudgetError("Replacement pages exceed cap or protected future commitments")
    plan = dict(
        request,
        config_sha256=state.get("config_hash"),
        metadata_sha256=state.get("metadata_hash"),
        gold_sha256=state.get("gold_hash"),
        items=eligible,
        skipped=skipped,
        pages=pages,
        additional_gross_kopecks=cost,
        projection=projection,
        geometry_changed=False,
        new_revisions=0,
    )
    fingerprint = digest(plan)
    if apply:
        if review_hash != fingerprint or not eligible:
            raise Error("Apply requires nonempty unchanged reviewed replacement plan hash")
        with state.transaction():
            state.event("review_replacement_authorized", dict(plan, reviewed_plan_sha256=fingerprint))
            for page in pages:
                state.reserve(page["outbox_key"], "review", [page["suite"]])
            for item in eligible:
                state.db.execute(
                    "UPDATE items SET state='in_review',decision='replacement_review_pending' WHERE key=?",
                    (item["key"],),
                )
                state.event(
                    "review_replacement_enqueued",
                    dict(item, reviewed_plan_sha256=fingerprint, reviewer=reviewer, reason=reason),
                )
            state.set(marker_key, {"plan": plan, "sha256": fingerprint})
    return dict(plan, sha256=fingerprint, apply=apply, already_applied=False)
