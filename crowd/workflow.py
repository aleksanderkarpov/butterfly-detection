import csv
import fcntl
import hashlib
import json
import math
import sqlite3
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from .api import APIError, Error, pages, subset
from .budget import base_revision_limit, guard_forward_budget, revision_limit
from .replacement import effective_votes, item_key_from_review, replacement_event

ROOT = Path(__file__).resolve().parent
CONTROL_INTERVAL = 10
MAX_CONTROL_PAGES = 14
sys.path.insert(0, str(ROOT.parent))
from models.metrics import maximum_matching


class BudgetError(Error):
    pass


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def money(value):
    return int((Decimal(str(value)) * 100).to_integral_value(rounding=ROUND_CEILING))


def boxes(value):
    value = json.loads(value) if isinstance(value, str) else value
    if not isinstance(value, list) or len(value) > 500:
        raise Error("Invalid boxes list")
    for b in value:
        if not isinstance(b, list) or len(b) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in b):
            raise Error("Invalid box coordinates")
        if not 0 <= b[0] < b[2] <= 1 or not 0 <= b[1] < b[3] <= 1:
            raise Error("Box outside normalized image or zero area")
    return value


def contest_boxes(value):
    return [{"left": b[0], "top": b[1], "width": b[2] - b[0], "height": b[3] - b[1]} for b in boxes(value)]


def annotation(value):
    status = value.get("image_status")
    result = boxes(value.get("boxes", "[]"))
    if status not in {"ok", "empty", "uncertain", "load_error"} or (status == "ok" and not result) or (status in {"empty", "load_error"} and result):
        raise Error("Invalid image status/boxes combination")
    if status == "uncertain" and (not isinstance(value.get("reason"), str) or not value["reason"].strip()):
        raise Error("Uncertain annotation requires an explanation")
    if value.get("whole_image_checked") is not True:
        raise Error("Whole-image confirmation is missing")
    return status, result


class State:
    def __init__(self, path, config):
        self.config = config
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(self.path.suffix + ".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            raise Error("Another runner holds this journal; use one process per journal")
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS resources(key TEXT PRIMARY KEY,path TEXT NOT NULL,payload TEXT NOT NULL,status TEXT NOT NULL,id TEXT);
CREATE TABLE IF NOT EXISTS source(pid TEXT PRIMARY KEY,data TEXT NOT NULL,ordinal INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS outbox(key TEXT PRIMARY KEY,role TEXT NOT NULL,payload TEXT NOT NULL,operation_id TEXT UNIQUE NOT NULL,status TEXT NOT NULL,reserved INTEGER NOT NULL,response TEXT);
CREATE TABLE IF NOT EXISTS assignments(id TEXT PRIMARY KEY,role TEXT NOT NULL,user_id TEXT NOT NULL,body TEXT NOT NULL,processed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS cohorts(user_id TEXT PRIMARY KEY,role TEXT NOT NULL,score REAL NOT NULL,evidence TEXT NOT NULL,synced INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS qc_blocks(user_id TEXT PRIMARY KEY,role TEXT NOT NULL,evidence TEXT NOT NULL,synced INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS items(key TEXT PRIMARY KEY,pid TEXT NOT NULL,revision INTEGER NOT NULL,phase TEXT NOT NULL,state TEXT NOT NULL,assignment_id TEXT,author TEXT,boxes TEXT,status TEXT,decision TEXT,UNIQUE(pid,revision));
CREATE TABLE IF NOT EXISTS votes(item_key TEXT NOT NULL,worker TEXT NOT NULL,assignment_id TEXT NOT NULL,decision TEXT NOT NULL,reason TEXT NOT NULL,PRIMARY KEY(item_key,worker));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT,at TEXT NOT NULL,kind TEXT NOT NULL,data TEXT NOT NULL);
""")
        if not self.get("run_id"):
            self.set("run_id", str(uuid.uuid4()))
        immutable = {k: v for k, v in config.items() if k not in {"quality_plan_verified", "offline_ui_verified", "platform_ui_verified", "gold_path"}}
        old = self.get("config_hash")
        if old and old != digest(immutable):
            raise Error("Financial/account settings differ from this journal; do not reuse it")
        self.set("config_hash", digest(immutable))
        if config["expected_login"] != "yandex-team-21247.503704" or str(config["expected_group"]) != "25":
            raise Error("Only the assigned group25 team account is allowed")
        if money(config["budget_cap_rub"]) > 85000 or money(config["bbox_reward_rub"]) < 50 or money(config["review_reward_rub"]) < 50:
            raise Error("Budget cap or platform minimum reward is invalid")
        if config["review_overlap"] != 2 or config["review_batch_size"] != 3 or config["exam_workers_per_role"] * 2 > 60:
            raise Error("Review/exam safety limits differ from reviewed design")

    def close(self):
        if getattr(self, "db", None) is not None:
            self.db.close()
            self.db = None
        if getattr(self, "lock", None) is not None:
            self.lock.close()
            self.lock = None

    def __del__(self):
        self.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, encode(value)))

    def event(self, kind, value):
        self.db.execute("INSERT INTO events(at,kind,data) VALUES(?,?,?)", (now(), kind, encode(value)))

    def resource(self, key):
        row = self.db.execute("SELECT id FROM resources WHERE key=? AND status='complete'", (key,)).fetchone()
        if not row or not row[0]:
            raise Error(f"Missing resource {key}; create both main pools first")
        return row[0]

    def marker(self, key):
        return f"HW5 group25 {self.get('run_id')} {key}"

    def spent_bound(self):
        return self.db.execute("SELECT COALESCE(SUM(reserved),0) FROM outbox").fetchone()[0]

    def reserve(self, key, role, payload):
        old = self.db.execute("SELECT payload FROM outbox WHERE key=?", (key,)).fetchone()
        if old:
            if json.loads(old[0]) != payload:
                raise Error("Idempotency key has a different payload")
            return False
        reward = Decimal(str(self.config["exam_reward_rub"] if role.endswith("exam") else self.config[role + "_reward_rub"]))
        fee = Decimal(1) + Decimal(str(self.config["commission_pct"])) / 100
        reserved = sum(money(reward * fee) * int(s["overlap"]) for s in payload)
        if self.spent_bound() + reserved > money(self.config["budget_cap_rub"]):
            raise BudgetError("Gross budget cap exceeded, including all issued/in-flight/exam/rework commitments")
        guard_forward_budget(self, (role, payload, reserved))
        self.db.execute("INSERT INTO outbox VALUES(?,?,?,?,?,?,NULL)", (key, role, encode(payload), str(uuid.uuid4()), "planned", reserved))
        self.event("reservation", {"key": key, "gross_kopecks": reserved})
        return True


def load_metadata(state, path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != state.config["expected_images"]:
        raise Error("Unexpected metadata row count")
    seen = set()
    parsed = []
    for row in rows:
        pid = str(row.get("pid") or row.get("photo_id") or row.get("image_id") or "")
        photo_url = row.get("sourcephoto_url") or row.get("photo_url") or ""
        width, height = int(row.get("display_width") or row["width"]), int(row.get("display_height") or row["height"])
        if "status" in row and row["status"] != "ok" or "decode_ok" in row and row["decode_ok"].lower() != "true":
            raise Error("Manifest contains an unvalidated image")
        if not pid or pid in seen or width <= 0 or height <= 0 or not photo_url.startswith("https://"):
            raise Error("Invalid/duplicate source metadata")
        seen.add(pid)
        parsed.append({"pid": pid, "photo_url": photo_url, "width": width, "height": height})
    fingerprint = digest(parsed)
    if state.get("metadata_hash") and state.get("metadata_hash") != fingerprint:
        raise Error("Source metadata changed")
    with state.transaction():
        for n, row in enumerate(parsed):
            state.db.execute("INSERT OR IGNORE INTO source VALUES(?,?,?)", (row["pid"], encode(row), n))
        state.set("metadata_hash", fingerprint)
    return len(parsed)


def gold_data(state):
    path = Path(state.config["gold_path"])
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise Error("Verified gold is required; no paid launch")
    data = json.loads(path.read_text())
    if data.get("verified") is not True or not data.get("verified_by"):
        raise Error("Gold has no explicit verification provenance")
    keys = set()
    for role in ("bbox", "review"):
        tasks = data.get(role, [])
        if len(tasks) != 5:
            raise Error("Each exam requires five verified gold images")
        for task in tasks:
            if task["key"] in keys or not task["photo_url"].startswith("https://"):
                raise Error("Invalid gold identifiers/URL")
            keys.add(task["key"])
            boxes(task["boxes"])
            if role == "review":
                boxes(task["candidate_boxes"])
                if task["expected_decision"] not in {"accept", "rework"}:
                    raise Error("Invalid review exam answer")
        if role == "bbox" and sum(not t["boxes"] for t in tasks) != 1:
            raise Error("Bbox exam must contain four positive images and one empty image")
    return data


def inventory(client, state):
    projects = pages(client, "/projects")
    external = [{k: p.get(k) for k in ("id", "public_name", "private_comment", "status")} for p in projects if state.get("run_id") not in str(p.get("private_comment", ""))]
    return {"projects": external, "fingerprint": digest(external)}


def bind(client, state, requester_id, login, group, verified):
    if not verified or login != state.config["expected_login"] or str(group) != "25":
        raise Error("Manual identity and existing-project review is required")
    actual = client.request("GET", "/requester")
    if str(actual.get("id")) != str(requester_id) or "662" in encode(actual.get("public_name", {})):
        raise Error("Requester identity mismatch or old HW2 account")
    inv = inventory(client, state)
    state.set("binding", {"requester_id": str(requester_id), "login": login, "group": "25", "inventory_fingerprint": inv["fingerprint"], "at": now()})
    state.event("identity_verified", state.get("binding"))
    return {"id": requester_id, "public_name": actual.get("public_name"), "existing_projects": inv}


def account(client, state):
    binding = state.get("binding")
    if not binding or binding.get("login") != state.config["expected_login"]:
        raise Error("Verify team login/group and bind requester before mutations")
    actual = client.request("GET", "/requester")
    if str(actual.get("id")) != binding["requester_id"] or "662" in encode(actual.get("public_name", {})):
        raise Error("Wrong requester; mutation refused")
    return actual


def create_resource(client, state, key, path, payload):
    old = state.db.execute("SELECT * FROM resources WHERE key=?", (key,)).fetchone()
    if old:
        if old["status"] == "complete":
            actual = client.request("GET", path + "/" + old["id"])
            if not subset(json.loads(old["payload"]), actual):
                raise Error("Remote resource differs from saved draft")
            return old["id"]
        raise Error(f"Prior creation {key} needs reconcile; no automatic retry")
    account(client, state)
    state.db.execute("INSERT INTO resources VALUES(?,?,?,'unknown',NULL)", (key, path, encode(payload)))
    state.event("create_intent", {"key": key, "hash": digest(payload)})
    result = client.request("POST", path, payload)
    if not result.get("id"):
        raise Error("Creation has unknown outcome")
    state.db.execute("UPDATE resources SET status='complete',id=? WHERE key=?", (str(result["id"]), key))
    return str(result["id"])


def reconcile(client, state):
    result = []
    for r in state.db.execute("SELECT * FROM resources WHERE status!='complete'").fetchall():
        want = json.loads(r["payload"])
        candidates = [v for v in pages(client, r["path"]) if subset(want, v)]
        if len(candidates) == 1:
            state.db.execute("UPDATE resources SET status='complete',id=? WHERE key=?", (str(candidates[0]["id"]), r["key"]))
        result.append({"key": r["key"], "matches": [v["id"] for v in candidates], "resolved": len(candidates) == 1})
    return result


def task_input(data, key, revision=0, candidate=None):
    result = {k: data[k] for k in ("pid", "photo_url", "width", "height")}
    result.update(task_key=key, revision=revision, candidate_boxes="[]", candidate_status="empty", author_user_id="", source_assignment_id="")
    if candidate:
        result.update(candidate)
    return result


def main_ready(state):
    state.resource("bbox_pool")
    state.resource("review_pool")


def stage(state, phase, photo_ids=None):
    main_ready(state)
    if phase not in {"pilot", "main"} or phase != "pilot" and photo_ids is not None:
        raise Error("Photo IDs may be supplied only for the pilot stage")
    if phase == "main" and not state.get("pilot_approved"):
        raise Error("Inspect the completed pilot and explicitly approve it before main")
    rows = state.db.execute("SELECT * FROM source ORDER BY ordinal").fetchall()
    if not rows:
        raise Error("Load source metadata first")
    source_ids = {r["pid"] for r in rows}
    saved = state.get("pilot_selection")
    if photo_ids is None:
        if saved:
            photo_ids = saved["photo_ids"]
        elif phase == "pilot" and state.get("fixture_only") and state.config["expected_images"] != 400:
            photo_ids = [r["pid"] for r in rows[:state.config["pilot_images"]]]
        else:
            raise Error("First pilot staging requires --photo-ids with the explicit representative selection")
    if not isinstance(photo_ids, list) or any(type(pid) not in (str, int) for pid in photo_ids):
        raise Error("Pilot photo IDs must be a JSON array of strings or integers")
    selected = {str(pid) for pid in photo_ids}
    if len(photo_ids) != state.config["pilot_images"] or len(selected) != len(photo_ids) or not selected <= source_ids:
        raise Error("Pilot IDs must be unique, match the configured pilot count, and belong to the source dataset")
    selection = {"photo_ids": [r["pid"] for r in rows if r["pid"] in selected], "metadata_hash": state.get("metadata_hash")}
    selection["sha256"] = digest(selection)
    if saved and saved != selection:
        raise Error("Pilot selection is immutable after its first staging")
    if not saved:
        if state.db.execute("SELECT 1 FROM items").fetchone():
            raise Error("Staged items without a recorded pilot selection require manual reconciliation")
        with state.transaction():
            state.set("pilot_selection", selection)
            state.event("pilot_selection_fixed", selection)
    for r in rows:
        if (r["pid"] in selected) != (phase == "pilot"):
            continue
        key = "bbox:" + r["pid"] + ":0"
        inp = task_input(json.loads(r["data"]), key)
        payload = [{"pool_id": state.resource("bbox_pool"), "overlap": 1, "tasks": [{"input_values": inp}]}]
        with state.transaction():
            if state.reserve(key, "bbox", payload):
                state.db.execute("INSERT INTO items(key,pid,revision,phase,state) VALUES(?,?,0,?,'queued')", (key, r["pid"], phase))
    return status(state)


def stage_exams(state):
    main_ready(state)
    gold = gold_data(state)
    state.set("gold_hash", digest(gold))
    for role in ("bbox", "review"):
        tasks = []
        for g in gold[role]:
            d = dict(g, pid=g["key"])
            candidate = None if role == "bbox" else {"candidate_boxes": encode(g["candidate_boxes"]), "candidate_status": g["candidate_status"]}
            task = {"input_values": task_input(d, g["key"], candidate=candidate)}
            if role == "review":
                task["known_solutions"] = [{"output_values": {"decision": g["expected_decision"], "whole_image_checked": True}, "correctness_weight": 1}]
            tasks.append(task)
        with state.transaction():
            state.reserve(role + ":exam", role + "_exam", [{"pool_id": state.resource(role + "_exam_pool"), "overlap": state.config["exam_workers_per_role"], "tasks": tasks}])


def suite_matches(expected, actual):
    if not subset({'tasks': expected['tasks'], 'overlap': expected['overlap']}, actual):
        return False
    if 'unavailable_for' not in expected:
        return True
    observed = actual.get('unavailable_for')
    return isinstance(observed, list) and all(isinstance(v, str) for v in observed) and sorted(expected['unavailable_for']) == sorted(observed)


def upload(client, state, retry_missing=False):
    account(client, state)
    results = []
    for row in state.db.execute("SELECT * FROM outbox WHERE status!='complete' ORDER BY rowid").fetchall():
        payload = json.loads(row["payload"])
        op = None
        if row["status"] != "planned":
            try:
                op = client.request("GET", "/operations/" + row["operation_id"])
            except APIError as e:
                if e.status != 404 or not retry_missing:
                    raise
                actual = pages(client, "/task-suites", pool_id=payload[0]["pool_id"])
                keys = {t["input_values"]["task_key"] for s in payload for t in s["tasks"]}
                if any(t.get("input_values", {}).get("task_key") in keys for s in actual for t in s.get("tasks", [])):
                    raise Error("Tasks exist but operation is missing; manual reconciliation required")
        if op is None:
            state.db.execute("UPDATE outbox SET status='unknown' WHERE key=?", (row["key"],))
            op = client.request("POST", "/task-suites", payload, {"async_mode": "true", "open_pool": "false", "skip_invalid_items": "false", "operation_id": row["operation_id"]})
        if str(op.get("id")) != row["operation_id"]:
            raise Error("Unexpected operation identifier")
        if op.get("status") == "SUCCESS":
            actual = pages(client, "/task-suites", pool_id=payload[0]["pool_id"])
            for suite in payload:
                expected_suite = {"tasks": suite["tasks"], "overlap": suite["overlap"]}
                if "unavailable_for" in suite:
                    expected_suite["unavailable_for"] = suite["unavailable_for"]
                matches = [s for s in actual if suite_matches(expected_suite, s)]
                if len(matches) != 1:
                    expected_keys = {t['input_values']['task_key'] for t in suite['tasks']}
                    related = [s for s in actual if expected_keys & {t.get('input_values', {}).get('task_key') for t in s.get('tasks', [])}]
                    diagnostic = {'outbox_key': row['key'], 'matches': len(matches), 'expected_overlap': suite['overlap'], 'expected_unavailable_for': suite.get('unavailable_for'), 'related': [{'id': s.get('id'), 'overlap': s.get('overlap'), 'unavailable_for': s.get('unavailable_for'), 'input_matches': subset({'tasks': suite['tasks']}, s)} for s in related]}
                    raise Error("Upload content verification failed: " + encode(diagnostic))
            state.db.execute("UPDATE outbox SET status='complete',response=? WHERE key=?", (encode(op), row["key"]))
        elif op.get("status") == "FAIL":
            raise Error("Async upload failed; reservations retained; inspect operation")
        else:
            state.db.execute("UPDATE outbox SET status='pending',response=? WHERE key=?", (encode(op), row["key"]))
        results.append({"key": row["key"], "operation_id": row["operation_id"], "status": op.get("status")})
    return results


def expected_inputs(state):
    return {t["input_values"]["task_key"]: (r["role"], t["input_values"]) for r in state.db.execute("SELECT role,payload FROM outbox") for s in json.loads(r["payload"]) for t in s["tasks"]}


def grade_exam(state, role, assignment):
    gold = gold_data(state)
    if digest(gold) != state.get("gold_hash"):
        raise Error("Gold changed after exam upload")
    reference = {x["key"]: x for x in gold[role]}
    seen = set()
    correct = 0
    for t, solution in zip(assignment["tasks"], assignment["solutions"]):
        key = t["input_values"]["task_key"]
        if key not in reference or key in seen:
            raise Error("Exam does not match verified gold")
        seen.add(key)
        out = solution["output_values"]
        if role == "bbox":
            st, predicted = annotation(out)
            target = reference[key]["boxes"]
            matches = maximum_matching(contest_boxes(predicted), contest_boxes(target), threshold=float(state.config["bbox_exam_iou"]))
            correct += st in {"ok", "empty"} and len(predicted) == len(target) == len(matches)
        else:
            correct += out.get("decision") == reference[key]["expected_decision"] and out.get("whole_image_checked") is True
    if seen != set(reference):
        raise Error("Incomplete exam")
    return correct / len(reference)


def claim_role(state, user, role, score, evidence):
    existing = state.db.execute("SELECT role FROM cohorts WHERE user_id=?", (user,)).fetchone()
    if existing and existing[0] != role:
        state.event("cohort_conflict", {"user_id": user, "attempted_role": role, "assignment": evidence})
        return False
    if score < float(state.config["exam_pass_fraction"]):
        state.event("exam_failed", {"user_id": user, "role": role, "score": score, "assignment": evidence})
        return False
    state.db.execute("INSERT OR IGNORE INTO cohorts VALUES(?,?,?,?,0)", (user, role, score, evidence))
    return True


def verify_worker(state, user, role):
    r = state.db.execute("SELECT role FROM cohorts WHERE user_id=?", (user,)).fetchone()
    if not r or r[0] != role:
        raise Error("Unqualified worker or overlapping author/reviewer cohort")


def decide(state, item_key):
    item = state.db.execute("SELECT * FROM items WHERE key=?", (item_key,)).fetchone()
    if item["state"] != "in_review":
        state.event("late_review_preserved", {"key": item_key, "state": item["state"], "decision": item["decision"]})
        return
    replacement = replacement_event(state, item)
    votes = effective_votes(state, item)
    if replacement:
        completed = state.db.execute("SELECT data FROM events WHERE kind='review_replacement_completed' AND json_extract(data,'$.key')=? AND json_extract(data,'$.replacement_task_key')=?", (item_key, replacement['replacement_task_key'])).fetchall()
        if not completed:
            return
        valid_ids = {v['assignment_id'] for v in votes}
        expected_ids = {v['assignment_id'] for v in replacement['retained_review_votes']} | {json.loads(e['data'])['replacement_assignment_id'] for e in completed}
        if len(completed) != 1 or len(votes) != 2 or valid_ids != expected_ids:
            state.db.execute("UPDATE items SET state='manual',decision='control_failure_audit' WHERE key=?", (item_key,))
            state.event('control_failure_audit', {'key': item_key, 'reason': 'Replacement lacks exactly two currently valid retained/new reviews'})
            return
    if any(state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (v["worker"],)).fetchone() for v in votes):
        state.db.execute("UPDATE items SET state='manual',decision='control_failure_audit' WHERE key=?", (item_key,))
        state.event("control_failure_audit", {"key": item_key, "review_assignments": [v["assignment_id"] for v in votes]})
        return
    if len(votes) < 2:
        return
    decisions = {v["decision"] for v in votes}
    decision = next(iter(decisions)) if len(decisions) == 1 and decisions <= {"accept", "rework"} else "manual"
    state.db.execute("UPDATE items SET state=?,decision=? WHERE key=?", ("accepted" if decision == "accept" else decision, decision, item_key))
    state.event("review_consensus", {"key": item_key, "decision": decision, "votes": [dict(v) for v in votes]})
    if decision == "rework":
        stage_rework(state, item)


def stage_rework(state, item):
    count = state.db.execute("SELECT COUNT(*) FROM items WHERE revision>0").fetchone()[0]
    revision = item["revision"] + 1
    if count >= base_revision_limit(state) or revision >= state.config["max_revisions"]:
        state.db.execute("UPDATE items SET state='manual' WHERE key=?", (item["key"],))
        return
    d = json.loads(state.db.execute("SELECT data FROM source WHERE pid=?", (item["pid"],)).fetchone()[0])
    key = f"bbox:{item['pid']}:{revision}"
    payload = [{"pool_id": state.resource("bbox_pool"), "overlap": 1, "tasks": [{"input_values": task_input(d, key, revision)}]}]
    try:
        reserved = state.reserve(key, "bbox", payload)
    except BudgetError:
        state.db.execute("UPDATE items SET state='manual' WHERE key=?", (item["key"],))
        state.event("rework_budget_manual", {"key": item["key"]})
        return
    if reserved:
        state.db.execute("INSERT INTO items(key,pid,revision,phase,state) VALUES(?,?,?,?,'queued')", (key, item["pid"], revision, item["phase"]))
        state.event("rework_created", {"previous": item["key"], "new": key})


def control_answer(state, assignment_id, user, inp, out):
    gold = gold_data(state)
    if state.get("gold_hash") != digest(gold):
        raise Error("Control gold changed after staging")
    reference = {g["key"]: g for g in gold["review"]}
    expected = reference[inp["pid"]]["expected_decision"]
    correct = out.get("decision") == expected and out.get("whole_image_checked") is True
    state.event("review_control", {"assignment_id": assignment_id, "worker": user, "task_key": inp["task_key"], "correct": correct, "expected": expected, "answer": out.get("decision")})
    if correct:
        return
    state.db.execute("INSERT OR IGNORE INTO qc_blocks(user_id,role,evidence) VALUES(?,'review',?)", (user, encode({"assignment_id": assignment_id, "task_key": inp["task_key"]})))
    related = state.db.execute("SELECT DISTINCT i.key FROM items i JOIN votes v ON v.item_key=i.key WHERE v.worker=? AND i.state IN ('in_review','accepted') AND COALESCE(i.decision,'') NOT LIKE 'manual_%' AND NOT EXISTS(SELECT 1 FROM items newer WHERE newer.pid=i.pid AND newer.revision>i.revision)", (user,)).fetchall()
    for item in related:
        state.db.execute("UPDATE items SET state='manual',decision='control_failure_audit' WHERE key=?", (item["key"],))
    state.event("worker_control_block", {"worker": user, "assignment_id": assignment_id, "related_items": [r["key"] for r in related]})


def ingest(state, role, assignments):
    expected = expected_inputs(state)
    completed = 0
    for a in sorted(assignments, key=lambda x: (x.get("submitted", ""), x["id"])):
        if str(a.get("pool_id")) != state.resource(role + "_pool"):
            raise Error("Assignment belongs to another pool")
        with state.transaction():
            previous = state.db.execute("SELECT * FROM assignments WHERE id=?", (a["id"],)).fetchone()
            if previous and previous["processed"]:
                old = json.loads(previous["body"])
                if old.get("tasks") != a.get("tasks") or old.get("solutions") != a.get("solutions") or old.get("user_id") != a.get("user_id"):
                    raise Error("Completed assignment content changed")
                state.db.execute("UPDATE assignments SET body=? WHERE id=?", (encode(a), a["id"]))
                continue
            state.db.execute("INSERT OR REPLACE INTO assignments VALUES(?,?,?,?,0)", (a["id"], role, str(a["user_id"]), encode(a)))
            if a.get("status") not in {"SUBMITTED", "ACCEPTED"}:
                continue
            if not a.get("tasks") or len(a["tasks"]) != len(a.get("solutions", [])):
                raise Error("Tasks/solutions mismatch")
            for t in a["tasks"]:
                inp = t.get("input_values", {})
                known = expected.get(inp.get("task_key"))
                if not known or known[0] != role or known[1] != inp:
                    raise Error("Unexpected task content; provenance check failed")
            user = str(a["user_id"])
            if role.endswith("_exam"):
                plain_role = role.removesuffix("_exam")
                claim_role(state, user, plain_role, grade_exam(state, plain_role, a), a["id"])
            else:
                verify_worker(state, user, role)
                for t, solution in zip(a["tasks"], a["solutions"]):
                    inp, out = t["input_values"], solution["output_values"]
                    if role == "bbox":
                        st, value = annotation(out)
                        row = state.db.execute("SELECT * FROM items WHERE key=?", (inp["task_key"],)).fetchone()
                        if not row or row["assignment_id"]:
                            raise Error("Duplicate bbox completion; manual reconciliation required")
                        state.db.execute("UPDATE items SET assignment_id=?,author=?,boxes=?,status=?,state=? WHERE key=?", (a["id"], user, encode(value), st, "manual" if st in {"load_error", "uncertain"} else "awaiting_review", inp["task_key"]))
                        if st == "uncertain":
                            state.event("bbox_uncertain", {"key": inp["task_key"], "assignment_id": a["id"], "reason": out["reason"], "candidate_boxes": value})
                    else:
                        if inp["task_key"].startswith("control:review:"):
                            control_answer(state, a["id"], user, inp, out)
                            continue
                        item_key = item_key_from_review(inp["task_key"])
                        row = state.db.execute("SELECT * FROM items WHERE key=?", (item_key,)).fetchone()
                        if not row or row["author"] == user or row["assignment_id"] != inp["source_assignment_id"]:
                            raise Error("Self-review or invalid review provenance")
                        replacement = replacement_event(state, row) if ':replacement:' in inp['task_key'] else None
                        if ':replacement:' in inp['task_key']:
                            cohort = state.db.execute('SELECT * FROM cohorts WHERE user_id=?', (user,)).fetchone()
                            if not replacement or replacement['replacement_task_key'] != inp['task_key'] or boxes(inp['candidate_boxes']) != boxes(row['boxes']) or inp['candidate_status'] != row['status'] or row['state'] != 'in_review':
                                raise Error('Replacement task lacks exact current journal and geometry evidence')
                            page = state.db.execute('SELECT payload FROM outbox WHERE key=?', (replacement['review_outbox_key'],)).fetchone()
                            excluded = json.loads(page['payload'])[0]['unavailable_for'] if page else []
                            if not page or user in excluded or not cohort['synced'] or cohort['score'] < float(state.config['exam_pass_fraction']) or state.db.execute('SELECT 1 FROM qc_blocks WHERE user_id=?', (user,)).fetchone():
                                raise Error('Replacement reviewer is excluded, QC blocked or unqualified')
                        decision = out.get("decision")
                        reason = str(out.get("reason", ""))[:2000]
                        if decision not in {"accept", "rework", "uncertain", "load_error"} or out.get("whole_image_checked") is not True or decision != "accept" and not reason.strip():
                            raise Error("Invalid review decision")
                        oldvote = state.db.execute("SELECT * FROM votes WHERE item_key=? AND worker=?", (item_key, user)).fetchone()
                        if oldvote:
                            if oldvote["assignment_id"] != a["id"]:
                                raise Error("Repeated reviewer cannot count twice")
                        else:
                            state.db.execute("INSERT INTO votes VALUES(?,?,?,?,?)", (item_key, user, a["id"], decision, reason))
                            if replacement:
                                state.event('review_replacement_completed', {'key': item_key, 'replacement_task_key': inp['task_key'], 'replacement_assignment_id': a['id'], 'worker': user, 'decision': decision, 'source_assignment_id': row['assignment_id'], 'source_control_block_event_id': replacement['source_control_block_event_id'], 'retained_assignment_ids': [v['assignment_id'] for v in replacement['retained_review_votes']], 'invalidated_assignment_ids': [v['assignment_id'] for v in replacement['invalidated_review_votes']], 'candidate_boxes_sha256': digest(boxes(row['boxes'])), 'enqueued_event_id': replacement['event_id']})
                            decide(state, item_key)
            state.db.execute("UPDATE assignments SET processed=1 WHERE id=?", (a["id"],))
            state.event("assignment_processed", {"id": a["id"], "role": role, "user_id": user, "status": a["status"]})
            completed += 1
    return completed


def queue_reviews(state, flush=False):
    main_ready(state)
    rows = state.db.execute("SELECT * FROM items WHERE state='awaiting_review' ORDER BY rowid").fetchall()
    n = state.config["review_batch_size"]
    count = 0
    while rows and (len(rows) >= n or flush):
        chunk, rows = rows[:n], rows[n:]
        tasks = []
        for item in chunk:
            d = json.loads(state.db.execute("SELECT data FROM source WHERE pid=?", (item["pid"],)).fetchone()[0])
            candidate = {"candidate_boxes": item["boxes"], "candidate_status": item["status"], "author_user_id": item["author"], "source_assignment_id": item["assignment_id"]}
            tasks.append({"input_values": task_input(d, "review:" + item["key"], item["revision"], candidate)})
        key = "review:" + digest([r["key"] for r in chunk])[:24]
        with state.transaction():
            state.reserve(key, "review", [{"pool_id": state.resource("review_pool"), "overlap": 2, "tasks": tasks}])
            for item in chunk:
                state.db.execute("UPDATE items SET state='in_review' WHERE key=?", (item["key"],))
            state.event("review_enqueued", {"key": key, "source_assignments": [r["assignment_id"] for r in chunk], "bbox_pool_can_still_be_open": True})
        count += len(chunk)
    queue_controls(state)
    return count


def queue_controls(state):
    normal_pages = state.db.execute("SELECT COUNT(*) FROM outbox WHERE role='review' AND key NOT LIKE 'control:review:%'").fetchone()[0]
    desired = min(MAX_CONTROL_PAGES, normal_pages // CONTROL_INTERVAL)
    existing = state.db.execute("SELECT COUNT(*) FROM outbox WHERE role='review' AND key LIKE 'control:review:%'").fetchone()[0]
    if desired <= existing:
        return
    gold = gold_data(state)
    if state.get("gold_hash") != digest(gold):
        raise Error("Stage verified exam gold before ongoing controls")
    for number in range(existing, desired):
        g = gold["review"][number % len(gold["review"])]
        key = f"control:review:{number}:{g['key']}"
        candidate = {"candidate_boxes": encode(g["candidate_boxes"]), "candidate_status": g["candidate_status"]}
        task = {"input_values": task_input(dict(g, pid=g["key"]), key, candidate=candidate), "known_solutions": [{"output_values": {"decision": g["expected_decision"], "whole_image_checked": True}, "correctness_weight": 1}]}
        with state.transaction():
            state.reserve(key, "review", [{"pool_id": state.resource("review_pool"), "overlap": 2, "tasks": [task]}])
            state.event("control_enqueued", {"key": key, "gold_key": g["key"], "regular_pages": normal_pages})


def sync_skills(client, state):
    account(client, state)
    role_skill = state.resource("cohort_skill")
    for worker in state.db.execute("SELECT * FROM cohorts ORDER BY user_id").fetchall():
        value = 1 if worker["role"] == "bbox" else 2
        existing = pages(client, "/user-skills", user_id=worker["user_id"], skill_id=role_skill)
        if existing and any(Decimal(str(s.get("exact_value", s.get("value")))) != value for s in existing):
            raise Error("Remote cohort conflicts with immutable local cohort")
        if worker["synced"]:
            if len(existing) != 1:
                raise Error("Previously assigned cohort skill disappeared")
            continue
        blocked = state.db.execute("SELECT 1 FROM qc_blocks WHERE user_id=?", (worker["user_id"],)).fetchone()
        qualification = 0 if blocked else round(worker["score"] * 100)
        for skill, score in ((role_skill, value), (state.resource(worker["role"] + "_skill"), qualification)):
            client.request("PUT", "/user-skills", {"skill_id": skill, "user_id": worker["user_id"], "value": score})
            actual = pages(client, "/user-skills", user_id=worker["user_id"], skill_id=skill)
            if len(actual) != 1 or Decimal(str(actual[0].get("exact_value", actual[0].get("value")))) != score:
                raise Error("Assigned skill readback failed")
        state.db.execute("UPDATE cohorts SET synced=1 WHERE user_id=?", (worker["user_id"],))
    for blocked in state.db.execute("SELECT * FROM qc_blocks WHERE synced=0").fetchall():
        skill = state.resource(blocked["role"] + "_skill")
        client.request("PUT", "/user-skills", {"skill_id": skill, "user_id": blocked["user_id"], "value": 0})
        actual = pages(client, "/user-skills", user_id=blocked["user_id"], skill_id=skill)
        if len(actual) != 1 or Decimal(str(actual[0].get("exact_value", actual[0].get("value")))) != 0:
            raise Error("Control failure skill revocation readback failed")
        state.db.execute("UPDATE qc_blocks SET synced=1 WHERE user_id=?", (blocked["user_id"],))


def sync(client, state, apply=False, flush=False):
    if apply:
        account(client, state)
    for role in ("bbox_exam", "review_exam", "bbox", "review"):
        ingest(state, role, pages(client, "/assignments", pool_id=state.resource(role + "_pool")))
    queue_reviews(state, flush)
    if apply:
        sync_skills(client, state)
        upload(client, state)
    from .assisted_review import assignment_snapshot
    snapshot = {"at": now(), "assignment_state_sha256": assignment_snapshot(state.db)}
    state.set("last_sync_completed", snapshot)
    state.event("sync_completed", snapshot)
    return status(state)


def adjudicate(state, key, decision, reviewer, reason, corrected=None, method="unspecified"):
    if not reviewer.strip() or not reason.strip() or decision not in {"accept", "rework", "correct", "flag"}:
        raise Error("Manual decision requires reviewer, reason, and explicit action")
    if method not in {"human", "assistant", "unspecified"} or "codex" in reviewer.casefold() and method != "assistant":
        raise Error("Codex correction must explicitly use assistant provenance")
    if method == "assistant" and decision == "accept":
        raise Error("Assistant-only acceptance is forbidden; obtain independent human review")
    with state.transaction():
        row = state.db.execute("SELECT * FROM items WHERE key=?", (key,)).fetchone()
        if not row or row["state"] not in {"manual", "rework", "awaiting_review", "in_review", "accepted"}:
            raise Error("Item is not ready for adjudication")
        if state.db.execute("SELECT 1 FROM items WHERE pid=? AND revision>?", (row["pid"], row["revision"])).fetchone():
            raise Error("A newer revision exists; adjudicate the latest revision")
        if row["phase"] == "pilot" and decision in {"flag", "rework", "correct"} and state.get("pilot_approved"):
            state.set("pilot_approved", None)
            state.event("pilot_approval_invalidated", {"key": key, "decision": decision, "reviewer": reviewer, "method": method})
        evidence = {"key": key, "decision": decision, "reviewer": reviewer, "method": method, "reason": reason, "previous_status": row["status"], "previous_boxes": json.loads(row["boxes"] or "[]"), "corrected_boxes": corrected}
        if decision == "flag":
            state.db.execute("UPDATE items SET state='manual',decision='manual_flag' WHERE key=?", (key,))
            state.event("manual_adjudication", evidence)
            return
        if decision == "correct" and method == "assistant":
            value = boxes(corrected)
            revision = row["revision"] + 1
            used = state.db.execute("SELECT COUNT(*) FROM items WHERE revision>0").fetchone()[0]
            if revision >= state.config["max_revisions"] or used >= revision_limit(state):
                raise Error("Correction revision limit reached; unresolved item needs independent human adjudication")
            if not row["assignment_id"] or not row["author"]:
                raise Error("Assistant correction requires an existing source assignment and author")
            new_key = f"bbox:{row['pid']}:{revision}"
            state.db.execute("UPDATE items SET state='rework',decision='assistant_corrected' WHERE key=?", (key,))
            state.db.execute("INSERT INTO items(key,pid,revision,phase,state,assignment_id,author,boxes,status,decision) VALUES(?,?,?,?,'awaiting_review',?,?,?,?,'assistant_correct_pending_review')", (new_key, row["pid"], revision, row["phase"], row["assignment_id"], "assistant:" + reviewer, encode(value), "ok" if value else "empty"))
            evidence.update(key=new_key, source_item_key=key, source_assignment_id=row["assignment_id"], requires_independent_review=True, corrected_boxes=value)
            state.event("manual_adjudication", evidence)
            guard_forward_budget(state)
            return
        if decision == "correct":
            value = boxes(corrected)
            state.db.execute("UPDATE items SET boxes=?,status=? WHERE key=?", (encode(value), "ok" if value else "empty", key))
        if decision == "accept" and row["status"] == "load_error":
            raise Error("A load error cannot become an empty annotation; supply corrected verified boxes")
        if decision == "accept" and row["status"] == "uncertain":
            state.db.execute("UPDATE items SET status=? WHERE key=?", ("ok" if json.loads(row["boxes"]) else "empty", key))
        state.db.execute("UPDATE items SET state=?,decision=? WHERE key=?", ("rework" if decision == "rework" else "accepted", "manual_" + decision, key))
        state.event("manual_adjudication", evidence)
        if decision == "rework":
            stage_rework(state, row)


def approve_pilot(state, reviewer, reason):
    rows = state.db.execute("SELECT * FROM items WHERE phase='pilot' AND state='accepted'").fetchall()
    pids = {r["pid"] for r in rows}
    unresolved = state.db.execute("SELECT COUNT(*) FROM items WHERE phase='pilot' AND state IN ('queued','awaiting_review','in_review','manual')").fetchone()[0]
    if len(pids) != state.config["pilot_images"] or unresolved or not reviewer or not reason:
        raise Error("Pilot must be complete and explicitly reviewed before expanding")
    state.set("pilot_approved", {"reviewer": reviewer, "reason": reason, "at": now(), "pids": sorted(pids)})
    state.event("pilot_approved", state.get("pilot_approved"))


def status(state):
    return {"run_id": state.get("run_id"), "resources": [dict(r) for r in state.db.execute("SELECT key,id,status FROM resources")], "items": {r[0]: r[1] for r in state.db.execute("SELECT state,COUNT(*) FROM items GROUP BY state")}, "cohorts": {r[0]: r[1] for r in state.db.execute("SELECT role,COUNT(*) FROM cohorts GROUP BY role")}, "outbox": {r[0]: r[1] for r in state.db.execute("SELECT status,COUNT(*) FROM outbox GROUP BY status")}, "gross_committed_rub": str(Decimal(state.spent_bound()) / 100), "budget_cap_rub": state.config["budget_cap_rub"], "pilot_approved": bool(state.get("pilot_approved")), "pilot_selection": state.get("pilot_selection")}


def export(state, path, jsonl_output=None, manifest_path=None):
    result = []
    events = [dict(r, data=json.loads(r["data"])) for r in state.db.execute("SELECT * FROM events ORDER BY id")]
    for source in state.db.execute("SELECT * FROM source ORDER BY ordinal"):
        item = state.db.execute("SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (source["pid"],)).fetchone()
        if not item or item["state"] != "accepted":
            raise Error("Export refused: every source image needs a final accepted revision")
        manual = [e for e in events if e["kind"] == "manual_adjudication" and e["data"].get("key") == item["key"]]
        assisted = [e for e in events if e["kind"] == "assisted_adjudication" and e["data"].get("key") == item["key"]]
        human_proof = None
        assisted_proof = None
        if item["decision"] in {"assisted_accept", "assisted_correct"}:
            from .assisted_review import validate_assisted_acceptance
            if not assisted:
                raise Error("Export refused: assisted acceptance lacks bound evidence")
            manifest = Path(manifest_path) if manifest_path else ROOT.parent / "data/main_manifest.csv"
            try:
                assisted_proof = validate_assisted_acceptance(item["key"], json.loads(item["boxes"]), item["decision"], assisted[-1], events, manifest, manifest.resolve().parent.parent)
            except (ValueError, OSError, KeyError, TypeError) as error:
                raise Error("Export refused: " + str(error)) from None
        if item["decision"] in {"manual_accept", "manual_correct"}:
            from .human_review import validate_human_acceptance
            if not manual:
                raise Error("Export refused: human acceptance lacks a received response")
            manifest = Path(manifest_path) if manifest_path else ROOT.parent / "data/main_manifest.csv"
            try:
                human_proof = validate_human_acceptance(item["key"], json.loads(item["boxes"]), item["decision"], manual[-1], events, manifest, manifest.resolve().parent.parent)
            except (ValueError, OSError, KeyError, TypeError) as error:
                raise Error("Export refused: " + str(error)) from None
        all_votes = [dict(v) for v in state.db.execute('SELECT * FROM votes WHERE item_key=?', (item['key'],))]
        final_proof = human_proof or assisted_proof
        valid_votes = [v for v in all_votes if not state.db.execute('SELECT 1 FROM qc_blocks WHERE user_id=?', (v['worker'],)).fetchone()] if final_proof else effective_votes(state, item)
        replacement = None if final_proof else replacement_event(state, item)
        if not final_proof and replacement and (len(valid_votes) != 2 or any(v['decision'] != 'accept' for v in valid_votes)):
            raise Error('Export refused: replacement lacks two valid independent accepts')
        invalid_votes = [v for v in all_votes if v not in valid_votes]
        provenance = {"item_key": item["key"], "bbox_assignment_id": item["assignment_id"], "author_user_id": item["author"], "decision": item["decision"], "review_votes": [] if final_proof else valid_votes, "invalidated_review_votes": invalid_votes, "replacement_events": [e for e in events if e['kind'] in {'review_replacement_enqueued', 'review_replacement_completed'} and e['data'].get('key') == item['key']], "manual_adjudications": manual}
        if human_proof:
            provenance.update(historical_review_votes=valid_votes, human_review_acceptance=human_proof)
        if assisted_proof:
            provenance.update(historical_review_votes=valid_votes, assisted_adjudications=assisted, assisted_review_acceptance=assisted_proof, independent_human_verification=False)
        result.append({"pid": source["pid"], "boxes": contest_boxes(json.loads(item["boxes"])), "provenance": provenance})
    if len(result) != state.config["expected_images"]:
        raise Error("Export source count differs from configured dataset")
    annotations = None
    if jsonl_output:
        if len(result) != 400 or any(not r["pid"].isdigit() for r in result):
            raise Error("Model-comparison JSONL requires exactly400 numeric photo IDs")
        annotations = [{"photo_id": int(r["pid"]), "boxes": r["boxes"], "error": None} for r in result]
        if len({r["photo_id"] for r in annotations}) != 400:
            raise Error("Duplicate numeric photo IDs in export")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    audit_path = path.parent / "audit_events.json"
    raw_path = path.parent / "raw_assignments.jsonl"
    audit_path.write_text(json.dumps(events, ensure_ascii=False, indent=2) + "\n")
    assignments = [dict(r, body=json.loads(r["body"])) for r in state.db.execute("SELECT * FROM assignments ORDER BY id")]
    raw_path.write_text("".join(encode(r) + "\n" for r in assignments))
    if annotations is not None:
        jsonl_output = Path(jsonl_output)
        jsonl_output.parent.mkdir(parents=True, exist_ok=True)
        jsonl_output.write_text("".join(encode(r) + "\n" for r in annotations))
    return {"images": len(result), "path": str(path), "jsonl": str(jsonl_output) if jsonl_output else None, "audit_events": str(audit_path), "raw_assignments": str(raw_path)}
