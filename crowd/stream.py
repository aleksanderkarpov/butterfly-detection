import json
import time
from datetime import datetime, timezone

from .api import Error, subset
from .replacement import item_key_from_review
from .templates import pool
from .workflow import account, digest, gold_data, sync


def pending_tasks(state, role):
    expected = {}
    for row in state.db.execute("SELECT payload FROM outbox WHERE role=? AND status='complete'", (role,)):
        for suite in json.loads(row["payload"]):
            for task in suite["tasks"]:
                key = task["input_values"]["task_key"]
                if not key.startswith("control:review:"):
                    item_key = item_key_from_review(key)
                    item = state.db.execute("SELECT state FROM items WHERE key=?", (item_key,)).fetchone()
                    if not item or item[0] != ("queued" if role == "bbox" else "in_review"):
                        continue
                expected[key] = suite["overlap"]
    occupied = {}
    for row in state.db.execute("SELECT body FROM assignments WHERE role=?", (role,)):
        assignment = json.loads(row["body"])
        if assignment.get("status") not in {"ACTIVE", "SUBMITTED", "ACCEPTED"}:
            continue
        for task in assignment.get("tasks", []):
            key = task.get("input_values", {}).get("task_key")
            occupied[key] = occupied.get(key, 0) + 1
    return sum(max(0, overlap - occupied.get(key, 0)) for key, overlap in expected.items())


def reopen_approved(client, state):
    if datetime.now(timezone.utc) >= datetime.fromisoformat(
        state.config["will_expire"].replace("Z", "+00:00")
    ):
        raise Error("Pool expiry reached; no automatic reopen")
    if not all(
        state.config.get(k) for k in ("quality_plan_verified", "offline_ui_verified", "platform_ui_verified")
    ):
        raise Error("Reopening requires the verified launch gates")
    account(client, state)
    if digest(gold_data(state)) != state.get("gold_hash"):
        raise Error("Gold changed since authorized launch")
    result = []
    for role in ("bbox", "review"):
        pool_id = state.resource(role + "_pool")
        authorization = state.get("spending_authorization_" + role)
        expected = {
            "pool_id": pool_id,
            "config_hash": state.get("config_hash"),
            "gold_hash": state.get("gold_hash"),
        }
        if authorization != expected:
            result.append({"role": role, "action": "not_authorized"})
            continue
        actual = client.request("GET", "/pools/" + pool_id)
        if not subset(pool(state, role), actual):
            raise Error("Pool settings changed after launch authorization")
        intent_key = "auto_reopen_" + role
        if actual.get("status") == "OPEN":
            state.set("observed_open_" + role, pool_id)
            if state.get(intent_key, {}).get("state") == "unknown":
                state.set(intent_key, {"state": "observed_open", "pool_id": pool_id})
            result.append({"role": role, "action": "already_open"})
            continue
        if state.get(intent_key, {}).get("state") == "unknown":
            raise Error("Reopen outcome unknown; inspect pool before retry")
        pending = pending_tasks(state, role)
        if actual.get("status") != "CLOSED" or not pending:
            result.append(
                {"role": role, "action": "no_reopen", "status": actual.get("status"), "pending": pending}
            )
            continue
        if state.get("observed_open_" + role) != pool_id:
            result.append({"role": role, "action": "first_open_requires_explicit_launch"})
            continue
        state.set(intent_key, {"state": "unknown", "pool_id": pool_id, "pending": pending})
        answer = client.request("POST", "/pools/" + pool_id + "/open")
        state.set(intent_key, {"state": "requested", "pool_id": pool_id, "response": answer})
        state.event("authorized_stream_reopen", {"role": role, "pool_id": pool_id, "pending": pending})
        result.append({"role": role, "action": "reopen_requested", "pending": pending})
    return result


def watch(client, state, apply, reopen, interval, cycles, flush):
    if reopen and not apply:
        raise Error("--reopen-approved-pools requires --apply")
    if interval < 10 or interval > 60 or cycles < 1 or cycles > 2880:
        raise Error("Watch interval must be10..60 seconds and cycles1..2880")
    for cycle in range(cycles):
        if datetime.now(timezone.utc) >= datetime.fromisoformat(
            state.config["will_expire"].replace("Z", "+00:00")
        ):
            return {"stopped": "expiry", "cycles": cycle}
        result = {"cycle": cycle + 1, "progress": sync(client, state, apply, flush)}
        if reopen:
            result["reopen"] = reopen_approved(client, state)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if cycle + 1 < cycles:
            time.sleep(interval)
    return {"stopped": "cycle_limit", "cycles": cycles}
