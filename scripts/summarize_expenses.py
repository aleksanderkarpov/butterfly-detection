import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crowd.workflow import money

ROLES = ("bbox_exam", "review_exam", "bbox", "review")
STATUSES = ("ACCEPTED", "SUBMITTED", "ACTIVE", "REJECTED", "SKIPPED", "EXPIRED")
FINANCIAL = {"ACCEPTED", "SUBMITTED", "ACTIVE"}


def utcnow():
    return datetime.now(timezone.utc)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rub(kopecks):
    return format(Decimal(kopecks) / 100, ".2f")


def amount(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing or invalid monetary amount")
    value = Decimal(str(value))
    if not value.is_finite() or value < 0 or value * 100 != (value * 100).to_integral_value():
        raise ValueError("Money must be finite, nonnegative and in whole kopecks")
    return value


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Explicit timezone-aware timestamp required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timestamp must include its timezone")
    return result.astimezone(timezone.utc)


def read_json(path):
    raw = path.read_bytes()
    provenance = {"path": str(path.resolve()), "sha256": digest(raw)}
    if path.resolve().is_relative_to(ROOT.resolve()):
        provenance["project_relative_path"] = path.resolve().relative_to(ROOT.resolve()).as_posix()
    return decode(raw), provenance


def read_database(path):
    started = utcnow().isoformat()
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        assignments = [
            dict(row, body=decode(row["body"]))
            for row in connection.execute("SELECT id,role,body FROM assignments ORDER BY id")
        ]
        outbox = [
            dict(row, payload=decode(row["payload"]))
            for row in connection.execute("SELECT key,role,status,reserved,payload FROM outbox ORDER BY key")
        ]
        resources = {
            row["key"].removesuffix("_pool"): str(row["id"])
            for row in connection.execute("SELECT key,id FROM resources WHERE status='complete'")
            if row["key"] in {role + "_pool" for role in ROLES} and row["id"]
        }
        event = connection.execute("SELECT id,at,kind FROM events ORDER BY id DESC LIMIT 1").fetchone()
        event = dict(event) if event else None
        snapshot = {"assignments": assignments, "outbox": outbox, "pool_ids": resources, "last_event": event}
        provenance = {
            "kind": "sqlite_readonly_transaction",
            "path": str(path.resolve()),
            "read_started_at_utc": started,
            "read_completed_at_utc": utcnow().isoformat(),
            "logical_snapshot_sha256": digest(canonical(snapshot)),
            "last_event": event,
            "remote_freshness_verified": False,
        }
        return assignments, outbox, resources, provenance
    finally:
        connection.rollback()
        connection.close()


def read_assignments(path):
    raw = path.read_bytes()
    rows = [decode(line) for line in raw.splitlines() if line.strip()]
    return rows, {
        "kind": "raw_assignments_jsonl",
        "path": str(path.resolve()),
        "sha256": digest(raw),
        "read_completed_at_utc": utcnow().isoformat(),
        "remote_freshness_verified": False,
    }


def normalize_assignments(rows, commission):
    unique = {}
    repeats = 0
    for row in rows:
        if not isinstance(row, dict) or row.get("role") not in ROLES or not isinstance(row.get("body"), dict):
            raise ValueError("Expected raw assignments with role and body")
        body = row["body"]
        if type(row.get("id")) not in (str, int) or type(body.get("id")) not in (str, int):
            raise ValueError("Assignment ID must be a string or integer")
        ident = str(row.get("id", ""))
        if not ident or ident != str(body.get("id", "")):
            raise ValueError("Assignment ID missing or differs from body")
        fingerprint = canonical({"role": row["role"], "body": body})
        if ident in unique:
            if unique[ident][0] != fingerprint:
                raise ValueError("Conflicting snapshots of the same assignment; reconcile before accounting")
            repeats += 1
            continue
        status = body.get("status")
        if status not in STATUSES:
            raise ValueError("Unsupported assignment status")
        if type(body.get("pool_id")) not in (str, int):
            raise ValueError("Assignment pool ID must be a string or integer")
        pool = str(body.get("pool_id", ""))
        if not pool:
            raise ValueError("Assignment pool ID is missing")
        reward = amount(body.get("reward"))
        reward_k = money(reward)
        gross_k = money(reward * (1 + commission / 100))
        tasks = body.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Task evidence is required to distinguish control pages")
        keys = []
        for task in tasks:
            inputs = task.get("input_values") if isinstance(task, dict) else None
            key = inputs.get("task_key") if isinstance(inputs, dict) else None
            if not isinstance(key, str) or not key:
                raise ValueError("Task key missing from assignment evidence")
            keys.append(key)
        flags = [key.startswith("control:review:") for key in keys]
        if any(flags) and (row["role"] != "review" or not all(flags)):
            raise ValueError("Mixed control/regular assignment cannot be allocated without inventing a split")
        item = {
            "id": ident,
            "role": row["role"],
            "pool_id": pool,
            "status": status,
            "task_suite_id": str(body.get("task_suite_id", "")),
            "task_keys": keys,
            "reward_rub": format(reward, ".2f"),
            "reward_kopecks": reward_k,
            "commission_kopecks": gross_k - reward_k,
            "gross_kopecks": gross_k,
            "is_review_control": bool(flags and all(flags)),
        }
        unique[ident] = (fingerprint, item)
    return [unique[key][1] for key in sorted(unique)], repeats


def financial_digest(items):
    return digest(
        canonical(
            [
                {
                    key: item[key]
                    for key in (
                        "id",
                        "role",
                        "pool_id",
                        "status",
                        "task_suite_id",
                        "task_keys",
                        "reward_rub",
                        "is_review_control",
                    )
                }
                for item in items
            ]
        )
    )


def total(items):
    items = list(items)
    return {
        "assignment_count": len(items),
        "task_count": sum(len(item["task_keys"]) for item in items),
        "reward_rub": rub(sum(item["reward_kopecks"] for item in items)),
        "commission_rub": rub(sum(item["commission_kopecks"] for item in items)),
        "gross_rub": rub(sum(item["gross_kopecks"] for item in items)),
    }


def statuses(items):
    result = {}
    for status in STATUSES:
        selected = [item for item in items if item["status"] == status]
        value = total(selected if status in FINANCIAL else [])
        value.update(
            assignment_count=len(selected),
            task_count=sum(len(item["task_keys"]) for item in selected),
            treatment={
                "ACCEPTED": "accepted_for_payment_not_independent_debit_proof",
                "SUBMITTED": "pending_review_obligation",
                "ACTIVE": "potential_obligation",
            }.get(status, "no_accepted_payment_or_current_assignment_obligation"),
        )
        result[status] = value
    return result


def outbox_accounting(rows, items, config):
    if rows is None:
        return {
            "available": False,
            "total_committed_upper_rub": None,
            "unissued_capacity_upper_rub": None,
            "note": "Outbox evidence not supplied; no reserve estimate inferred",
        }, ["outbox_evidence_missing"]
    known = set()
    by_status = {}
    bound = 0
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("role") not in ROLES
            or not row.get("key")
            or row["key"] in known
        ):
            raise ValueError("Invalid or duplicate outbox row")
        known.add(row["key"])
        if (
            row.get("status") not in {"planned", "pending", "unknown", "complete"}
            or type(row.get("reserved")) is not int
            or row["reserved"] < 0
        ):
            raise ValueError("Invalid outbox status or reservation")
        payload = decode(row["payload"]) if isinstance(row.get("payload"), str) else row.get("payload")
        if not isinstance(payload, list):
            raise ValueError("Outbox payload evidence missing")
        role = row["role"]
        reward = amount(config["exam_reward_rub"] if role.endswith("_exam") else config[role + "_reward_rub"])
        slots = []
        for suite in payload:
            overlap = suite.get("overlap") if isinstance(suite, dict) else None
            if type(overlap) is not int or overlap <= 0:
                raise ValueError("Outbox overlap must be a positive integer")
            slots.append(overlap)
        expected = sum(slots) * money(reward * (1 + Decimal(str(config["commission_pct"])) / 100))
        if expected != row["reserved"]:
            raise ValueError("Outbox reserve disagrees with configured per-assignment rounding")
        value = by_status.setdefault(row["status"], {"outbox_rows": 0, "reserved_kopecks": 0})
        value["outbox_rows"] += 1
        value["reserved_kopecks"] += row["reserved"]
        bound += row["reserved"]
    assigned = sum(item["gross_kopecks"] for item in items if item["status"] in FINANCIAL)
    unconfirmed = sum(value["reserved_kopecks"] for key, value in by_status.items() if key != "complete")
    blockers = []
    if assigned > bound:
        blockers.append("observed_assignments_exceed_outbox_bound")
    if Decimal(bound) / 100 > amount(config["budget_cap_rub"]):
        blockers.append("outbox_reserve_exceeds_authorized_budget")
    if any(key != "complete" and value["outbox_rows"] for key, value in by_status.items()):
        blockers.append("unconfirmed_outbox_uploads")
    return {
        "available": True,
        "total_committed_upper_rub": rub(bound),
        "not_confirmed_uploaded_upper_rub": rub(unconfirmed),
        "unissued_capacity_upper_rub": rub(max(0, bound - assigned)),
        "by_status": {
            key: {"outbox_rows": value["outbox_rows"], "gross_upper_rub": rub(value["reserved_kopecks"])}
            for key, value in sorted(by_status.items())
        },
        "nonadditive_with_assignment_amounts": True,
        "note": "Reserve is a bound for all pages/overlaps, including already paid work. Residual is max(bound minus ACCEPTED/SUBMITTED/ACTIVE,0), not an exact remaining task count, actual expense or additional charge; expired/skipped attempts may be reissued.",
    }, blockers


def remote_readiness(remote, items, pool_ids, generated, max_age):
    if remote is None:
        return ["fresh_remote_snapshot_missing"]
    if not isinstance(remote, dict):
        return ["remote_snapshot_invalid"]
    problems = []
    try:
        requested = timestamp(remote.get("requested_at_utc"))
        completed = timestamp(remote.get("completed_at_utc"))
        if (
            completed < requested
            or (generated - requested).total_seconds() > max_age
            or (completed - generated).total_seconds() > 5
        ):
            problems.append("remote_snapshot_not_fresh")
    except (ValueError, TypeError):
        problems.append("remote_snapshot_timestamps_missing_or_invalid")
    if remote.get("source") != "yandex_tasks_api" or remote.get("assignments_complete") is not True:
        problems.append("remote_all_assignments_request_not_confirmed")
    if remote.get("financial_snapshot_sha256") != financial_digest(items):
        problems.append("remote_financial_snapshot_hash_mismatch")
    pools = remote.get("pools")
    if (
        not isinstance(pools, list)
        or len(pools) != 4
        or any(not isinstance(pool, dict) for pool in pools)
        or {pool.get("role") for pool in pools} != set(ROLES)
        or len({str(pool.get("id", "")) for pool in pools}) != 4
    ):
        return problems + ["remote_snapshot_requires_exactly_four_distinct_role_pools"]
    for pool in pools:
        role = pool["role"]
        ident = str(pool.get("id", ""))
        if not ident or pool.get("status") != "CLOSED":
            problems.append("remote_pool_not_closed:" + role)
        if pool.get("identity_matches") is not True:
            problems.append("remote_pool_identity_not_verified:" + role)
        local_ids = {item["pool_id"] for item in items if item["role"] == role}
        if local_ids - {ident} or role in pool_ids and pool_ids[role] != ident:
            problems.append("remote_pool_id_mismatch:" + role)
        counts = pool.get("assignment_status_counts")
        if not isinstance(counts, dict) or any(
            key not in STATUSES or type(value) is not int or value < 0 for key, value in counts.items()
        ):
            problems.append("remote_status_counts_invalid:" + role)
            continue
        if any(counts.get(status, 0) for status in ("ACTIVE", "SUBMITTED")):
            problems.append("remote_assignments_still_active_or_submitted:" + role)
        expected = Counter(item["status"] for item in items if item["role"] == role)
        if Counter({key: value for key, value in counts.items() if value}) != expected or pool.get(
            "assignment_count"
        ) != sum(counts.values()):
            problems.append("remote_assignment_counts_differ:" + role)
    return problems


def reconciliation_readiness(reconciliation, remote, remote_sha, items, accepted, evidence_root, generated):
    if reconciliation is None:
        return ["root_remote_reconciliation_missing"]
    if not isinstance(reconciliation, dict):
        return ["remote_reconciliation_invalid"]
    problems = []
    if (
        reconciliation.get("template_not_final")
        or reconciliation.get("confirmed") is not True
        or reconciliation.get("method") != "remote_platform_reconciliation"
        or not str(reconciliation.get("reviewer", "")).strip()
    ):
        problems.append("remote_reconciliation_not_explicitly_confirmed")
    if (
        not isinstance(remote_sha, str)
        or len(remote_sha) != 64
        or any(char not in "0123456789abcdef" for char in remote_sha)
    ):
        problems.append("remote_snapshot_source_hash_missing_or_invalid")
    if (
        reconciliation.get("currency") != "RUB"
        or reconciliation.get("financial_snapshot_sha256") != financial_digest(items)
        or reconciliation.get("remote_snapshot_sha256") != remote_sha
    ):
        problems.append("reconciliation_binding_mismatch")
    try:
        if amount(reconciliation.get("confirmed_total_spent_rub")) != Decimal(accepted["gross_rub"]):
            problems.append("reconciled_debits_differ_from_assignment_accounting")
        reconciled_at = timestamp(reconciliation.get("reconciled_at"))
        if not isinstance(remote, dict) or reconciled_at < timestamp(remote.get("completed_at_utc")):
            problems.append("reconciliation_precedes_remote_snapshot")
        if (reconciled_at - generated).total_seconds() > 5:
            problems.append("reconciliation_timestamp_is_in_future")
    except (ValueError, TypeError, ArithmeticError):
        problems.append("reconciliation_amount_or_time_invalid")
    evidence = reconciliation.get("evidence_files")
    if not isinstance(evidence, list) or not evidence:
        problems.append("remote_reconciliation_evidence_missing")
    else:
        for item in evidence:
            try:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not item["path"]:
                    raise ValueError("Invalid evidence reference")
                path = evidence_root / item["path"]
                if digest(path.read_bytes()) != item.get("sha256"):
                    problems.append("remote_reconciliation_evidence_hash_mismatch")
            except (OSError, KeyError, TypeError, ValueError):
                problems.append("remote_reconciliation_evidence_unreadable")
    return problems


def build_report(
    rows,
    outbox,
    config,
    pool_ids=None,
    source=None,
    remote=None,
    remote_source=None,
    reconciliation=None,
    reconciliation_source=None,
    evidence_root=Path("."),
    mode="draft",
    generated=None,
    max_age=300,
):
    generated = generated or utcnow()
    commission = Decimal(str(config["commission_pct"]))
    if commission != Decimal(40):
        raise ValueError("This course report requires the confirmed 40 percent commission")
    if mode not in {"draft", "final"} or not 1 <= max_age <= 3600:
        raise ValueError("Invalid mode or remote snapshot freshness limit")
    items, duplicates = normalize_assignments(rows, commission)
    accepted = total(item for item in items if item["status"] == "ACCEPTED")
    obligations = total(item for item in items if item["status"] in {"ACTIVE", "SUBMITTED"})
    controls = [item for item in items if item["is_review_control"]]
    reserves, blockers = outbox_accounting(outbox, items, config)
    blockers += remote_readiness(remote, items, pool_ids or {}, generated, max_age)
    blockers += reconciliation_readiness(
        reconciliation, remote, (remote_source or {}).get("sha256"), items, accepted, evidence_root, generated
    )
    if obligations["assignment_count"]:
        blockers.append("local_assignments_still_active_or_submitted")
    cap = amount(config["budget_cap_rub"])
    if Decimal(accepted["gross_rub"]) > cap or cap > Decimal(850):
        blockers.append("authorized_budget_exceeded")
    categories = []
    for role in ROLES:
        bucket = total(
            item
            for item in items
            if item["role"] == role and item["status"] == "ACCEPTED" and not item["is_review_control"]
        )
        categories.append({"category": role, **bucket})
    categories.append(
        {
            "category": "corrections_and_controls",
            **total(item for item in controls if item["status"] == "ACCEPTED"),
            "scope": "Only standalone review controls, removed from additive review category. Ordinary correction/rework assignments remain in their bbox/review role.",
        }
    )
    if sum(Decimal(row["gross_rub"]) for row in categories) != Decimal(accepted["gross_rub"]):
        raise ValueError("Internal accounting categories do not partition accepted assignments")
    eligible = not blockers
    final = mode == "final" and eligible
    return {
        "schema_version": 1,
        "kind": "hw5_expense_accounting",
        "generated_at_utc": generated.isoformat(),
        "mode": mode,
        "template_not_final": not final,
        "status": "final_remote_reconciled" if final else "preliminary_acceptance_accounting",
        "currency": "RUB",
        "commission_pct": "40",
        "rounding": "Per unique assignment: workflow.money(reward * Decimal('1.40')); commission = rounded gross minus exact reward in kopecks. Task/image count does not multiply page reward.",
        "accepted_for_payment": accepted,
        "actual_debits_verified": final,
        "total_spent_rub": accepted["gross_rub"] if final else None,
        "outstanding_obligations_rub": obligations["gross_rub"],
        "obligations": {
            "total": obligations,
            "submitted": total(item for item in items if item["status"] == "SUBMITTED"),
            "active": total(item for item in items if item["status"] == "ACTIVE"),
        },
        "by_role": {role: statuses([item for item in items if item["role"] == role]) for role in ROLES},
        "review_controls": {
            "subset_of": "by_role.review",
            "nonadditive": True,
            "statuses": statuses(controls),
        },
        "categories": categories,
        "categories_basis": "Accepted-for-payment allocations, not independent proof of actual debit until final remote reconciliation; each assignment appears in one additive category only.",
        "outbox_reserve": reserves,
        "assignment_count": len(items),
        "identical_duplicate_rows_ignored": duplicates,
        "financial_snapshot_sha256": financial_digest(items),
        "provenance": {
            "assignments_source": source,
            "remote_snapshot": remote_source,
            "reconciliation": reconciliation_source,
            "workflow_money_source_sha256": digest((ROOT / "crowd/workflow.py").read_bytes()),
            "pool_ids_from_journal": pool_ids or {},
            "no_api_calls": True,
            "database_modified": False,
        },
        "reconciled_at": reconciliation.get("reconciled_at") if final else None,
        "evidence": reconciliation.get("evidence_files") if final else None,
        "final_readiness": {
            "eligible_after_reconciliation": eligible,
            "ready": final,
            "maximum_remote_snapshot_age_seconds": max_age,
            "blockers": sorted(set(blockers)),
        },
        "limitations": [
            "ACCEPTED proves acceptance for payment in this input snapshot; it alone is not independent proof of actual account debit.",
            "Payment event counts are not used as amounts or assignment counts.",
            "Unused outbox reserve is an upper bound and is not added to actual expenses or assignment obligations.",
            "Draft mode never reports total_spent_rub or claims final readiness, even if supporting evidence is supplied.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", type=Path)
    source.add_argument("--assignments", type=Path)
    parser.add_argument("--outbox", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "crowd/config.json")
    parser.add_argument("--remote-snapshot", type=Path)
    parser.add_argument("--reconciliation", type=Path)
    parser.add_argument("--mode", choices=("draft", "final"), default="draft")
    parser.add_argument("--max-snapshot-age-seconds", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = [
            path.resolve()
            for path in (
                args.db,
                args.assignments,
                args.outbox,
                args.config,
                args.remote_snapshot,
                args.reconciliation,
            )
            if path
        ]
        if args.output.resolve() in inputs or args.output.exists():
            raise ValueError("Choose a new output path; inputs and existing reports are never overwritten")
        if args.db and args.outbox:
            raise ValueError("Database mode reads its own outbox in the same transaction")
        config, config_source = read_json(args.config)
        if args.db:
            rows, outbox, pools, provenance = read_database(args.db)
        else:
            rows, provenance = read_assignments(args.assignments)
            outbox, pools = None, {}
            if args.outbox:
                outbox, outbox_source = read_json(args.outbox)
                provenance["outbox_source"] = outbox_source
        remote, remote_source = read_json(args.remote_snapshot) if args.remote_snapshot else (None, None)
        reconciliation, reconciliation_source = (
            read_json(args.reconciliation) if args.reconciliation else (None, None)
        )
        report = build_report(
            rows,
            outbox,
            config,
            pools,
            provenance,
            remote,
            remote_source,
            reconciliation,
            reconciliation_source,
            args.reconciliation.parent if args.reconciliation else Path("."),
            args.mode,
            max_age=args.max_snapshot_age_seconds,
        )
        report["provenance"]["config"] = config_source
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(
            json.dumps(
                {
                    "path": str(args.output),
                    "status": report["status"],
                    "accepted_for_payment_rub": report["accepted_for_payment"]["gross_rub"],
                    "total_spent_rub": report["total_spent_rub"],
                    "outstanding_obligations_rub": report["outstanding_obligations_rub"],
                    "final_ready": report["final_readiness"]["ready"],
                    "blockers": report["final_readiness"]["blockers"],
                },
                ensure_ascii=False,
            )
        )
        return 2 if args.mode == "final" and not report["final_readiness"]["ready"] else 0
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
