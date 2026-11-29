import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("summarize_expenses", ROOT / "scripts/summarize_expenses.py")
expenses = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(expenses)
NOW = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)
CONFIG = {
    "commission_pct": "40",
    "budget_cap_rub": "850.00",
    "exam_reward_rub": "0.50",
    "bbox_reward_rub": "0.75",
    "review_reward_rub": "0.60",
}
POOLS = {role: str(index + 10) for index, role in enumerate(expenses.ROLES)}


def assignment(ident, role="review", status="ACCEPTED", reward=None, keys=None):
    reward = (
        reward
        if reward is not None
        else CONFIG["exam_reward_rub" if role.endswith("_exam") else role + "_reward_rub"]
    )
    keys = keys if keys is not None else [role + ":photo:" + ident]
    return {
        "id": ident,
        "role": role,
        "body": {
            "id": ident,
            "status": status,
            "pool_id": POOLS[role],
            "task_suite_id": "suite-" + ident,
            "reward": reward,
            "tasks": [{"input_values": {"task_key": key}} for key in keys],
        },
    }


def outbox(role="review", count=10, state="complete", config=CONFIG):
    reward = config["exam_reward_rub" if role.endswith("_exam") else role + "_reward_rub"]
    return [
        {
            "key": "box-" + role,
            "role": role,
            "status": state,
            "reserved": count * expenses.money(Decimal(reward) * Decimal("1.40")),
            "payload": [{"overlap": count}],
        }
    ]


class ExpenseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def report(self, rows, reservations=None, **kwargs):
        return expenses.build_report(
            rows,
            reservations if reservations is not None else outbox(),
            CONFIG,
            pool_ids=POOLS,
            generated=NOW,
            **kwargs
        )

    def evidence(self, rows):
        items, _ = expenses.normalize_assignments(rows, Decimal(40))
        remote = {
            "source": "yandex_tasks_api",
            "requested_at_utc": (NOW - timedelta(seconds=20)).isoformat(),
            "completed_at_utc": (NOW - timedelta(seconds=10)).isoformat(),
            "assignments_complete": True,
            "financial_snapshot_sha256": expenses.financial_digest(items),
            "pools": [],
        }
        for role in expenses.ROLES:
            counts = dict(expenses.Counter(item["status"] for item in items if item["role"] == role))
            remote["pools"].append(
                {
                    "role": role,
                    "id": POOLS[role],
                    "status": "CLOSED",
                    "identity_matches": True,
                    "assignment_status_counts": counts,
                    "assignment_count": sum(counts.values()),
                }
            )
        remote_source = {"path": "remote.json", "sha256": expenses.digest(expenses.canonical(remote))}
        evidence = self.path / "platform_evidence.json"
        evidence.write_text('{"fixture":true}')
        accepted = expenses.total(item for item in items if item["status"] == "ACCEPTED")
        reconciliation = {
            "template_not_final": False,
            "confirmed": True,
            "method": "remote_platform_reconciliation",
            "reviewer": "test_fixture_only",
            "currency": "RUB",
            "financial_snapshot_sha256": expenses.financial_digest(items),
            "remote_snapshot_sha256": remote_source["sha256"],
            "confirmed_total_spent_rub": accepted["gross_rub"],
            "reconciled_at": NOW.isoformat(),
            "evidence_files": [{"path": evidence.name, "sha256": expenses.digest(evidence.read_bytes())}],
        }
        return {
            "remote": remote,
            "remote_source": remote_source,
            "reconciliation": reconciliation,
            "evidence_root": self.path,
        }

    def test_review_page_paid_once_controls_subset_and_disjoint_categories(self):
        rows = [
            assignment("main", keys=["review:bbox:1:1", "review:bbox:2:1", "review:bbox:3:1"]),
            assignment("control", keys=["control:review:u:1"]),
        ]
        report = self.report(rows)
        self.assertEqual(
            report["accepted_for_payment"],
            {
                "assignment_count": 2,
                "task_count": 4,
                "reward_rub": "1.20",
                "commission_rub": "0.48",
                "gross_rub": "1.68",
            },
        )
        self.assertEqual(report["by_role"]["review"]["ACCEPTED"]["gross_rub"], "1.68")
        self.assertEqual(report["review_controls"]["statuses"]["ACCEPTED"]["gross_rub"], "0.84")
        categories = {row["category"]: row for row in report["categories"]}
        self.assertEqual(categories["review"]["gross_rub"], "0.84")
        self.assertEqual(categories["corrections_and_controls"]["gross_rub"], "0.84")
        self.assertEqual(sum(Decimal(row["gross_rub"]) for row in categories.values()), Decimal("1.68"))

    def test_per_assignment_fee_ceil_differs_from_aggregate_rounding(self):
        config = {**CONFIG, "review_reward_rub": "0.51"}
        rows = [assignment("a", reward="0.51"), assignment("b", reward="0.51")]
        report = expenses.build_report(rows, outbox(config=config), config, generated=NOW)
        self.assertEqual(report["accepted_for_payment"]["gross_rub"], "1.44")
        self.assertEqual(report["accepted_for_payment"]["commission_rub"], "0.42")
        self.assertEqual(expenses.money(Decimal("1.02") * Decimal("1.4")), 143)

    def test_duplicate_assignment_deduplicated_but_rework_paid_separately(self):
        original = assignment("original", "bbox", keys=["bbox:1:1"])
        rework = assignment("rework", "bbox", keys=["bbox:1:2"])
        report = self.report([original, deepcopy(original), rework], outbox("bbox"))
        self.assertEqual(report["assignment_count"], 2)
        self.assertEqual(report["identical_duplicate_rows_ignored"], 1)
        self.assertEqual(report["accepted_for_payment"]["gross_rub"], "2.10")
        conflict = deepcopy(original)
        conflict["body"]["status"] = "SUBMITTED"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.report([original, conflict])

    def test_statuses_do_not_conflate_acceptance_obligations_and_nonpayment(self):
        rows = [assignment(status, status=status) for status in expenses.STATUSES]
        report = self.report(rows)
        self.assertEqual(report["accepted_for_payment"]["gross_rub"], "0.84")
        self.assertEqual(report["outstanding_obligations_rub"], "1.68")
        self.assertEqual(report["obligations"]["submitted"]["gross_rub"], "0.84")
        self.assertEqual(report["obligations"]["active"]["gross_rub"], "0.84")
        for status in ("REJECTED", "SKIPPED", "EXPIRED"):
            self.assertEqual(report["by_role"]["review"][status]["assignment_count"], 1)
            self.assertEqual(report["by_role"]["review"][status]["gross_rub"], "0.00")
        self.assertIsNone(report["total_spent_rub"])
        self.assertFalse(report["actual_debits_verified"])

    def test_reserve_is_nonadditive_and_residual_is_not_expense(self):
        report = self.report([assignment("a"), assignment("b", status="ACTIVE")], outbox(count=3))
        self.assertEqual(report["outbox_reserve"]["total_committed_upper_rub"], "2.52")
        self.assertEqual(report["outbox_reserve"]["unissued_capacity_upper_rub"], "0.84")
        self.assertEqual(report["accepted_for_payment"]["gross_rub"], "0.84")
        self.assertTrue(report["outbox_reserve"]["nonadditive_with_assignment_amounts"])
        missing = expenses.build_report([], None, CONFIG, generated=NOW)
        self.assertIsNone(missing["outbox_reserve"]["total_committed_upper_rub"])
        self.assertIn("outbox_evidence_missing", missing["final_readiness"]["blockers"])
        bad = outbox()
        bad[0]["reserved"] += 1
        with self.assertRaisesRegex(ValueError, "rounding"):
            self.report([], bad)
        overbudget = self.report([], outbox(count=1100))
        self.assertIn("outbox_reserve_exceeds_authorized_budget", overbudget["final_readiness"]["blockers"])

    def test_final_requires_fresh_closed_complete_remote_and_reconciliation(self):
        rows = [assignment("a")]
        evidence = self.evidence(rows)
        final = self.report(rows, mode="final", **evidence)
        self.assertTrue(final["final_readiness"]["ready"])
        self.assertEqual(final["total_spent_rub"], "0.84")
        self.assertFalse(final["template_not_final"])
        self.assertEqual(
            sum(Decimal(row["reward_rub"]) + Decimal(row["commission_rub"]) for row in final["categories"]),
            Decimal(final["total_spent_rub"]),
        )
        draft = self.report(rows, **evidence)
        self.assertFalse(draft["final_readiness"]["ready"])
        self.assertTrue(draft["template_not_final"])
        self.assertIsNone(draft["total_spent_rub"])
        for field in ("remote", "reconciliation"):
            invalid = {**evidence, field: None}
            self.assertFalse(self.report(rows, mode="final", **invalid)["final_readiness"]["ready"])

    def test_final_rejects_stale_snapshot_counts_hash_open_pool_and_bad_evidence(self):
        rows = [assignment("a")]
        cases = []
        evidence = self.evidence(rows)
        evidence["remote"]["requested_at_utc"] = (NOW - timedelta(seconds=301)).isoformat()
        cases.append(evidence)
        evidence = self.evidence(rows)
        evidence["remote"]["pools"][-1]["assignment_count"] += 1
        cases.append(evidence)
        evidence = self.evidence(rows)
        evidence["remote"]["financial_snapshot_sha256"] = "wrong"
        cases.append(evidence)
        evidence = self.evidence(rows)
        evidence["remote"]["pools"][0]["status"] = "OPEN"
        cases.append(evidence)
        evidence = self.evidence(rows)
        evidence["reconciliation"]["evidence_files"][0]["sha256"] = "wrong"
        cases.append(evidence)
        for evidence in cases:
            with self.subTest(evidence=evidence):
                report = self.report(rows, mode="final", **evidence)
                self.assertFalse(report["final_readiness"]["ready"])
                self.assertIsNone(report["total_spent_rub"])

    def test_active_submitted_block_even_with_reconciliation(self):
        for status in ("ACTIVE", "SUBMITTED"):
            rows = [assignment("a", status=status)]
            report = self.report(rows, mode="final", **self.evidence(rows))
            self.assertFalse(report["final_readiness"]["ready"])
            self.assertIn(
                "local_assignments_still_active_or_submitted", report["final_readiness"]["blockers"]
            )

    def test_invalid_evidence_fails_closed(self):
        rows = [assignment("a")]
        for remote, reconciliation in (([], {}), ({"pools": [1, 2, 3, 4]}, [])):
            report = self.report(rows, remote=remote, reconciliation=reconciliation, mode="final")
            self.assertFalse(report["final_readiness"]["ready"])
        evidence = self.evidence(rows)
        evidence["reconciliation"]["evidence_files"] = [None]
        self.assertFalse(self.report(rows, mode="final", **evidence)["final_readiness"]["ready"])
        evidence = self.evidence(rows)
        evidence["remote_source"] = None
        evidence["reconciliation"]["remote_snapshot_sha256"] = None
        self.assertFalse(self.report(rows, mode="final", **evidence)["final_readiness"]["ready"])

    def test_invalid_money_duplicate_keys_and_mixed_controls_are_rejected(self):
        for value in (None, True, "NaN", "Infinity", "-1", "0.001"):
            with self.subTest(value=value), self.assertRaises((ValueError, ArithmeticError)):
                self.report([assignment("a", reward=value)]) if value is not None else expenses.amount(value)
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            expenses.decode('{"id":1,"id":2}')
        with self.assertRaisesRegex(ValueError, "Mixed control"):
            self.report([assignment("a", keys=["control:review:1", "review:bbox:1:1"])])
        bad = assignment("bad")
        bad["body"]["tasks"][0]["input_values"] = []
        with self.assertRaisesRegex(ValueError, "Task key missing"):
            self.report([bad])

    def test_database_read_has_consistent_snapshot_and_no_mutation(self):
        db = self.path / "state.sqlite"
        row = assignment("a")
        reservation = outbox()[0]
        connection = sqlite3.connect(db)
        connection.executescript(
            "CREATE TABLE assignments(id TEXT PRIMARY KEY,role TEXT,body TEXT);CREATE TABLE outbox(key TEXT,role TEXT,status TEXT,reserved INTEGER,payload TEXT);CREATE TABLE resources(key TEXT,id TEXT,status TEXT);CREATE TABLE events(id INTEGER PRIMARY KEY,at TEXT,kind TEXT);"
        )
        connection.execute(
            "INSERT INTO assignments VALUES(?,?,?)", (row["id"], row["role"], json.dumps(row["body"]))
        )
        connection.execute(
            "INSERT INTO outbox VALUES(?,?,?,?,?)",
            (
                reservation["key"],
                reservation["role"],
                reservation["status"],
                reservation["reserved"],
                json.dumps(reservation["payload"]),
            ),
        )
        connection.executemany(
            "INSERT INTO resources VALUES(?,?,'complete')",
            [(role + "_pool", ident) for role, ident in POOLS.items()],
        )
        connection.execute("INSERT INTO events VALUES(1,?,'fixture')", (NOW.isoformat(),))
        connection.commit()
        connection.close()
        before = db.read_bytes()
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("Network forbidden")):
            rows, reservations, pools, provenance = expenses.read_database(db)
        self.assertEqual(before, db.read_bytes())
        self.assertEqual(rows, [row])
        self.assertEqual(reservations, [reservation])
        self.assertEqual(pools, POOLS)
        self.assertEqual(provenance["kind"], "sqlite_readonly_transaction")
        self.assertFalse(provenance["remote_freshness_verified"])
        self.assertEqual(len(provenance["logical_snapshot_sha256"]), 64)

    def test_cli_default_draft_and_no_overwrite(self):
        source = self.path / "raw.jsonl"
        source.write_text(json.dumps(assignment("a")) + "\n")
        config = self.path / "config.json"
        config.write_text(json.dumps(CONFIG))
        output = self.path / "report.json"
        args = [
            "summarize_expenses.py",
            "--assignments",
            str(source),
            "--config",
            str(config),
            "--output",
            str(output),
        ]
        with patch.object(sys, "argv", args), patch("builtins.print"):
            self.assertEqual(expenses.main(), 0)
        before = output.read_bytes()
        self.assertEqual(json.loads(before)["status"], "preliminary_acceptance_accounting")
        with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
            expenses.main()
        self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
