import json
import sqlite3

import pytest
from PIL import Image

from models.schema import sha256_file
from scripts.snapshot_annotation_audit import check_snapshot, save_snapshot, take_snapshot


def fixture(tmp_path):
    image = tmp_path / "2.jpg"
    Image.new("RGB", (8, 6), "white").save(image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"photo_id,local_path,sha256\n2,2.jpg,{sha256_file(image)}\n")
    pilot = tmp_path / "pilot.json"
    pilot.write_text("[1]\n")
    database = tmp_path / "state.sqlite"
    connection = sqlite3.connect(database)
    connection.executescript(
        "CREATE TABLE items(key TEXT PRIMARY KEY,pid TEXT,revision INTEGER,phase TEXT,state TEXT,assignment_id TEXT,author TEXT,boxes TEXT,status TEXT,decision TEXT);CREATE TABLE votes(item_key TEXT,worker TEXT,assignment_id TEXT,decision TEXT,reason TEXT);CREATE TABLE assignments(id TEXT PRIMARY KEY,role TEXT,user_id TEXT,body TEXT,processed INTEGER);CREATE TABLE events(id INTEGER PRIMARY KEY,at TEXT,kind TEXT,data TEXT);CREATE TABLE qc_blocks(user_id TEXT PRIMARY KEY,role TEXT,evidence TEXT,synced INTEGER);"
    )
    connection.execute(
        "INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?)",
        ("bbox:2:0", "2", 0, "main", "accepted", "a", "author", "[[0.1,0.2,0.8,0.9]]", "ok", "accept"),
    )
    for assignment, role, worker in (
        ("a", "bbox", "author"),
        ("r1", "review", "reviewer1"),
        ("r2", "review", "reviewer2"),
    ):
        connection.execute(
            "INSERT INTO assignments VALUES(?,?,?,?,?)",
            (assignment, role, worker, '{"status":"ACCEPTED"}', 1),
        )
    for number in (1, 2):
        connection.execute(
            "INSERT INTO votes VALUES(?,?,?,?,?)",
            ("bbox:2:0", f"reviewer{number}", f"r{number}", "accept", ""),
        )
    connection.execute("INSERT INTO events VALUES(1,'2026-11-18T12:30:00Z','review_consensus','{}')")
    connection.commit()
    connection.close()
    return database, manifest, pilot


def change(database, query, values=()):
    with sqlite3.connect(database) as connection:
        connection.execute(query, values)


def test_snapshot_is_read_only_bound_and_not_an_audit(tmp_path):
    args = fixture(tmp_path)
    database_hash = sha256_file(args[0])
    snapshot = take_snapshot(*args, [2], "assigned-agent")
    output = tmp_path / "batch"
    digest = save_snapshot(snapshot, output)
    assert sha256_file(args[0]) == database_hash
    assert sha256_file(output / "snapshot.json") == digest
    assert snapshot["items"][0]["item_key"] == "bbox:2:0"
    assert snapshot["items"][0]["source_sha256"] == sha256_file(tmp_path / "2.jpg")
    template = json.loads((output / "review_template.json").read_text())
    assert template["audited_images"] == 0 and not template["audit_performed"]
    assert template["items"][0]["verdict"] is None
    assert not ((output / "snapshot.json").stat().st_mode & 0o222)
    assert check_snapshot(output / "snapshot.json", *args)["current_bindings_match"]
    assert sha256_file(args[0]) == database_hash
    with pytest.raises(ValueError, match="already exists"):
        save_snapshot(snapshot, output)


@pytest.mark.parametrize(
    "case",
    [
        "pilot",
        "duplicate",
        "pending",
        "latest_pending",
        "wrong_phase",
        "self_review",
        "one_vote",
        "rework_vote",
        "rejected_assignment",
        "changed_image",
    ],
)
def test_unready_or_unassigned_data_is_rejected(tmp_path, case):
    args = fixture(tmp_path)
    ids = [2]
    if case == "pilot":
        args[2].write_text("[2]")
    elif case == "duplicate":
        ids = [2, 2]
    elif case == "pending":
        change(args[0], "UPDATE items SET state='in_review'")
    elif case == "latest_pending":
        change(
            args[0],
            "INSERT INTO items VALUES('bbox:2:1','2',1,'main','in_review','a','author','[]','empty','pending')",
        )
    elif case == "wrong_phase":
        change(args[0], "UPDATE items SET phase='pilot'")
    elif case == "self_review":
        change(args[0], "UPDATE items SET author='reviewer1'")
    elif case == "one_vote":
        change(args[0], "DELETE FROM votes WHERE worker='reviewer2'")
    elif case == "rework_vote":
        change(args[0], "UPDATE votes SET decision='rework' WHERE worker='reviewer2'")
    elif case == "rejected_assignment":
        change(args[0], "UPDATE assignments SET body=? WHERE id='r1'", ('{"status":"REJECTED"}',))
    else:
        (tmp_path / "2.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError):
        take_snapshot(*args, ids, "assigned-agent")


def test_same_key_changed_boxes_make_existing_audit_stale(tmp_path):
    args = fixture(tmp_path)
    output = tmp_path / "batch"
    save_snapshot(take_snapshot(*args, [2], "assigned-agent"), output)
    change(args[0], "UPDATE items SET boxes='[[0.1,0.3,0.8,0.9]]'")
    with pytest.raises(ValueError, match="stale"):
        check_snapshot(output / "snapshot.json", *args)


def test_modified_snapshot_or_render_input_is_rejected(tmp_path):
    args = fixture(tmp_path)
    output = tmp_path / "batch"
    save_snapshot(take_snapshot(*args, [2], "assigned-agent"), output)
    annotations = output / "annotations.jsonl"
    annotations.chmod(0o644)
    annotations.write_text('{"photo_id":2,"boxes":[],"error":null}\n')
    with pytest.raises(ValueError, match="Immutable batch file"):
        check_snapshot(output / "snapshot.json", *args)
