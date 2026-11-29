import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.schema import load_manifest, sha256_file, unique_object
from crowd.workflow import boxes


def read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_object)


def digest(value, sorted_keys=False):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=sorted_keys, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def build(database, manifest, plan_path, output):
    plan = read(plan_path)
    if not isinstance(plan, list) or not plan or len({p["photo_id"] for p in plan}) != len(plan):
        raise ValueError("Expected explicit unique photo proposals")
    if output.exists():
        raise ValueError("Use a new packet directory")
    sources = {r["photo_id"]: r for r in load_manifest(manifest)}
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("BEGIN")
    items = []
    try:
        for proposal in plan:
            pid = proposal["photo_id"]
            current = connection.execute(
                "SELECT * FROM items WHERE pid=? ORDER BY revision DESC LIMIT 1", (str(pid),)
            ).fetchone()
            if (
                current is None
                or current["key"] != proposal["item_key"]
                or current["state"] not in {"accepted", "manual"}
            ):
                raise ValueError(f"Stale or unfinished proposal for {pid}")
            source = sources[pid]
            image = Path(source["resolved_path"])
            image_hash = sha256_file(image)
            if image_hash != source.get("sha256", source.get("expected_sha256")):
                raise ValueError(f"Image source changed for {pid}")
            current_boxes = boxes(current["boxes"])
            candidate_path = (ROOT / proposal["candidate_file"]).resolve()
            if not candidate_path.is_relative_to(ROOT):
                raise ValueError("Candidate outside project")
            proposed = boxes(read(candidate_path))
            evidence = []
            for name in proposal["reports"]:
                path = (ROOT / name).resolve()
                if not path.is_relative_to(ROOT):
                    raise ValueError("Evidence outside project")
                report = read(path)
                matches = [
                    row
                    for row in report.get("items", [])
                    if row.get("photo_id") == pid and row.get("item_key") == current["key"]
                ]
                if (
                    len(matches) != 1
                    or matches[0].get("source_or_overlay_viewed") is not True
                    or report.get("audit_performed") is not True
                ):
                    raise ValueError(f"Missing actual current visual review for {pid}")
                if (
                    matches[0].get("boxes_xyxy_sha256") != digest(current_boxes)
                    or matches[0].get("source_sha256") != image_hash
                ):
                    raise ValueError(f"Visual review source or geometry differs for {pid}")
                evidence.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path)})
            if not evidence or not isinstance(proposal.get("reason"), str) or not proposal["reason"].strip():
                raise ValueError(f"Proposal lacks reviewed explanation for {pid}")
            items.append(
                {
                    "photo_id": pid,
                    "item_key": current["key"],
                    "revision": current["revision"],
                    "source_sha256": image_hash,
                    "current_boxes": current_boxes,
                    "current_boxes_sha256": digest(current_boxes),
                    "proposed_boxes": proposed,
                    "proposed_boxes_sha256": digest(proposed),
                    "image_url": "images/" + str(pid) + image.suffix,
                    "reason": proposal["reason"],
                    "uncertainty": proposal.get("uncertainty"),
                    "report_evidence": evidence,
                }
            )
    finally:
        connection.rollback()
        connection.close()
    packet = {
        "schema_version": 1,
        "kind": "human_review_packet",
        "packet_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": sha256_file(manifest),
        "items": items,
    }
    packet["packet_sha256"] = digest(packet, True)
    html = (
        (ROOT / "scripts/human_review_template.html")
        .read_text()
        .replace("__PACKET_JSON__", json.dumps(packet, ensure_ascii=False).replace("<", "\\u003c"))
    )
    output.mkdir(parents=True)
    (output / "packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    (output / "packet.json").chmod(0o444)
    (output / "index.html").write_text(html)
    (output / "images").mkdir()
    for item in items:
        shutil.copyfile(sources[item["photo_id"]]["resolved_path"], output / item["image_url"])
        if sha256_file(output / item["image_url"]) != item["source_sha256"]:
            raise ValueError("Image copy verification failed")
    return {
        "photos": len(items),
        "packet_id": packet["packet_id"],
        "packet_sha256": packet["packet_sha256"],
        "html": str(output / "index.html"),
        "human_answers_created": False,
        "database_modified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=ROOT / "crowd/run/state.sqlite")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/main_manifest.csv")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(build(args.database, args.manifest, args.plan, args.output.resolve()), ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
