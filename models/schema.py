import csv
import hashlib
import json
import math
from pathlib import Path


BOX_KEYS = ("left", "top", "width", "height")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        raw_id = row.get("photo_id") or row.get("image_id")
        if raw_id is None or not str(raw_id).isdigit():
            raise ValueError(f"Invalid photo_id: {raw_id!r}")
        row["photo_id"] = int(raw_id)
        if row["photo_id"] in seen:
            raise ValueError(f"Duplicate photo_id: {raw_id}")
        seen.add(row["photo_id"])
        raw_path = row.get("local_path") or f"images/{raw_id}.jpg"
        local = Path(raw_path)
        if not local.is_absolute():
            base = path.parent.parent if local.parts[0] == "data" else path.parent
            local = base / local
        row["resolved_path"] = str(local.resolve())
    if not rows:
        raise ValueError("Manifest contains no images")
    return rows


def validate_box(box):
    if not isinstance(box, dict) or set(box) != set(BOX_KEYS):
        raise ValueError("Box must contain exactly left, top, width, height")
    for key in BOX_KEYS:
        value = box[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid box number: {key}={value!r}")
        if not 0 <= value <= 1:
            raise ValueError(f"Box coordinate outside [0, 1]: {key}={value}")
    if box["width"] <= 0 or box["height"] <= 0:
        raise ValueError("Box width and height must be positive")
    if box["left"] + box["width"] > 1 + 1e-9 or box["top"] + box["height"] > 1 + 1e-9:
        raise ValueError("Box extends beyond image")


def validate_record(record, allow_errors=False):
    if not isinstance(record, dict):
        raise ValueError("Prediction must be an object")
    if set(record) - {"photo_id", "boxes", "error", "photo_url"}:
        raise ValueError("Unexpected prediction fields")
    if type(record.get("photo_id")) is not int:
        raise ValueError("photo_id must be an integer")
    if "photo_url" in record and not isinstance(record["photo_url"], str):
        raise ValueError("photo_url must be a string")
    if not isinstance(record.get("boxes"), list):
        raise ValueError("boxes must be a list")
    for box in record["boxes"]:
        validate_box(box)
    error = record.get("error")
    if error is not None:
        if not allow_errors:
            raise ValueError(f"Prediction failed for {record['photo_id']}: {error}")
        if not isinstance(error, str) or not error:
            raise ValueError("error must be null or a nonempty string")
        if record["boxes"]:
            raise ValueError("Failed predictions must have empty boxes")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_jsonl(path, allow_errors=False):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Empty JSONL line {line_number}")
            record = json.loads(line, object_pairs_hook=unique_object, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            validate_record(record, allow_errors)
            key = record["photo_id"]
            if key in rows:
                raise ValueError(f"Duplicate photo_id {key} on line {line_number}")
            rows[key] = record
    return rows


def validate_predictions(path, expected_ids, expected_count=400, allow_errors=False, max_bytes=5 * 1024 * 1024):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"File exceeds {max_bytes} bytes")
    expected_ids = list(expected_ids)
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Expected IDs contain duplicates")
    if expected_count is not None and len(expected_ids) != expected_count:
        raise ValueError(f"Expected manifest has {len(expected_ids)} IDs, required {expected_count}")
    records = read_jsonl(path, allow_errors)
    missing = set(expected_ids) - records.keys()
    extra = records.keys() - set(expected_ids)
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")
    return {"count": len(records), "bytes": path.stat().st_size, "errors": sum(r.get("error") is not None for r in records.values())}


def normalize_xyxy(box, width, height):
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError(f"Invalid xyxy box: {box!r}")
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Reversed or empty xyxy box: {box!r}")
    x1, x2 = max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, x2 / width))
    y1, y2 = max(0.0, min(1.0, y1 / height)), max(0.0, min(1.0, y2 / height))
    result = {"left": x1, "top": y1, "width": x2 - x1, "height": y2 - y1}
    validate_box(result)
    return result
