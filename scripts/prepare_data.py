import argparse
import concurrent.futures
import csv
import fcntl
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = None
EXAM_SOURCE_DIR = None
API = "https://api.inaturalist.org/v1"
USER_AGENT = "SHAD-Course-Image-Data-QA/1.0"
LOCK = threading.Lock()
LAST_REQUEST = 0.0
TRANSFERRED = 0
MAX_TRANSFER = 4 * 1024**3
MAX_FILE = 40 * 1024**2
REQUEST_INTERVAL = 1.1
WORKERS = 24


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + "." + str(os.getpid()) + "." + str(threading.get_ident()) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(path.suffix + "." + str(os.getpid()) + "." + str(threading.get_ident()) + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get(url):
    global LAST_REQUEST, TRANSFERRED
    host = urllib.parse.urlparse(url).hostname or ""
    if host not in {
        "api.inaturalist.org",
        "inaturalist-open-data.s3.amazonaws.com",
        "static.inaturalist.org",
        "www.inaturalist.org",
        "raw.githubusercontent.com",
    }:
        raise ValueError("Unexpected public host: " + host)
    for attempt in range(3):
        with LOCK:
            delay = REQUEST_INTERVAL - (time.monotonic() - LAST_REQUEST)
            if delay > 0:
                time.sleep(delay)
            LAST_REQUEST = time.monotonic()
            with (DATA / "http_rate_state.json").open("a+", encoding="utf-8") as rate_file:
                fcntl.flock(rate_file, fcntl.LOCK_EX)
                rate_file.seek(0)
                state = json.loads(rate_file.read() or "{}")
                delay = 1.1 - (time.time() - state.get("last_started", 0))
                if delay > 0:
                    time.sleep(delay)
                if state.get("transferred_bytes", 0) >= MAX_TRANSFER:
                    raise ValueError("Conservative shared 4 GiB transfer cap reached")
                state["last_started"] = time.time()
                rate_file.seek(0)
                rate_file.truncate()
                json.dump(state, rate_file)
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                pieces = []
                size = 0
                while True:
                    piece = response.read(65536)
                    if not piece:
                        break
                    size += len(piece)
                    if size > MAX_FILE:
                        raise ValueError("Public response exceeds 40 MiB cap")
                    pieces.append(piece)
                payload = b"".join(pieces)
                if response.headers.get("Content-Encoding") == "gzip":
                    payload = gzip.decompress(payload)
                    if len(payload) > MAX_FILE:
                        raise ValueError("Decompressed public response exceeds 40 MiB cap")
                with LOCK:
                    TRANSFERRED += len(payload)
                    with (DATA / "http_rate_state.json").open("r+", encoding="utf-8") as rate_file:
                        fcntl.flock(rate_file, fcntl.LOCK_EX)
                        state = json.load(rate_file)
                        state["transferred_bytes"] = state.get("transferred_bytes", 0) + len(payload)
                        rate_file.seek(0)
                        rate_file.truncate()
                        json.dump(state, rate_file)
                return payload, {
                    "url": url,
                    "final_url": response.geturl(),
                    "http_status": response.status,
                    "content_type": response.headers.get("Content-Type"),
                    "etag": response.headers.get("ETag"),
                    "checked_at": now(),
                }
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(min(float(error.headers.get("Retry-After", 3 * 2**attempt)), 30))
        except (OSError, TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
            time.sleep(3 * 2**attempt)


def compact_observation(obj):
    taxon = obj.get("taxon") or {}
    return {
        "id": obj["id"],
        "uri": obj.get("uri", "https://www.inaturalist.org/observations/" + str(obj["id"])),
        "quality_grade": obj.get("quality_grade"),
        "observed_on": obj.get("observed_on"),
        "description": obj.get("description"),
        "taxon": {
            key: taxon.get(key) for key in ["id", "name", "rank", "ancestor_ids", "preferred_common_name"]
        },
        "annotations": [
            {
                "attribute_id": a.get("controlled_attribute_id"),
                "value_id": a.get("controlled_value_id"),
                "attribute": (a.get("controlled_attribute") or {}).get("label"),
                "value": (a.get("controlled_value") or {}).get("label"),
            }
            for a in obj.get("annotations", [])
        ],
        "photos": [
            {
                key: p.get(key)
                for key in [
                    "id",
                    "license_code",
                    "original_dimensions",
                    "url",
                    "attribution",
                    "hidden",
                    "flags",
                ]
            }
            for p in obj.get("photos", [])
        ],
    }


def observation_batch(ids, path):
    if path.exists():
        return json.loads(path.read_text())
    url = API + "/observations/" + ",".join(map(str, ids))
    payload, evidence = get(url)
    parsed = json.loads(payload)
    result = {
        "request": evidence,
        "response_sha256": digest(payload),
        "requested_ids": ids,
        "results": [compact_observation(o) for o in parsed.get("results", [])],
    }
    write_json(path, result)
    return result


def initialize():
    for sub in [
        "source",
        "images",
        "api",
        "qa",
        "contacts",
        "reference",
        "supplementary/images",
        "supplementary/api",
    ]:
        (DATA / sub).mkdir(parents=True, exist_ok=True)
    copied = DATA / "source/metadata.csv"
    source = SOURCE if SOURCE is not None else copied
    if not source.exists():
        raise ValueError("No bundled metadata.csv; provide --source-metadata for the first import")
    original = source.read_bytes()
    if copied.exists() and copied.read_bytes() != original:
        raise ValueError("Source metadata changed; existing immutable source copy differs")
    if not copied.exists():
        shutil.copyfile(source, copied)
    rows = read_csv(copied)
    provenance_path = DATA / "source/source_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance["source_sha256"] != digest(original):
            raise ValueError("Bundled metadata SHA256 differs from original provenance")
    else:
        write_json(
            provenance_path,
            {
                "source_path": str(source),
                "copied_path": str(copied),
                "source_sha256": digest(original),
                "bytes": len(original),
                "row_count": len(rows),
                "has_utf8_bom": original.startswith(b"\xef\xbb\xbf"),
                "columns": list(rows[0]) if rows else [],
                "captured_at": now(),
                "unchanged_copy": original == copied.read_bytes(),
            },
        )
    if len(rows) != 400:
        raise ValueError("Expected 400 original metadata rows")
    return rows


def photo_evidence(row, observations):
    observation = observations.get(int(row["observation_id"]))
    result = {
        "api_checked": bool(observation),
        "api_photo_found": False,
        "api_license": "",
        "license_verified_cc0": False,
        "taxon_id": "",
        "taxon_name": "",
        "source_taxon_group": "unknown",
        "source_life_stage": "unknown",
        "source_quality_grade": "",
        "api_photo_width": "",
        "api_photo_height": "",
    }
    if not observation:
        return result
    taxon = observation.get("taxon") or {}
    ancestors = (taxon.get("ancestor_ids") or []) + [taxon.get("id")]
    result.update(
        taxon_id=taxon.get("id", ""),
        taxon_name=taxon.get("name", ""),
        source_quality_grade=observation.get("quality_grade", ""),
    )
    result["source_taxon_group"] = (
        "Papilionoidea"
        if 47224 in ancestors
        else "Lepidoptera_other"
        if 47157 in ancestors
        else "non_Lepidoptera"
    )
    stages = [
        a.get("value") or {2: "Adult"}.get(a.get("value_id"), str(a.get("value_id")))
        for a in observation.get("annotations", [])
        if a.get("attribute_id") == 1
    ]
    if stages:
        result["source_life_stage"] = ";".join(stages)
    for photo in observation.get("photos", []):
        if str(photo.get("id")) == str(row["photo_id"]):
            dims = photo.get("original_dimensions") or {}
            result.update(
                api_photo_found=True,
                api_license=photo.get("license_code", ""),
                license_verified_cc0=photo.get("license_code") == "cc0" and not photo.get("hidden", False),
                api_photo_width=dims.get("width", ""),
                api_photo_height=dims.get("height", ""),
            )
            break
    return result


def inspect_image(path):
    payload = path.read_bytes()
    with Image.open(io.BytesIO(payload)) as image:
        image.verify()
    with Image.open(io.BytesIO(payload)) as image:
        image.load()
        width, height = image.size
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        grayscale = oriented.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(grayscale)
        bits = (arr[:, 1:] > arr[:, :-1]).ravel()
        dhash = sum(int(bit) << i for i, bit in enumerate(bits))
        return {
            "sha256": digest(payload),
            "decoded_pixels_sha256": digest(oriented.tobytes() + str(oriented.size).encode()),
            "dhash": f"{dhash:016x}",
            "width": width,
            "height": height,
            "display_width": oriented.width,
            "display_height": oriented.height,
            "format": image.format,
            "bytes": len(payload),
            "decode_ok": True,
        }


def download_row(row, relative_dir="images"):
    photo_id = str(row["photo_id"])
    if not photo_id.isdigit():
        raise ValueError("Non-numeric photo_id")
    relative = relative_dir + "/" + photo_id + ".jpg"
    path = DATA / relative
    result = {
        "image_id": photo_id,
        "photo_id": photo_id,
        "observation_id": row["observation_id"],
        "local_path": relative,
        "photo_url": row["photo_url"],
        "observation_url": row["observation_url"],
        "license": row.get("license", ""),
        "expected_sha256": row.get("sha256", ""),
        "expected_width": row.get("width", ""),
        "expected_height": row.get("height", ""),
        "status": "error",
        "error": "",
    }
    try:
        evidence_path = DATA / "qa/downloads" / (relative.replace("/", "__") + ".json")
        if path.exists():
            if evidence_path.exists():
                result.update(json.loads(evidence_path.read_text()))
            else:
                legacy_path = DATA / "qa" / (photo_id + "_http.json")
                if legacy_path.exists():
                    evidence = json.loads(legacy_path.read_text())
                    if evidence.get("url") == row["photo_url"]:
                        result.update(evidence)
                        write_json(evidence_path, evidence)
        else:
            payload, evidence = get(row["photo_url"])
            tmp = path.with_suffix("." + str(os.getpid()) + "." + str(threading.get_ident()) + ".download")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(payload)
            tmp.replace(path)
            write_json(evidence_path, evidence)
            result.update(evidence)
        result.update(inspect_image(path))
        result["source_sha256_matches"] = not row.get("sha256") or result["sha256"] == row["sha256"].lower()
        result["source_dimensions_match"] = not row.get("width") or (result["width"], result["height"]) == (
            int(row["width"]),
            int(row["height"]),
        )
        result["status"] = (
            "ok" if result["source_sha256_matches"] and result["source_dimensions_match"] else "mismatch"
        )
    except Exception as error:
        result["error"] = type(error).__name__ + ": " + str(error)
    return result


def contact_sheets(rows, prefix, per_page=48):
    outputs = []
    cell_w, cell_h, cols = 190, 190, 8
    for page_index, start in enumerate(range(0, len(rows), per_page), 1):
        batch = rows[start : start + per_page]
        canvas = Image.new("RGB", (cols * cell_w, math.ceil(len(batch) / cols) * cell_h + 32), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), prefix + " | source IDs only; no gold annotations", fill="black")
        for i, row in enumerate(batch):
            x, y = i % cols * cell_w, 32 + i // cols * cell_h
            try:
                with Image.open(DATA / row["local_path"]) as image:
                    thumb = ImageOps.exif_transpose(image).convert("RGB")
                    thumb.thumbnail((184, 154))
                    canvas.paste(thumb, (x + (cell_w - thumb.width) // 2, y + (154 - thumb.height) // 2))
            except Exception:
                draw.text((x + 5, y + 65), "UNAVAILABLE", fill="red")
            draw.text((x + 5, y + 156), str(row["image_id"]), fill="black")
            draw.text(
                (x + 5, y + 171),
                str(row.get("candidate_category", row.get("source_taxon_group", "")))[:27],
                fill="black",
            )
        path = DATA / "contacts" / f"{prefix}_{page_index:02d}.jpg"
        canvas.save(path, quality=90)
        outputs.append(str(path.relative_to(DATA)))
    return outputs


def duplicates(rows):
    result = {}
    valid = [row for row in rows if row.get("decode_ok")]
    for field in ["image_id", "observation_id", "photo_url", "sha256", "decoded_pixels_sha256"]:
        groups = defaultdict(list)
        for row in rows:
            if row.get(field):
                groups[row[field]].append(row["image_id"])
        result[field] = [ids for ids in groups.values() if len(ids) > 1]
    near = []
    for i, first in enumerate(valid):
        for second in valid[i + 1 :]:
            distance = (int(first["dhash"], 16) ^ int(second["dhash"], 16)).bit_count()
            if distance <= 5:
                near.append(
                    {
                        "first": first["image_id"],
                        "second": second["image_id"],
                        "dhash_hamming_distance": distance,
                        "status": "candidate_only_manual_review_required",
                    }
                )
    result["perceptual_candidates"] = near
    return result


def save_main(rows):
    write_json(DATA / "main_manifest.json", rows)
    write_csv(DATA / "main_manifest.csv", rows)


def prepare_main():
    source = initialize()
    observations = {}
    api_errors = []
    ids = [int(row["observation_id"]) for row in source]

    def fetch_api():
        for start in range(0, len(ids), 20):
            try:
                batch = observation_batch(ids[start : start + 20], DATA / "api" / f"main20_{start:04d}.json")
                observations.update({obj["id"]: obj for obj in batch["results"]})
            except Exception as error:
                api_errors.append({"start": start, "error": str(error)})
                print(
                    json.dumps({"phase": "main_api_error", "start": start, "error": str(error)}), flush=True
                )
            write_json(DATA / "qa/main_api_errors.json", api_errors)
            write_json(
                DATA / "qa/main_api_progress.json",
                {
                    "processed": min(start + 20, len(ids)),
                    "verified_observations": len(observations),
                    "checked_at": now(),
                },
            )
            print(
                json.dumps(
                    {
                        "phase": "main_api",
                        "processed": min(start + 20, len(ids)),
                        "verified_observations": len(observations),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        taxonomy = [
            {
                "image_id": row["photo_id"],
                "observation_id": row["observation_id"],
                **photo_evidence(row, observations),
            }
            for row in source
        ]
        write_json(DATA / "qa/main_license_taxonomy.json", taxonomy)
        write_json(
            DATA / "qa/main_license_taxonomy_summary.json",
            {
                "rows": len(taxonomy),
                "observations_found": sum(row["api_checked"] for row in taxonomy),
                "verified_cc0": sum(row["license_verified_cc0"] for row in taxonomy),
                "source_taxon_group": dict(Counter(row["source_taxon_group"] for row in taxonomy)),
                "source_life_stage": dict(Counter(row["source_life_stage"] for row in taxonomy)),
                "source_quality_grade": dict(Counter(row["source_quality_grade"] for row in taxonomy)),
                "unverified": [row["image_id"] for row in taxonomy if not row["license_verified_cc0"]],
            },
        )

    results = [
        {
            "source_row": i + 2,
            "image_id": str(row["photo_id"]),
            "photo_id": str(row["photo_id"]),
            "observation_id": row["observation_id"],
            "photo_url": row["photo_url"],
            "local_path": "images/" + str(row["photo_id"]) + ".jpg",
            "status": "pending",
            "license": row["license"],
        }
        for i, row in enumerate(source)
    ]
    save_main(results)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=WORKERS
    ) as executor, concurrent.futures.ThreadPoolExecutor(max_workers=1) as api_executor:
        api_future = api_executor.submit(fetch_api)
        pending = {executor.submit(download_row, row): i for i, row in enumerate(source)}
        for completed, future in enumerate(concurrent.futures.as_completed(pending), 1):
            i = pending[future]
            results[i] = {"source_row": i + 2, **future.result(), **photo_evidence(source[i], observations)}
            if completed <= 3 or completed % 10 == 0 or completed == len(source):
                save_main(results)
                print(
                    json.dumps(
                        {
                            "phase": "main_download",
                            "complete": completed,
                            "latest_image_id": results[i]["image_id"],
                            "latest_status": results[i]["status"],
                        }
                    ),
                    flush=True,
                )
        api_future.result()
    for i, row in enumerate(results):
        row.update(photo_evidence(source[i], observations))
    save_main(results)
    write_json(DATA / "qa/main_api_errors.json", api_errors)
    write_json(DATA / "qa/main_duplicates.json", duplicates(results))
    write_json(DATA / "qa/main_contacts.json", contact_sheets(results, "main"))
    build_report()


def search_observations(category, params):
    path = DATA / "supplementary/api" / (category + ".json")
    if path.exists():
        return json.loads(path.read_text())
    url = API + "/observations?" + urllib.parse.urlencode(params)
    payload, evidence = get(url)
    parsed = json.loads(payload)
    result = {
        "request": evidence,
        "response_sha256": digest(payload),
        "params": params,
        "total_results": parsed.get("total_results"),
        "results": [compact_observation(o) for o in parsed.get("results", [])],
    }
    write_json(path, result)
    return result


def prepare_supplementary(quick=False):
    source = initialize()
    main = json.loads((DATA / "main_manifest.json").read_text())
    frozen_path = DATA / "supplementary/frozen_manifest.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        selected = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            futures = [executor.submit(download_row, row, "supplementary/images") for row in frozen]
            for row, future in zip(frozen, futures):
                selected.append({**row, **future.result()})
        write_json(DATA / "supplementary/candidate_manifest.json", selected)
        write_csv(DATA / "supplementary/candidate_manifest.csv", selected)
        write_json(DATA / "supplementary/duplicates.json", duplicates(selected + main))
        write_json(
            DATA / "supplementary/contact_sheets.json",
            contact_sheets(selected, "supplementary_candidates", 24),
        )
        build_report()
        return
    excluded_photos = {str(row["photo_id"]) for row in source}
    excluded_observations = {str(row["observation_id"]) for row in source}
    excluded_hashes = {row.get("sha256") for row in source}
    exam_file = DATA / "exam/source/dataset.jsonl"
    if exam_file.exists():
        excluded_photos.update(
            str(json.loads(line)["photo_id"]) for line in exam_file.read_text().splitlines() if line.strip()
        )
    base = {
        "photo_license": "cc0",
        "quality_grade": "research",
        "per_page": 40,
        "order_by": "id",
        "order": "desc",
        "created_d2": "2026-11-16",
    }
    searches = [
        ("no_lepidoptera_candidate", {"taxon_id": 47158, "without_taxon_id": 47157}, 3 if quick else 7),
        (
            "moth_candidate",
            {"taxon_id": 47157, "without_taxon_id": 47224, "term_id": 1, "term_value_id": 2},
            3 if quick else 7,
        ),
        (
            "butterfly_simple_candidate",
            {"taxon_id": 47224, "term_id": 1, "term_value_id": 2},
            3 if quick else 7,
        ),
        (
            "multiple_candidate",
            {"taxon_id": 47224, "q": "mating", "search_on": "description"},
            6 if quick else 7,
        ),
    ]
    candidate_path = DATA / "supplementary/candidate_manifest.json"
    selected = json.loads(candidate_path.read_text()) if candidate_path.exists() else []
    selected = list({str(row["photo_id"]): row for row in selected}.values())
    excluded_photos.update(str(row["photo_id"]) for row in selected)
    excluded_observations.update(str(row["observation_id"]) for row in selected)
    excluded_hashes.update(row.get("sha256") for row in selected)
    decisions = []
    for category, params, limit in searches:
        kept = sum(row.get("candidate_category") == category for row in selected)
        if kept >= limit:
            continue
        response = search_observations(category, {**base, **params})
        candidates = []
        for observation in response["results"]:
            if str(observation["id"]) in excluded_observations:
                continue
            for photo in observation["photos"]:
                dims = photo.get("original_dimensions") or {}
                if (
                    photo.get("license_code") != "cc0"
                    or photo.get("hidden")
                    or str(photo["id"]) in excluded_photos
                ):
                    continue
                if min(dims.get("width", 0), dims.get("height", 0)) < 300:
                    continue
                url = photo.get("url", "")
                if "/square." not in url:
                    continue
                row = {
                    "photo_id": str(photo["id"]),
                    "observation_id": str(observation["id"]),
                    "photo_url": url.replace("/square.", "/original."),
                    "observation_url": observation["uri"],
                    "license": "cc0",
                    "width": dims["width"],
                    "height": dims["height"],
                }
                candidates.append((row, observation))
                break
        while candidates and kept < limit:
            count = limit - kept
            batch, candidates = candidates[:count], candidates[count:]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(batch))) as executor:
                futures = [
                    executor.submit(download_row, row, "supplementary/images") for row, observation in batch
                ]
                for (row, observation), future in zip(batch, futures):
                    downloaded = future.result()
                    downloaded.update(photo_evidence(row, {observation["id"]: observation}))
                    downloaded.update(
                        candidate_category=category,
                        human_gold_approved=False,
                        intended_use="instruction_exam_control_candidate_only",
                        annotation_status="UNANNOTATED",
                        source_query_url=response["request"]["url"],
                    )
                    if downloaded.get("sha256") in excluded_hashes:
                        decisions.append(
                            {
                                "photo_id": row["photo_id"],
                                "reason": "exact_hash_overlap",
                                "category": category,
                            }
                        )
                        continue
                    if downloaded["status"] != "ok":
                        decisions.append(
                            {
                                "photo_id": row["photo_id"],
                                "reason": "download_or_dimension_error",
                                "details": downloaded,
                                "category": category,
                            }
                        )
                        continue
                    selected.append(downloaded)
                    excluded_photos.add(str(row["photo_id"]))
                    excluded_observations.add(str(observation["id"]))
                    excluded_hashes.add(downloaded["sha256"])
                    kept += 1
                    write_json(DATA / "supplementary/candidate_manifest.json", selected)
                    write_csv(DATA / "supplementary/candidate_manifest.csv", selected)
                    print(
                        json.dumps(
                            {
                                "phase": "supplementary_download",
                                "image_id": downloaded["image_id"],
                                "category": category,
                                "local_path": downloaded["local_path"],
                            }
                        ),
                        flush=True,
                    )
        print(json.dumps({"phase": "supplementary", "category": category, "candidates": kept}), flush=True)
        write_json(DATA / "supplementary/candidate_manifest.json", selected)
        write_csv(DATA / "supplementary/candidate_manifest.csv", selected)
        contact_sheets(selected, "supplementary_candidates", 24)
    write_json(DATA / "supplementary/selection_exclusions.json", decisions)
    write_json(DATA / "supplementary/duplicates.json", duplicates(selected + main))
    write_json(
        DATA / "supplementary/contact_sheets.json", contact_sheets(selected, "supplementary_candidates", 24)
    )
    build_report()


def exam_reference_hashes(ids):
    freeze_path = DATA / "freeze.json"
    if freeze_path.exists():
        frozen = json.loads(freeze_path.read_text())
        hashes = frozen.get("image_sha256", {}).get("exam")
        if not isinstance(hashes, dict) or set(hashes) != set(ids):
            raise ValueError(
                "Frozen exam SHA256 map must cover exactly the official 400 IDs; no manifest fallback is allowed"
            )
        authority = "freeze.json"
    else:
        hashes = {}
        prior_path = DATA / "exam/manifest.json"
        if prior_path.exists():
            seen = set()
            for row in json.loads(prior_path.read_text()):
                photo_id = str(row["photo_id"])
                if photo_id in seen or photo_id not in ids:
                    raise ValueError("Prior exam manifest has duplicate or unexpected IDs")
                seen.add(photo_id)
                value = row.get("expected_sha256") or row.get("sha256")
                if value:
                    hashes[photo_id] = value
        authority = "exam/manifest.json" if hashes else "first_capture"
    for photo_id, value in hashes.items():
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in value)
        ):
            raise ValueError("Invalid expected exam SHA256 for photo " + photo_id)
    return {photo_id: value.lower() for photo_id, value in hashes.items()}, authority


def prepare_exam():
    initialize()
    folder = DATA / "exam"
    files = ["dataset.jsonl", "submission-template.jsonl"]
    provenance = []
    parsed = {}
    for name in files:
        target = folder / "source" / name
        source = (EXAM_SOURCE_DIR / name) if EXAM_SOURCE_DIR is not None else target
        if not source.exists():
            raise ValueError("No bundled exam source; provide --exam-source-dir for the first import")
        payload = source.read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != payload:
            raise ValueError("Official exam source differs from saved immutable copy")
        if not target.exists():
            shutil.copyfile(source, target)
        rows = [json.loads(line) for line in payload.decode("utf-8-sig").splitlines() if line.strip()]
        parsed[name] = rows
        provenance.append(
            {
                "source_path": str(source),
                "copied_path": str(target),
                "sha256": digest(payload),
                "bytes": len(payload),
                "rows": len(rows),
                "unchanged_copy": target.read_bytes() == payload,
            }
        )
    source = parsed["dataset.jsonl"]
    template = parsed["submission-template.jsonl"]
    ids = [str(row["photo_id"]) for row in source]
    if len(ids) != 400 or len(set(ids)) != 400:
        raise ValueError("Official exam must contain 400 unique photo IDs")
    if [(r["photo_id"], r["photo_url"]) for r in source] != [
        (r["photo_id"], r["photo_url"]) for r in template
    ]:
        raise ValueError("Exam template IDs or URLs differ from dataset")
    expected_hashes, hash_authority = exam_reference_hashes(ids)
    main_source = read_csv(DATA / "source/metadata.csv")
    overlap = sorted(set(ids) & {str(r["photo_id"]) for r in main_source})
    provenance_path = folder / "source/provenance.json"
    if provenance_path.exists():
        original = json.loads(provenance_path.read_text())
        if [r["sha256"] for r in original["files"]] != [r["sha256"] for r in provenance]:
            raise ValueError("Bundled exam SHA256 differs from original provenance")
    else:
        write_json(
            provenance_path,
            {
                "captured_at": now(),
                "files": provenance,
                "main_photo_id_overlap": overlap,
                "template_ids_and_urls_match": True,
                "license_evidence": "CC0 stated in official Contest task, relayed by parent agent; individual API revalidation not performed",
                "source": "Official Contest exam download",
            },
        )
    results = [
        {
            "source_row": i + 1,
            "image_id": str(row["photo_id"]),
            "photo_id": str(row["photo_id"]),
            "photo_url": row["photo_url"],
            "local_path": "images/" + str(row["photo_id"]) + ".jpg",
            "status": "pending",
            "license": "cc0",
            "license_verification": "stated_in_official_contest",
            "api_license_verified": False,
            "sha256_reference": hash_authority
            if str(row["photo_id"]) in expected_hashes
            else "first_capture",
            "expected_sha256": expected_hashes.get(str(row["photo_id"]), ""),
        }
        for i, row in enumerate(source)
    ]
    write_csv(folder / "manifest.csv", results)
    write_json(folder / "manifest.json", results)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        pending = {
            executor.submit(
                download_row,
                {
                    **row,
                    "observation_id": "",
                    "observation_url": "",
                    "license": "cc0",
                    "sha256": expected_hashes.get(str(row["photo_id"]), ""),
                },
                "exam/images",
            ): i
            for i, row in enumerate(source)
        }
        for completed, future in enumerate(concurrent.futures.as_completed(pending), 1):
            i = pending[future]
            downloaded = future.result()
            downloaded["local_path"] = "images/" + downloaded["photo_id"] + ".jpg"
            matches = downloaded.pop("source_sha256_matches", None)
            downloaded["expected_sha256_matches"] = (
                matches if downloaded["photo_id"] in expected_hashes else None
            )
            downloaded.pop("source_dimensions_match", None)
            results[i].update(downloaded)
            if completed <= 3 or completed % 10 == 0 or completed == len(source):
                write_csv(folder / "manifest.csv", results)
                write_json(folder / "manifest.json", results)
                print(
                    json.dumps(
                        {
                            "phase": "exam_download",
                            "complete": completed,
                            "latest_image_id": results[i]["image_id"],
                            "latest_status": results[i]["status"],
                        }
                    ),
                    flush=True,
                )
    failures = [
        {
            key: row.get(key)
            for key in ["photo_id", "status", "error", "expected_sha256", "sha256", "expected_sha256_matches"]
        }
        for row in results
        if row["status"] != "ok"
    ]
    write_json(
        folder / "restore_validation.json",
        {
            "checked_at_utc": now(),
            "ready": not failures,
            "hash_authority": hash_authority,
            "expected_hash_count": len(expected_hashes),
            "matched_expected_hash_count": sum(row.get("expected_sha256_matches") is True for row in results),
            "failures": failures,
            "freeze_modified": False,
        },
    )
    if failures:
        raise ValueError(
            "Exam restoration failed integrity checks for "
            + ", ".join(row["photo_id"] for row in failures)
            + "; frozen reference was not changed"
        )
    write_json(folder / "duplicates.json", duplicates(results))
    write_json(
        folder / "contact_sheets.json",
        contact_sheets([{**r, "local_path": "exam/" + r["local_path"]} for r in results], "exam"),
    )
    main_path = DATA / "main_manifest.json"
    main = json.loads(main_path.read_text()) if main_path.exists() else []
    write_json(
        folder / "main_overlap.json",
        {
            "photo_ids": overlap,
            "photo_urls": sorted({r["photo_url"] for r in source} & {r["photo_url"] for r in main_source}),
            "sha256": sorted(
                {r.get("sha256") for r in results if r.get("sha256")} & {r.get("sha256") for r in main_source}
            ),
            "decoded_pixels_sha256": sorted(
                {r.get("decoded_pixels_sha256") for r in results if r.get("decoded_pixels_sha256")}
                & {r.get("decoded_pixels_sha256") for r in main if r.get("decoded_pixels_sha256")}
            ),
            "main_rows_available_for_pixel_check": len(main),
        },
    )
    build_report()


def build_report():
    main_path = DATA / "main_manifest.json"
    main = json.loads(main_path.read_text()) if main_path.exists() else []
    extra_path = DATA / "supplementary/candidate_manifest.json"
    extra = json.loads(extra_path.read_text()) if extra_path.exists() else []
    exam_path = DATA / "exam/manifest.json"
    exam = json.loads(exam_path.read_text()) if exam_path.exists() else []
    widths = [row["width"] for row in main if row.get("decode_ok")]
    heights = [row["height"] for row in main if row.get("decode_ok")]
    dup_path = DATA / "qa/main_duplicates.json"
    dup = json.loads(dup_path.read_text()) if dup_path.exists() else {}
    report = {
        "checked_at_utc": now(),
        "source_provenance": json.loads((DATA / "source/source_provenance.json").read_text()),
        "external_verification_reference": "../docs/exam_annotations.json",
        "external_verification_reference_base": "data",
        "download_recovery_records": [
            str(p.relative_to(DATA)) for p in sorted((DATA / "qa").glob("retry_*.json"))
        ],
        "visual_near_duplicate_review": json.loads(
            (DATA / "qa/visual_near_duplicate_candidates.json").read_text()
        )
        if (DATA / "qa/visual_near_duplicate_candidates.json").exists()
        else None,
        "final_validation": json.loads((DATA / "qa/final_validation.json").read_text())
        if (DATA / "qa/final_validation.json").exists()
        else None,
        "main": {
            "expected_rows": 400,
            "manifest_rows": len(main),
            "status_counts": dict(Counter(row["status"] for row in main)),
            "decoded": sum(bool(row.get("decode_ok")) for row in main),
            "source_sha256_matches": sum(bool(row.get("source_sha256_matches")) for row in main),
            "source_dimensions_match": sum(bool(row.get("source_dimensions_match")) for row in main),
            "api_photo_found": sum(bool(row.get("api_photo_found")) for row in main),
            "verified_cc0": sum(bool(row.get("license_verified_cc0")) for row in main),
            "source_licenses": dict(Counter(row.get("license", "") for row in main)),
            "api_licenses": dict(Counter(row.get("api_license", "") for row in main)),
            "source_taxon_groups": dict(Counter(row.get("source_taxon_group", "unknown") for row in main)),
            "source_life_stages": dict(Counter(row.get("source_life_stage", "unknown") for row in main)),
            "source_quality_grades": dict(Counter(row.get("source_quality_grade", "") for row in main)),
            "source_taxon_names": dict(Counter(row.get("taxon_name", "") for row in main)),
            "dimensions": {
                "width_min": min(widths, default=None),
                "width_max": max(widths, default=None),
                "height_min": min(heights, default=None),
                "height_max": max(heights, default=None),
            },
            "total_bytes": sum(row.get("bytes", 0) for row in main),
            "exact_duplicate_groups": {
                key: value for key, value in dup.items() if key != "perceptual_candidates"
            },
            "perceptual_duplicate_candidates": len(dup.get("perceptual_candidates", [])),
            "rows_requiring_attention": [
                {
                    "image_id": row["image_id"],
                    "status": row["status"],
                    "error": row.get("error", ""),
                    "license_verified_cc0": row.get("license_verified_cc0"),
                }
                for row in main
                if row["status"] != "ok" or not row.get("license_verified_cc0")
            ],
        },
        "supplementary": {
            "candidate_count": len(extra),
            "categories_from_search_only": dict(Counter(row.get("candidate_category", "") for row in extra)),
            "approved_gold_count": 0,
            "status": "CANDIDATES_REQUIRE_MANUAL_REVIEW",
            "shared_photo_ids": sorted({r["photo_id"] for r in main} & {r["photo_id"] for r in extra}),
            "shared_observation_ids": sorted(
                {r["observation_id"] for r in main} & {r["observation_id"] for r in extra}
            ),
            "shared_sha256": sorted({r.get("sha256") for r in main} & {r.get("sha256") for r in extra}),
        },
        "official_exam": {
            "expected_rows": 400,
            "manifest_rows": len(exam),
            "status_counts": dict(Counter(row["status"] for row in exam)),
            "decoded": sum(bool(row.get("decode_ok")) for row in exam),
            "license_verification": "CC0 stated in official Contest; no individual API check",
            "manifest_path": "data/exam/manifest.csv",
            "local_path_base": "data/exam",
            "main_photo_id_overlap": sorted({r["photo_id"] for r in main} & {r["photo_id"] for r in exam}),
            "main_sha256_overlap": sorted(
                {r.get("sha256") for r in main if r.get("sha256")}
                & {r.get("sha256") for r in exam if r.get("sha256")}
            ),
        },
        "limitations": [
            "Source taxon and life-stage annotations describe an observation and do not prove the number or visibility of target objects in a photograph.",
            "This data preparation pipeline creates no bounding boxes or crowd labels; separate assistant visual reviews may exist elsewhere in the homework folder.",
            "Perceptual hashes flag possible near duplicates only; they are not proof and no source row is removed.",
            "Main rows stay in original order. No split or label is inferred.",
            "Both day butterflies and adult moths are in scope. Visible antennae and legs belong in final human-verified bounding boxes.",
            "Supplementary query categories are retrieval hypotheses, not gold labels; independent manual review is required before exam/control deployment.",
        ],
        "reproduction": {
            "command": "python3 scripts/prepare_data.py --phase all",
            "network": "Public HTTP GET only; no login, token or paid API",
            "shared_request_interval_seconds": 1.1,
            "maximum_parallel_downloads_per_process": WORKERS,
            "cache": "Completed images and API snapshots are reused; source CSV is checked byte-for-byte",
            "shared_transfer_cap_bytes": MAX_TRANSFER,
            "additional_python_dependencies": ["numpy", "Pillow"],
        },
        "official_sources": [
            "https://www.inaturalist.org/pages/api+reference",
            "https://www.inaturalist.org/pages/api+recommended+practices",
            "https://www.inaturalist.org/pages/developers",
            "https://api.inaturalist.org/v1/docs/",
            "https://www.inaturalist.org/pages/terms",
            "https://creativecommons.org/publicdomain/zero/1.0/",
        ],
    }
    write_json(ROOT / "data_report.json", report)
    print(
        json.dumps(
            {
                "phase": "report",
                "main": report["main"]["status_counts"],
                "verified_cc0": report["main"]["verified_cc0"],
                "supplementary_candidates": len(extra),
            }
        ),
        flush=True,
    )


def audit():
    source = read_csv(DATA / "source/metadata.csv")
    main_rows = json.loads((DATA / "main_manifest.json").read_text())
    exam_source = [
        json.loads(line)
        for line in (DATA / "exam/source/dataset.jsonl").read_text().splitlines()
        if line.strip()
    ]
    exam_rows = json.loads((DATA / "exam/manifest.json").read_text())
    extra = json.loads((DATA / "supplementary/candidate_manifest.json").read_text())
    main_ids = {row["photo_id"] for row in main_rows}
    exam_ids = {row["photo_id"] for row in exam_rows}
    extra_ids = {row["photo_id"] for row in extra}
    groups = {"main": main_rows, "exam": exam_rows, "supplementary": extra}
    cross = {}
    for first, second in [("main", "exam"), ("main", "supplementary"), ("exam", "supplementary")]:
        cross[first + "__" + second] = {
            field: sorted(
                {r.get(field) for r in groups[first] if r.get(field)}
                & {r.get(field) for r in groups[second] if r.get(field)}
            )
            for field in ["photo_id", "observation_id", "photo_url", "sha256", "decoded_pixels_sha256"]
        }
    main_provenance = json.loads((DATA / "source/source_provenance.json").read_text())
    exam_provenance = json.loads((DATA / "exam/source/provenance.json").read_text())
    checks = {
        "main_source_sha_matches_import_provenance": digest((DATA / "source/metadata.csv").read_bytes())
        == main_provenance["source_sha256"],
        "exam_source_sha_matches_import_provenance": all(
            digest((DATA / "exam/source" / Path(row["copied_path"]).name).read_bytes()) == row["sha256"]
            for row in exam_provenance["files"]
        ),
        "main_400_unique_in_original_order": len(main_rows) == len(main_ids) == 400
        and [r["photo_id"] for r in main_rows] == [r["photo_id"] for r in source],
        "exam_400_unique_in_original_order": len(exam_rows) == len(exam_ids) == 400
        and [r["photo_id"] for r in exam_rows] == [str(r["photo_id"]) for r in exam_source],
        "main_all_decoded_matching_source": all(
            r.get("status") == "ok"
            and r.get("decode_ok")
            and r.get("source_sha256_matches")
            and r.get("source_dimensions_match")
            for r in main_rows
        ),
        "main_all_cc0_api_confirmed": all(r.get("license_verified_cc0") for r in main_rows),
        "exam_all_decoded": all(r.get("status") == "ok" and r.get("decode_ok") for r in exam_rows),
        "supplementary_20_to_30_unique": 20 <= len(extra) == len(extra_ids) <= 30,
        "supplementary_all_decoded_cc0": all(
            r.get("status") == "ok" and r.get("decode_ok") and r.get("license_verified_cc0") for r in extra
        ),
        "no_exact_cross_dataset_overlap": all(
            not overlap for item in cross.values() for overlap in item.values()
        ),
    }
    gold_path = ROOT / "crowd/gold.json"
    gold = json.loads(gold_path.read_text()).get("bbox", []) if gold_path.exists() else []
    gold_ids = {str(r["photo_id"]) for r in gold}
    gold_separation = {
        "photo_ids": sorted(gold_ids),
        "main_overlap": sorted(gold_ids & main_ids),
        "exam_overlap": sorted(gold_ids & exam_ids),
        "all_in_supplementary": gold_ids <= extra_ids,
    }
    if gold:
        checks["gold_separate_from_main_exam"] = (
            not (gold_ids & (main_ids | exam_ids)) and gold_ids <= extra_ids
        )
    exif = {
        name: [
            {
                "photo_id": r["photo_id"],
                "file_size": [r["width"], r["height"]],
                "display_size": [r["display_width"], r["display_height"]],
            }
            for r in rows
            if r.get("decode_ok") and (r["width"], r["height"]) != (r["display_width"], r["display_height"])
        ]
        for name, rows in groups.items()
    }
    write_json(DATA / "qa/all_dedup.json", duplicates(main_rows + exam_rows + extra))
    write_json(DATA / "qa/cross_dataset_overlap.json", cross)
    write_json(DATA / "qa/exif_orientation.json", exif)
    write_json(DATA / "qa/gold_separation.json", gold_separation)
    result = {
        "checked_at_utc": now(),
        "ready": all(checks.values()),
        "checks": checks,
        "cross_dataset_overlap": cross,
        "gold_separation": gold_separation,
        "exif_rotated_counts": {name: len(rows) for name, rows in exif.items()},
        "source_labels": "Observation taxonomy and life stage are metadata only, not photograph annotations or ground truth",
        "source_files_unchanged": "Original main CSV and Contest JSONL are preserved byte-for-byte; source provenance SHA256s are retained",
    }
    write_json(DATA / "qa/final_validation.json", result)
    build_report()
    if not result["ready"]:
        raise ValueError("Data audit failed: " + ", ".join(k for k, v in checks.items() if not v))
    paths = [
        "source/metadata.csv",
        "main_manifest.csv",
        "main_manifest.json",
        "exam/source/dataset.jsonl",
        "exam/source/submission-template.jsonl",
        "exam/manifest.csv",
        "exam/manifest.json",
        "supplementary/candidate_manifest.csv",
        "supplementary/candidate_manifest.json",
        "supplementary/frozen_manifest.json",
        "qa/final_validation.json",
    ]
    write_json(
        DATA / "freeze.json",
        {
            "frozen_at_utc": now(),
            "ready": True,
            "manifest_sha256": {path: digest((DATA / path).read_bytes()) for path in paths},
            "data_report_sha256": digest((ROOT / "data_report.json").read_bytes()),
            "image_counts": {name: len(rows) for name, rows in groups.items()},
            "image_sha256": {
                name: {r["photo_id"]: r["sha256"] for r in rows} for name, rows in groups.items()
            },
            "images_modified": False,
            "source_rows_removed_or_replaced": 0,
        },
    )
    print(
        json.dumps(
            {
                "phase": "audit",
                "ready": True,
                "image_counts": {name: len(rows) for name, rows in groups.items()},
                "exif_rotated_counts": result["exif_rotated_counts"],
            }
        ),
        flush=True,
    )


def main():
    global REQUEST_INTERVAL, WORKERS, SOURCE, EXAM_SOURCE_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=["main", "supplementary", "exam", "report", "audit", "all"], default="all"
    )
    parser.add_argument("--request-interval", type=float, default=1.1)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--source-metadata", type=Path)
    parser.add_argument("--exam-source-dir", type=Path)
    args = parser.parse_args()
    REQUEST_INTERVAL = max(args.request_interval, 1.1)
    WORKERS = max(1, min(args.workers, 24))
    SOURCE = args.source_metadata
    EXAM_SOURCE_DIR = args.exam_source_dir
    if args.phase in {"main", "all"}:
        prepare_main()
    if args.phase in {"supplementary", "all"}:
        prepare_supplementary(args.quick)
    if args.phase in {"exam", "all"}:
        prepare_exam()
    if args.phase == "report":
        build_report()
    if args.phase in {"audit", "all"}:
        audit()


if __name__ == "__main__":
    main()
