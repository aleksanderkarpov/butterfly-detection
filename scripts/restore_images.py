import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def restore(row, check_only):
    path, url, expected = row
    if path.exists():
        if digest(path) != expected:
            raise ValueError("Existing image differs from frozen SHA256: " + str(path.relative_to(ROOT)))
        return "verified"
    if check_only:
        return "missing"
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "inaturalist-open-data.s3.amazonaws.com":
        raise ValueError("Unexpected image source")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download-" + str(os.getpid()))
    request = urllib.request.Request(url, headers={"User-Agent": "SHAD-Team25-Reproduction/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=90) as source, temporary.open("xb") as target:
            total = 0
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > 40 * 1024 * 1024:
                    raise ValueError("Image exceeds 40 MiB")
                target.write(block)
        if digest(temporary) != expected:
            raise ValueError("Downloaded image differs from frozen SHA256: " + str(path.relative_to(ROOT)))
        temporary.replace(path)
        return "downloaded"
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["main", "exam", "all"], default="all")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    frozen = json.loads((ROOT / "data/freeze.json").read_text())
    jobs = []
    datasets = ["main", "exam"] if args.dataset == "all" else [args.dataset]
    for name in datasets:
        relative = "main_manifest.csv" if name == "main" else "exam/manifest.csv"
        manifest = ROOT / "data" / relative
        if digest(manifest) != frozen["manifest_sha256"][relative]:
            raise ValueError("Manifest differs from frozen SHA256: " + relative)
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 400 or len({row["photo_id"] for row in rows}) != 400:
            raise ValueError("Expected 400 unique IDs in " + name)
        for row in rows:
            expected = frozen["image_sha256"][name][row["photo_id"]]
            if row["sha256"] != expected:
                raise ValueError("Image hash differs from freeze")
            path = (manifest.parent / row["local_path"]).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError("Image path escapes project")
            jobs.append((path, row["photo_url"], expected))
    counts = {"verified": 0, "downloaded": 0, "missing": 0}
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(restore, row, args.check_only): row[0] for row in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                counts[future.result()] += 1
            except Exception as error:
                failures.append({"path": str(futures[future].relative_to(ROOT)), "error": str(error)})
    print(
        json.dumps(
            {"expected": len(jobs), **counts, "failures": failures, "metadata_modified": False},
            ensure_ascii=False,
        )
    )
    return 1 if failures else 2 if counts["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
