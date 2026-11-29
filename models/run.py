import argparse
import fcntl
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .runners import MODEL_IDS, MLX_QWEN_ID, PROMPTS, MLXRunner, ModelRunner
from .schema import load_manifest, read_jsonl, sha256_file, validate_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_IDS), required=True)
    parser.add_argument("--backend", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--manifest", type=Path, default=Path("data/main_manifest.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--prompt")
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path, default=Path("models/cache"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-errors", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.backend == "mlx" and (args.model != "qwen" or args.dtype is not None or args.device != "auto"):
        parser.error("MLX is supported only for 4-bit Qwen; omit --device and --dtype")
    if args.model == "qwen" and args.threshold is not None:
        parser.error("Qwen has no detection confidence score; --threshold is not applicable")
    if args.max_side < 64 or args.max_new_tokens < 1 or args.offset < 0 or args.max_errors < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid image size, generation limit or manifest slice")
    for value in [args.threshold, args.text_threshold, args.nms_threshold]:
        if value is not None and not 0 <= value <= 1:
            parser.error("Thresholds must be in [0, 1]")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    lock_path = Path(__file__).parent / ".inference.lock"
    inference_lock = lock_path.open("a")
    try:
        fcntl.flock(inference_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another model inference process is running; models must run sequentially")
    import numpy as np
    import psutil
    from PIL import Image, ImageOps

    if args.backend == "mlx":
        device = "mlx"
    else:
        import torch
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS is unavailable in this process")
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        if device == "mps":
            torch.mps.set_per_process_memory_fraction(0.7)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rows = load_manifest(args.manifest)[args.offset:]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        parser.error("No images selected")
    config = {"model": args.model, "model_id": MODEL_IDS[args.model], "device": device, "dtype": args.dtype or ("bfloat16" if args.model == "qwen" and device != "cpu" else "float32"), "threshold": args.threshold if args.threshold is not None else (0.25 if args.model == "dino" else 0.1), "text_threshold": args.text_threshold, "nms_threshold": args.nms_threshold, "prompt": args.prompt or PROMPTS[args.model], "max_side": args.max_side, "max_new_tokens": args.max_new_tokens, "revision": args.revision, "cache_dir": str(args.cache_dir.resolve()), "offline": args.offline, "seed": args.seed, "threads": args.threads, "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256_file(args.manifest), "photo_ids": [row["photo_id"] for row in rows]}
    if args.model == "qwen":
        config["threshold"] = None
        config["text_threshold"] = None
        config["nms_threshold"] = None
    config["backend"] = args.backend
    if args.backend == "mlx":
        config.update({"model_id": MLX_QWEN_ID, "source_model_id": MODEL_IDS["qwen"], "dtype": "int4", "memory_limit_bytes": 6 * 1024 ** 3, "cache_limit_bytes": 512 * 1024 ** 2})
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "predictions.jsonl"
    raw_path = args.output / "raw_results.jsonl"
    config_path = args.output / "config.json"
    done = {}
    if config_path.exists():
        if not args.resume:
            parser.error("Output exists; use a new directory or --resume")
        previous = json.loads(config_path.read_text())
        if previous["parameters"] != config:
            parser.error("Resume configuration differs from the original run")
        if prediction_path.exists():
            done = read_jsonl(prediction_path, allow_errors=True)
        raw_ids = [json.loads(line)["photo_id"] for line in raw_path.read_text().split("\n") if line.strip()] if raw_path.exists() else []
        if len(raw_ids) != len(done) or set(raw_ids) != set(done):
            parser.error("Raw/prediction files are out of sync; preserve them and start a new output directory")
        if not set(done).issubset(config["photo_ids"]):
            parser.error("Resume output contains unexpected photo IDs")
    elif prediction_path.exists() or raw_path.exists():
        parser.error("Output has results without provenance; choose a new directory")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "transformers", "huggingface-hub", "accelerate", "Pillow", "numpy", "scipy", "tokenizers", "safetensors")}
    if args.backend == "mlx":
        versions.update({name: importlib.metadata.version(name) for name in ("mlx", "mlx-metal", "mlx-vlm", "mlx-lm")})
    provenance = {"parameters": config, "versions": versions, "python": sys.version, "platform": platform.platform(), "memory_bytes": psutil.virtual_memory().total, "started_utc": datetime.now(timezone.utc).isoformat(), "code_sha256": {name: sha256_file(Path(__file__).with_name(name)) for name in ("run.py", "runners.py", "schema.py", "metrics.py")}, "annotation_source": None, "training": False, "paid_api": False}
    if done and len(done) == len(rows):
        print(json.dumps({"status": "already_complete", "photos": len(done)}), flush=True)
        return
    started = time.perf_counter()
    print(json.dumps({"status": "loading_model", "model": config["model_id"], "device": device, "dtype": config["dtype"]}), flush=True)
    try:
        runner = MLXRunner(config) if args.backend == "mlx" else ModelRunner(config)
    except Exception as error:
        failure = {**provenance, "error": f"{type(error).__name__}: {error}"}
        (args.output / "load_failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise
    provenance["model_load_seconds"] = time.perf_counter() - started
    provenance["model_commit"] = runner.commit
    if device == "mps":
        provenance["mps_allocated_after_load_bytes"] = torch.mps.current_allocated_memory()
        provenance["mps_driver_after_load_bytes"] = torch.mps.driver_allocated_memory()
    elif device == "mlx":
        provenance["mlx_active_after_load_bytes"] = runner.mx.get_active_memory()
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous.get("model_commit") != runner.commit or previous.get("code_sha256") != provenance["code_sha256"] or previous.get("versions") != versions:
            parser.error("Model revision, source code or package versions changed; cannot resume mixed results")
        with (args.output / "resume_events.jsonl").open("a") as stream:
            stream.write(json.dumps(provenance) + "\n")
    else:
        config_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    errors = sum(row.get("error") is not None for row in done.values())
    completed = len(done)
    pending_downloads = []
    with prediction_path.open("a", encoding="utf-8") as predictions, raw_path.open("a", encoding="utf-8") as raw_stream:
        for row in rows:
            photo_id = row["photo_id"]
            if photo_id in done:
                continue
            if args.available_only and not Path(row["resolved_path"]).is_file():
                pending_downloads.append(photo_id)
                continue
            started = time.perf_counter()
            raw = {"photo_id": photo_id, "local_path": row["resolved_path"]}
            result = {"photo_id": photo_id, "boxes": [], "error": None}
            try:
                image_path = Path(row["resolved_path"])
                raw["image_sha256"] = sha256_file(image_path)
                if row.get("sha256") and row["sha256"] != raw["image_sha256"]:
                    raise ValueError("Local image checksum differs from manifest")
                with Image.open(image_path) as original:
                    raw["file_size_pixels"] = list(original.size)
                    image = ImageOps.exif_transpose(original).convert("RGB")
                raw["oriented_size_pixels"] = list(image.size)
                image.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
                raw["inference_size_pixels"] = list(image.size)
                boxes, output, error = runner.predict(image)
                raw["model_output"] = output
                if error:
                    result["error"] = error
                else:
                    result["boxes"] = boxes
                runner.synchronize()
                validate_record(result, allow_errors=True)
            except Exception as error:
                result = {"photo_id": photo_id, "boxes": [], "error": f"{type(error).__name__}: {error}"}
                if device == "mps":
                    torch.mps.empty_cache()
                elif device == "mlx":
                    runner.mx.clear_cache()
            raw["runtime_seconds"] = time.perf_counter() - started
            raw["error"] = result["error"]
            raw["process_rss_bytes"] = psutil.Process().memory_info().rss
            raw["system_available_memory_bytes"] = psutil.virtual_memory().available
            if device == "mps":
                raw["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
                raw["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
            elif device == "mlx":
                raw["mlx_active_memory_bytes"] = runner.mx.get_active_memory()
                raw["mlx_peak_memory_bytes"] = runner.mx.get_peak_memory()
            raw_stream.write(json.dumps(raw, ensure_ascii=False, allow_nan=False) + "\n")
            raw_stream.flush()
            predictions.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            predictions.flush()
            completed += 1
            errors += result["error"] is not None
            if completed % 10 == 0 or result["error"] or completed == len(rows):
                print(json.dumps({"completed": completed, "total": len(rows), "photo_id": photo_id, "boxes": len(result["boxes"]), "errors": errors, "last_seconds": round(raw["runtime_seconds"], 3), "last_error": result["error"]}), flush=True)
            if errors >= args.max_errors:
                print(json.dumps({"status": "stopped_after_errors", "errors": errors}), flush=True)
                break
    summary = {"model": args.model, "completed": completed, "expected": len(rows), "errors": errors, "pending_download_ids": pending_downloads, "finished_utc": datetime.now(timezone.utc).isoformat(), "complete": completed == len(rows), "quality_metrics": None, "quality_status": "Human-reviewed gold is required; no quality score computed"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if errors or completed != len(rows):
        raise SystemExit(1 if errors else 2)


if __name__ == "__main__":
    main()
