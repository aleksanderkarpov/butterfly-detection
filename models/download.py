import argparse
import json
import os
from pathlib import Path

from .runners import MODEL_IDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=list(MODEL_IDS))
    parser.add_argument("--cache-dir", type=Path, default=Path("models/cache"))
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    for model in args.models:
        print(json.dumps({"status": "downloading", "model": MODEL_IDS[model]}), flush=True)
        path = snapshot_download(
            MODEL_IDS[model],
            revision=args.revision,
            cache_dir=args.cache_dir,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
            max_workers=2,
        )
        print(json.dumps({"status": "downloaded", "model": MODEL_IDS[model], "snapshot": path}), flush=True)


if __name__ == "__main__":
    main()
