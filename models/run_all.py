import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/main_manifest.csv"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--qwen-backend", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--available-only", action="store_true")
    args = parser.parse_args()
    for model in ("dino", "owlv2", "qwen"):
        command = [
            sys.executable,
            "-m",
            "models.run",
            "--model",
            model,
            "--manifest",
            str(args.manifest),
            "--output",
            str(args.output / model),
            "--max-side",
            str(args.max_side),
        ]
        if model == "qwen" and args.qwen_backend == "mlx":
            command.extend(["--backend", "mlx"])
        else:
            command.extend(["--device", args.device])
        if args.limit:
            command.extend(["--limit", str(args.limit)])
        if args.resume:
            command.append("--resume")
        if args.offline:
            command.append("--offline")
        if args.available_only:
            command.append("--available-only")
        completed = subprocess.run(command, check=False)
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
