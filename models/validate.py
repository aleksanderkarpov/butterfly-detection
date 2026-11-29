import argparse
import json
from pathlib import Path

from .schema import load_manifest, validate_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-count", type=int, default=400)
    parser.add_argument("--allow-errors", action="store_true")
    args = parser.parse_args()
    try:
        result = validate_predictions(
            args.predictions,
            [r["photo_id"] for r in load_manifest(args.manifest)],
            args.expected_count,
            args.allow_errors,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
