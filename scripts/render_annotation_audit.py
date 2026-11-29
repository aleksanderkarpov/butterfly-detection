import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.schema import load_manifest, read_jsonl, sha256_file, unique_object, validate_record


def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_object)


def records_from_rows(rows, box_field):
    if not isinstance(rows, list):
        raise ValueError("Expected an annotation array or an audit queue with items")
    records = {}
    for row in rows:
        raw_id = row.get("photo_id", row.get("pid"))
        if isinstance(raw_id, bool) or not str(raw_id).isascii() or not str(raw_id).isdigit():
            raise ValueError("Invalid photo ID")
        pid = int(raw_id)
        record = {"photo_id": pid, "boxes": row.get(box_field), "error": row.get("error")}
        validate_record(record)
        if pid in records:
            raise ValueError(f"Duplicate photo ID: {pid}")
        records[pid] = record
    return records


def annotation_records(path):
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    return records_from_rows(read_json(path), "boxes")


def outlined(image, boxes):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    colors = ("#12ff59", "#ed39dc", "#00d9ff", "#ffb700", "#ee3322")
    for number, box in enumerate(boxes):
        x1, y1 = box["left"] * width, box["top"] * height
        x2, y2 = (box["left"] + box["width"]) * width, (box["top"] + box["height"]) * height
        draw.rectangle(
            (min(width - 1, x1), min(height - 1, y1), min(width - 1, x2), min(height - 1, y2)),
            outline=colors[number % len(colors)],
            width=max(2, round(max(width, height) / 600)),
        )
    return result


def clipped_text(draw, value, width, font):
    text = str(value)
    while text and draw.textlength(text, font=font) > width:
        text = text[:-1]
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--audit-queue", type=Path)
    parser.add_argument("--ids", nargs="+", type=int)
    parser.add_argument("--overlay-ids", nargs="+", type=int, default=[])
    parser.add_argument("--per-page", type=int, choices=(8, 9, 10, 12), default=9)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if not args.annotations and not args.audit_queue:
            raise ValueError("Provide --annotations and/or --audit-queue; no database is opened")
        manifest = {row["photo_id"]: row for row in load_manifest(args.manifest)}
        audit = read_json(args.audit_queue) if args.audit_queue else None
        queue_records = records_from_rows(audit["items"], "boxes_before_audit") if audit else None
        records = annotation_records(args.annotations) if args.annotations else queue_records
        ids = list(queue_records) if queue_records is not None else list(records)
        if args.ids:
            if len(set(args.ids)) != len(args.ids) or not set(args.ids) <= set(ids):
                raise ValueError("Requested IDs must be unique and present in the selected annotation source")
            ids = args.ids
        if not ids or not set(ids) <= set(records) or not set(ids) <= set(manifest):
            raise ValueError("Selected annotations and manifest must contain the same requested IDs")
        if not set(args.overlay_ids) <= set(ids):
            raise ValueError("Overlay IDs must be present in the contact-sheet selection")
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Choose an empty output directory; existing audit views are preserved")
        args.output.mkdir(parents=True, exist_ok=True)
        columns = 3 if args.per_page in (9, 12) else 4 if args.per_page == 8 else 5
        cell_width, cell_height, top = 600, 650, 82
        font = ImageFont.load_default(size=20)
        small_font = ImageFont.load_default(size=16)
        entries, pages = [], []
        for offset in range(0, len(ids), args.per_page):
            page_ids = ids[offset : offset + args.per_page]
            canvas = Image.new(
                "RGB",
                (columns * cell_width, math.ceil(len(page_ids) / columns) * cell_height + 35),
                "#f4f4f4",
            )
            draw = ImageDraw.Draw(canvas)
            page_name = f"contact_{len(pages) + 1:03d}.jpg"
            for index, pid in enumerate(page_ids):
                row, record = manifest[pid], records[pid]
                source = Path(row["resolved_path"])
                checksum = sha256_file(source)
                expected = row.get("sha256") or row.get("expected_sha256")
                if expected and checksum != expected:
                    raise ValueError(f"Image checksum differs from manifest for photo {pid}")
                with Image.open(source) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                entry = {
                    "photo_id": pid,
                    "contact_page": page_name,
                    "cell": index + 1,
                    "source_path": str(source),
                    "image_sha256": checksum,
                    "display_size_pixels": list(image.size),
                    "box_count": len(record["boxes"]),
                }
                if pid in args.overlay_ids:
                    overlay_name = f"{pid}_overlay.jpg"
                    outlined(image, record["boxes"]).save(args.output / overlay_name, quality=95)
                    entry["overlay"] = overlay_name
                image.thumbnail((cell_width - 20, cell_height - top - 15), Image.Resampling.LANCZOS)
                tile = outlined(image, record["boxes"])
                x, y = index % columns * cell_width, index // columns * cell_height
                draw.text((x + 10, y + 8), f"{pid}   boxes: {len(record['boxes'])}", font=font, fill="black")
                draw.text(
                    (x + 10, y + 36),
                    clipped_text(draw, row.get("source_taxon_group", ""), cell_width - 20, small_font),
                    font=small_font,
                    fill="#333333",
                )
                draw.text(
                    (x + 10, y + 58),
                    "EMPTY ANNOTATION" if not record["boxes"] else "ANNOTATION TO INSPECT",
                    font=small_font,
                    fill="#333333",
                )
                canvas.paste(
                    tile,
                    (x + (cell_width - tile.width) // 2, y + top + (cell_height - top - tile.height) // 2),
                )
                entries.append(entry)
            draw.text(
                (10, canvas.height - 27),
                "RENDER ONLY: no audit verdicts or annotation changes were produced",
                font=small_font,
                fill="#333333",
            )
            canvas.save(args.output / page_name, quality=93)
            pages.append({"file": page_name, "photo_ids": page_ids})
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "render_only": True,
            "audit_performed": False,
            "annotations_modified": False,
            "database_opened": False,
            "model_predictions_used": False,
            "manifest_sha256": sha256_file(args.manifest),
            "annotations_path": str(args.annotations.resolve()) if args.annotations else None,
            "annotations_sha256": sha256_file(args.annotations) if args.annotations else None,
            "audit_queue_path": str(args.audit_queue.resolve()) if args.audit_queue else None,
            "audit_queue_sha256": sha256_file(args.audit_queue) if args.audit_queue else None,
            "boxes_source": "annotations" if args.annotations else "audit_queue.boxes_before_audit",
            "photos": len(entries),
            "pages": pages,
            "items": entries,
        }
        (args.output / "render_index.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "photos": len(entries),
                    "contact_pages": len(pages),
                    "overlays": len(args.overlay_ids),
                    "audit_performed": False,
                }
            )
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
