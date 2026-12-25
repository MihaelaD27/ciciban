#!/usr/bin/env python3
"""Ciciban D1: full page image -> all illustration bounding boxes (incl. rebus pictures).

Same output format as Ilustrirani Slovenec dataset3(2).py:
- 25 Slovenian prompt variants (some adapted to "ilustracije")
- normalized xyxy coordinates in [0, 1]
- boxes sorted top-to-bottom then left-to-right
- rebus pictures (segments of type image) are included as illustrations
- skip pages without illustrations
- one QA sample per scanned PDF page
- do NOT split train/test here
- include pages with needs_review=True

The JPG files are checked in --images-dir, but the saved image_path is RELATIVE:
    images/1945-46_page_0010.jpg

Run from any directory:
  python make_ciciban_d1.py \
    --input /work/home/matejm/IJS/ciciban/out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir /work/home/matejm/IJS/ciciban/images \
    --output /work/home/matejm/IJS/ciciban/dataset1.jsonl

The VLM data loader should resolve relative paths from:
    /work/home/matejm/IJS/ciciban/

Python 3.9+, standard library only.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

PROMPT_TEMPLATES = [
    "Poišči vse ilustracije na tej strani.",
    "Vrni koordinate vseh ilustracij na tej strani.",
    "Najdi vse ilustracije na strani in vrni koordinate.",
    "Vrni boxe vseh ilustracij na tej strani.",
    "Kje so vse ilustracije na tej strani?",
    "Vrni vse ilustracije na strani kot boxe.",
    "Poišči vse ilustracije in vrni njihove koordinate.",
    "Vrni bounding boxe vseh ilustracij na strani.",
    "Najdi vse ilustrirane regije na tej strani.",
    "Vrni lokacije vseh ilustracij na tej strani.",
    "Poišči vse slike na tej strani.",
    "Vrni koordinate vseh slik na tej strani.",
    "Najdi vse slike na strani in vrni koordinate.",
    "Vrni bounding boxe vseh slik na strani.",
    "Poišči vse slikovne regije na tej strani.",
    "Vrni seznam koordinat vseh ilustracij.",
    "Najdi vse boxe ilustracij na tej strani.",
    "Vrni koordinate za vse ilustracije.",
    "Poišči vse regije, kjer so ilustracije.",
    "Vrni vse bounding boxe ilustracij.",
    "Na tej strani najdi vse ilustracije.",
    "Vrni koordinate vseh zaznanih ilustracij.",
    "Poišči vse ilustracije in vrni boxe.",
    "Vrni vse boxe ilustracij.",
    "Kateri boxi pripadajo ilustracijam?",
]

PAGE_ID_PATTERN = re.compile(r"^(\d{4}-\d{2})_page_(\d+)$")


def image_for_page(page_id, images_dir):
    """e.g. 1945-46_page_005 -> /.../images/1945-46_page_0005.jpg"""
    match = PAGE_ID_PATTERN.fullmatch(str(page_id))
    if not match:
        return None
    volume, page_num = match.groups()
    return images_dir / f"{volume}_page_{int(page_num):04d}.jpg"


def normalize_box(box, width, height):
    """Validate original-pixel xyxy box and normalize using annotation dimensions."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(value) for value in box)
        if not (
            width > 0 and height > 0
            and 0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            return None
    except (ValueError, TypeError, OverflowError):
        return None
    return [
        round(x1 / width, 4),
        round(y1 / height, 4),
        round(x2 / width, 4),
        round(y2 / height, 4),
    ]


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D1 QA dataset")
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"),
                    help="Directory containing the JPG files (for existence checks)")
    ap.add_argument("--output", type=Path, default=Path("dataset1.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-check-images", action="store_true",
                    help="Allow missing JPGs (offline testing only)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    stats = Counter()
    seen_pages = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as out:
        for input_path in args.input:
            if not input_path.is_file():
                raise FileNotFoundError(f"Input JSONL missing: {input_path}")

            with input_path.open(encoding="utf-8") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        page = json.loads(line)
                    except json.JSONDecodeError as exc:
                        stats["invalid_json"] += 1
                        print(f"WARN {input_path}:{line_no}: invalid JSON: {exc}")
                        continue
                    if not isinstance(page, dict):
                        stats["invalid_page_records"] += 1
                        print(f"WARN {input_path}:{line_no}: expected a JSON object")
                        continue

                    stats["pages_read"] += 1
                    page_id = page.get("page_id")
                    img = image_for_page(page_id, args.images_dir)
                    if img is None:
                        stats["bad_page_ids"] += 1
                        print(f"WARN: unrecognized page_id {page_id!r}")
                        continue
                    if page_id in seen_pages:
                        stats["duplicate_pages"] += 1
                        print(f"WARN: duplicate page_id {page_id}, skipping")
                        continue
                    if not args.no_check_images and not img.is_file():
                        stats["missing_images"] += 1
                        print(f"WARN: JPG does not exist: {img}")
                        continue

                    width, height = page.get("image_width"), page.get("image_height")
                    if (not isinstance(width, (int, float))
                            or not isinstance(height, (int, float))
                            or width <= 0 or height <= 0):
                        stats["bad_dimensions"] += 1
                        print(f"WARN: missing/bad annotation dimensions: {page_id}")
                        continue
                    if page.get("coordinate_format") not in (None, "xyxy_original_pixels"):
                        stats["unexpected_coordinates"] += 1
                        print(f"WARN: unexpected coordinate format: {page_id}")
                        continue

                    boxes = []
                    unique = set()
                    for block in page.get("content_blocks") or []:
                        if not isinstance(block, dict):
                            continue
                        # Ordinary illustrations ('images') plus rebus pictures
                        # ('segments' of type image), as in make_ciciban_d2.py.
                        rebus = [s for s in block.get("segments") or []
                                 if isinstance(s, dict) and s.get("type") == "image" and s.get("box_2d")]
                        stats["rebus_pictures"] += len(rebus)
                        for drawing in (block.get("images") or []) + rebus:
                            if not isinstance(drawing, dict):
                                continue
                            original = drawing.get("box_2d")
                            coords = normalize_box(original, width, height)
                            if coords is None:
                                stats["invalid_boxes"] += 1
                                print(f"WARN: invalid box on {page_id}: {original}")
                                continue
                            key = tuple(coords)
                            if key not in unique:
                                unique.add(key)
                                boxes.append(coords)

                    # Same convention as Slovenec dataset3(2).py.
                    if not boxes:
                        stats["pages_without_illustrations"] += 1
                        seen_pages.add(page_id)
                        continue

                    boxes.sort(key=lambda b: (b[1], b[0]))
                    prompt = rng.choice(PROMPT_TEMPLATES)
                    sample = {
                        "id": page_id,
                        # Use a relative path in the JSONL, NOT the server absolute path.
                        "image_path": f"images/{img.name}",
                        "conversations": [
                            {"from": "human", "value": f"<image>\n{prompt}"},
                            {"from": "gpt", "value": json.dumps(boxes, ensure_ascii=False)},
                        ],
                    }
                    out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    seen_pages.add(page_id)
                    stats["qa_samples"] += 1
                    stats["illustration_boxes"] += len(boxes)
                    if page.get("needs_review") is True:
                        stats["included_review_pages"] += 1

    print("\n=== Combined Ciciban D1 ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")
    print("NOTE: JPG page geometry must match annotated page crop/orientation.")


if __name__ == "__main__":
    main()
