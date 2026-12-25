#!/usr/bin/env python3
"""Ciciban D8: title (naslov) -> boxes of its illustrations (pripadajoče ilustracije).

One row per titled work (with or without text: comics count too). The row gets ALL
pages of the work (title page ... last continuation page, same page links as D2-D6).
The answer is a JSON list of the work's illustration boxes (rebus pictures included):
- 1 page:       [[x1, y1, x2, y2], ...]                       (same format as D1)
- several pages: [{"stran": 1, "box": [x1, y1, x2, y2]}, ...]  (page number 1-based)
boxes sorted by page, then top to bottom, then left to right; duplicates removed.
- a work without illustrations -> NO_ILLUSTRATIONS_ANSWER = "Delo nima ilustracij."
- skip titles that occur twice on one page (ambiguous, as D3)
- relative image paths; do NOT split train/test here (use split_grouped/)

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d8.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset8.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import PageLinks, blocks_of, clean_title, load_pages, page_image_name, pages_intro
from make_ciciban_d1 import normalize_box
from make_ciciban_d3 import quote

NO_ILLUSTRATIONS_ANSWER = "Delo nima ilustracij."

PROMPT_TEMPLATES = [
    "Poišči vse ilustracije, ki pripadajo delu z naslovom [TITLE].",
    "Vrni koordinate ilustracij dela [TITLE].",
    "Katere ilustracije spadajo k delu [TITLE]? Vrni njihove koordinate.",
    "Za naslov [TITLE] vrni boxe vseh pripadajočih ilustracij.",
    "Kje so ilustracije dela [TITLE]?",
    "Vrni bounding boxe ilustracij, ki ilustrirajo delo [TITLE].",
    "Na tej strani poišči delo [TITLE] in vrni koordinate njegovih ilustracij.",
    "Poišči slike, ki pripadajo naslovu [TITLE], in vrni njihove koordinate.",
    "Delo [TITLE]: vrni vse njegove ilustracije kot boxe.",
    "Katere slike ilustrirajo delo [TITLE]? Vrni koordinate.",
    "Za delo z naslovom [TITLE] vrni lokacije vseh ilustracij.",
    "Vrni seznam koordinat ilustracij dela [TITLE].",
    "Poišči vse slike dela [TITLE].",
    "Kje na strani so slike, ki spadajo k naslovu [TITLE]?",
    "Vrni koordinate vseh slik, ki pripadajo besedilu [TITLE].",
    "Osredotoči se na delo [TITLE] in vrni boxe njegovih ilustracij.",
    "Za naslov [TITLE] poišči pripadajoče ilustracije.",
    "Katere ilustracije so narisane k delu [TITLE]?",
    "Vrni boxe slik za delo [TITLE].",
    "Poišči naslov [TITLE] in vrni koordinate ilustracij, ki mu pripadajo.",
]

MULTIPAGE_TEMPLATES = [
    "Delo z naslovom [TITLE] se začne na 1. strani. Vrni vse njegove ilustracije z vseh strani.",
    "Poišči vse ilustracije dela [TITLE], tudi na naslednjih straneh.",
    "Za naslov [TITLE] vrni ilustracije z vseh podanih strani in pri vsaki navedi stran.",
    "Katere ilustracije spadajo k delu [TITLE]? Vrni stran in koordinate vsake.",
    "Delo [TITLE] se nadaljuje čez več strani. Vrni vse pripadajoče ilustracije.",
    "Vrni koordinate in strani vseh ilustracij dela [TITLE].",
    "Poišči slike, ki pripadajo naslovu [TITLE], na vseh straneh.",
    "Za delo [TITLE], ki se začne na 1. strani, vrni boxe vseh ilustracij.",
    "Kje so ilustracije dela [TITLE]? Navedi stran in koordinate.",
    "Vrni vse ilustracije dela [TITLE] od začetka do konca.",
]

ANSWER_FORMATS_SINGLE = [
    "Odgovori kot JSON seznam: [[x1, y1, x2, y2], ...].",
    "Odgovor zapiši kot JSON seznam boxov: [[x1, y1, x2, y2], ...].",
    "Vrni JSON seznam oblike [[x1, y1, x2, y2], ...].",
    "Odgovori v obliki JSON: [[x1, y1, x2, y2], ...].",
    "Rezultat podaj kot JSON seznam [[x1, y1, x2, y2], ...].",
]
ANSWER_FORMATS_MULTI = [
    'Odgovori kot JSON seznam: [{"stran": ..., "box": [x1, y1, x2, y2]}, ...].',
    'Odgovor zapiši kot JSON seznam: [{"stran": ..., "box": [x1, y1, x2, y2]}, ...].',
    'Vrni JSON seznam oblike [{"stran": ..., "box": [x1, y1, x2, y2]}, ...].',
    'Odgovori v obliki JSON: [{"stran": ..., "box": [x1, y1, x2, y2]}, ...].',
    'Rezultat podaj kot JSON seznam [{"stran": ..., "box": [x1, y1, x2, y2]}, ...].',
]


def block_boxes(block, page):
    """Normalized boxes of a block: illustrations ('images') + rebus pictures."""
    width, height = page.get("image_width"), page.get("image_height")
    drawings = [d for d in block.get("images") or [] if isinstance(d, dict)]
    drawings += [s for s in block.get("segments") or []
                 if isinstance(s, dict) and s.get("type") == "image" and s.get("box_2d")]
    out = []
    for drawing in drawings:
        coords = normalize_box(drawing.get("box_2d"), width, height)
        if coords is not None and coords not in out:
            out.append(coords)
    return out


def work_illustrations(pages, volume, work_pages, work_blocks):
    """[(page position 1-based, box)] of a work, sorted by page, top, left."""
    found = []
    for position, (number, block) in enumerate(zip(work_pages, work_blocks), 1):
        for box in block_boxes(block, pages[(volume, number)]):
            if (position, box) not in found:
                found.append((position, box))
    found.sort(key=lambda pb: (pb[0], pb[1][1], pb[1][0]))
    return found


def format_illustrations(found, n_pages):
    """JSON value: list of boxes (1 page) / list of {stran, box} (several) / sentence."""
    if not found:
        return NO_ILLUSTRATIONS_ANSWER
    if n_pages == 1:
        return [box for _, box in found]
    return [{"stran": position, "box": box} for position, box in found]


def add_common_args(ap, default_output):
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path(default_output))
    ap.add_argument("--approved", type=Path,
                    help="page_links_decisions.json from the review page; use only links marked OK")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Skip rows needing more than N pages (0 = no limit)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-check-images", action="store_true",
                    help="Allow missing JPGs (offline testing only)")


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D8 QA dataset")
    add_common_args(ap, "dataset8.jsonl")
    args = ap.parse_args()

    stats = Counter()
    pages = load_pages(args.input, stats)
    decisions = json.loads(args.approved.read_text(encoding="utf-8")) if args.approved else None
    links = PageLinks(pages, decisions)
    rng = random.Random(args.seed)

    def image_ok(name):
        return args.no_check_images or (args.images_dir / name).is_file()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for (volume, number), page in sorted(pages.items()):
            blocks = blocks_of(page)
            title_counts = Counter(clean_title(b.get("title")) for b in blocks)
            for index, block in enumerate(blocks):
                title = clean_title(block.get("title"))
                if not title:
                    continue
                stats["titled_blocks"] += 1
                if title_counts[title] > 1:
                    stats["skipped_title_twice_on_page"] += 1
                    continue
                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    stats[f"skipped_{reason}"] += 1
                    continue
                work_pages = [number] + [n for n, _ in parts]
                work_blocks = [block] + [b for _, b in parts]
                names = [page_image_name(volume, n) for n in work_pages]
                if not all(image_ok(n) for n in names):
                    stats["skipped_missing_image"] += 1
                    continue
                found = work_illustrations(pages, volume, work_pages, work_blocks)
                value = format_illustrations(found, len(names))
                answer = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

                if len(names) == 1:
                    prompt = rng.choice(PROMPT_TEMPLATES).replace("[TITLE]", quote(title))
                    prompt += " " + rng.choice(ANSWER_FORMATS_SINGLE)
                else:
                    prompt = (f"{pages_intro(len(names), rng)} "
                              + rng.choice(MULTIPAGE_TEMPLATES).replace("[TITLE]", quote(title))
                              + " " + rng.choice(ANSWER_FORMATS_MULTI))
                sample = {
                    "id": f"{page['page_id']}_{block.get('id', index)}",
                    "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                    "conversations": [
                        {"from": "human", "value": "<image>\n" * len(names) + prompt},
                        {"from": "gpt", "value": answer},
                    ],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                stats["rows_no_illustrations" if not found else "illustration_boxes"] += 1 if not found else len(found)

    print("\n=== Combined Ciciban D8 (naslov -> pripadajoče ilustracije) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
