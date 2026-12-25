#!/usr/bin/env python3
"""Ciciban D7: full page image -> all titles (naslovi) printed on the page.

One row per scanned page (1 image). The answer is a JSON list of all titles on the
page, in the reading order of the annotation (content block order):
    ["KRIŽANKA", "IGRA S ŠIBICAMI", "UGANKE", "TINČE IN BINČE"]

- titles whitespace-normalized, original casing; a title printed twice on the page
  (e.g. readers' letters "Dragi striček!") is listed twice
- only titles printed on THIS page: a work continued from the previous page does not
  add its title again
- a page without any title -> NO_TITLES_ANSWER = "Na strani ni naslovov."
  (--skip-no-titles leaves such pages out)
- relative image paths; do NOT split train/test here (use split_grouped/)
- include pages with needs_review=True

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d7.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset7.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import blocks_of, clean_title, load_pages, page_image_name

NO_TITLES_ANSWER = "Na strani ni naslovov."

PROMPT_TEMPLATES = [
    "Vrni vse naslove na tej strani.",
    "Kateri naslovi so na tej strani?",
    "Naštej vse naslove del na strani.",
    "Poišči vse naslove na tej strani in jih vrni po vrsti.",
    "Vrni seznam naslovov vseh del na tej strani.",
    "Katera dela so na tej strani? Vrni njihove naslove.",
    "Prepiši vse naslove, ki so na tej strani.",
    "Vrni naslove vseh zgodb, pesmi in drugih del na strani.",
    "Naštej naslove na strani v vrstnem redu branja.",
    "Kakšni so naslovi del na tej strani?",
    "Poišči vse naslove na strani.",
    "Vrni vse naslove, kot so zapisani na strani.",
    "Na tej strani poišči vse naslove in jih naštej.",
    "Katere naslove vidiš na tej strani?",
    "Vrni naslove vseh besedil na tej strani.",
    "Zapiši vse naslove na strani, od zgoraj navzdol.",
    "Naštej vse naslove na podani strani.",
    "Kateri naslovi se pojavijo na tej strani? Vrni jih vse.",
    "Vrni seznam vseh naslovov na strani.",
    "Osredotoči se na naslove in vrni vse, ki so na tej strani.",
]

ANSWER_FORMATS = [
    'Odgovori kot JSON seznam: ["naslov 1", "naslov 2", ...].',
    'Odgovor zapiši kot JSON seznam: ["naslov 1", "naslov 2", ...].',
    'Vrni JSON seznam oblike ["naslov 1", "naslov 2", ...].',
    'Odgovori v obliki JSON: ["naslov 1", "naslov 2", ...].',
    'Rezultat podaj kot JSON seznam ["naslov 1", "naslov 2", ...].',
]


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D7 QA dataset")
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path("dataset7.jsonl"))
    ap.add_argument("--skip-no-titles", action="store_true",
                    help=f"Leave out pages without titles (default: answer {NO_TITLES_ANSWER!r})")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-check-images", action="store_true",
                    help="Allow missing JPGs (offline testing only)")
    args = ap.parse_args()

    stats = Counter()
    pages = load_pages(args.input, stats)
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as out:
        for (volume, number), page in sorted(pages.items()):
            name = page_image_name(volume, number)
            if not args.no_check_images and not (args.images_dir / name).is_file():
                stats["missing_images"] += 1
                print(f"WARN: JPG does not exist: {args.images_dir / name}")
                continue
            titles = [t for t in (clean_title(b.get("title")) for b in blocks_of(page)) if t]
            if not titles:
                if args.skip_no_titles:
                    stats["skipped_no_titles"] += 1
                    continue
                answer = NO_TITLES_ANSWER
                stats["rows_no_titles"] += 1
            else:
                answer = json.dumps(titles, ensure_ascii=False)
                stats["titles"] += len(titles)
            prompt = f"{rng.choice(PROMPT_TEMPLATES)} {rng.choice(ANSWER_FORMATS)}"
            sample = {
                "id": page["page_id"],
                "image_path": f"images/{name}",
                "conversations": [
                    {"from": "human", "value": f"<image>\n{prompt}"},
                    {"from": "gpt", "value": answer},
                ],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stats["qa_samples"] += 1

    print("\n=== Combined Ciciban D7 (vsi naslovi na strani) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
