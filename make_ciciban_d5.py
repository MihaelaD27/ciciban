#!/usr/bin/env python3
"""Ciciban D5: title (naslov) -> text + author + illustrator (besedilo + avtor + ilustrator).

Same rows as D3 (make_ciciban_d3.py): one row per titled work with text, joined over
the following pages with the same page links (ciciban_chains.py). The answer is a
JSON object:
    {"besedilo": "...", "avtor": "...", "ilustrator": "..."}

- besedilo: exactly as in D3 (texts of all pages joined; rebus pictures read as words)
- avtor / ilustrator: as annotated, whitespace-normalized, original casing.
  Taken from the title block; if it is empty there, from the first continuation
  page that has one (Ciciban often prints "Napisal ... Narisal ..." at the end).
- missing author      -> "Besedilo nima avtorja."
- missing illustrator -> "Besedilo nima ilustratorja."
- skip blocks without title or text, and titles that occur twice on one page (as D3)
- relative image paths; "image_path" is a string for 1 image, a list for several
- do NOT split train/test here (use split_grouped/)
- include pages with needs_review=True

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d5.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset5.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import PageLinks, block_text, blocks_of, clean_title, is_rebus, load_pages, page_image_name
from ciciban_chains import pages_intro, rebus_note
from make_ciciban_d3 import join_texts, quote

NO_AUTHOR = "Besedilo nima avtorja."
NO_ILLUSTRATOR = "Besedilo nima ilustratorja."
ANSWER_FORMATS = [
    'Odgovori kot JSON: {"besedilo": ..., "avtor": ..., "ilustrator": ...}.',
    'Odgovor zapiši kot JSON: {"besedilo": ..., "avtor": ..., "ilustrator": ...}.',
    'Vrni JSON oblike {"besedilo": ..., "avtor": ..., "ilustrator": ...}.',
    'Odgovori v obliki JSON: {"besedilo": ..., "avtor": ..., "ilustrator": ...}.',
    'Rezultat podaj kot JSON {"besedilo": ..., "avtor": ..., "ilustrator": ...}.',
]

# Single page. [TITLE] -> „title“
PROMPT_TEMPLATES = [
    "Za delo z naslovom [TITLE] vrni besedilo, avtorja in ilustratorja.",
    "Poišči delo [TITLE] in vrni njegovo besedilo, avtorja in ilustratorja.",
    "Naslov: [TITLE]. Vrni besedilo, avtorja in ilustratorja.",
    "Kdo je napisal in kdo ilustriral delo [TITLE]? Vrni tudi besedilo.",
    "Vrni besedilo dela [TITLE] ter ime avtorja in ilustratorja.",
    "Na tej strani poišči naslov [TITLE] in vrni besedilo, avtorja in ilustratorja.",
    "Prepiši besedilo dela [TITLE] in navedi avtorja ter ilustratorja.",
    "Za naslov [TITLE] vrni celotno besedilo, avtorja in ilustratorja.",
    "Kaj piše pod naslovom [TITLE], kdo je avtor in kdo ilustrator?",
    "Vrni besedilo, avtorja in ilustratorja dela z naslovom [TITLE].",
    "Delo [TITLE]: vrni besedilo, avtorja in ilustratorja.",
    "Poišči naslov [TITLE] na strani ter vrni besedilo, avtorja in ilustratorja.",
    "Za delo [TITLE] navedi besedilo, kdo ga je napisal in kdo ga je narisal.",
    "Vrni celotno besedilo dela [TITLE], njegovega avtorja in ilustratorja.",
    "Prepiši delo [TITLE] ter vrni avtorja in ilustratorja.",
    "Kdo je avtor in kdo ilustrator dela [TITLE]? Vrni tudi celotno besedilo.",
    "Za naslov [TITLE] vrni besedilo ter imeni avtorja in ilustratorja, kot sta zapisani.",
    "Vrni besedilo pod naslovom [TITLE] ter avtorja in ilustratorja.",
    "Osredotoči se na delo [TITLE] in vrni besedilo, avtorja in ilustratorja.",
    "Poišči delo z naslovom [TITLE]; vrni besedilo, avtorja in ilustratorja.",
]

# Several pages; a sentence giving the number of pages is put in front.
MULTIPAGE_TEMPLATES = [
    "Za delo z naslovom [TITLE], ki se začne na 1. strani, vrni celotno besedilo, avtorja in ilustratorja.",
    "Poišči delo [TITLE] na 1. strani in vrni besedilo z vseh strani, avtorja in ilustratorja.",
    "Naslov: [TITLE]. Vrni celotno besedilo z vseh strani, avtorja in ilustratorja.",
    "Delo [TITLE] se nadaljuje čez strani. Vrni celotno besedilo, avtorja in ilustratorja.",
    "Prepiši delo [TITLE] od začetka do konca in navedi avtorja ter ilustratorja.",
    "Vrni besedilo dela [TITLE] z vseh podanih strani ter avtorja in ilustratorja.",
    "Kdo je napisal in kdo ilustriral delo [TITLE]? Vrni tudi celotno besedilo z vseh strani.",
    "Za naslov [TITLE] vrni besedilo, tudi nadaljevanje na naslednjih straneh, ter avtorja in ilustratorja.",
    "Vrni celotno besedilo, avtorja in ilustratorja dela [TITLE], ki se začne na 1. strani.",
    "Prepiši delo [TITLE] z vseh strani ter vrni avtorja in ilustratorja.",
]


def clean_name(name):
    if not isinstance(name, str):
        return None
    text = " ".join(name.split()).strip()
    return text or None


def first_name(blocks, field):
    """The first non-empty author/illustrator in blocks (title block first)."""
    for block in blocks:
        name = clean_name(block.get(field))
        if name:
            return name
    return None


def build_prompt(rng, title, n_pages, rebus):
    if n_pages == 1:
        prompt = rng.choice(PROMPT_TEMPLATES).replace("[TITLE]", quote(title))
    else:
        prompt = f"{pages_intro(n_pages, rng)} " + rng.choice(MULTIPAGE_TEMPLATES).replace("[TITLE]", quote(title))
    if rebus:
        prompt += " " + rebus_note(rng)
    return f"{prompt} {rng.choice(ANSWER_FORMATS)}"


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D5 QA dataset")
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path("dataset5.jsonl"))
    ap.add_argument("--approved", type=Path,
                    help="page_links_decisions.json from the review page; use only links marked OK")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Max page images per row; longer works are skipped (0 = no limit)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-check-images", action="store_true",
                    help="Allow missing JPGs (offline testing only)")
    args = ap.parse_args()

    stats = Counter()
    pages = load_pages(args.input, stats)
    decisions = json.loads(args.approved.read_text(encoding="utf-8")) if args.approved else None
    links = PageLinks(pages, decisions)

    def image_ok(name):
        return args.no_check_images or (args.images_dir / name).is_file()

    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as out:
        for (volume, number), page in sorted(pages.items()):
            page_id = page["page_id"]
            if not image_ok(page_image_name(volume, number)):
                stats["missing_images"] += 1
                print(f"WARN: JPG does not exist: {page_image_name(volume, number)}")
                continue
            blocks = blocks_of(page)
            title_counts = Counter(clean_title(b.get("title")) for b in blocks)
            for index, block in enumerate(blocks):
                title = clean_title(block.get("title"))
                if not title:
                    continue
                stats["titled_blocks"] += 1
                text = block_text(block)
                if not text:
                    stats["skipped_no_text"] += 1
                    continue
                if title_counts[title] > 1:
                    stats["skipped_title_twice_on_page"] += 1
                    continue
                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    stats[f"skipped_{reason}"] += 1
                    continue
                names = [page_image_name(volume, number)] + [page_image_name(volume, n) for n, _ in parts]
                if not all(image_ok(n) for n in names):
                    stats["skipped_missing_image"] += 1
                    continue

                work_blocks = [block] + [b for _, b in parts]
                rebus = any(is_rebus(b) for b in work_blocks)
                texts = [t for t in (block_text(b) for b in work_blocks) if t]
                author = first_name(work_blocks, "author")
                illustrator = first_name(work_blocks, "illustrator")
                if author and not clean_name(block.get("author")):
                    stats["author_from_continuation"] += 1
                if illustrator and not clean_name(block.get("illustrator")):
                    stats["illustrator_from_continuation"] += 1
                stats["with_author" if author else "no_author"] += 1
                stats["with_illustrator" if illustrator else "no_illustrator"] += 1

                answer = json.dumps({
                    "besedilo": join_texts(texts),
                    "avtor": author or NO_AUTHOR,
                    "ilustrator": illustrator or NO_ILLUSTRATOR,
                }, ensure_ascii=False)
                sample = {
                    "id": f"{page_id}_{block.get('id', index)}",
                    "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                    "conversations": [
                        {"from": "human", "value": "<image>\n" * len(names)
                         + build_prompt(rng, title, len(names), rebus)},
                        {"from": "gpt", "value": answer},
                    ],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                if rebus:
                    stats["rows_rebus"] += 1

    print("\n=== Combined Ciciban D5 (naslov -> besedilo + avtor + ilustrator) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
