#!/usr/bin/env python3
"""Ciciban D6: illustration bounding box -> title + author + illustrator of its work.

Exactly the D2 rows (make_ciciban_d2.py, same boxes, same pages, same titles): one row
per illustration (rebus pictures included), with ALL pages of the work it belongs to.
The answer is a JSON object:
    {"naslov": "...", "avtor": "...", "ilustrator": "..."}

- naslov: as in D2 ("Ilustracija nima naslova." for a work without a title)
- avtor / ilustrator: as annotated, whitespace-normalized, original casing; from the
  title block, and if empty there, from the first continuation page of the work that
  has one (all those pages are in the row, so the name is always visible)
- missing author      -> "Besedilo nima avtorja."
- missing illustrator -> "Besedilo nima ilustratorja."
- relative image paths; "image_path" is a string for 1 image, a list for several
- do NOT split train/test here (use split_grouped/)

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d6.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset6.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter

from make_ciciban_d2 import add_common_args, build_prompt, illustration_items, row, NO_TITLE_ANSWER
from make_ciciban_d5 import NO_AUTHOR, NO_ILLUSTRATOR, clean_name, first_name

# Single page. [COORDS] -> "[x1, y1, x2, y2]"
PROMPT_TEMPLATES = [
    "Za ilustracijo na [COORDS] vrni naslov dela, avtorja in ilustratorja.",
    "Kateremu delu pripada ilustracija na [COORDS]? Vrni naslov, avtorja in ilustratorja.",
    "Ilustracija na [COORDS]: vrni naslov, avtorja in ilustratorja dela.",
    "Za sliko na [COORDS] povej naslov dela, kdo ga je napisal in kdo ga je ilustriral.",
    "Vrni naslov, avtorja in ilustratorja dela, ki mu pripada slika na [COORDS].",
    "Kdo je avtor in kdo ilustrator dela z ilustracijo na [COORDS]? Vrni tudi naslov.",
    "Poišči ilustracijo na [COORDS] in vrni naslov, avtorja in ilustratorja pripadajočega dela.",
    "Za območje [COORDS] vrni naslov dela ter imeni avtorja in ilustratorja.",
    "Na tej strani je ilustracija na [COORDS]. Vrni naslov, avtorja in ilustratorja dela.",
    "Kakšen je naslov dela z ilustracijo na [COORDS], kdo ga je napisal in kdo narisal?",
    "Za ilustracijo na koordinatah [COORDS] vrni naslov, avtorja in ilustratorja.",
    "Slika na [COORDS]: kateremu delu pripada, kdo je avtor in kdo ilustrator?",
    "Vrni naslov dela za ilustracijo [COORDS] ter njegovega avtorja in ilustratorja.",
    "Osredotoči se na ilustracijo na [COORDS] in vrni naslov, avtorja in ilustratorja dela.",
    "H kateremu delu spada slika na [COORDS]? Navedi naslov, avtorja in ilustratorja.",
    "Za sliko na [COORDS] vrni naslov besedila ter avtorja in ilustratorja, kot so zapisani.",
    "Na podani strani poišči sliko na [COORDS] in vrni naslov, avtorja in ilustratorja.",
    "Kdo je narisal ilustracijo na [COORDS], kdo je napisal pripadajoče delo in kako je naslov?",
    "Ilustracija na [COORDS] pripada nekemu delu. Vrni njegov naslov, avtorja in ilustratorja.",
    "Za ilustracijo na [COORDS] navedi naslov, avtorja in ilustratorja.",
]

# Several pages. [COORDS] -> "[x1, y1, x2, y2] na K. strani"; the page-count sentence is put in front.
MULTIPAGE_TEMPLATES = [
    "Za ilustracijo na [COORDS] vrni naslov dela, avtorja in ilustratorja.",
    "Kateremu delu pripada ilustracija na [COORDS]? Vrni naslov, avtorja in ilustratorja.",
    "Ilustracija na [COORDS]: vrni naslov, avtorja in ilustratorja dela.",
    "Vrni naslov, avtorja in ilustratorja dela, ki mu pripada slika na [COORDS].",
    "Kdo je avtor in kdo ilustrator dela z ilustracijo na [COORDS]? Vrni tudi naslov.",
    "Poišči ilustracijo na [COORDS] in vrni naslov, avtorja in ilustratorja pripadajočega dela.",
    "Delo se nadaljuje čez več strani. Za ilustracijo na [COORDS] vrni naslov, avtorja in ilustratorja.",
    "Naslov, avtor in ilustrator so lahko na drugi strani. Za sliko na [COORDS] jih vrni.",
    "Za sliko na [COORDS] vrni naslov dela ter avtorja in ilustratorja, kot so zapisani na straneh.",
    "Kdo je narisal ilustracijo na [COORDS], kdo je napisal pripadajoče delo in kako je naslov?",
    "Osredotoči se na ilustracijo na [COORDS] in vrni naslov, avtorja in ilustratorja dela.",
    "H kateremu delu spada slika na [COORDS]? Navedi naslov, avtorja in ilustratorja.",
]

ANSWER_FORMATS = [
    'Odgovori kot JSON: {"naslov": ..., "avtor": ..., "ilustrator": ...}.',
    'Odgovor zapiši kot JSON: {"naslov": ..., "avtor": ..., "ilustrator": ...}.',
    'Vrni JSON oblike {"naslov": ..., "avtor": ..., "ilustrator": ...}.',
    'Odgovori v obliki JSON: {"naslov": ..., "avtor": ..., "ilustrator": ...}.',
    'Rezultat podaj kot JSON {"naslov": ..., "avtor": ..., "ilustrator": ...}.',
]


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D6 QA dataset")
    add_common_args(ap, "dataset6.jsonl")
    args = ap.parse_args()

    stats = Counter()
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for page_id, items in illustration_items(args, stats):
            for idx, (coords, title, names, box_page, work_blocks) in enumerate(items):
                author = first_name(work_blocks, "author")
                illustrator = first_name(work_blocks, "illustrator")
                if author and not clean_name(work_blocks[0].get("author")):
                    stats["author_from_continuation"] += 1
                if illustrator and not clean_name(work_blocks[0].get("illustrator")):
                    stats["illustrator_from_continuation"] += 1
                stats["with_author" if author else "no_author"] += 1
                stats["with_illustrator" if illustrator else "no_illustrator"] += 1

                prompt = build_prompt(rng, coords, len(names), box_page, PROMPT_TEMPLATES, MULTIPAGE_TEMPLATES)
                prompt += " " + rng.choice(ANSWER_FORMATS)
                answer = json.dumps({
                    "naslov": title,
                    "avtor": author or NO_AUTHOR,
                    "ilustrator": illustrator or NO_ILLUSTRATOR,
                }, ensure_ascii=False)
                out.write(json.dumps(row(f"{page_id}_box_{idx}", names, prompt, answer), ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                if title == NO_TITLE_ANSWER:
                    stats["rows_no_title"] += 1

    links_used = stats.pop("_links")
    print("\n=== Combined Ciciban D6 (ilustracija -> naslov + avtor + ilustrator) ===")
    for key, value in sorted(stats.items()):
        if value:
            print(f"{key}: {value}")
    print(f"Page links used: {links_used}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
