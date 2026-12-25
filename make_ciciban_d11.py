#!/usr/bin/env python3
"""Ciciban D11: title (naslov) -> type of the work (vrsta dela).

One row per titled work (with or without text), same rows as D8. The row gets ALL
pages of the work (title page ... last continuation page, same page links as D2-D10).
The prompt gives the title and the closed list of 9 types (order shuffled per row);
the answer is one Slovenian type name:

  zgodba, pesem, uganka, dejavnost, rebus, pismo, strip, dramska igra, drugo

The type is norm_type() of the title block (37 Gemini types merged into 9, article =
story, title-based letter / puzzle fix; see ciciban_chains.py).
- skip titles that occur twice on one page (ambiguous, as D3/D8)
- relative image paths; do NOT split train/test here (use split_grouped/)

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d11.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset11.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter

from ciciban_chains import PageLinks, blocks_of, clean_title, load_pages, norm_type, page_image_name, pages_intro
from make_ciciban_d3 import quote
from make_ciciban_d8 import add_common_args

TYPE_NAMES = {
    "story": "zgodba", "poem": "pesem", "puzzle": "uganka", "activity": "dejavnost",
    "rebus": "rebus", "letter": "pismo", "comic": "strip", "play": "dramska igra", "other": "drugo",
}

PROMPT_TEMPLATES = [
    "Kakšne vrste je delo z naslovom [TITLE]?",
    "Določi vrsto dela [TITLE].",
    "Katere vrste je delo [TITLE]?",
    "Kaj je delo [TITLE]: katera vrsta besedila je to?",
    "Za delo z naslovom [TITLE] določi njegovo vrsto.",
    "Poišči delo [TITLE] in povej, kakšne vrste je.",
    "V katero vrsto spada delo [TITLE]?",
    "Razvrsti delo [TITLE] v eno od vrst.",
    "Kakšno delo je [TITLE]?",
    "Določi zvrst dela z naslovom [TITLE].",
    "Ali je [TITLE] zgodba, pesem ali kaj drugega? Določi vrsto.",
    "Za naslov [TITLE] povej, kakšne vrste je delo.",
    "Kateri vrsti pripada delo [TITLE]?",
    "Preberi delo [TITLE] in določi njegovo vrsto.",
    "Poišči naslov [TITLE] in razvrsti delo.",
]
MULTIPAGE_TEMPLATES = [
    "Delo z naslovom [TITLE] se začne na 1. strani. Kakšne vrste je?",
    "Delo [TITLE] se nadaljuje čez več strani. Določi njegovo vrsto.",
    "Katere vrste je delo [TITLE], ki se začne na 1. strani?",
    "Poišči delo [TITLE] in povej, kakšne vrste je.",
    "V katero vrsto spada delo [TITLE]?",
    "Za delo z naslovom [TITLE] določi njegovo vrsto.",
    "Preberi delo [TITLE] na vseh straneh in določi njegovo vrsto.",
    "Razvrsti delo [TITLE] v eno od vrst.",
]
CHOICES = [
    "Izberi eno od vrst: [LIST].",
    "Možne vrste: [LIST].",
    "Odgovori z eno vrsto s seznama: [LIST].",
    "Vrsta je ena od: [LIST].",
    "Izbiraj med: [LIST].",
]
ANSWER_NOTES = [
    "Odgovori samo z imenom vrste.",
    "Vrni samo ime vrste.",
    "Odgovor naj bo samo vrsta dela.",
    "",
    "",
]


def build_prompt(rng, title, n_pages):
    names = list(TYPE_NAMES.values())
    rng.shuffle(names)
    if n_pages == 1:
        parts = [rng.choice(PROMPT_TEMPLATES)]
    else:
        parts = [pages_intro(n_pages, rng), rng.choice(MULTIPAGE_TEMPLATES)]
    parts += [rng.choice(CHOICES).replace("[LIST]", ", ".join(names)), rng.choice(ANSWER_NOTES)]
    return " ".join(p for p in parts if p).replace("[TITLE]", quote(title))


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D11 QA dataset")
    add_common_args(ap, "dataset11.jsonl")
    args = ap.parse_args()

    stats = Counter()
    types = Counter()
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
                kind = TYPE_NAMES.get(norm_type(block))
                if kind is None:
                    stats["skipped_unknown_type"] += 1
                    continue
                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    stats[f"skipped_{reason}"] += 1
                    continue
                names = [page_image_name(volume, n) for n in [number] + [n for n, _ in parts]]
                if not all(image_ok(n) for n in names):
                    stats["skipped_missing_image"] += 1
                    continue
                prompt = build_prompt(rng, title, len(names))
                sample = {
                    "id": f"{page['page_id']}_{block.get('id', index)}",
                    "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                    "conversations": [
                        {"from": "human", "value": "<image>\n" * len(names) + prompt},
                        {"from": "gpt", "value": kind},
                    ],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                types[kind] += 1

    print("\n=== Combined Ciciban D11 (naslov -> vrsta dela) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print("types:", dict(types.most_common()))
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
