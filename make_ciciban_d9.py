#!/usr/bin/env python3
"""Ciciban D9: all titles of a page -> the illustrations of each title.

One row per page that has at least one title. The prompt GIVES all titles printed on
the page; the model returns, for each title, the boxes of its illustrations:
    [{"naslov": "...", "ilustracije": [...]}, ...]      (same order as in the prompt)
- "ilustracije" as in D8: list of boxes (1 page), list of {"stran", "box"} (several
  pages), or "Delo nima ilustracij."
- the row gets the page plus the following pages as long as one of its works
  continues (up to the last page of the longest work), same page links as D2-D8
- works without a title are not in D9 (a title must be given in the prompt); a work
  continued from the previous page is not either (its title is on that page)
- titles that occur twice on the page are left out (ambiguous); a page whose titles
  are all ambiguous is left out
- relative image paths; do NOT split train/test here (use split_grouped/)

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d9.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset9.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter

from ciciban_chains import PageLinks, blocks_of, clean_title, load_pages, page_image_name, pages_intro
from make_ciciban_d3 import quote
from make_ciciban_d8 import add_common_args, format_illustrations, work_illustrations

# [TITLES] -> „A“, „B“, „C“
PROMPT_TEMPLATES = [
    "Na strani so naslovi: [TITLES]. Za vsak naslov vrni pripadajoče ilustracije.",
    "Naslovi na tej strani: [TITLES]. Poišči ilustracije, ki pripadajo vsakemu od njih.",
    "Za naslove [TITLES] vrni koordinate njihovih ilustracij.",
    "Na tej strani so dela [TITLES]. Katere ilustracije spadajo h kateremu delu?",
    "Podani so naslovi [TITLES]. Vsakemu naslovu pripiši njegove ilustracije.",
    "Za vsako delo ([TITLES]) vrni boxe pripadajočih ilustracij.",
    "Poišči ilustracije za naslove [TITLES] in jih razvrsti po delih.",
    "Katere ilustracije pripadajo naslovom [TITLES]? Vrni koordinate za vsak naslov.",
    "Na strani so naslovi [TITLES]. Za vsakega vrni seznam ilustracij.",
    "Naslovi: [TITLES]. Vrni ilustracije vsakega dela.",
    "Za naslove [TITLES] poišči pripadajoče slike in vrni njihove koordinate.",
    "Vsakemu od naslovov [TITLES] dodaj ilustracije, ki mu pripadajo.",
    "Na tej strani najdi ilustracije za vsa dela: [TITLES].",
    "Razvrsti ilustracije na strani k naslovom [TITLES].",
    "Za dela [TITLES] vrni, katere ilustracije so njihove.",
]

# Used when the page has only ONE title (singular wording).
SINGLE_TITLE_TEMPLATES = [
    "Na strani je naslov [TITLES]. Vrni pripadajoče ilustracije.",
    "Naslov na tej strani: [TITLES]. Poišči ilustracije, ki mu pripadajo.",
    "Za naslov [TITLES] vrni koordinate njegovih ilustracij.",
    "Na tej strani je delo [TITLES]. Katere ilustracije spadajo k njemu?",
    "Podan je naslov [TITLES]. Pripiši mu njegove ilustracije.",
    "Za delo [TITLES] vrni boxe pripadajočih ilustracij.",
    "Naslov: [TITLES]. Vrni ilustracije tega dela.",
    "Na tej strani najdi ilustracije dela [TITLES].",
]

MULTI_NOTES = [
    "Besedila se lahko nadaljujejo na naslednjih straneh; pri vsaki ilustraciji navedi stran.",
    "Ilustracije so lahko tudi na naslednjih straneh; navedi stran in koordinate.",
    "Upoštevaj vse podane strani in pri vsaki ilustraciji zapiši stran.",
]

ANSWER_FORMATS = [
    'Odgovori kot JSON seznam: [{"naslov": ..., "ilustracije": [...]}, ...].',
    'Odgovor zapiši kot JSON seznam: [{"naslov": ..., "ilustracije": [...]}, ...].',
    'Vrni JSON seznam oblike [{"naslov": ..., "ilustracije": [...]}, ...].',
    'Odgovori v obliki JSON: [{"naslov": ..., "ilustracije": [...]}, ...].',
    'Rezultat podaj kot JSON seznam [{"naslov": ..., "ilustracije": [...]}, ...].',
]


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D9 QA dataset")
    add_common_args(ap, "dataset9.jsonl")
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
            works, incomplete = [], False     # (title, work pages, work blocks)
            for block in blocks:
                title = clean_title(block.get("title"))
                if not title:
                    continue
                if title_counts[title] > 1:
                    stats["titles_left_out_twice_on_page"] += 1
                    continue
                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    incomplete = True
                    break
                works.append((title, [number] + [n for n, _ in parts], [block] + [b for _, b in parts]))
            if incomplete:
                stats["skipped_too_many_pages"] += 1
                continue
            if not works:
                stats["skipped_no_titles"] += 1
                continue

            last = max(wp[-1] for _, wp, _ in works)
            row_pages = list(range(number, last + 1))
            names = [page_image_name(volume, n) for n in row_pages]
            if not all(image_ok(n) for n in names):
                stats["skipped_missing_image"] += 1
                continue

            answer = []
            for title, work_pages, work_blocks in works:
                found = work_illustrations(pages, volume, work_pages, work_blocks)
                # page positions relative to the row (the row starts on this page)
                found = [(work_pages[pos - 1] - number + 1, box) for pos, box in found]
                answer.append({"naslov": title, "ilustracije": format_illustrations(found, len(names))})
                stats["works"] += 1
                stats["works_no_illustrations" if not found else "illustration_boxes"] += 1 if not found else len(found)

            titles = ", ".join(quote(t) for t, _, _ in works)
            templates = SINGLE_TITLE_TEMPLATES if len(works) == 1 else PROMPT_TEMPLATES
            prompt = rng.choice(templates).replace("[TITLES]", titles)
            if len(names) > 1:
                prompt = f"{pages_intro(len(names), rng)} {prompt} {rng.choice(MULTI_NOTES)}"
            prompt += " " + rng.choice(ANSWER_FORMATS)
            sample = {
                "id": page["page_id"],
                "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                "conversations": [
                    {"from": "human", "value": "<image>\n" * len(names) + prompt},
                    {"from": "gpt", "value": json.dumps(answer, ensure_ascii=False)},
                ],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stats["qa_samples"] += 1
            stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1

    print("\n=== Combined Ciciban D9 (vsi naslovi -> pripadajoče ilustracije) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
