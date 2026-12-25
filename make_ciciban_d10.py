#!/usr/bin/env python3
"""Ciciban D10: full extraction of connected pages (celotna ekstrakcija).

One row per GROUP OF CONNECTED PAGES (pages joined by the accepted page links of
ciciban_chains.py, the same links as D2-D9; no page limit by default). The model gets
all pages of the group and returns every work on them, in reading order, as JSON:

  [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": ...}, ...]

- a work that continues over a page break is written ONCE, with its whole text
  (continuation text joined as in D3) and the illustrations from all its pages
- missing values get fixed sentences:
    naslov      "Besedilo nima naslova."   (own untitled work, as D4)
    avtor       "Besedilo nima avtorja."   (as D5/D6)
    ilustrator  "Besedilo nima ilustratorja."
    besedilo    "Delo nima besedila."      (comics / picture-only works)
    ilustracije "Delo nima ilustracij."    (as D8/D9)
- ilustracije: 1 page -> [[x1, y1, x2, y2], ...]; several pages ->
  [{"stran": K, "box": [...]}, ...] (as D8); rebus pictures included
- rebus text rebuilt from its segments (picture words as plain words, as D3)
- a page without any content blocks -> "Na strani ni del."
- relative image paths; do NOT split train/test here (use split_grouped/)

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d10.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset10.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter

from ciciban_chains import (PageLinks, block_text, blocks_of, clean_title, is_rebus, load_pages,
                            page_image_name, pages_intro, rebus_note)
from make_ciciban_d3 import join_texts
from make_ciciban_d4 import NO_TITLE_ANSWER
from make_ciciban_d5 import NO_AUTHOR, NO_ILLUSTRATOR, first_name
from make_ciciban_d8 import add_common_args, block_boxes, format_illustrations

NO_TEXT_ANSWER = "Delo nima besedila."
EMPTY_PAGE_ANSWER = "Na strani ni del."

PROMPT_TEMPLATES = [
    "Iz strani izlušči vsa dela: naslov, avtorja, ilustratorja, besedilo in ilustracije.",
    "Za vsako delo na strani vrni naslov, avtorja, ilustratorja, celotno besedilo in koordinate ilustracij.",
    "Preberi celo stran in za vsako delo zapiši naslov, avtorja, ilustratorja, besedilo in ilustracije.",
    "Izvleci vso vsebino strani po delih: naslov, avtor, ilustrator, besedilo, ilustracije.",
    "Naredi popolno ekstrakcijo strani: za vsako delo naslov, avtorja, ilustratorja, besedilo in boxe ilustracij.",
    "Poišči vsa dela na strani in za vsako vrni naslov, avtorja, ilustratorja, besedilo in ilustracije.",
    "Zapiši vsebino strani: vsa dela z naslovom, avtorjem, ilustratorjem, besedilom in ilustracijami.",
    "Katera dela so na strani? Za vsako vrni naslov, avtorja, ilustratorja, besedilo in koordinate ilustracij.",
    "Razčleni stran na dela in za vsako navedi naslov, avtorja, ilustratorja, besedilo in ilustracije.",
    "Vrni vse naslove, besedila, avtorje, ilustratorje in ilustracije na strani, urejeno po delih.",
]

MULTIPAGE_TEMPLATES = [
    "Iz vseh strani izlušči vsa dela: naslov, avtorja, ilustratorja, besedilo in ilustracije.",
    "Za vsako delo na teh straneh vrni naslov, avtorja, ilustratorja, celotno besedilo in ilustracije.",
    "Preberi vse strani in za vsako delo zapiši naslov, avtorja, ilustratorja, besedilo in ilustracije. Delo, ki se nadaljuje na naslednji strani, zapiši samo enkrat.",
    "Naredi popolno ekstrakcijo strani: za vsako delo naslov, avtorja, ilustratorja, besedilo in ilustracije z navedbo strani.",
    "Poišči vsa dela na podanih straneh. Besedilo, ki se nadaljuje čez stran, združi v eno delo.",
    "Izvleci vso vsebino strani po delih: naslov, avtor, ilustrator, besedilo, ilustracije.",
    "Katera dela so na teh straneh? Za vsako vrni naslov, avtorja, ilustratorja, celotno besedilo in ilustracije.",
    "Razčleni strani na dela. Za vsako delo navedi naslov, avtorja, ilustratorja, besedilo in ilustracije; pri ilustracijah navedi tudi stran.",
    "Vrni vse naslove, besedila, avtorje, ilustratorje in ilustracije na straneh, urejeno po delih.",
    "Zapiši vsebino vseh strani: vsa dela z naslovom, avtorjem, ilustratorjem, besedilom in ilustracijami.",
]

ANSWER_FORMATS_SINGLE = [
    'Odgovori kot JSON seznam: [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [[x1, y1, x2, y2], ...]}, ...].',
    'Odgovor zapiši kot JSON seznam objektov s ključi "naslov", "avtor", "ilustrator", "besedilo" in "ilustracije" ([[x1, y1, x2, y2], ...]).',
    'Vrni JSON oblike [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [[x1, y1, x2, y2], ...]}, ...].',
    'Odgovori v obliki JSON: [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [[x1, y1, x2, y2], ...]}, ...].',
    'Rezultat podaj kot JSON seznam, za vsako delo en objekt s ključi "naslov", "avtor", "ilustrator", "besedilo", "ilustracije".',
]
ANSWER_FORMATS_MULTI = [
    'Odgovori kot JSON seznam: [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [{"stran": ..., "box": [x1, y1, x2, y2]}, ...]}, ...].',
    'Odgovor zapiši kot JSON seznam objektov s ključi "naslov", "avtor", "ilustrator", "besedilo" in "ilustracije" ([{"stran": ..., "box": [x1, y1, x2, y2]}, ...]).',
    'Vrni JSON oblike [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [{"stran": ..., "box": [x1, y1, x2, y2]}, ...]}, ...].',
    'Odgovori v obliki JSON: [{"naslov": ..., "avtor": ..., "ilustrator": ..., "besedilo": ..., "ilustracije": [{"stran": ..., "box": [x1, y1, x2, y2]}, ...]}, ...].',
    'Rezultat podaj kot JSON seznam, za vsako delo en objekt s ključi "naslov", "avtor", "ilustrator", "besedilo", "ilustracije" (z navedbo strani).',
]
MISSING_NOTES = [
    'Če kaj manjka, zapiši "Besedilo nima naslova.", "Besedilo nima avtorja.", "Besedilo nima ilustratorja.", "Delo nima besedila." ali "Delo nima ilustracij."',
    'Za manjkajoče podatke uporabi stavke "Besedilo nima naslova.", "Besedilo nima avtorja.", "Besedilo nima ilustratorja.", "Delo nima besedila." in "Delo nima ilustracij."',
    "",
    "",
    "",
]


def connected_groups(pages, links):
    """[(volume, [page numbers])]: consecutive pages joined by accepted links."""
    groups = []
    for (volume, number) in sorted(pages):
        link = links.back.get((volume, number))
        if groups and link is not None and links.accepted(link) \
                and groups[-1][0] == volume and groups[-1][1][-1] == number - 1:
            groups[-1][1].append(number)
        else:
            groups.append((volume, [number]))
    return groups


def group_works(pages, volume, numbers):
    """Works of a group in reading order: [{"title", "parts": [(position, block)]}].
    The first block of a later page continues the last work of the previous page."""
    works = []
    for position, number in enumerate(numbers, 1):
        for index, block in enumerate(blocks_of(pages[(volume, number)])):
            if index == 0 and position > 1 and works:
                works[-1]["parts"].append((position, block))
            else:
                works.append({"title": clean_title(block.get("title")), "parts": [(position, block)]})
    return works


def work_entry(pages, volume, numbers, work, stats):
    blocks = [b for _, b in work["parts"]]
    texts = [t for t in (block_text(b) for b in blocks) if t]
    found = []
    for position, block in work["parts"]:
        for box in block_boxes(block, pages[(volume, numbers[position - 1])]):
            if (position, box) not in found:
                found.append((position, box))
    found.sort(key=lambda pb: (pb[0], pb[1][1], pb[1][0]))
    entry = {
        "naslov": work["title"] or NO_TITLE_ANSWER,
        "avtor": first_name(blocks, "author") or NO_AUTHOR,
        "ilustrator": first_name(blocks, "illustrator") or NO_ILLUSTRATOR,
        "besedilo": join_texts(texts) if texts else NO_TEXT_ANSWER,
        "ilustracije": format_illustrations(found, len(numbers)),
    }
    stats["works"] += 1
    stats["works_over_page_break"] += len({p for p, _ in work["parts"]}) > 1
    for key, missing in (("naslov", NO_TITLE_ANSWER), ("avtor", NO_AUTHOR), ("ilustrator", NO_ILLUSTRATOR),
                         ("besedilo", NO_TEXT_ANSWER)):
        stats[f"works_no_{key}"] += entry[key] == missing
    stats["works_no_ilustracije"] += not found
    stats["illustration_boxes"] += len(found)
    return entry, any(is_rebus(b) for b in blocks)


def build_prompt(rng, n_pages, rebus):
    if n_pages == 1:
        parts = [rng.choice(PROMPT_TEMPLATES), rng.choice(ANSWER_FORMATS_SINGLE)]
    else:
        parts = [pages_intro(n_pages, rng), rng.choice(MULTIPAGE_TEMPLATES), rng.choice(ANSWER_FORMATS_MULTI)]
    parts.append(rng.choice(MISSING_NOTES))
    if rebus:
        parts.append(rebus_note(rng))
    return " ".join(p for p in parts if p)


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D10 QA dataset")
    add_common_args(ap, "dataset10.jsonl")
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
        for volume, numbers in connected_groups(pages, links):
            if args.max_pages and len(numbers) > args.max_pages:
                stats["skipped_too_many_pages"] += 1
                continue
            names = [page_image_name(volume, n) for n in numbers]
            if not all(image_ok(n) for n in names):
                stats["skipped_missing_image"] += 1
                continue
            works = group_works(pages, volume, numbers)
            entries = [work_entry(pages, volume, numbers, w, stats) for w in works]
            if entries:
                answer = json.dumps([e for e, _ in entries], ensure_ascii=False)
            else:
                answer = EMPTY_PAGE_ANSWER
                stats["rows_empty_page"] += 1
            prompt = build_prompt(rng, len(names), any(r for _, r in entries))
            first_id = pages[(volume, numbers[0])]["page_id"]
            sample = {
                "id": first_id if len(names) == 1 else f"{first_id}_to_{numbers[-1]:04d}",
                "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                "conversations": [
                    {"from": "human", "value": "<image>\n" * len(names) + prompt},
                    {"from": "gpt", "value": answer},
                ],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            stats["qa_samples"] += 1
            stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
            stats["max_pages_in_row"] = max(stats["max_pages_in_row"], len(names))
            stats["max_answer_chars"] = max(stats["max_answer_chars"], len(answer))

    print("\n=== Combined Ciciban D10 (celotna ekstrakcija) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
