#!/usr/bin/env python3
"""Ciciban D4: author (avtor) -> title + text (naslov + besedilo) of their work(s).

One QA row per (page, author): the prompt gives the author as printed, the answer is
a JSON list of ALL works by that author that START on that page, in page order:
    [{"naslov": "...", "besedilo": "..."}, ...]
(usually one work; sometimes several, e.g. two poems by the same poet on one page)

Same conventions as make_ciciban_d3.py:
- author and title whitespace-normalized, original casing; text stripped, line breaks kept
- a work that continues on the following pages -> those pages are added as images
  (title page first, in page order) and its text joined over the pages
- rebus: read as normal text, pictures replaced by their words; the prompt says so
- a work WITHOUT a title (untitled block that is not the continuation of a work on
  the previous page) gets "naslov": NO_TITLE_ANSWER = "Besedilo nima naslova."
  (--skip-untitled leaves such works out)
- skip works without author or text
- relative image paths; "image_path" is a string for 1 image, a list for several
- do NOT split train/test here (use split_grouped/)
- include pages with needs_review=True

Page links come from ciciban_chains.py: without --approved only "strict" links,
with --approved page_links_decisions.json only links marked OK.

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d4.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset4.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import PageLinks, block_text, blocks_of, clean_title, is_rebus, load_pages, page_image_name
from ciciban_chains import pages_intro, rebus_note
from make_ciciban_d3 import join_texts

PROMPT_TEMPLATES = [
    "Vrni naslov in besedilo dela, ki ga je napisal avtor [AUTHOR].",
    "Avtor: [AUTHOR]. Vrni naslov in besedilo.",
    "Za avtorja [AUTHOR] vrni naslov in besedilo dela na tej strani.",
    "Kaj je na tej strani napisal avtor [AUTHOR]? Vrni naslov in besedilo.",
    "Poišči delo avtorja [AUTHOR] in vrni naslov ter besedilo.",
    "Vrni naslov in celotno besedilo dela avtorja [AUTHOR].",
    "Avtor [AUTHOR]: kateri je naslov dela in kakšno je besedilo?",
    "Na tej strani poišči delo, pod katerim je podpisan [AUTHOR], in vrni naslov ter besedilo.",
    "Za avtorja [AUTHOR] vrni naslov in besedilo.",
    "Katero delo je napisal [AUTHOR]? Vrni naslov in besedilo.",
    "Vrni naslov ter besedilo za avtorja [AUTHOR].",
    "Poišči ime [AUTHOR] in vrni naslov in besedilo pripadajočega dela.",
    "Vrni delo avtorja [AUTHOR]: naslov in besedilo.",
    "Naslov in besedilo dela, ki ga je napisal [AUTHOR].",
    "Na strani poišči ime [AUTHOR] in vrni naslov ter besedilo pripadajočega dela.",
    "Kakšen je naslov dela avtorja [AUTHOR] in kaj piše v njem?",
    "Za ime avtorja [AUTHOR] vrni naslov in besedilo, kot sta zapisana na strani.",
    "Vrni vsa dela avtorja [AUTHOR] na tej strani, z naslovom in besedilom.",
    "Prepiši naslov in besedilo dela avtorja [AUTHOR].",
    "Osredotoči se na delo avtorja [AUTHOR] in vrni naslov in besedilo.",
]

MULTIPAGE_TEMPLATES = [
    "Vrni naslov in celotno besedilo dela avtorja [AUTHOR], tudi nadaljevanje na naslednjih straneh.",
    "Avtor: [AUTHOR]. Vrni naslov in besedilo z vseh strani.",
    "Za avtorja [AUTHOR] vrni naslov in celotno besedilo dela, ki se začne na 1. strani.",
    "Poišči delo avtorja [AUTHOR] na 1. strani in vrni naslov ter celotno besedilo.",
    "Kaj je napisal avtor [AUTHOR]? Vrni naslov in besedilo, tudi če se nadaljuje na naslednji strani.",
    "Vrni naslov in besedilo dela avtorja [AUTHOR] od začetka do konca.",
    "Delo avtorja [AUTHOR] se lahko nadaljuje čez strani. Vrni naslov in celotno besedilo.",
    "Za ime avtorja [AUTHOR] vrni naslov in besedilo z vseh podanih strani.",
    "Prepiši naslov in celotno besedilo dela avtorja [AUTHOR].",
    "Vrni vsa dela avtorja [AUTHOR], ki se začnejo na 1. strani, z naslovom in celotnim besedilom.",
]

# Used when the author has several works on the page.
SEVERAL_TEMPLATES = [
    "Vrni vsa dela avtorja [AUTHOR] na tej strani, z naslovi in besedili.",
    "Avtor: [AUTHOR]. Vrni naslove in besedila vseh del na strani.",
    "Za avtorja [AUTHOR] vrni naslov in besedilo vsakega dela na tej strani.",
    "Katera dela je na tej strani napisal [AUTHOR]? Vrni naslove in besedila.",
    "Poišči vsa dela, podpisana z imenom [AUTHOR], in vrni naslove ter besedila.",
    "Prepiši naslove in besedila vseh del avtorja [AUTHOR].",
]

ANSWER_FORMATS = [
    'Odgovori kot JSON seznam: [{"naslov": ..., "besedilo": ...}].',
    'Odgovor zapiši kot JSON seznam: [{"naslov": ..., "besedilo": ...}].',
    'Vrni JSON seznam oblike [{"naslov": ..., "besedilo": ...}].',
    'Odgovori v obliki JSON: [{"naslov": ..., "besedilo": ...}].',
    'Rezultat podaj kot JSON seznam [{"naslov": ..., "besedilo": ...}].',
]

# "naslov" of a work that has no title (one fixed sentence, easy to score).
NO_TITLE_ANSWER = "Besedilo nima naslova."


def clean_name(name):
    if not isinstance(name, str):
        return None
    text = " ".join(name.split()).strip()
    return text or None


def build_prompt(rng, author, n_pages, rebus, several=False):
    if several:
        prompt = rng.choice(SEVERAL_TEMPLATES).replace("[AUTHOR]", author)
        if n_pages > 1:
            prompt = f"{pages_intro(n_pages, rng)} {prompt} Dela se lahko nadaljujejo na naslednjih straneh."
    elif n_pages == 1:
        prompt = rng.choice(PROMPT_TEMPLATES).replace("[AUTHOR]", author)
    else:
        prompt = f"{pages_intro(n_pages, rng)} " + rng.choice(MULTIPAGE_TEMPLATES).replace("[AUTHOR]", author)
    if rebus:
        prompt += " " + rebus_note(rng)
    return f"{prompt} {rng.choice(ANSWER_FORMATS)}"


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D4 QA dataset")
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path("dataset4.jsonl"))
    ap.add_argument("--approved", type=Path,
                    help="page_links_decisions.json from the review page; use only links marked OK")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Max page images per row; rows needing more are skipped (0 = no limit)")
    ap.add_argument("--skip-untitled", action="store_true",
                    help="Leave out works without a title (default: naslov = 'Besedilo nima naslova.')")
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

            # author -> list of (title, text, last page number, rebus), in page order
            by_author = {}
            for index, block in enumerate(blocks_of(page)):
                title = clean_title(block.get("title"))
                if not title:
                    # untitled first block joined to the previous page = continuation
                    # of a work that starts there (it is part of that work's text)
                    back = links.back.get((volume, number))
                    if index == 0 and back is not None and links.accepted(back):
                        continue
                    if args.skip_untitled:
                        stats["skipped_untitled"] += 1
                        continue
                    title = NO_TITLE_ANSWER
                    stats["untitled_works"] += 1
                else:
                    stats["titled_blocks"] += 1
                author = clean_name(block.get("author"))
                if not author:
                    stats["skipped_no_author"] += 1
                    continue
                text = block_text(block)
                if not text:
                    stats["skipped_no_text"] += 1
                    continue
                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    stats[f"skipped_{reason}"] += 1
                    by_author.setdefault(author, []).append(None)   # incomplete -> drop author row
                    continue
                texts = [text] + [t for t in (block_text(b) for _, b in parts) if t]
                rebus = is_rebus(block) or any(is_rebus(b) for _, b in parts)
                last = parts[-1][0] if parts else number
                by_author.setdefault(author, []).append((title, join_texts(texts), last, rebus))

            for idx, (author, works) in enumerate(by_author.items()):
                if any(w is None for w in works):
                    stats["skipped_author_rows_incomplete"] += 1
                    continue
                last = max(w[2] for w in works)
                names = [page_image_name(volume, n) for n in range(number, last + 1)]
                if not all(image_ok(n) for n in names):
                    stats["skipped_missing_image"] += 1
                    continue
                answer = json.dumps([{"naslov": t, "besedilo": x} for t, x, _, _ in works],
                                    ensure_ascii=False)
                prompt = build_prompt(rng, author, len(names), any(w[3] for w in works), several=len(works) > 1)
                sample = {
                    "id": f"{page_id}_author_{idx}",
                    "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                    "conversations": [
                        {"from": "human", "value": "<image>\n" * len(names) + prompt},
                        {"from": "gpt", "value": answer},
                    ],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["works_in_answers"] += len(works)
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                stats["rows_with_1_work" if len(works) == 1 else "rows_with_several_works"] += 1
                if any(w[3] for w in works):
                    stats["rows_rebus"] += 1

    print("\n=== Combined Ciciban D4 (avtor -> naslov + besedilo) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
