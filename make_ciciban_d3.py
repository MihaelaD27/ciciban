#!/usr/bin/env python3
"""Ciciban D3: title (naslov) -> text (besedilo) of the work.

ONE dataset, one QA row per titled work (content block with a title and text):
- work fits on its page              -> 1 image, answer = the block's text
- work continues on following pages  -> all its pages (title page first, in page order),
  answer = the texts of all pages joined

Conventions (as make_ciciban_d1.py / make_ciciban_d2.py):
- Slovenian prompt variants with [TITLE] (title in „…“ quotes)
- answer = annotated text, stripped; line breaks inside the text are kept
- page texts are joined with a line break if the previous part ends a sentence,
  otherwise with a space (the sentence continues over the page break)
- relative image paths; "image_path" is a string for 1 image, a list for several
- rebus: the whole text is read as one normal text, each picture replaced by the
  word it stands for (in capitals if the rebus is in capitals); the prompt of a
  rebus row says to read pictures as words
  (--rebus-format brackets: picture words in [square brackets], none: skip rebuses)
- skip blocks without text (comics) and titles that occur twice on one page
- do NOT split train/test here (use split_grouped/)
- include pages with needs_review=True

Pages are linked with ciciban_chains.py (shared with D2): the last block of a page
continues on the next page when that page's first block has no title. Without
--approved only "strict" links (same block type) are used; with --approved
page_links_decisions.json only links marked OK. No page limit by default; with
--max-pages N a work that continues past N pages is skipped (text would be incomplete).

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d3.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset3.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import PageLinks, block_text, blocks_of, clean_title, is_rebus, load_pages, page_image_name, pages_intro, rebus_note

PROMPT_TEMPLATES = [
    "Vrni besedilo dela z naslovom [TITLE].",
    "Kaj piše v delu z naslovom [TITLE]?",
    "Prepiši besedilo, ki pripada naslovu [TITLE].",
    "Vrni celotno besedilo pod naslovom [TITLE].",
    "Za naslov [TITLE] vrni pripadajoče besedilo.",
    "Kakšno je besedilo dela [TITLE]?",
    "Poišči delo z naslovom [TITLE] in vrni njegovo besedilo.",
    "Vrni besedilo zgodbe, pesmi ali članka z naslovom [TITLE].",
    "Besedilo za naslov [TITLE].",
    "Naslov: [TITLE]. Vrni besedilo.",
    "Kaj je zapisano pod naslovom [TITLE]?",
    "Vrni vsebino dela z naslovom [TITLE].",
    "Prepiši delo z naslovom [TITLE].",
    "Za delo [TITLE] vrni besedilo, kot je zapisano na strani.",
    "Vrni besedilo, ki sledi naslovu [TITLE].",
    "Poišči naslov [TITLE] in prepiši pripadajoče besedilo.",
    "Kateri tekst pripada naslovu [TITLE]?",
    "Vrni tekst dela z naslovom [TITLE].",
    "Na tej strani poišči delo z naslovom [TITLE] in vrni njegovo besedilo.",
    "Osredotoči se na delo z naslovom [TITLE] in vrni celotno besedilo.",
    "Na podani strani poišči naslov [TITLE] in prepiši besedilo, ki mu pripada.",
    "Za naslov [TITLE] vrni besedilo dela, kot je zapisano v dokumentu.",
    "Na tej strani je delo z naslovom [TITLE]. Vrni njegovo besedilo.",
    "Vrni samo besedilo dela [TITLE], brez naslova.",
    "Kaj je besedilo, ki spada pod naslov [TITLE]?",
]

# A sentence giving the number of pages is put in front (see build_prompt).
MULTIPAGE_TEMPLATES = [
    "Vrni celotno besedilo dela z naslovom [TITLE].",
    "Delo z naslovom [TITLE] se nadaljuje čez strani. Vrni celotno besedilo.",
    "Prepiši celotno besedilo, ki pripada naslovu [TITLE].",
    "Za naslov [TITLE] vrni pripadajoče besedilo z vseh strani.",
    "Poišči delo z naslovom [TITLE] in vrni njegovo celotno besedilo.",
    "Vrni besedilo zgodbe, pesmi ali članka z naslovom [TITLE], tudi nadaljevanje na naslednjih straneh.",
    "Kaj piše v delu z naslovom [TITLE]? Upoštevaj vse strani.",
    "Vrni vsebino dela z naslovom [TITLE] od začetka do konca.",
    "Prepiši delo z naslovom [TITLE], ki se začne na 1. strani.",
    "Besedilo se lahko nadaljuje na naslednji strani. Vrni celotno besedilo dela [TITLE].",
    "Za delo [TITLE] vrni besedilo, kot je zapisano na straneh.",
    "Delo [TITLE] se začne na 1. strani. Vrni celotno besedilo.",
    "Poišči naslov [TITLE] in prepiši vse besedilo, ki mu pripada.",
    "Vrni tekst dela z naslovom [TITLE] z vseh podanih strani.",
    "Kaj je zapisano pod naslovom [TITLE]? Vrni besedilo z vseh strani.",
    "Osredotoči se na delo z naslovom [TITLE] in vrni celotno besedilo, tudi nadaljevanje.",
    "Za naslov [TITLE] vrni besedilo dela, kot je zapisano v dokumentu.",
    "Vrni samo besedilo dela [TITLE], brez naslova, z vseh strani.",
    "Kateri tekst pripada naslovu [TITLE]? Vrni ga v celoti.",
    "Vrni celotno vsebino dela [TITLE].",
]

REBUS_NOTE = {
    "brackets": "Besede, ki so narisane s sličicami, zapiši v oglatih oklepajih.",
    "plain": "Sličice, ki nadomeščajo besede, preberi kot besede.",
}

SENTENCE_END = (".", "!", "?", "…", ":", "“", "”", "\"", "»", "«")


def quote(title):
    return f"„{title}“"


def build_prompt(rng, title, n_pages):
    if n_pages == 1:
        return rng.choice(PROMPT_TEMPLATES).replace("[TITLE]", quote(title))
    return f"{pages_intro(n_pages, rng)} " + rng.choice(MULTIPAGE_TEMPLATES).replace("[TITLE]", quote(title))


def join_texts(parts):
    text = parts[0]
    for part in parts[1:]:
        text += ("\n" if text.rstrip().endswith(SENTENCE_END) else " ") + part
    return text


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D3 QA dataset")
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path("dataset3.jsonl"))
    ap.add_argument("--approved", type=Path,
                    help="page_links_decisions.json from the review page; use only links marked OK")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Max page images per row; longer works are skipped (0 = no limit)")
    ap.add_argument("--no-multipage", action="store_true",
                    help="Single page only: skip works that continue on the next page")
    ap.add_argument("--rebus-format", choices=["plain", "brackets", "none"], default="plain",
                    help="How picture words of a rebus are written in the answer (none = skip rebuses)")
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
                rebus_style = None if args.rebus_format == "none" else args.rebus_format
                rebus = is_rebus(block)
                text = block_text(block, rebus_style)
                if not text:
                    stats["skipped_rebus" if rebus else "skipped_no_text"] += 1
                    continue
                if title_counts[title] > 1:
                    stats["skipped_title_twice_on_page"] += 1
                    print(f"WARN: title {title!r} occurs more than once on {page_id}")
                    continue

                parts, reason = links.follow_forward(volume, number, block, args.max_pages)
                if parts is None:
                    stats[f"skipped_{reason}"] += 1
                    continue
                if parts and args.no_multipage:
                    stats["skipped_continues_on_next_page"] += 1
                    continue
                names = [page_image_name(volume, number)] + [page_image_name(volume, n) for n, _ in parts]
                if not all(image_ok(n) for n in names):
                    stats["skipped_missing_image"] += 1
                    continue
                rebus = rebus or any(is_rebus(b) for _, b in parts)
                texts = [text] + [t for t in (block_text(b, rebus_style) for _, b in parts) if t]
                answer = join_texts(texts)

                prompt = build_prompt(rng, title, len(names))
                if rebus:
                    prompt += " " + (rebus_note(rng) if args.rebus_format == "plain" else REBUS_NOTE["brackets"])
                    stats["rows_rebus"] += 1
                sample = {
                    "id": f"{page_id}_{block.get('id', index)}",
                    "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
                    "conversations": [
                        {"from": "human", "value": "<image>\n" * len(names) + prompt},
                        {"from": "gpt", "value": answer},
                    ],
                }
                out.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else f"rows_{len(names)}_pages"] += 1

    print("\n=== Combined Ciciban D3 (naslov -> besedilo) ===")
    for key, value in sorted(stats.items()):
        print(f"{key}: {value}")
    print(f"Page links used: {'approved decisions' if decisions is not None else 'strict only'}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
