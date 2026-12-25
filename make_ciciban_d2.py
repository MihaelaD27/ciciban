#!/usr/bin/env python3
"""Ciciban D2: illustration bounding box -> title (naslov) of the work it belongs to.

ONE dataset, one QA row per illustration. The row gets ALL pages of the work the
illustration belongs to (title page ... last continuation page, in page order), as
D3-D5 do; with several pages the prompt says on which page the coordinates are.

Conventions (as make_ciciban_d1.py / Slovenec bbox->caption):
- Slovenian prompt variants with [COORDS], normalized xyxy in [0, 1], 4 decimals
- answer = block title, whitespace-normalized, original casing
- relative image paths: images/1945-46_page_0010.jpg
  ("image_path" is a string for 1 image, a list for several)
- do NOT split train/test here (use split_grouped/, which keeps connected pages together)
- include pages with needs_review=True
- rebus pictures ('segments' of type image) count as illustrations of their rebus;
  all of them by default (--rebus-max-per-block N keeps a random N per rebus)
- illustrations whose work has NO title (untitled block, and no accepted link back
  to a titled block) get the fixed answer NO_TITLE_ANSWER = "Ilustracija nima naslova."
  (as Slovenec dataset4 did for images without a caption); --skip-untitled leaves them out

Pages are linked with ciciban_chains.py (shared with D3): an untitled first block
continues the last block of the previous page. Walking back over accepted links
gives the title. Without --approved only "strict" links (same block type) are
used; with --approved page_links_decisions.json only links marked OK.

Run (from /work/home/matejm/IJS/ciciban):
  python make_ciciban_d2.py \
    --input out_argon_meta/out_*/*_dataset.jsonl \
    --images-dir images \
    --output dataset2.jsonl

Python 3.9+, standard library only.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ciciban_chains import PageLinks, blocks_of, clean_title, load_pages, page_image_name, pages_intro
from make_ciciban_d1 import normalize_box

# Answer for an illustration whose work has no title (one fixed sentence, easy to score).
NO_TITLE_ANSWER = "Ilustracija nima naslova."
# resolve_back reasons that mean "there is no title for this work" (by our link rules).
NO_TITLE_REASONS = {"no_link", "link_weak_not_accepted", "link_strict_not_accepted", "no_title_found"}

# Single page. [COORDS] -> "[x1, y1, x2, y2]"
PROMPT_TEMPLATES = [
    "Vrni naslov dela, ki mu pripada ilustracija na [COORDS].",
    "Kakšen je naslov dela z ilustracijo na [COORDS]?",
    "Za ilustracijo na [COORDS] vrni naslov.",
    "Naslov za ilustracijo na [COORDS].",
    "Kateremu delu pripada ilustracija na [COORDS]? Vrni naslov.",
    "Vrni naslov besedila, ki ga ilustrira slika na [COORDS].",
    "Za sliko na [COORDS] vrni naslov pripadajočega besedila.",
    "Kako je naslov zgodbe ali pesmi z ilustracijo na [COORDS]?",
    "Kateri naslov pripada ilustraciji na [COORDS]?",
    "Vrni naslov za sliko na [COORDS].",
    "Za ilustracijo na koordinatah [COORDS] vrni naslov dela.",
    "Pod katerim naslovom je ilustracija na [COORDS]?",
    "Naslov besedila, ki mu pripada slika na [COORDS].",
    "Kaj je naslov dela, h kateremu spada ilustracija na [COORDS]?",
    "Za območje [COORDS] vrni naslov pripadajočega dela.",
    "Ilustracija na [COORDS]: vrni naslov.",
    "Vrni naslov, povezan z ilustracijo na [COORDS].",
    "H kateremu naslovu spada slika na [COORDS]?",
    "Za sliko na [COORDS] povej, kateremu delu pripada.",
    "Vrni naslov dela za ilustracijo [COORDS].",
    "Na tej strani poišči ilustracijo na [COORDS] in vrni naslov dela, ki mu pripada.",
    "Osredotoči se na ilustracijo na [COORDS] in vrni naslov zgodbe, pesmi ali članka, ki ga ilustrira.",
    "Za ilustracijo na koordinatah [COORDS] vrni naslov besedila, kot je zapisan na strani.",
    "Na podani strani poišči sliko na [COORDS] in vrni naslov dela, h kateremu spada.",
    "Na tej strani je ilustracija na [COORDS]. Vrni naslov dela, ki mu pripada.",
]

# Several pages. [COORDS] -> "[x1, y1, x2, y2] na K. strani"; a sentence giving the
# number of pages is put in front (see build_prompt).
MULTIPAGE_TEMPLATES = [
    "Vrni naslov dela, ki mu pripada ilustracija na [COORDS].",
    "Kakšen je naslov dela z ilustracijo na [COORDS]?",
    "Za ilustracijo na [COORDS] vrni naslov.",
    "Naslov za ilustracijo na [COORDS].",
    "Kateremu delu pripada ilustracija na [COORDS]? Vrni naslov.",
    "Vrni naslov besedila, ki ga ilustrira slika na [COORDS].",
    "Za sliko na [COORDS] vrni naslov pripadajočega besedila.",
    "Kako je naslov zgodbe ali pesmi z ilustracijo na [COORDS]?",
    "Kateri naslov pripada ilustraciji na [COORDS]?",
    "Vrni naslov za sliko na [COORDS].",
    "Za ilustracijo na koordinatah [COORDS] vrni naslov dela.",
    "Pod katerim naslovom je ilustracija na [COORDS]?",
    "Kaj je naslov dela, h kateremu spada ilustracija na [COORDS]?",
    "Ilustracija na [COORDS]: vrni naslov.",
    "H kateremu naslovu spada slika na [COORDS]?",
    "Poišči ilustracijo na [COORDS] in vrni naslov dela, ki mu pripada.",
    "Osredotoči se na ilustracijo na [COORDS] in vrni naslov zgodbe, pesmi ali članka, ki ga ilustrira.",
    "Besedilo se lahko nadaljuje čez več strani. Vrni naslov dela za ilustracijo na [COORDS].",
    "Naslov je lahko na drugi strani. Za ilustracijo na [COORDS] vrni naslov dela.",
    "Za ilustracijo na [COORDS] vrni naslov besedila, kot je zapisan na straneh.",
]


def format_coords(coords):
    return "[" + ", ".join(f"{c:.4f}" for c in coords) + "]"


def where(coords, n_pages, box_page):
    """Coordinates, plus 'na K. strani' when several pages are given."""
    return format_coords(coords) if n_pages == 1 else f"{format_coords(coords)} na {box_page}. strani"


def build_prompt(rng, coords, n_pages, box_page, single_templates, multi_templates):
    if n_pages == 1:
        return rng.choice(single_templates).replace("[COORDS]", where(coords, 1, 1))
    return (f"{pages_intro(n_pages, rng)} "
            + rng.choice(multi_templates).replace("[COORDS]", where(coords, n_pages, box_page)))


def add_common_args(ap, default_output):
    ap.add_argument("--input", nargs="+", type=Path, required=True,
                    help="Input JSONL files from all seven Ciciban volumes")
    ap.add_argument("--images-dir", type=Path,
                    default=Path("/work/home/matejm/IJS/ciciban/images"))
    ap.add_argument("--output", type=Path, default=Path(default_output))
    ap.add_argument("--approved", type=Path,
                    help="page_links_decisions.json from the review page; use only links marked OK")
    ap.add_argument("--max-pages", type=int, default=0,
                    help="Skip rows whose work has more than N pages (0 = no limit)")
    ap.add_argument("--rebus-max-per-block", type=int, default=-1,
                    help="Max rebus pictures per rebus block (0 = no rebus pictures, -1 = all)")
    ap.add_argument("--skip-untitled", action="store_true",
                    help=f"Leave out illustrations without a title (default: answer {NO_TITLE_ANSWER!r})")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-check-images", action="store_true",
                    help="Allow missing JPGs (offline testing only)")


def illustration_items(args, stats):
    """Yield (page_id, items) per page; items sorted top-to-bottom, left-to-right:
        (coords, title, page image names, box_page, work blocks)
    - the row's pages are ALL pages of the work the box belongs to (title page to
      the last continuation page); box_page = on which of them the box is (1-based)
    - title = NO_TITLE_ANSWER for a work without a title
    - work blocks = title block (or the untitled block) + its continuation blocks
    Shared by D2 (-> title) and D6 (-> title + author + illustrator)."""
    pages = load_pages(args.input, stats)
    decisions = json.loads(args.approved.read_text(encoding="utf-8")) if args.approved else None
    links = PageLinks(pages, decisions)
    stats["_links"] = "approved decisions" if decisions is not None else "strict only"

    def image_ok(name):
        return args.no_check_images or (args.images_dir / name).is_file()

    def whole_work(volume, start, block):
        """Pages and blocks of the work starting with `block` on page `start`."""
        parts, reason = links.follow_forward(volume, start, block, args.max_pages)
        if parts is None:
            return None, reason
        return ([start] + [n for n, _ in parts], [block] + [b for _, b in parts]), None

    for (volume, number), page in sorted(pages.items()):
        page_id = page["page_id"]
        if not image_ok(page_image_name(volume, number)):
            stats["missing_images"] += 1
            print(f"WARN: JPG does not exist: {page_image_name(volume, number)}")
            continue
        width, height = page.get("image_width"), page.get("image_height")
        if (not isinstance(width, (int, float)) or not isinstance(height, (int, float))
                or width <= 0 or height <= 0):
            stats["bad_dimensions"] += 1
            print(f"WARN: missing/bad annotation dimensions: {page_id}")
            continue
        if page.get("coordinate_format") not in (None, "xyxy_original_pixels"):
            stats["unexpected_coordinates"] += 1
            print(f"WARN: unexpected coordinate format: {page_id}")
            continue

        # coords -> {title: block} on this page, and the first untitled block holding the box
        boxes = {}
        for index, block in enumerate(blocks_of(page)):
            title = clean_title(block.get("title"))
            drawings = [d for d in block.get("images") or [] if isinstance(d, dict)]
            stats["illustrations_seen"] += len(drawings)
            rebus = [s for s in block.get("segments") or []
                     if isinstance(s, dict) and s.get("type") == "image" and s.get("box_2d")]
            stats["rebus_pictures_seen"] += len(rebus)
            limit = args.rebus_max_per_block
            if 0 <= limit < len(rebus):
                rebus = random.Random(f"{args.seed}:{page_id}:{block.get('id', index)}").sample(rebus, limit)
            stats["rebus_pictures_used"] += len(rebus)
            for drawing in drawings + rebus:
                coords = normalize_box(drawing.get("box_2d"), width, height)
                if coords is None:
                    stats["invalid_boxes"] += 1
                    print(f"WARN: invalid box on {page_id}: {drawing.get('box_2d')}")
                    continue
                entry = boxes.setdefault(tuple(coords), {"titled": {}, "untitled": None})
                if title:
                    entry["titled"].setdefault(title, block)
                elif entry["untitled"] is None:
                    entry["untitled"] = (index, block)

        items = []
        for coords, entry in boxes.items():
            if len(entry["titled"]) > 1:
                stats["skipped_ambiguous_title"] += 1
                print(f"WARN: box on {page_id} has several titles: {sorted(entry['titled'])}")
                continue
            if entry["titled"]:                              # title on this page
                title, block = next(iter(entry["titled"].items()))
                work, reason = whole_work(volume, number, block)
                start = number
            else:
                index, block = entry["untitled"]
                found, reason = (None, "not_first_block") if index != 0 else \
                    links.resolve_back(volume, number, args.max_pages)
                if found is not None:                        # title on an earlier page
                    source, chain = found
                    title, start = clean_title(source.get("title")), chain[0]
                    work, reason = whole_work(volume, start, source)
                elif reason in NO_TITLE_REASONS or reason == "not_first_block":
                    if args.skip_untitled:
                        stats[f"skipped_untitled_{reason}"] += 1
                        continue
                    title, start = NO_TITLE_ANSWER, number   # work without a title
                    work, reason = whole_work(volume, number, block)
                else:
                    stats[f"skipped_{reason}"] += 1
                    continue
            if work is None:
                stats[f"skipped_{reason}"] += 1
                continue
            work_pages, work_blocks = work
            if number not in work_pages:                     # should not happen
                stats["skipped_box_page_not_in_work"] += 1
                continue
            names = [page_image_name(volume, n) for n in work_pages]
            if not all(image_ok(n) for n in names):
                stats["skipped_missing_image"] += 1
                continue
            items.append((list(coords), title, names, work_pages.index(number) + 1, work_blocks))

        items.sort(key=lambda it: (it[0][1], it[0][0]))
        yield page_id, items


def row(sample_id, names, prompt, answer):
    return {
        "id": sample_id,
        "image_path": f"images/{names[0]}" if len(names) == 1 else [f"images/{n}" for n in names],
        "conversations": [
            {"from": "human", "value": "<image>\n" * len(names) + prompt},
            {"from": "gpt", "value": answer},
        ],
    }


def main():
    ap = argparse.ArgumentParser(description="Build combined Ciciban D2 QA dataset")
    add_common_args(ap, "dataset2.jsonl")
    args = ap.parse_args()

    stats = Counter()
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for page_id, items in illustration_items(args, stats):
            for idx, (coords, title, names, box_page, _) in enumerate(items):
                prompt = build_prompt(rng, coords, len(names), box_page, PROMPT_TEMPLATES, MULTIPAGE_TEMPLATES)
                out.write(json.dumps(row(f"{page_id}_box_{idx}", names, prompt, title), ensure_ascii=False) + "\n")
                stats["qa_samples"] += 1
                stats["rows_single_page" if len(names) == 1 else "rows_multipage"] += 1
                if title == NO_TITLE_ANSWER:
                    stats["rows_no_title"] += 1

    links_used = stats.pop("_links")
    print("\n=== Combined Ciciban D2 (ilustracija -> naslov) ===")
    for key, value in sorted(stats.items()):
        if value:
            print(f"{key}: {value}")
    print(f"Page links used: {links_used}")
    print(f"Output: {args.output.resolve()}")
    if stats["missing_images"]:
        print("WARNING: some records were skipped because JPG files are missing.")


if __name__ == "__main__":
    main()
