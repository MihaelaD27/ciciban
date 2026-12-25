#!/usr/bin/env python3
"""Ciciban train/test split that keeps connected (multi-page) pages together.

Like create_ciciban_master_ids.py, but splits GROUPS of pages instead of pages.
A page is linked to the previous page of the same release when any of its
content_blocks has title == null (a work continued from the previous page).
Linked pages are merged transitively (union-find) into one group, and every
group goes entirely to train or entirely to test.

The linking is deliberately generous: an untitled block that is really a new
work with a missing title only makes a group a little larger, while a missed
real link would leak a story across train and test.

Outputs (in --output-dir):
  train_ids.txt, test_ids.txt   same format as before: 1945-46_page_0010.jpg
  page_groups.json              list of groups (page names in page order),
                                for building multipage datasets later

Run:
  python create_ciciban_master_ids_grouped.py \
    --annotations-root /work/home/matejm/IJS/ciciban/out_argon_meta \
    --output-dir /work/home/matejm/IJS/ciciban/split_grouped

Python 3.9+, standard library only.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PAGE_RE = re.compile(r"^(\d{4}-\d{2})_page_(\d+)$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not 0 < args.train_ratio < 1:
        p.error("--train-ratio must be strictly between 0 and 1")

    paths = sorted(args.annotations_root.glob("out_*/*_dataset.jsonl"))
    if len(paths) != 7:
        raise SystemExit(f"ERROR: expected 7 release files; found {len(paths)}.")

    pages = {}            # (volume, number) -> has an untitled block
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"ERROR: invalid JSON {path}:{line_no}: {e}")
                match = PAGE_RE.fullmatch(str(record.get("page_id", "")))
                if match is None:
                    raise SystemExit(f"ERROR: invalid page_id at {path}:{line_no}")
                key = (match.group(1), int(match.group(2)))
                if key in pages:
                    continue
                blocks = [b for b in record.get("content_blocks") or [] if isinstance(b, dict)]
                pages[key] = any(b.get("title") is None for b in blocks)

    parent = {key: key for key in pages}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = 0
    for (volume, number), untitled in pages.items():
        prev = (volume, number - 1)
        if untitled and prev in pages:
            parent[find((volume, number))] = find(prev)
            links += 1

    members = defaultdict(list)
    for key in sorted(pages):
        members[find(key)].append(key)
    name = lambda key: f"{key[0]}_page_{key[1]:04d}.jpg"
    groups = [[name(k) for k in keys] for _, keys in sorted(members.items())]

    # Shuffle groups, then fill test up to its target page count.
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    target_test = round(len(pages) * (1 - args.train_ratio))
    train, test = [], []
    for group in groups:
        (test if len(test) + len(group) <= target_test else train).extend(group)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train_ids.txt": "".join(n + "\n" for n in train),
        "test_ids.txt": "".join(n + "\n" for n in test),
        "page_groups.json": json.dumps(sorted(groups), ensure_ascii=False, indent=1) + "\n",
    }
    for filename in outputs:
        if (args.output_dir / filename).exists():
            raise SystemExit(f"ERROR: {args.output_dir / filename} exists. Refusing to overwrite the split.")
    for filename, text in outputs.items():
        (args.output_dir / filename).write_text(text, encoding="utf-8")

    sizes = Counter(len(g) for g in groups)
    test_set = set(test)
    print(f"Pages: {len(pages)}, continuation links: {links}, groups: {len(groups)}")
    print("Group sizes (size: count):", dict(sorted(sizes.items())))
    print(f"Train: {len(train)} pages, Test: {len(test)} pages")
    print("Test pages by release:",
          dict(sorted(Counter(n[:7] for n in test).items())))
    multi_test = sum(1 for g in groups if len(g) > 1 and g[0] in test_set)
    print(f"Multi-page groups in test: {multi_test}")
    print(f"Saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
