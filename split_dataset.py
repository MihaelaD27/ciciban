#!/usr/bin/env python3
"""Split a Ciciban dataset JSONL into train / test with the grouped split (split_grouped/).

A row goes to train if ALL its page images are in train_ids.txt, to test if ALL are in
test_ids.txt. A row with pages in both would be an error (all D1-D11 have 0 such rows).

  python split_dataset.py datasets/dataset3.jsonl
  -> datasets/dataset3_train.jsonl, datasets/dataset3_test.jsonl
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="+", type=Path)
    ap.add_argument("--split-dir", type=Path, default=Path("split_grouped"))
    args = ap.parse_args()
    train = set((args.split_dir / "train_ids.txt").read_text().split())
    test = set((args.split_dir / "test_ids.txt").read_text().split())

    for path in args.dataset:
        rows = {"train": [], "test": []}
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            images = row["image_path"] if isinstance(row["image_path"], list) else [row["image_path"]]
            names = {Path(p).name for p in images}
            if names <= train:
                rows["train"].append(line)
            elif names <= test:
                rows["test"].append(line)
            else:
                raise SystemExit(f"{path}: row {row['id']} has pages in both train and test (or unknown)")
        for part, lines in rows.items():
            out = path.with_name(f"{path.stem}_{part}.jsonl")
            out.write_text("".join(lines), encoding="utf-8")
            print(f"{out}: {len(lines)} rows")


if __name__ == "__main__":
    main()
