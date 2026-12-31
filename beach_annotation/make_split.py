#!/usr/bin/env python3
"""Decide, once, which ZED frames are for training and which for testing.

Neighbouring frames of a recording are almost the same picture, so a random
train/test split would leak test frames into training. Instead every
recording (condition folder) is cut into equal time blocks by frame number,
and whole blocks go to test. Frames close to a border between a train block
and a test block are marked "gap" and used for neither. The 42 answer-key
frames are always test, wherever they lie, with the same gap around them.

The result is written to splits/zed_split.csv (one row per block) and should
be committed: then everyone uses the same split. Look up a frame with
split_of(); select_batch.py and later export scripts use that.

  python make_split.py            # writes splits/zed_split.csv
"""
import argparse
import csv
import re
from pathlib import Path

ZED_ROOT = Path("/data/ml/ZED_left_v2")
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "zed_split.csv"
BLOCKS = 10
TEST_BLOCKS = (2, 7)   # 0-based: the 3rd and 8th of 10, one early and one late per recording
GAP = 60               # frame numbers (about 2 s of 30 fps video) on each side of a train/test border
ANSWER_KEY = Path(__file__).resolve().parent / "answer_key" / "frames.csv"


def frame_number(name):
    return int(re.search(r"(\d+)", name).group(1))


def load_split(path=SPLIT_FILE):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    blocks = {}
    for row in rows:
        blocks.setdefault(row["condition"], []).append(
            (int(row["start_frame"]), int(row["end_frame"]), row["split"]))
    with open(ANSWER_KEY, newline="") as handle:
        for row in csv.DictReader(handle):
            condition, name = row["file_name"].split("/")
            number = frame_number(name)
            blocks[condition].append((number, number, "answer_key"))
    return blocks


def split_of(file_name, blocks, gap=GAP):
    """'train', 'test' or 'gap' for a file name like 'single_goodLight/left000105.png'."""
    condition, name = file_name.split("/")
    number = frame_number(name)
    spans = blocks[condition]
    key_frames = [start for start, _, split in spans if split == "answer_key"]
    if number in key_frames:
        return "test"
    for start, end, split in spans:
        if split != "answer_key" and start <= number <= end:
            for other_start, other_end, other_split in spans:
                other = "test" if other_split == "answer_key" else other_split
                if other != split and (abs(number - other_start) <= gap or abs(number - other_end) <= gap):
                    return "gap"
            return split
    raise ValueError(f"{file_name} lies outside every block of {condition}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    if SPLIT_FILE.exists() and not args.force:
        raise SystemExit(f"{SPLIT_FILE} exists. The split is meant to be decided once; use --force only "
                         "if no labelled frame has been used for training or testing yet.")

    rows = []
    for folder in sorted(p for p in ZED_ROOT.iterdir() if p.is_dir()):
        numbers = [frame_number(p.name) for p in folder.iterdir() if p.name.startswith("left") and p.suffix == ".png"]
        last = max(numbers)
        size = (last + 1) / BLOCKS
        for block in range(BLOCKS):
            rows.append({"condition": folder.name, "block": block,
                         "start_frame": int(block * size), "end_frame": int((block + 1) * size) - 1 if block < BLOCKS - 1 else last,
                         "split": "test" if block in TEST_BLOCKS else "train"})

    SPLIT_FILE.parent.mkdir(exist_ok=True)
    with open(SPLIT_FILE, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "block", "start_frame", "end_frame", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} blocks to {SPLIT_FILE}")


if __name__ == "__main__":
    main()
