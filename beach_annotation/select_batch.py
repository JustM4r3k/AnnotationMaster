#!/usr/bin/env python3
"""Pick an evenly spread batch of ZED frames for CVAT review.

Takes N frames per recording condition, evenly spaced over time: the frames
of a condition are cut into N equal time slices and one frame is taken from
each, either the sharpest one (default, using the Laplacian sharpness in the
condition's frame_scores.csv) or the middle one (--pick middle, how batch 1
was first chosen). Frames near the answer-key frames
are skipped, so the answer key stays independent of any training data made
from the batch. Frames in a "gap" of the fixed train/test split
(splits/zed_split.csv, see make_split.py) are skipped, and frames.csv gets a
split column (train or test). Frames are linked (symlinks), not copied.

  python select_batch.py --output data/batch1 --per-condition 40
"""
import argparse
import csv
import os
import re
from pathlib import Path

from make_split import load_split, split_of

ZED_ROOT = Path("/data/ml/ZED_left_v2")
ANSWER_KEY = Path(__file__).resolve().parent / "answer_key" / "frames.csv"


def frame_number(name):
    return int(re.search(r"(\d+)", name).group(1))


def sharpness_scores(folder):
    with open(folder / "frame_scores.csv", newline="") as handle:
        return {row["source_frame"]: float(row["sharpness"]) for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-condition", type=int, default=40)
    parser.add_argument("--exclude-radius", type=int, default=60,
                        help="skip frames within this many frame numbers of an answer-key frame")
    parser.add_argument("--batch-radius", type=int, default=20,
                        help="skip frames within this many frame numbers of a frame of an earlier batch")
    parser.add_argument("--exclude-list", type=Path, action="append", default=[],
                        help="frames.csv of an earlier batch whose frames must not be picked again")
    parser.add_argument("--pick", choices=("sharpest", "middle"), default="sharpest",
                        help="which frame to take from each time slice")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder")

    split_blocks = load_split()
    blocked = {}  # condition -> [(frame number, radius)]
    for path, radius in [(ANSWER_KEY, args.exclude_radius), *((p, args.batch_radius) for p in args.exclude_list)]:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                condition, name = row["file_name"].split("/")
                blocked.setdefault(condition, []).append((frame_number(name), radius))

    rows = []
    for folder in sorted(p for p in ZED_ROOT.iterdir() if p.is_dir()):
        frames = sorted((p for p in folder.iterdir() if p.name.startswith("left") and p.suffix == ".png"),
                        key=lambda p: frame_number(p.name))
        near = blocked.get(folder.name, [])
        frames = [p for p in frames if all(abs(frame_number(p.name) - b) > r for b, r in near)
                  and split_of(f"{folder.name}/{p.name}", split_blocks) != "gap"]
        if len(frames) < args.per_condition:
            raise SystemExit(f"{folder.name}: only {len(frames)} usable frames")
        scores = sharpness_scores(folder)
        step = len(frames) / args.per_condition
        for i in range(args.per_condition):
            window = frames[int(i * step):int((i + 1) * step)]  # one equal time slice
            if args.pick == "middle":
                source = frames[int(i * step + step / 2)]
            else:
                source = max(window, key=lambda p: scores.get(p.name, 0.0))
            target = args.output / folder.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source, target)
            rows.append({"file_name": f"{folder.name}/{source.name}", "condition": folder.name,
                         "source_path": str(source), "sharpness": f"{scores.get(source.name, 0.0):.1f}",
                         "split": split_of(f"{folder.name}/{source.name}", split_blocks)})

    with open(args.output / "frames.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "condition", "source_path", "sharpness", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Linked {len(rows)} frames into {args.output}")


if __name__ == "__main__":
    main()
