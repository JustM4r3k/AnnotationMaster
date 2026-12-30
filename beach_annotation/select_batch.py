#!/usr/bin/env python3
"""Pick an evenly spread batch of ZED frames for CVAT review.

Takes N frames per recording condition, evenly spaced over time, from the
sharpest-per-window frames in ZED_left_v2. Frames near the answer-key frames
are skipped, so the answer key stays independent of any training data made
from the batch. Frames are linked (symlinks), not copied.

  python select_batch.py --output data/batch1 --per-condition 40
"""
import argparse
import csv
import os
import re
from pathlib import Path

ZED_ROOT = Path("/data/ml/ZED_left_v2")
ANSWER_KEY = Path(__file__).resolve().parent / "answer_key" / "frames.csv"


def frame_number(name):
    return int(re.search(r"(\d+)", name).group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-condition", type=int, default=40)
    parser.add_argument("--exclude-radius", type=int, default=60,
                        help="skip frames within this many frame numbers of an answer-key frame")
    parser.add_argument("--exclude-list", type=Path, action="append", default=[],
                        help="frames.csv of an earlier batch whose frames must not be picked again")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder")

    blocked = {}
    for path in [ANSWER_KEY, *args.exclude_list]:
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                condition, name = row["file_name"].split("/")
                blocked.setdefault(condition, []).append(frame_number(name))

    rows = []
    for folder in sorted(p for p in ZED_ROOT.iterdir() if p.is_dir()):
        frames = sorted((p for p in folder.iterdir() if p.name.startswith("left") and p.suffix == ".png"),
                        key=lambda p: frame_number(p.name))
        near = blocked.get(folder.name, [])
        frames = [p for p in frames if all(abs(frame_number(p.name) - b) > args.exclude_radius for b in near)]
        if len(frames) < args.per_condition:
            raise SystemExit(f"{folder.name}: only {len(frames)} usable frames")
        step = len(frames) / args.per_condition
        for i in range(args.per_condition):
            source = frames[int(i * step + step / 2)]  # middle of each equal time slice
            target = args.output / folder.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source, target)
            rows.append({"file_name": f"{folder.name}/{source.name}", "condition": folder.name,
                         "source_path": str(source)})

    with open(args.output / "frames.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "condition", "source_path"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Linked {len(rows)} frames into {args.output}")


if __name__ == "__main__":
    main()
