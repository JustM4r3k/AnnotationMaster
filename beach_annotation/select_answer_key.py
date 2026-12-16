#!/usr/bin/env python3
"""Pick a small, spread-out set of ZED frames to hand-label as an answer key.

For each recording condition the video is cut into N equal time segments and
the sharpest kept frame of each segment is chosen, so the set covers different
objects instead of N near-identical neighbouring frames. Frames near the ones
used to tune config_notile_t035.json are excluded to avoid data leakage.

Writes copies of the frames to --output/<condition>/ and a frames.csv listing
where each one came from. Only the standard library is used.

Sharpness alone also favours frames of the lab around the sandbox, so this
produces CANDIDATES (we used --per-condition 21). The final answer-key frames
were picked from these by eye (does the frame show litter on sand?), never by
the detector, and are listed in answer_key/frames.csv.
"""
import argparse
import csv
import re
import shutil
from pathlib import Path

# condition -> (frame folder, frame_scores.csv, prefix of source_frame in that csv)
SOURCES = {
    "single_goodLight": ("/data/ml/labeling/ZED_trimmed/single_goodLight",
                         "/data/ml/labeling/ZED_trimmed/frame_scores.csv", "single_goodLight/"),
    "single_badLight": ("/data/ml/ZED_left_v2/single_badLight",
                        "/data/ml/ZED_left_v2/single_badLight/frame_scores.csv", ""),
    "single_badLight_burried": ("/data/ml/ZED_left_v2/single_badLight_burried",
                                "/data/ml/ZED_left_v2/single_badLight_burried/frame_scores.csv", ""),
    "multiple_goodLight": ("/data/ml/ZED_left_v2/multiple_goodLight",
                           "/data/ml/ZED_left_v2/multiple_goodLight/frame_scores.csv", ""),
    "multiple_goodLight_burried": ("/data/ml/ZED_left_v2/multiple_goodLight_burried",
                                   "/data/ml/ZED_left_v2/multiple_goodLight_burried/frame_scores.csv", ""),
    "multiple_badLight": ("/data/ml/ZED_left_v2/multiple_badLight",
                          "/data/ml/ZED_left_v2/multiple_badLight/frame_scores.csv", ""),
}
# Frames used in HANDOFF_cvat_test5.md to tune the detector config.
TUNING_FRAMES = {"single_goodLight": [2100, 4200, 6300, 9450, 12600]}


def frame_number(name):
    return int(re.search(r"(\d+)", name).group(1))


def sharpness_scores(csv_path, prefix):
    scores = {}
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["status"].strip() == "kept" and row["source_frame"].startswith(prefix + "left"):
                scores[row["source_frame"][len(prefix):]] = float(row["sharpness"])
    return scores


def pick(condition, per_condition, exclude_radius):
    folder, csv_path, prefix = SOURCES[condition]
    scores = sharpness_scores(csv_path, prefix)
    frames = sorted((name for name in scores if (Path(folder) / name).is_file()), key=frame_number)
    blocked = TUNING_FRAMES.get(condition, [])
    frames = [f for f in frames if all(abs(frame_number(f) - b) > exclude_radius for b in blocked)]
    if len(frames) < per_condition:
        raise SystemExit(f"{condition}: only {len(frames)} usable frames")
    chosen = []
    for i in range(per_condition):
        segment = frames[i * len(frames) // per_condition:(i + 1) * len(frames) // per_condition]
        chosen.append(max(segment, key=lambda name: scores[name]))
    return [(condition, Path(folder) / name, scores[name]) for name in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-condition", type=int, default=7)
    parser.add_argument("--exclude-radius", type=int, default=300,
                        help="skip frames within this many frame numbers of a tuning frame")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; choose a new folder")

    rows = [row for condition in SOURCES for row in pick(condition, args.per_condition, args.exclude_radius)]
    for condition, source, _ in rows:
        target = args.output / condition / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    with open(args.output / "frames.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "condition", "source_path", "sharpness"])
        for condition, source, score in rows:
            writer.writerow([f"{condition}/{source.name}", condition, source, round(score, 2)])
    print(f"Copied {len(rows)} frames to {args.output}")


if __name__ == "__main__":
    main()
