#!/usr/bin/env python3
"""Score class predictions against the hand-made answer key.

Only objects whose true class is one of the four target classes are scored
(other / not_litter / part/duplicate have no correct answer among them).

Predictions come either from an annotate.py run (--draft, old seven classes
mapped to the four targets) or from a CSV with columns annotation_id,predicted_class.

  python score_answer_key.py --labels answer_key/labels.csv --draft output/answer_key_notile/annotations_draft.json
  python score_answer_key.py --labels answer_key/labels.csv --predictions output/siglip_predictions.csv

If the run dropped objects (so its annotation ids shifted), add --reference with
the run the labels were made on: objects are then matched by file name and box,
and objects missing from the new run are reported as "(dropped)".
"""
import argparse
import csv
import json
from collections import Counter, defaultdict

TARGETS = ["Metal", "Glass", "Carton", "Plastic"]
OLD_TO_TARGET = {"can": "Metal", "metal_other": "Metal", "glass": "Glass", "paper_cardboard": "Carton",
                 "plastic_bottle": "Plastic", "plastic_other": "Plastic", "other_trash": "(none)"}


def box_key(data):
    files = {im["id"]: im["file_name"] for im in data["images"]}
    return lambda a: (files[a["image_id"]], tuple(round(v, 1) for v in a["bbox"]))


def load_predictions(args):
    if args.draft:
        data = json.load(open(args.draft))
        names = {c["id"]: c["name"] for c in data["categories"]}
        predicted = {a["id"]: OLD_TO_TARGET.get(names[a["category_id"]], names[a["category_id"]])
                     for a in data["annotations"]}
        if not args.reference:
            return {str(k): v for k, v in predicted.items()}
        reference = json.load(open(args.reference))
        new_key, ref_key = box_key(data), box_key(reference)
        by_box = {new_key(a): predicted[a["id"]] for a in data["annotations"]}
        return {str(a["id"]): by_box.get(ref_key(a), "(dropped)") for a in reference["annotations"]}
    with open(args.predictions, newline="") as handle:
        return {row["annotation_id"]: row["predicted_class"] for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--draft")
    source.add_argument("--predictions")
    parser.add_argument("--reference", help="annotations_draft.json of the run the labels were made on")
    args = parser.parse_args()

    predictions = load_predictions(args)
    rows = [r for r in csv.DictReader(open(args.labels, newline="")) if r["true_class"] in TARGETS]
    missing = [r["annotation_id"] for r in rows if r["annotation_id"] not in predictions]
    if missing:
        raise SystemExit(f"No prediction for annotation ids: {missing}")

    confusion = Counter()
    by_condition = defaultdict(lambda: [0, 0])
    for r in rows:
        predicted = predictions[r["annotation_id"]]
        confusion[(r["true_class"], predicted)] += 1
        condition = r["file_name"].split("/")[0]
        by_condition[condition][0] += predicted == r["true_class"]
        by_condition[condition][1] += 1

    correct = sum(n for (t, p), n in confusion.items() if t == p)
    print(f"Accuracy: {correct}/{len(rows)} = {correct / len(rows):.0%}\n")
    if args.reference:
        all_rows = list(csv.DictReader(open(args.labels, newline="")))
        dropped = Counter(r["true_class"] for r in all_rows if predictions[r["annotation_id"]] == "(dropped)")
        print(f"Dropped objects by true label: {dict(dropped) or 'none'}\n")

    columns = TARGETS + sorted({p for _, p in confusion} - set(TARGETS))
    print("Confusion (rows = true class, columns = predicted)")
    print(f"{'':10}" + "".join(f"{c:>9}" for c in columns) + f"{'recall':>9}")
    for t in TARGETS:
        total = sum(confusion[(t, p)] for p in columns)
        recall = confusion[(t, t)] / total if total else 0
        print(f"{t:10}" + "".join(f"{confusion[(t, p)]:>9}" for p in columns) + f"{recall:>9.0%}")

    print("\nBy condition")
    for condition, (ok, n) in sorted(by_condition.items()):
        print(f"  {condition:28} {ok:>3}/{n:<3} {ok / n:.0%}")


if __name__ == "__main__":
    main()
