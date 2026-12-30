#!/usr/bin/env python3
"""Zero-shot material classification of annotate.py proposals with SigLIP 2.

For every proposal in an annotations_draft.json, crop the object, embed it with
SigLIP and compare it with text prompts for the four target classes. Writes a
CSV (annotation_id, predicted_class, confidence, p_<class>...) that
score_answer_key.py can score.

  python classify_siglip.py --draft output/answer_key_notile/annotations_draft.json \
      --images data/answer_key --output output/siglip_context.csv --crop context
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from transformers import AutoModel, AutoProcessor

MODEL = "google/siglip2-so400m-patch14-384"
# Several descriptions per class; their text embeddings are averaged ("prompt ensembling").
PROMPTS = {
    "Metal": ["a metal drink can", "a crushed aluminium can", "a metal bottle cap",
              "a piece of aluminium foil", "a tin can"],
    "Glass": ["a glass bottle", "a green glass bottle", "a brown glass beer bottle",
              "a glass jar", "a piece of broken glass"],
    "Carton": ["a piece of paper", "a cardboard box", "a paper cup", "a crumpled paper tissue",
               "a drink carton", "a paper packet"],
    "Plastic": ["a plastic bottle", "a plastic bag", "a crumpled plastic wrapper", "a crisp packet",
                "a transparent plastic food container", "a plastic bottle cap"],
}
TEMPLATE = "a photo of {} lying on sand."
# Things in the lab that are not litter. Used only with --reject: they compete
# with the four classes, and p_not_litter is reported, but never chosen as a class.
NOT_LITTER = ["a shoe", "a person's foot in a sneaker", "a person's leg in jeans", "a blue plastic tarp",
              "a folded blue tarp at the edge of a sandbox", "bare sand", "a footprint in sand",
              "a shadow on sand", "a black cable"]
NOT_LITTER_TEMPLATE = "a photo of {}."


def gray_world(image):
    """Simple white balance: scale each channel so the image's average colour is grey."""
    pixels = np.asarray(image, dtype=np.float32)
    means = pixels.reshape(-1, 3).mean(axis=0)
    pixels *= means.mean() / np.maximum(means, 1e-6)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def make_crop(image, ann, mode, margin):
    x, y, w, h = ann["bbox"]
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    box = (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
           int(min(image.width, cx + side / 2)), int(min(image.height, cy + side / 2)))
    if mode == "masked" and ann["segmentation"]:
        mask = mask_utils.decode(ann["segmentation"]).astype(bool)
        pixels = np.asarray(image).copy()
        pixels[~mask] = 128  # neutral grey everywhere except the object
        image = Image.fromarray(pixels)
    return image.crop(box)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crop", choices=["context", "masked"], default="context")
    parser.add_argument("--margin", type=float, default=0.15, help="extra space around the box, per side")
    parser.add_argument("--white-balance", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reject", action="store_true", help="also score the not-litter descriptions")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(args.device).eval()

    classes = list(PROMPTS)
    with torch.inference_mode():
        text_features = []
        for name in classes:
            texts = [TEMPLATE.format(p) for p in PROMPTS[name]]
            tokens = processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(args.device)
            features = torch.nn.functional.normalize(model.get_text_features(**tokens), dim=-1)
            text_features.append(torch.nn.functional.normalize(features.mean(0), dim=-1))
        if args.reject:
            texts = [NOT_LITTER_TEMPLATE.format(p) for p in NOT_LITTER]
            tokens = processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(args.device)
            features = torch.nn.functional.normalize(model.get_text_features(**tokens), dim=-1)
            text_features.append(torch.nn.functional.normalize(features.mean(0), dim=-1))
        text_features = torch.stack(text_features)

    data = json.loads(args.draft.read_text())
    images = {img["id"]: img["file_name"] for img in data["images"]}
    loaded = {}
    rows = []
    for ann in data["annotations"]:
        name = images[ann["image_id"]]
        if name not in loaded:
            image = Image.open(args.images / name).convert("RGB")
            loaded = {name: gray_world(image) if args.white_balance else image}
        crop = make_crop(loaded[name], ann, args.crop, args.margin)
        with torch.inference_mode():
            pixels = processor(images=crop, return_tensors="pt").to(args.device)
            image_features = torch.nn.functional.normalize(
                model.get_image_features(pixel_values=pixels["pixel_values"].half()), dim=-1)
            # Softmax over the four classes' cosine similarities (scaled like SigLIP's logits).
            logits = model.logit_scale.exp() * image_features.float() @ text_features.float().T
            probs = logits.softmax(dim=-1)[0].cpu().numpy()
        extra = {}
        if args.reject:
            extra["p_not_litter"] = round(float(probs[-1]), 4)
            probs = probs[:-1] / probs[:-1].sum()  # class choice and confidence among the four only
        best = int(probs.argmax())
        rows.append({"annotation_id": ann["id"], "predicted_class": classes[best],
                     "confidence": round(float(probs[best]), 4),
                     **{f"p_{c}": round(float(p), 4) for c, p in zip(classes, probs)}, **extra})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
