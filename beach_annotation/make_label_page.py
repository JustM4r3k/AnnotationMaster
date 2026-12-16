#!/usr/bin/env python3
"""Build a self-contained HTML page for hand-labelling the pipeline's proposals.

One card per proposal: a context crop with the SAM mask outlined, plus buttons
for the true class. The detector's own guess is deliberately NOT shown, so the
labeller is not anchored by it. The page keeps progress in the browser and
exports a CSV (file_name, annotation_id, image_object_id, true_class).

Usage:
  python make_label_page.py --run output/answer_key_notile \
      --images data/answer_key --output answer_key/label_page.html
"""
import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils

CHOICES = ["Metal", "Glass", "Carton", "Plastic", "other", "not_litter", "part/duplicate"]


def outline(mask):
    """Pixels on the mask border (mask minus its 1-pixel erosion), thickened."""
    inner = mask.copy()
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    edge = mask & ~inner
    thick = edge.copy()
    for dy in (-2, -1, 1, 2):
        thick |= np.roll(edge, dy, axis=0)
        thick |= np.roll(edge, dy, axis=1)
    return thick


def card_image(image, ann, size=420):
    x, y, w, h = ann["bbox"]
    side = max(w, h) * 1.6 + 40
    cx, cy = x + w / 2, y + h / 2
    box = (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
           int(min(image.width, cx + side / 2)), int(min(image.height, cy + side / 2)))
    view = np.array(image.convert("RGB"))
    if ann["segmentation"]:
        edge = outline(mask_utils.decode(ann["segmentation"]).astype(bool))
        view[edge] = (255, 0, 255)
    else:
        ImageDraw.Draw(img := Image.fromarray(view)).rectangle([x, y, x + w, y + h], outline=(255, 0, 255), width=4)
        view = np.array(img)
    crop = Image.fromarray(view).crop(box)
    crop.thumbnail((size, size))
    buffer = io.BytesIO()
    crop.save(buffer, "JPEG", quality=82)
    return base64.b64encode(buffer.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="annotate.py output folder")
    parser.add_argument("--images", required=True, type=Path, help="the --images folder of that run")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    data = json.loads((args.run / "annotations_draft.json").read_text())
    images = {img["id"]: img for img in data["images"]}
    by_image = {}
    for ann in data["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    cards = []
    for image_id in sorted(by_image, key=lambda i: images[i]["file_name"]):
        name = images[image_id]["file_name"]
        image = Image.open(args.images / name)
        thumb = image.convert("RGB")
        thumb.thumbnail((420, 420))
        buffer = io.BytesIO()
        thumb.save(buffer, "JPEG", quality=70)
        whole = base64.b64encode(buffer.getvalue()).decode()
        for ann in sorted(by_image[image_id], key=lambda a: a["attributes"]["image_object_id"]):
            key = f"{name}#{ann['id']}"
            buttons = "".join(
                f'<label><input type="radio" name="{html.escape(key)}" value="{c}">{c}</label>' for c in CHOICES)
            cards.append(
                f'<div class="card" data-key="{html.escape(key)}" data-file="{html.escape(name)}" '
                f'data-ann="{ann["id"]}" data-obj="{ann["attributes"]["image_object_id"]}">'
                f'<div class="title">{html.escape(name)} &middot; object {ann["attributes"]["image_object_id"]}</div>'
                f'<img src="data:image/jpeg;base64,{card_image(image, ann)}">'
                f'<img class="whole" src="data:image/jpeg;base64,{whole}" title="whole frame">'
                f'<div class="choices">{buttons}</div></div>')

    page = TEMPLATE.replace("{{COUNT}}", str(len(cards))).replace("{{CARDS}}", "\n".join(cards))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page)
    print(f"Wrote {len(cards)} cards to {args.output}")


TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Answer key labelling</title>
<style>
body{font-family:system-ui,sans-serif;background:#f4f4f2;margin:0;padding:16px 16px 80px}
h1{font-size:20px;margin:0 0 4px} p{margin:4px 0 12px;max-width:900px;line-height:1.4}
.card{background:#fff;border:2px solid #ddd;border-radius:8px;padding:10px;margin:0 0 14px;max-width:880px}
.card.done{border-color:#3a9d5d}
.title{font-size:13px;color:#555;margin-bottom:6px}
.card img{max-height:420px;margin-right:8px;vertical-align:top;border-radius:4px}
.card img.whole{max-height:200px;opacity:.85}
.choices{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px}
.choices label{border:1px solid #bbb;border-radius:6px;padding:6px 10px;cursor:pointer;font-size:14px}
.choices input{margin-right:5px}
.choices label:has(input:checked){background:#2d6cdf;color:#fff;border-color:#2d6cdf}
#bar{position:fixed;bottom:0;left:0;right:0;background:#222;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:center}
#bar button{font-size:15px;padding:6px 14px}
</style></head><body>
<h1>Answer key: {{COUNT}} proposals</h1>
<p>For each card, pick what the <b>magenta-outlined</b> object really is. The small picture is the whole frame.
<b>other</b> = real litter that is not Metal/Glass/Carton/Plastic. <b>not_litter</b> = sand, tarp, shoe, shadow...
<b>part/duplicate</b> = only a piece of an object, or an object that already has its own card.
Progress is saved in this browser; press <b>Export CSV</b> when done.</p>
{{CARDS}}
<div id="bar"><span id="progress"></span><button onclick="exportCsv()">Export CSV</button></div>
<script>
const STORE = "answer_key_labels";
const saved = JSON.parse(localStorage.getItem(STORE) || "{}");
const cards = [...document.querySelectorAll(".card")];
function refresh(){
  let done = 0;
  for (const c of cards){ const v = saved[c.dataset.key]; c.classList.toggle("done", !!v); if (v) done++; }
  document.getElementById("progress").textContent = done + " / " + cards.length + " labelled";
}
for (const c of cards){
  for (const input of c.querySelectorAll("input")){
    if (saved[c.dataset.key] === input.value) input.checked = true;
    input.addEventListener("change", () => { saved[c.dataset.key] = input.value; localStorage.setItem(STORE, JSON.stringify(saved)); refresh(); });
  }
}
function exportCsv(){
  const rows = [["file_name","annotation_id","image_object_id","true_class"]];
  for (const c of cards) rows.push([c.dataset.file, c.dataset.ann, c.dataset.obj, saved[c.dataset.key] || ""]);
  const blob = new Blob([rows.map(r => r.join(",")).join("\\n") + "\\n"], {type:"text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "labels.csv"; a.click();
}
refresh();
</script></body></html>
"""

if __name__ == "__main__":
    main()
