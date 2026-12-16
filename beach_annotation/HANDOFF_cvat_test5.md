# Handoff: beach_annotation pipeline on 5 CVAT frames (2026-12-13)

For Marek / Shira. This was a test of `annotate.py` (Grounding DINO + SAM 2.1, optional Qwen2.5-VL)
on 5 frames of the ZED "single_goodLight" footage, with the results loaded into a **separate** CVAT
project for review. Everything below was actually run and checked unless marked otherwise.

## TL;DR
- The pipeline works end to end on this VM (Python 3.10, A10 24 GB) and its output imports cleanly into CVAT.
- **With the default config the output is unusable on these frames**: ~50 proposals per image, almost all
  of them sand ("broken glass" at ~0.55 score), plus masks on the operator's jeans/shoes. Cause: the
  384 px detector tiles (designed for small BeachLitter photos) + `box_threshold` 0.25.
- **Fix found: `config_notile_t035.json`** (no tiles, threshold 0.35, 4 sand-prone prompts removed):
  8 proposals instead of 257, all 6 real objects found with good masks (SAM quality >= 0.94), 0 on
  the person, ~20x faster.
- **Open problem: classification.** Masks are right, labels mostly wrong ("crushed plastic bottle" wins on
  can, cap, carton, wrapper). Qwen fixes some labels and breaks others; it is not a reliable fix.

## CVAT (http://100.100.117.76:8080 only; localhost / 192.168.3.151 return 404)
Project **AutoLabel-Test** (id 2), 7 pipeline labels, no attributes. Same 5 images in every task.

| task | job | run (output folder) | shapes | what it shows |
|---|---|---|---|---|
| 2 cvat_test5_dino_sam_noqwen | [18](http://100.100.117.76:8080/tasks/2/jobs/18) | `output/cvat_test5` (default config) | 257 | sand junk everywhere |
| 3 cvat_test5_tiles_qwen | [19](http://100.100.117.76:8080/tasks/3/jobs/19) | `output/cvat_test5_qwen` (default + `--qwen`) | 257 | same masks; Qwen relabels, never says not_trash |
| 4 cvat_test5_notile_t035_noqwen | [20](http://100.100.117.76:8080/tasks/4/jobs/20) | `output/cvat_test5_notile` (`config_notile_t035.json`) | 8 | clean masks, wrong classes |
| 5 cvat_test5_notile_t035_qwen | [21](http://100.100.117.76:8080/tasks/5/jobs/21) | `output/cvat_test5_notile_qwen` (no-tile + `--qwen`) | 8 | clean masks, different wrong classes |

CVAT shape counts equal COCO annotation counts for all four imports (all masks). CVAT drops the review
attributes (`review_group`, `flags`, scores, `qwen_reason`) because the labels have no attributes;
`review.csv` in each output folder still has them.

**Never import into task 1 / project 1** ("Single_goodLight", humans annotating, 3 jobs in progress):
CVAT annotation import *replaces* existing annotations. At handoff task 1 still had its 8 human shapes.
`cvat_upload_test.py` refuses ids 1 and only creates new tasks.

## Test frames
Left frames from task 1 jobs nobody had started (task frames 50-424). Copied to
`data/cvat_test5/single_goodLight/` with the same relative names as in CVAT.

| task frame | file | content |
|---|---|---|
| 70 | left002100.png | blue crumpled wrapper/bag, motion blur |
| 140 | left004200.png | flat packet/carton, dark shoe/shadow at left |
| 210 | left006300.png | beer can + jeans leg and shoe |
| 315 | left009450.png | green glass bottle, candy wrapper, small white fragment |
| 420 | left012600.png | metal bottle cap |

**Frame mapping gotcha:** `engine_image.frame` in the CVAT DB is the raw file index, not the task frame.
Task 1 uses `frame_filter step=30` over the lexicographically sorted share files (left*, then right*), so
**task frame = raw index / 30** (`left001470.png` = task frame 49; task frames 425+ are `right*`).
Full list: `data/task1_frames.txt` (task_frame|raw_index|path).

## Results

| | default (tiles 384, thr 0.25) | default + Qwen | **no tiles, thr 0.35** | no tiles + Qwen |
|---|---|---|---|---|
| proposals | 257 | 257 | **8** | 8 |
| real objects found (of 6) | 6 | 6 | 6 | 6 |
| junk proposals | ~250 | ~250 | 1 (part of packet label) | 1 |
| on jeans/shoe | 16 | 16 | 0 | 0 |
| wall time, 5 images | 6:42 | 17:40 | **0:36** | 1:03 |
| per image after model load | ~68 s | ~2 min | ~3.5 s | ~5 s |
| peak GPU memory | 4.0 GB | 20.1 GB | not logged | not logged |

All runs: exit 0, `annotate.py validate` passes, no Qwen format errors. At the no-tile speed, 850 frames
would take roughly 50 min without Qwen (estimate, not measured).

Classes on the 6 real objects (my judgement of the true class, from looking at the frames):

| object | no tiles | no tiles + Qwen | Qwen's reason |
|---|---|---|---|
| beer can | plastic_bottle | **can** | "Metal drink can with visible branding." |
| green glass bottle | **glass** | plastic_bottle | "Recognisable plastic bottle." |
| flat packet/carton | plastic_bottle | plastic_other (plausible) | "A plastic bag or wrapper." |
| blue crumpled wrapper | plastic_bottle | other_trash | "Crushed paper or cardboard." (contradicts label) |
| candy wrapper | can | can | "Recognisable metal can." |
| bottle cap | plastic_bottle | plastic_bottle (Qwen: uncertain) | "Material is not visible." |

With tiles, Qwen labelled sand crops as real litter ("Metal drink can", "plastic bag or wrapper") — it
appears to classify the real object visible in the context crop. It returned `not_trash` 0 times in 257.

Review groups are not useful as a filter on this data: nearly everything lands in `uncertain` because
any flag routes there (`class_disagreement`, `tile_edge_check_whole_object`, `low_sam_quality`,
`qwen_detector_disagreement`).

### Qwen is unstable under tiny box changes (measured)
The glass bottle got `glass` in the tiled Qwen run and `plastic_bottle` in the no-tile Qwen run; the
detector boxes differ by a few pixels and generation is deterministic. `probe_qwen_stability.py`
re-classified it with 9 box variants (original, grow/shrink 2/5/10 %, shift 5 %): **7x glass, 2x
plastic_bottle, non-monotonic** (shrink 5 % -> plastic, shrink 10 % -> glass; grow 10 % -> plastic).
The tight crops for a glass and a plastic answer look essentially identical
(`output/qwen_probe/shrink2_tight.png` vs `shrink5_tight.png`; results in `output/qwen_probe/results.json`,
log `output/logs/qwen_probe_glass.log`). Treat any single Qwen label as unreliable. Ideas (not tried):
majority vote over 3-5 jittered crops with disagreement -> `uncertain`; score the label tokens' logprobs
instead of greedy text and use the margin as confidence; ask a material-only question
(glass/metal/plastic/paper), which maps directly onto Metal/Glass/Carton/Plastic.

## Likely cause of the misclassification
`Models.detect()` runs Grounding DINO **once per class**, each with only that class's prompts. Every
class therefore finds its best match on the most salient object, and the box-merge keeps the highest
score; "crushed plastic bottle" tends to win. The correct class is often in `candidate_classes`
(e.g. `can` for the beer can, `metal_other` for the cap) but loses on score. Not verified by an experiment.

## Suggested next steps (not run)
- **(b) Prompt for the 4 project labels directly** (Metal / Glass / Carton / Plastic, material-oriented
  prompts) instead of mapping 7 -> 4 afterwards. Config only (~30 min) but `CLASS_NAMES` in `annotate.py`
  and the validator hard-code the 7 classes, so it is a small code change too.
- **(c) Single detector pass with all prompts competing** (or class-agnostic "litter" detection, then a
  classifier). Code change in `detect()`, ~1-2 h with tests.
- **(d) Evaluate against human labels** once task 1 jobs 1/13/16 are done: per-class precision/recall
  per config, instead of eyeballing 5 frames. ~half a day.
- Optional: add text attributes (`review_group`, `flags`, `detector_score`, `qwen_reason`) to the CVAT
  labels so reviewers see them; filter `low_sam_quality` / tile-shaped boxes before import.

Proposed mapping to the project labels (needs a decision):
can -> Metal; metal_other -> Metal (detector cannot separate it from can); glass -> Glass;
paper_cardboard -> Carton (depends on whether Carton means paper/cardboard or drink cartons);
plastic_bottle, plastic_other -> Plastic; **other_trash -> no target** (drop, manual, or a 5th label).

## Files (all in this folder)
- `.venv/` — python3.10 venv: torch 2.7.1+cu126, torchvision 0.22.1, `requirements.txt` (5.3 GB).
  20/20 unit tests pass. Pinned versions work on 3.10 (README asks 3.11/3.12).
- Models are **not** here: use `--models-dir /data/ml/gaia_cv/datasets/Marek/AnnotationMaster/beach_annotation/models`.
  `annotate.py` and `config.json` are byte-identical to that copy.
- `config_notile_t035.json` — the improved config (copy of `config.json`, `tile_size` 0, `box_threshold`
  0.35, removed prompts: "broken glass", "glass fragment", "styrofoam", "plastic fragment").
- `output/cvat_test5*/` — the four runs; `output/logs/` — run logs, GPU-memory logs, CVAT upload logs.
- `probe_qwen_stability.py` — classifies one box + jittered variants with Qwen exactly as `annotate.py` does,
  saves the crops Qwen saw. Usage: `python probe_qwen_stability.py IMAGE x0 y0 x1 y1 --models-dir ...`
- `check_cvat_test5.py` — matches proposals against rough hand-drawn boxes of the real objects (not ground truth).
- `cvat_upload_test.py` — creates project AutoLabel-Test (or adds a task with `--existing-project`),
  uploads `images_for_cvat.zip`, imports COCO 1.0, compares counts. Reads `.cvat_env`.
- `.cvat_env` — CVAT login (user Tomics) in plain text, mode 600. Delete when no longer needed.
- `data/task1_frames.txt` — task 1 frame -> file mapping.

Environment used for every run (keeps caches out of ~):
```bash
export DATA_CACHE=/data/ml/cache/btomics
export PIP_CACHE_DIR=$DATA_CACHE/pip HF_HOME=$DATA_CACHE/hf TORCH_HOME=$DATA_CACHE/torch \
       TMPDIR=$DATA_CACHE/tmp XDG_CACHE_HOME=$DATA_CACHE HF_HUB_OFFLINE=1
source .venv/bin/activate
python annotate.py run --images data/cvat_test5 --output output/<new_folder> \
  --config config_notile_t035.json \
  --models-dir /data/ml/gaia_cv/datasets/Marek/AnnotationMaster/beach_annotation/models --pack-images
```
