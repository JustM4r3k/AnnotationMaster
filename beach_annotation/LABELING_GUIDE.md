# How to label: reviewing auto-annotations in CVAT

This guide is for anyone helping to review the beach-litter frames in CVAT.
You don't need to know how the pipeline works. You only fix what it got wrong.

## What you are doing

A pipeline has already drawn a mask (an outline) around each piece of litter
it found and given it one of four labels. It makes mistakes. Your job is to
make every frame **complete and correct**:

1. every piece of litter has exactly one mask,
2. every mask has the right label,
3. nothing that isn't litter has a mask.

These frames become training data for the robot's detector. A wrong or
missing label teaches the model the wrong thing, so it matters more to be
complete than to be fast.

## The four labels

| Label | What belongs in it | Examples |
|---|---|---|
| **Plastic** | anything made of plastic | bottles, caps, bags, wrappers, chip bags (also with foil inside), cups, straws, cutlery, foam |
| **Metal** | anything made of metal | cans, aluminium foil, metal bottle caps, pull tabs, metal lids |
| **Glass** | anything made of glass | bottles, jars, broken glass |
| **Carton** | all paper and cardboard | cardboard pieces, paper, drink cartons (Tetra Pak), paper cups, egg boxes |

**Mixed materials:** choose the material most of the object is made of. A
glass bottle with a paper label is Glass. A plastic bottle with its cap on is
one Plastic object (don't draw the cap separately).

**Not sure?** Pick your best guess. There is no "uncertain" label. If you
really can't tell what the object is, see "Delete the whole frame" below.

### What is NOT labelled (delete these masks)

- shoes, feet, legs, hands, people
- the blue tarp around the sandbox, cables, chairs, the room and furniture
- footprints, shadows, bumps in the sand
- litter that is not one of the four materials (for example cigarette butts, fabric): delete it and leave it unlabelled

## Getting started

1. Go to **http://100.100.117.76:8080** and log in. (You need to be on the
   team's Tailscale network.)
2. Open the project and the task (for example `batch1`). The task is split
   into **jobs** of 60 frames.
3. Pick a job nobody else is doing, set the **assignee** to yourself, and
   open it. 
4. When you're done, open the **Menu** at the top left of the job and set
   the job state to **completed**.

**Never import or upload annotations into project/task 1** ("Single_goodLight").
An import there would overwrite work that people did by hand.

## Working through a frame

For each frame, in this order:

1. **Look at the whole frame first** (press `H` to hide the masks for a
   moment). Count the pieces of litter you see.
2. **Delete junk:** click the mask, press `Delete`.
3. **Fix wrong labels:** click the mask, change the label in the sidebar on
   the right.
4. **Fix bad masks:** a mask that covers only half an object, or two objects
   in one mask. Double-click the mask to edit it with the brush and eraser,
   or delete it and draw a new one.
5. **Draw missed objects.** This is the most important step: a missed object
   teaches the model "this is just sand".
   - **Polygon** (fast for simple shapes): choose the polygon tool in the
     left toolbar, pick the label, click around the object's outline, press
     `N` to finish.
   - **Brush / mask** (for odd shapes): choose the brush tool, pick the label,
     paint the object, then press the check mark to save the mask.
6. Press `Ctrl+S` to save, then `F` for the next frame.

### Rules for masks

- **One object, one mask.** If the pipeline drew two masks on the same can,
  delete one.
- **Partly buried or hidden objects:** outline only the part you can see.
- **Touching objects:** give each its own mask, even if they overlap.
- **Tight, not perfect:** follow the edge of the object roughly. A few pixels
  off is fine; including a big area of sand is not.
- **Tiny objects:** label them if you can tell what they are. If they're just
  a few pixels and you can't tell, leave them.

### Delete the whole frame (rarely)

Use the **trash-can icon in the top bar** (this deletes the *frame*, not a
shape) only when you can't label the frame completely:

- it is so blurry or dark that you can't tell what or where the objects are,
- or the litter is too far away or too small to outline.

Do **not** delete a frame just because it's a bit blurry: if you can still
see and outline everything, label it. The robot's camera also takes blurry
pictures, and the model needs to learn from them.

A frame with **no litter at all** (only sand, tarp or the room) is kept, with
no masks on it. That is a useful "nothing here" example.

A deleted frame can be brought back with the same button ("Restore frame").

## Using the pipeline's hints

Each mask carries attributes, shown in the sidebar when you click it. You
never need to edit them.

- `class_confidence`: how sure the pipeline was of the label (0 to 1). Below
  0.7, check the label carefully: about a third of those are wrong. Above 0.7,
  about 9 in 10 are right.
- `flags`: for example `low_class_confidence`. You can use the **filter**
  (funnel icon at the top) to show only flagged objects.
- `review_group`: `candidates` (likely fine), `uncertain` (check the label)
  or `background_review` (might not be litter at all).

Masks you draw yourself have no attributes. That's fine.

## Shortcuts

| Key | Action |
|---|---|
| `F` / `D` | next / previous frame |
| `Delete` | delete the selected mask |
| `N` | start drawing (again) with the last tool; finishes a polygon |
| `H` | hide or show all masks |
| `Ctrl+S` | save (do it often; CVAT does not always save automatically) |
| `Ctrl+Z` | undo |
| `Esc` | cancel the current drawing |

## Things the pipeline often gets wrong

Watch out for these:

- it labels **shoes** as Glass or Plastic, and the **blue tarp** as Carton
  (most of these are already removed automatically, but not all),
- it **misses objects in dark frames** and half-buried objects,
- it gets labels wrong more often in **blurry frames**.

If you notice another mistake that keeps coming back, write it down (frame
name and what happened) and tell the team. That's how the pipeline improves.
