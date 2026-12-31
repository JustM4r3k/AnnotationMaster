#!/usr/bin/env python3
"""Create a CVAT task in an existing project and import an annotate.py run into it.

The images are taken from CVAT's connected file share (/data/ml/ZED_left_v2 on
this VM) when every frame lives there, so nothing has to be uploaded; otherwise
the run's images_for_cvat.zip is uploaded. annotations_draft.json is then
imported as COCO 1.0 and the result is checked: CVAT must hold exactly as many
shapes as the COCO file has annotations, with the attributes filled in.

Safety: refuses project or task id 1 (the human-annotated Single_goodLight
work), refuses a task name that already exists in the project, and checks that
the project has the four labels. It only ever creates a NEW task.

The password is asked for interactively and never stored. Set CVAT_USER to skip
the user-name question.

  python cvat_upload.py --run output/batch1_v2 --images data/batch1 --project-id 5 --task-name "batch1 (240 frames)"
"""
import argparse
import getpass
import json
import os
import time
from pathlib import Path

import requests

HOST = "http://100.100.117.76:8080"
SHARE_ROOT = Path("/data/ml/ZED_left_v2")  # what CVAT sees as its connected file share
PROTECTED_IDS = {1}
LABELS = {"Carton", "Glass", "Metal", "Plastic"}


def wait(session, rq_id, what, timeout=1800):
    start = time.time()
    while time.time() - start < timeout:
        status = session.get(f"{HOST}/api/requests/{rq_id}").json()
        if status.get("status") == "finished":
            print(f"  {what}: finished")
            return
        if status.get("status") == "failed":
            raise SystemExit(f"{what} failed: {status.get('message')}")
        time.sleep(3)
    raise SystemExit(f"{what} did not finish within {timeout} s")


def share_paths(coco, images):
    """Relative share paths for every image, or None if any image is not in the share."""
    paths = []
    for im in coco["images"]:
        real = (images / im["file_name"]).resolve()
        if SHARE_ROOT not in real.parents or real.relative_to(SHARE_ROOT).as_posix() != im["file_name"]:
            return None
        paths.append(im["file_name"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="annotate.py output folder")
    parser.add_argument("--images", required=True, type=Path, help="the --images folder of that run")
    parser.add_argument("--project-id", required=True, type=int)
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--segment-size", type=int, default=60, help="frames per job")
    parser.add_argument("--image-quality", type=int, default=95)
    args = parser.parse_args()
    if args.project_id in PROTECTED_IDS:
        raise SystemExit("Refusing to touch project 1 (human annotation work).")

    coco_path = args.run / "annotations_draft.json"
    coco = json.loads(coco_path.read_text())

    session = requests.Session()
    user = os.environ.get("CVAT_USER") or input("CVAT user name: ")
    session.auth = (user, getpass.getpass("CVAT password (not shown, not stored): "))
    session.headers["Accept"] = "application/vnd.cvat+json"

    project = session.get(f"{HOST}/api/projects/{args.project_id}")
    if project.status_code == 401:
        raise SystemExit("Login failed: check user name and password.")
    project.raise_for_status()
    labels = session.get(f"{HOST}/api/labels", params={"project_id": args.project_id, "page_size": 100}).json()["results"]
    names = {label["name"] for label in labels}
    if not LABELS <= names:
        raise SystemExit(f"Project {args.project_id} lacks labels {sorted(LABELS - names)}.")
    tasks = session.get(f"{HOST}/api/tasks", params={"project_id": args.project_id, "page_size": 500}).json()["results"]
    if any(t["name"] == args.task_name for t in tasks):
        raise SystemExit(f"A task named {args.task_name!r} already exists in project {args.project_id}.")
    print(f"Project {args.project_id} '{project.json()['name']}', labels OK")

    r = session.post(f"{HOST}/api/tasks", json={"name": args.task_name, "project_id": args.project_id,
                                                 "segment_size": args.segment_size})
    r.raise_for_status()
    task_id = r.json()["id"]
    if task_id in PROTECTED_IDS:
        raise SystemExit("Unexpected task id 1; stopping.")
    print(f"Created task {task_id} '{args.task_name}'")

    options = {"image_quality": args.image_quality, "sorting_method": "lexicographical"}
    paths = share_paths(coco, args.images)
    if paths is not None:
        print(f"Adding {len(paths)} frames from the connected file share (no upload)...")
        r = session.post(f"{HOST}/api/tasks/{task_id}/data", json=dict(options, server_files=paths))
    else:
        zip_path = args.run / "images_for_cvat.zip"
        print(f"Uploading {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)...")
        with open(zip_path, "rb") as handle:
            r = session.post(f"{HOST}/api/tasks/{task_id}/data", data=options,
                             files={"client_files[0]": (zip_path.name, handle, "application/zip")})
    r.raise_for_status()
    wait(session, r.json()["rq_id"], "adding images")

    frames = [f["name"] for f in session.get(f"{HOST}/api/tasks/{task_id}/data/meta").json()["frames"]]
    missing = {im["file_name"] for im in coco["images"]} - set(frames)
    if missing:
        raise SystemExit(f"Task frame names do not match the COCO file (e.g. {sorted(missing)[:3]}); not importing.")

    with open(coco_path, "rb") as handle:
        r = session.post(f"{HOST}/api/tasks/{task_id}/annotations", params={"format": "COCO 1.0"},
                         files={"annotation_file": (coco_path.name, handle, "application/json")})
    r.raise_for_status()
    wait(session, r.json()["rq_id"], "COCO import")

    shapes = session.get(f"{HOST}/api/tasks/{task_id}/annotations").json().get("shapes", [])
    with_attributes = sum(any(a.get("value") for a in shape.get("attributes", [])) for shape in shapes)
    print(f"COCO annotations: {len(coco['annotations'])}; CVAT shapes: {len(shapes)}; "
          f"shapes with attribute values: {with_attributes}")
    print("OK" if len(shapes) == len(coco["annotations"]) and with_attributes == len(shapes) else "CHECK THIS: counts differ")
    print(f"Task: {HOST}/tasks/{task_id}")


if __name__ == "__main__":
    main()
