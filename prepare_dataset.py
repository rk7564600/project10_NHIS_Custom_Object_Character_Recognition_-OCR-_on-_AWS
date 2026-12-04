"""
Build the YOLO train/val folders + data.yaml from the output of auto_label.py.

The split is stratified by report type (thyroid / vitamin / liver) so every type appears in both sets.
Note: the 100 images are augmented copies of only 3 reports, so validation scores are optimistic
(val images are augmented versions of training images).

Usage: python prepare_dataset.py --labeled labeled_dataset --out yolo_data --val 0.15
"""
import argparse
import json
import os
import random
import shutil

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--out", default="yolo_data")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=1024,
                    help="resize images so the longer side is at most this many px (0 = keep original size)")
    a = ap.parse_args()

    groups = json.load(open(os.path.join(a.labeled, "groups.json")))
    classes = [l.strip() for l in open(os.path.join(a.labeled, "classes.txt")) if l.strip()]
    by_group = {}
    for f, g in groups.items():
        by_group.setdefault(g, []).append(f)

    rnd = random.Random(a.seed)
    split = {"train": [], "val": []}
    for g, files in sorted(by_group.items()):
        files.sort()
        rnd.shuffle(files)
        n_val = max(1, round(len(files) * a.val))
        split["val"] += files[:n_val]
        split["train"] += files[n_val:]

    shutil.rmtree(a.out, ignore_errors=True)
    out = os.path.abspath(a.out)
    for sp, files in split.items():
        os.makedirs(os.path.join(out, "images", sp))
        os.makedirs(os.path.join(out, "labels", sp))
        for f in files:
            stem = os.path.splitext(f)[0]
            src, dst = os.path.join(a.labeled, "images", f), os.path.join(out, "images", sp, f)
            img = cv2.imread(src)
            longest = max(img.shape[:2])
            if a.max_side and longest > a.max_side:  # YOLO labels are normalised, so they stay valid
                s = a.max_side / longest
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst, img)
            else:
                shutil.copy(src, dst)
            shutil.copy(os.path.join(a.labeled, "labels", stem + ".txt"), os.path.join(out, "labels", sp, stem + ".txt"))

    with open(os.path.join(out, "data.yaml"), "w") as fh:
        fh.write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n")
        fh.writelines(f"  {i}: {n}\n" for i, n in enumerate(classes))
    print({k: len(v) for k, v in split.items()}, "groups:", {g: len(f) for g, f in by_group.items()})


if __name__ == "__main__":
    main()
