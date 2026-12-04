"""
Create YOLO labels automatically for the lab-report dataset (the dataset ships without annotations).

How: Tesseract finds the table header row (TEST NAME / TECHNOLOGY / VALUE / UNITS / REFERENCE RANGE).
The header x-positions give the column boxes; the vertical extent runs from the header to the last
numeric result row. Classes: 0 test_name, 1 value, 2 unit, 3 reference_value.

These are pseudo-labels: check the overlays in <out>/overlays before trusting them, and correct
wrong ones with a labelling tool (LabelImg / Roboflow / CVAT) for a production model.

Usage: python auto_label.py --data <jpg folder> --out labeled_dataset
"""
import argparse
import glob
import json
import os
import re
import shutil
from multiprocessing import Pool

import cv2
import numpy as np

from dataset_analysis import ocr_words

CLASSES = ["test_name", "value", "unit", "reference_value"]
COLORS = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (200, 0, 200)]
STOP = {"please", "comments", "comment", "clinical", "sample", "page", "labcode", "barcode", "interpretation"}
NUM = re.compile(r"^[<>]?\d+([.,]\d+)?$")


def find_header(words):
    for v in [w for w in words if w["t"].strip(":").upper() == "VALUE" and w["t"].strip(":").isupper()]:
        cy = v["y"] + v["h"] / 2
        row = [w for w in words if abs(w["y"] + w["h"] / 2 - cy) < 12]
        units = [w for w in row if w["t"].strip(":").upper() in ("UNITS", "UNIT") and w["t"].strip(":").isupper()]
        if not units:
            continue
        u = units[0]
        hdr = {"value": v, "unit": u, "row": row}
        tests = [w for w in row if w["t"].upper() == "TEST" and w["x"] < v["x"]]
        tech = [w for w in row if w["t"].upper().startswith("TECHNOLOGY")]
        refs = [w for w in row if w["t"].strip(":").upper() in ("REFERENCE", "NORMAL", "RANGE") and w["x"] > u["x"]]
        hdr["test"] = tests[0] if tests else None
        hdr["tech"] = tech[0] if tech else None
        hdr["ref"] = refs if refs else None
        return hdr
    return None


def label_one(path):
    # try several OCR settings: the header is small and some photos are blurry
    for up, psm in ((2, 11), (3, 6), (3, 11), (2, 4)):
        (H, W), words = ocr_words(path, up, psm)
        hdr = find_header(words)
        if hdr is not None:
            break
    if hdr is None:
        return {"file": os.path.basename(path), "boxes": None, "reason": "no table header found"}
    v, u = hdr["value"], hdr["unit"]
    test_x0 = (hdr["test"]["x"] if hdr["test"] else max(0, v["x"] - 0.65 * W)) - 6
    hdr_bottom = max(w["y"] + w["h"] for w in hdr["row"]) + 2
    # Photos are often tilted, so the table rows slope. Every column therefore gets its own vertical
    # position, taken from the header word of that column (dy = shift relative to the VALUE column).
    hb_val = v["y"] + v["h"]
    hb_col = {
        0: (hdr["test"]["y"] + hdr["test"]["h"]) if hdr["test"] else hb_val,
        1: hb_val,
        2: u["y"] + u["h"],
        3: float(np.mean([w["y"] + w["h"] for w in hdr["ref"]])) if hdr["ref"] else hb_val,
    }
    # where the results table stops
    stops = [w["y"] for w in words if w["y"] > hdr_bottom and w["t"].strip(":").lower() in STOP and w["x"] < test_x0 + 60]
    y_stop = min(stops) if stops else H
    nums = [w for w in words if hb_val - 2 < w["y"] < y_stop and NUM.match(w["t"])
            and v["x"] - 15 < w["x"] + w["w"] / 2 < u["x"] - 4]
    bottoms = [w["y"] + w["h"] for w in nums]
    # a light number may be missed by OCR (e.g. 551 in the vitamin report), but its unit (pg/ml) is usually found
    units = [w for w in words if hb_col[2] - 2 < w["y"] < y_stop and "/" in w["t"] and len(w["t"]) >= 4
             and u["x"] - 10 < w["x"] < u["x"] + u["w"] + 80]
    bottoms += [w["y"] + w["h"] - (hb_col[2] - hb_val) for w in units]  # bring unit y back to the VALUE column
    if not bottoms:
        return {"file": os.path.basename(path), "boxes": None, "reason": "no numeric result or unit found"}
    y1_val = max(bottoms) + 14  # last row text sits slightly below its number

    def span(col):
        dy = hb_col[col] - hb_val
        return hb_col[col] - 4, y1_val + dy

    tech_or_val_x = hdr["tech"]["x"] if hdr["tech"] else v["x"]
    boxes = {}
    boxes[0] = (test_x0, span(0)[0], tech_or_val_x - 8, span(0)[1])
    boxes[1] = (v["x"] - 12, span(1)[0], u["x"] - 8, span(1)[1])
    if hdr["ref"]:
        rx0 = min(w["x"] for w in hdr["ref"]) - 8
        rx1 = min(W - 1, max(w["x"] + w["w"] for w in hdr["ref"]) + 45)
        boxes[2] = (u["x"] - 6, span(2)[0], rx0 + 5, span(2)[1])  # a few px of overlap so unit text is not cut
        boxes[3] = (rx0, span(3)[0], rx1, span(3)[1])
    else:
        boxes[2] = (u["x"] - 6, span(2)[0], min(W - 1, u["x"] + u["w"] + 60), span(2)[1])
    text = " ".join(w["t"].upper() for w in words)
    # note: every page carries the tagline "Think Thyroid", so use test names instead
    group = ("thyroid" if "THYROXINE" in text or "TRIIODOTHYRONINE" in text or "STIMULATING" in text else
             "liver" if "BILIRUBIN" in text or "ALKALINE" in text or "TRANSFERASE" in text else
             "vitamin" if "VITAMIN" in text else "other")
    clean = {k: tuple(int(round(c)) for c in b) for k, b in boxes.items()}
    return {"file": os.path.basename(path), "boxes": clean, "size": [W, H], "group": group}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="labeled_dataset")
    a = ap.parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(a.data, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg")))
    for sub in ("images", "labels", "overlays"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    with Pool() as p:
        res = p.map(label_one, paths)
    summary = {"labeled": 0, "skipped": []}
    meta = {}
    for p, r in zip(paths, res):
        if not r["boxes"]:
            summary["skipped"].append((r["file"], r["reason"]))
            continue
        img = cv2.imread(p)
        H, W = img.shape[:2]
        stem = os.path.splitext(r["file"])[0]
        lines = []
        for c, (x0, y0, x1, y1) in sorted(r["boxes"].items()):
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            cv2.rectangle(img, (x0, y0), (x1, y1), COLORS[c], 2)
            cv2.putText(img, CLASSES[c], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1)
        shutil.copy(p, os.path.join(a.out, "images", r["file"]))
        open(os.path.join(a.out, "labels", stem + ".txt"), "w").write("\n".join(lines) + "\n")
        cv2.imwrite(os.path.join(a.out, "overlays", r["file"]), img)
        meta[r["file"]] = r["group"]
        summary["labeled"] += 1
    open(os.path.join(a.out, "classes.txt"), "w").write("\n".join(CLASSES) + "\n")
    json.dump(meta, open(os.path.join(a.out, "groups.json"), "w"), indent=1)
    print(json.dumps({"labeled": summary["labeled"], "skipped": len(summary["skipped"])}))
    for f, why in summary["skipped"]:
        print("  skipped", f, "-", why)


if __name__ == "__main__":
    main()
