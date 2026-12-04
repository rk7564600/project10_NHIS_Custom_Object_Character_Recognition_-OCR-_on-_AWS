"""
Custom-Object Character Recognition (OCR): YOLOv3 + Tesseract for lab reports.

Pipeline (as in the project brief):
  1. YOLOv3 detects the columns/cells: Test Name, Value, Unit, Reference Value
  2. Each detected box is cropped
  3. Crop -> resize 4x -> grayscale -> Gaussian blur -> Otsu threshold -> bitwise_not
  4. Tesseract reads the preprocessed crop (line positions are kept)
  5. Lines from all columns are aligned into table rows and saved as CSV

Usage:
    python Custom_OCR.py --image report.jpg
    python Custom_OCR.py --image reports_folder/ --output results
Model folder (default ./model) must contain ONE of:
    * a Ultralytics YOLOv3 weights file  (*.pt)
    * Darknet files: *.weights + *.cfg + obj.names
"""
import argparse
import csv
import glob
import os
import re
import sys
from difflib import SequenceMatcher

import cv2
import numpy as np
import pytesseract

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab_vocab import correct_name, correct_unit  # noqa: E402

# Column order of the output sheet shown in the project brief
OUTPUT_COLUMNS = ["Test Name", "Unit", "Reference Value", "Value"]

# Accept many spellings of the class names used while annotating
CLASS_ALIASES = {
    "testname": "Test Name",
    "test": "Test Name",
    "name": "Test Name",
    "value": "Value",
    "result": "Value",
    "unit": "Unit",
    "units": "Unit",
    "referencevalue": "Reference Value",
    "reference": "Reference Value",
    "referencerange": "Reference Value",
    "ref": "Reference Value",
    "range": "Reference Value",
}

# Characters allowed for numeric columns (improves Tesseract accuracy a lot)
WHITELISTS = {
    "Value": "0123456789.<>,-",
    "Reference Value": "0123456789.<>,-:",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def normalize_class(name):
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    return CLASS_ALIASES.get(key, str(name))


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
class UltralyticsDetector:
    def __init__(self, weights, imgsz=None):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        # detect at the size the model was trained with (a mismatch noticeably hurts detection)
        self.imgsz = imgsz or int((getattr(self.model, "overrides", None) or {}).get("imgsz", 640))

    def detect(self, image, conf, nms):
        res = self.model.predict(image, conf=conf, iou=nms, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            name = res.names[int(b.cls[0])]
            out.append((normalize_class(name), float(b.conf[0]), x1, y1, x2, y2))
        return out


class DarknetDetector:
    def __init__(self, cfg, weights, names, imgsz=416):
        self.net = cv2.dnn.readNetFromDarknet(cfg, weights)
        with open(names) as f:
            self.names = [l.strip() for l in f if l.strip()]
        self.imgsz = imgsz
        self.out_layers = self.net.getUnconnectedOutLayersNames()

    def detect(self, image, conf, nms):
        H, W = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.out_layers)
        boxes, confs, ids = [], [], []
        for out in outs:
            for det in out:
                scores = det[5:]
                cid = int(np.argmax(scores))
                c = float(det[4] * scores[cid])
                if c < conf:
                    continue
                cx, cy, w, h = det[0] * W, det[1] * H, det[2] * W, det[3] * H
                boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
                confs.append(c)
                ids.append(cid)
        keep = cv2.dnn.NMSBoxes(boxes, confs, conf, nms) if boxes else []
        result = []
        for i in np.array(keep).flatten():
            x, y, w, h = boxes[i]
            result.append((normalize_class(self.names[ids[i]]), confs[i], x, y, x + w, y + h))
        return result


def load_detector(model_dir, imgsz=None):
    pts = sorted(glob.glob(os.path.join(model_dir, "*.pt")))
    if pts:
        return UltralyticsDetector(pts[-1], imgsz)
    weights = sorted(glob.glob(os.path.join(model_dir, "*.weights")))
    cfgs = sorted(glob.glob(os.path.join(model_dir, "*.cfg")))
    names = os.path.join(model_dir, "obj.names")
    if weights and cfgs and os.path.exists(names):
        return DarknetDetector(cfgs[-1], weights[-1], names, imgsz or 416)
    sys.exit(
        f"No model found in '{model_dir}'. Put a *.pt file (Ultralytics YOLOv3) or "
        "*.weights + *.cfg + obj.names (Darknet) inside it."
    )


# --------------------------------------------------------------------------
# Preprocessing + OCR
# --------------------------------------------------------------------------
PAD = 10  # white border (px) added around crops for Tesseract
SCALE = 3  # crops are tiny -> blow them up 3x (as in the project brief); change with --scale
GRAY_MODE = "gray"  # "gray" (as in the brief) or "lab" (lightness channel of LAB); change with --gray-mode
THRESHOLD = "otsu"  # "otsu" (as in the brief) or "adaptive"; change with --threshold


CROP_MARGIN = 6  # extra pixels around every detected box before cropping; change with --margin


def crop_box(image, box, margin=None):
    margin = CROP_MARGIN if margin is None else margin
    H, W = image.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1) - margin), max(0, int(y1) - margin)
    x2, y2 = min(W, int(x2) + margin), min(H, int(y2) + margin)
    return image[y1:y2, x1:x2], x1, y1


def preprocess(crop):
    """resize (SCALE x) -> gray -> blur -> Otsu (white text on black) -> bitwise_not (black on white)."""
    img = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    if img.ndim == 2:
        gray = img
    elif GRAY_MODE == "lab":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]  # lightness; separates text from tinted backgrounds
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if THRESHOLD == "adaptive":
        # local threshold: copes better with uneven lighting / blur in photographed reports (black text on white)
        block = int(10 * SCALE) | 1
        out = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12)
    else:
        thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]  # white text on black
        out = cv2.bitwise_not(thresh)  # black text on white
    return cv2.copyMakeBorder(out, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)


def ocr_lines(binary, column, box_y):
    """Return [(y_center_in_original_image, line_height, text), ...] for one crop."""
    config = "--oem 3 --psm 6"
    if column in WHITELISTS:
        config += f" -c tessedit_char_whitelist={WHITELISTS[column]}"
    d = pytesseract.image_to_data(binary, config=config, output_type=pytesseract.Output.DICT)
    lines = {}
    for i, txt in enumerate(d["text"]):
        txt = txt.strip()
        if not txt or float(d["conf"][i]) < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        lines.setdefault(key, []).append((d["left"][i], txt, d["top"][i], d["height"][i]))
    out = []
    for words in lines.values():
        words.sort()
        text = " ".join(w[1] for w in words)
        top = min(w[2] for w in words)
        bottom = max(w[2] + w[3] for w in words)
        yc = box_y + ((top + bottom) / 2 - PAD) / SCALE
        out.append((yc, (bottom - top) / SCALE, text))
    return sorted(out)


# --------------------------------------------------------------------------
# Table assembly
# --------------------------------------------------------------------------
COLUMN_ORDER = ["Test Name", "Value", "Unit", "Reference Value"]  # left-to-right order in these reports
HEADER_WORDS = ["TEST NAME", "TECHNOLOGY", "VALUE", "UNITS", "REFERENCE RANGE", "NORMAL RANGE", "REFERENCE VALUE"]


def fix_columns(dets):
    """One column per class: if the model labels two boxes with the same class (e.g. the Reference column
    as 'Value'), the extra box takes a missing class when that keeps the left-to-right column order."""
    best, extras = {}, []
    for d in sorted(dets, key=lambda d: -d[1]):
        if d[0] in COLUMN_ORDER and d[0] not in best:
            best[d[0]] = d
        else:
            extras.append(d)
    for d in extras:
        for c in [c for c in COLUMN_ORDER if c not in best]:
            trial = dict(best)
            trial[c] = (c,) + tuple(d[1:])
            xs = [(trial[k][2] + trial[k][4]) / 2 for k in COLUMN_ORDER if k in trial]
            if xs == sorted(xs):
                best[c] = trial[c]
                break
    return list(best.values()) + [d for d in dets if d[0] not in COLUMN_ORDER]


def is_header(text):
    """True for a column heading that ended up inside a crop (e.g. 'TEST NAME')."""
    t = "".join(ch for ch in text.upper() if ch.isalpha() or ch == " ").strip()
    return len(t) >= 4 and any(SequenceMatcher(None, t, h).ratio() >= 0.75 for h in HEADER_WORDS)


def align_columns(items, anchor="Value"):
    """Photos are often tilted, so the rows of one column sit a few px higher/lower than the rows of the
    next one. Shift every column so its lines line up with the anchor (Value) column."""
    by = {}
    for it in items:
        by.setdefault(it[0], []).append(it)
    if anchor not in by:
        return items
    a = sorted(it[1] for it in by[anchor])
    out = list(by[anchor])
    for col, lines in by.items():
        if col == anchor:
            continue
        lines = sorted(lines, key=lambda l: l[1])
        if len(lines) == len(a) + 1:
            # one line too many: the crops start at the header row, so the top line is a (badly read) heading
            lines = lines[1:]
        ys = [l[1] for l in lines]
        shift = 0.0
        if len(ys) == len(a):
            shift = float(np.median([y - b for y, b in zip(ys, a)]))
        elif ys and abs(len(ys) - len(a)) <= 2:
            best = None
            for d in np.arange(-25, 25.1, 0.5):
                # symmetric capped distance between the two sets of lines; the small |d| term breaks ties in
                # favour of the smaller shift (a stray header line must not push every row down by one)
                cost = sum(min(10, min(abs(y - d - b) for b in a)) for y in ys) + \
                       sum(min(10, min(abs(y - d - b) for y in ys)) for b in a) + 0.3 * abs(d)
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, float(d))
            shift = best[1]
        out += [(c, y - shift, h, t) for (c, y, h, t) in lines]
    return out


def build_rows(items):
    """items: [(column, y_center, height, text)] -> list of row dicts aligned by y position."""
    if not items:
        return []
    items = sorted(items, key=lambda it: it[1])
    tol = max(4.0, 0.6 * float(np.median([it[2] for it in items])))
    rows = []
    for col, yc, _h, text in items:
        for r in rows:
            if abs(r["y"] - yc) <= tol and col not in r["cells"]:
                r["cells"][col] = text
                r["n"] += 1
                r["y"] += (yc - r["y"]) / r["n"]
                break
        else:
            rows.append({"y": yc, "n": 1, "cells": {col: text}})
    rows.sort(key=lambda r: r["y"])
    return rows


NUMBER = re.compile(r"[<>]?\s*\d+(?:[.,]\d+)?")


def clean_value(text):
    """Keep only the number of a Value cell ('0 ,57' -> '0.57'); '' when there is none (text noise)."""
    m = NUMBER.match(text.replace(" ,", ",").replace(", ", ",").strip(" .|-_:"))  # must START with the number
    if not m:
        return ""
    s = m.group(0).replace(" ", "")
    return s.replace(",", ".")


def apply_vocab(row, mode="full"):
    """Clean Test Name / Unit with lab_vocab.py.
    mode 'units': only snap the unit to the generic unit list (no test-name list needed);
    mode 'full' : also snap the test name to the known test names (and use their usual unit)."""
    ti, ui = OUTPUT_COLUMNS.index("Test Name"), OUTPUT_COLUMNS.index("Unit")
    row = list(row)
    expected = None
    if mode == "full":
        row[ti], expected = correct_name(row[ti])
    row[ui] = correct_unit(row[ui], expected)
    return row


def process_image(path, detector, conf, nms, out_dir, save_debug=True, keep_empty=False, vocab="full"):
    image = cv2.imread(path)
    if image is None:
        print(f"[skip] cannot read {path}")
        return []
    detections = fix_columns(detector.detect(image, conf, nms))
    if not detections:
        print(f"[warn] nothing detected in {path}")
    # step 1: crop every detected object and store the crops in a list (as in the project brief)
    crops = []
    debug = image.copy()
    for col, score, x1, y1, x2, y2 in detections:
        crop, ox, oy = crop_box(image, (x1, y1, x2, y2))
        if crop.size == 0:
            continue
        crops.append((col, oy, crop))
        cv2.rectangle(debug, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        cv2.putText(debug, f"{col} {score:.2f}", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    # step 2: preprocess each crop and pass the list through Tesseract
    items = []
    for col, oy, crop in crops:
        for yc, h, text in ocr_lines(preprocess(crop), col, oy):
            if not is_header(text):
                items.append((col, yc, h, text))
    rows = build_rows(align_columns(items))
    table = [[r["cells"].get(c, "") for c in OUTPUT_COLUMNS] for r in rows]
    vi, ri = OUTPUT_COLUMNS.index("Value"), OUTPUT_COLUMNS.index("Reference Value")
    for r in table:
        r[vi] = clean_value(r[vi])
        r[ri] = r[ri].strip(" .,:;|_")  # stray punctuation around ranges such as '<0.3.'
    if vocab != "off":
        table = [apply_vocab(r, vocab) for r in table]
    if not keep_empty:
        # rows without a numeric Value are explanatory text (notes, method lines), not results
        table = [r for r in table if any(ch.isdigit() for ch in r[vi])]

    stem = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(OUTPUT_COLUMNS)
        w.writerows(table)
    if save_debug:
        cv2.imwrite(os.path.join(out_dir, stem + "_detected.jpg"), debug)
    print(f"[ok] {path}: {len(table)} rows -> {os.path.join(out_dir, stem + '.csv')}")
    return table


def main():
    global SCALE, GRAY_MODE, THRESHOLD, CROP_MARGIN
    ap =argparse.ArgumentParser(description="YOLOv3 + Tesseract custom OCR for lab reports")
    ap.add_argument("--image", required=True, help="image file or folder of images")
    ap.add_argument("--output", default="results", help="output folder for CSV files")
    ap.add_argument("--model-dir", default="model", help="folder with trained weights")
    ap.add_argument("--conf", type=float, default=0.1, help="detection confidence threshold (one box per column is kept, so a low value is safe)")
    ap.add_argument("--margin", type=int, default=CROP_MARGIN, help="pixels added around each detected box before cropping")
    ap.add_argument("--nms", type=float, default=0.4, help="NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=None, help="YOLO input size")
    ap.add_argument("--tesseract-cmd", default=None, help="path to tesseract executable (Windows)")
    ap.add_argument("--keep-empty", action="store_true", help="keep rows that have no numeric Value")
    ap.add_argument("--vocab", choices=["full", "units", "off"], default="full",
                    help="post-correction with lab_vocab.py: full = test names + units, units = generic unit list "
                         "only, off = raw Tesseract text")
    ap.add_argument("--scale", type=int, default=SCALE, help="crop enlargement factor before OCR (brief: 3)")
    ap.add_argument("--gray-mode", choices=["gray", "lab"], default=GRAY_MODE, help="grayscale conversion")
    ap.add_argument("--threshold", choices=["otsu", "adaptive"], default=THRESHOLD, help="thresholding method")
    args = ap.parse_args()
    SCALE, GRAY_MODE, THRESHOLD, CROP_MARGIN = args.scale, args.gray_mode, args.threshold, args.margin

    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd

    if os.path.isdir(args.image):
        paths = sorted(p for p in glob.glob(os.path.join(args.image, "*")) if p.lower().endswith(IMAGE_EXTS))
    else:
        paths = [args.image]
    if not paths:
        sys.exit("No images found.")

    detector = load_detector(args.model_dir, args.imgsz)
    combined = []
    for p in paths:
        for row in process_image(p, detector, args.conf, args.nms, args.output,
                                 keep_empty=args.keep_empty, vocab=args.vocab):
            combined.append([os.path.basename(p)] + row)

    if len(paths) > 1:
        os.makedirs(args.output, exist_ok=True)
        with open(os.path.join(args.output, "all_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Image"] + OUTPUT_COLUMNS)
            w.writerows(combined)
        print(f"[ok] combined file: {os.path.join(args.output, 'all_results.csv')}")


if __name__ == "__main__":
    main()
