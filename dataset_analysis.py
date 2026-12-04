"""
Analyse the lab-report dataset: image sizes, report groups (to avoid train/val leakage),
and the table header positions (TEST NAME / TECHNOLOGY / VALUE / UNITS) found by Tesseract.

Usage: python dataset_analysis.py --data <folder_with_jpgs> --out analysis.json
"""
import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import cv2
import pytesseract

UP = 2  # upscale factor for header/word detection


def ocr_words(path, up=UP, psm=11):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    big = cv2.resize(gray, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    d = pytesseract.image_to_data(big, config=f"--oem 3 --psm {psm}", output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        if t and float(d["conf"][i]) > 0:
            words.append({"t": t, "x": d["left"][i] / up, "y": d["top"][i] / up,
                          "w": d["width"][i] / up, "h": d["height"][i] / up})
    return img.shape[:2], words


def find_header(words):
    """Return dict of column header boxes if a row containing VALUE and UNITS is found."""
    cands = [w for w in words if w["t"].upper().strip(":") == "VALUE" and w["t"].isupper()]
    for v in cands:
        row = [w for w in words if abs((w["y"] + w["h"] / 2) - (v["y"] + v["h"] / 2)) < 12]
        units = [w for w in row if w["t"].upper() in ("UNITS", "UNIT") and w["t"].isupper()]
        if not units:
            continue
        hdr = {"value": v, "unit": units[0]}
        tests = [w for w in row if w["t"].upper() == "TEST" and w["x"] < v["x"]]
        tech = [w for w in row if w["t"].upper().startswith("TECHNOLOGY")]
        if tests:
            hdr["test"] = tests[0]
        if tech:
            hdr["tech"] = tech[0]
        return hdr
    return None


def analyse(path):
    (h, w), words = ocr_words(path)
    top = " ".join(x["t"] for x in sorted(words, key=lambda a: (round(a["y"] / 12), a["x"])) if x["y"] < h * 0.3)
    m = re.search(r"NAME\s*[:;]?\s*([A-Z][A-Z ]{3,40})\s*\(", top)
    pg = re.search(r"Page\s*[:;]?\s*(\d+)\s*of\s*(\d+)", " ".join(x["t"] for x in words if x["y"] > h * 0.8), re.I)
    hdr = find_header(words)
    return {
        "file": os.path.basename(path), "h": h, "w": w,
        "patient": m.group(1).strip() if m else None,
        "page": f"{pg.group(1)}/{pg.group(2)}" if pg else None,
        "header": {k: [round(v["x"]), round(v["y"]), round(v["w"]), round(v["h"])] for k, v in hdr.items()} if hdr else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="analysis.json")
    a = ap.parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(a.data, "**", "*"), recursive=True)
                   if p.lower().endswith((".jpg", ".jpeg")))
    with Pool() as p:
        res = p.map(analyse, paths)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{len(res)} images analysed -> {a.out}")


if __name__ == "__main__":
    main()
