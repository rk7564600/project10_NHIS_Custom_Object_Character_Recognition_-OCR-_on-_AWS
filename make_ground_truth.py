"""
Write ground-truth CSVs for the dataset.

The 100 images are augmented copies of 3 source reports, so every image of a report type has the same
content. The values below were read by eye from zoomed, clean images of each report
(thyroid, liver function, vitamin D / B-12).

Vitamin D / B-12: the reference ranges are written as text under the test name, not in a column,
so the Reference Value cell is left empty for them.

Usage: python make_ground_truth.py --groups labeled_dataset/groups.json --out ground_truth
"""
import argparse
import csv
import json
import os

COLUMNS = ["Test Name", "Unit", "Reference Value", "Value"]

TRUTH = {
    "thyroid": [
        ["TOTAL TRIIODOTHYRONINE (T3)", "ng/dl", "60-200", "76"],
        ["TOTAL THYROXINE (T4)", "µg/dl", "4.5-12", "5"],
        ["THYROID STIMULATING HORMONE (TSH)", "µIU/ml", "0.3-5.5", "2.14"],
    ],
    "liver": [
        ["ALKALINE PHOSPHATASE", "U/L", "45-129", "67"],
        ["BILIRUBIN - TOTAL", "mg/dl", "0.3-1.2", "0.57"],
        ["BILIRUBIN -DIRECT", "mg/dl", "<0.3", "0.18"],
        ["BILIRUBIN (INDIRECT)", "mg/dl", "0-0.9", "0.39"],
        ["GAMMA GLUTAMYL TRANSFERASE (GGT)", "U/l", "<55", "34.3"],
        ["ASPARTATE AMINOTRANSFERASE (SGOT )", "U/l", "<35", "33.1"],
        ["ALANINE TRANSAMINASE (SGPT)", "U/l", "<45", "38.9"],
        ["PROTEIN - TOTAL", "gm/dl", "5.7-8.2", "7.14"],
        ["ALBUMIN - SERUM", "gm/dl", "3.2-4.8", "3.93"],
        ["SERUM ALB/GLOBULIN RATIO", "Ratio", "0.9-2", "1.22"],
        ["SERUM GLOBULIN", "gm/dL", "2.5-3.4", "3.21"],
    ],
    "vitamin": [
        ["25-OH VITAMIN D (TOTAL)", "ng/ml", "", "21"],
        ["VITAMIN B-12", "pg/ml", "", "551"],
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="groups.json written by auto_label.py")
    ap.add_argument("--out", default="ground_truth")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = json.load(open(a.groups))
    for f, g in groups.items():
        with open(os.path.join(a.out, os.path.splitext(f)[0] + ".csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            w.writerows(TRUTH[g])
    print(f"{len(groups)} ground-truth files -> {a.out}")


if __name__ == "__main__":
    main()
