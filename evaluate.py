"""
Compare OCR output CSVs with ground-truth CSVs.

Ground truth: one CSV per image, same file name, same columns as the OCR output
(Test Name, Unit, Reference Value, Value).

Rows are matched with a sequence alignment on the whole row text, so one missing or extra row does not
shift (and spoil) all the rows after it. A ground-truth row with no matching predicted row counts as
all cells wrong; predicted rows with no ground-truth partner are reported as "extra rows".

Usage:
    python evaluate.py --pred results --gt ground_truth [--by-file]
Reports exact-match accuracy and character error rate (CER) per column.
"""
import argparse
import csv
import glob
import os
from difflib import SequenceMatcher

COLUMNS = ["Test Name", "Unit", "Reference Value", "Value"]
MATCH_MIN = 0.35  # minimum row similarity for two rows to be paired


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def norm(s, col):
    s = (s or "").lower().replace("µ", "u").replace("μ", "u")
    if col in ("Reference Value", "Value"):
        return "".join(s.split())  # "45 - 129" == "45-129"
    return " ".join(s.split())


def row_text(r):
    return "|".join(norm(r.get(c), c) for c in COLUMNS)


def align(gt, pred):
    """Monotone alignment of ground-truth rows to predicted rows. Returns {gt_index: pred_index}."""
    n, m = len(gt), len(pred)
    sim = [[SequenceMatcher(None, row_text(g), row_text(p)).ratio() for p in pred] for g in gt]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            gain = sim[i - 1][j - 1] if sim[i - 1][j - 1] >= MATCH_MIN else -1
            best[i][j] = max(best[i - 1][j], best[i][j - 1], best[i - 1][j - 1] + gain)
    pairs, i, j = {}, n, m
    while i > 0 and j > 0:
        gain = sim[i - 1][j - 1] if sim[i - 1][j - 1] >= MATCH_MIN else -1
        if gain > 0 and abs(best[i][j] - (best[i - 1][j - 1] + gain)) < 1e-9:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results")
    ap.add_argument("--gt", default="ground_truth")
    ap.add_argument("--by-file", action="store_true", help="also print the worst files")
    args = ap.parse_args()

    stats = {c: {"cells": 0, "exact": 0, "edits": 0, "chars": 0} for c in COLUMNS}
    files = no_pred = 0
    rows_gt = rows_pred = rows_matched = 0
    per_file = []
    for gt_path in sorted(glob.glob(os.path.join(args.gt, "*.csv"))):
        pred_path = os.path.join(args.pred, os.path.basename(gt_path))
        if not os.path.exists(pred_path):
            no_pred += 1  # e.g. ground truth exists for images that were not processed
            continue
        files += 1
        gt, pred = read(gt_path), read(pred_path)
        pairs = align(gt, pred)
        rows_gt += len(gt)
        rows_pred += len(pred)
        rows_matched += len(pairs)
        ok = 0
        for i, g in enumerate(gt):
            p = pred[pairs[i]] if i in pairs else {}
            for c in COLUMNS:
                gv, pv = norm(g.get(c), c), norm(p.get(c), c)
                s = stats[c]
                s["cells"] += 1
                s["exact"] += gv == pv
                ok += gv == pv
                s["edits"] += levenshtein(gv, pv)
                s["chars"] += max(len(gv), 1)
        per_file.append((ok / (4 * len(gt)), os.path.basename(gt_path)))

    if not files:
        print("No matching files to evaluate.")
        return
    if no_pred:
        print(f"({no_pred} ground-truth file(s) skipped: no prediction CSV with the same name)")
    print(f"Evaluated {files} file(s): rows expected {rows_gt}, predicted {rows_pred}, "
          f"matched {rows_matched}, missing {rows_gt - rows_matched}, extra {rows_pred - rows_matched}\n")
    print(f"{'Column':<17}{'Exact match':>12}{'CER':>8}")
    tot_cells = tot_exact = tot_edits = tot_chars = 0
    for c, s in stats.items():
        if s["cells"]:
            print(f"{c:<17}{s['exact'] / s['cells']:>11.1%}{s['edits'] / s['chars']:>8.3f}")
            tot_cells += s["cells"]; tot_exact += s["exact"]
            tot_edits += s["edits"]; tot_chars += s["chars"]
    print(f"{'ALL':<17}{tot_exact / tot_cells:>11.1%}{tot_edits / tot_chars:>8.3f}")
    if args.by_file:
        print("\nWorst files (share of cells exactly right):")
        for score, name in sorted(per_file)[:8]:
            print(f"  {name:<28}{score:>7.1%}")


if __name__ == "__main__":
    main()
