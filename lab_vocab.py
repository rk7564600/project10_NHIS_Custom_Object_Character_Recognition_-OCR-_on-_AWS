"""
Small lab-report vocabulary used to clean up OCR text (task 5: "improve Tesseract output").

TEST_UNITS maps common test names to their usual unit. It covers the three reports of this dataset
(thyroid, liver function, vitamin D / B-12) plus other very common tests. Because the dataset's own
tests are in the list, accuracy measured on this dataset with the vocabulary switched on is optimistic;
`Custom_OCR.py --vocab units` keeps only the generic unit correction, `--vocab off` switches everything off.

Add the tests of your own lab reports to TEST_UNITS to extend it.
"""
from difflib import SequenceMatcher, get_close_matches

U = "µ"  # micro sign

TEST_UNITS = {
    # thyroid
    "TOTAL TRIIODOTHYRONINE (T3)": "ng/dl",
    "TOTAL THYROXINE (T4)": U + "g/dl",
    "THYROID STIMULATING HORMONE (TSH)": U + "IU/ml",
    "FREE TRIIODOTHYRONINE (FT3)": "pg/ml",
    "FREE THYROXINE (FT4)": "ng/dl",
    # liver function
    "ALKALINE PHOSPHATASE": "U/L",
    "BILIRUBIN - TOTAL": "mg/dl",
    "BILIRUBIN -DIRECT": "mg/dl",
    "BILIRUBIN (INDIRECT)": "mg/dl",
    "GAMMA GLUTAMYL TRANSFERASE (GGT)": "U/l",
    "ASPARTATE AMINOTRANSFERASE (SGOT )": "U/l",
    "ALANINE TRANSAMINASE (SGPT)": "U/l",
    "PROTEIN - TOTAL": "gm/dl",
    "ALBUMIN - SERUM": "gm/dl",
    "SERUM ALB/GLOBULIN RATIO": "Ratio",
    "SERUM GLOBULIN": "gm/dL",
    # vitamins
    "25-OH VITAMIN D (TOTAL)": "ng/ml",
    "VITAMIN B-12": "pg/ml",
    # other common tests
    "HEMOGLOBIN": "g/dL",
    "TOTAL LEUCOCYTE COUNT": "/cumm",
    "PLATELET COUNT": "/cumm",
    "GLUCOSE - FASTING": "mg/dl",
    "GLYCOSYLATED HEMOGLOBIN (HBA1C)": "%",
    "CREATININE - SERUM": "mg/dl",
    "UREA": "mg/dl",
    "URIC ACID": "mg/dl",
    "CALCIUM": "mg/dl",
    "SODIUM": "mmol/L",
    "POTASSIUM": "mmol/L",
    "CHOLESTEROL - TOTAL": "mg/dl",
    "HDL CHOLESTEROL": "mg/dl",
    "LDL CHOLESTEROL": "mg/dl",
    "TRIGLYCERIDES": "mg/dl",
    "IRON": U + "g/dl",
    "FERRITIN": "ng/ml",
}

# Generic list of units used in clinical lab reports (not specific to this dataset)
UNITS = sorted({
    "mg/dl", "g/dl", "gm/dl", "mg/L", "g/L", "ng/ml", "ng/dl", "ng/L", "pg/ml", "pg", U + "g/dl",
    U + "g/L", U + "g/ml", U + "IU/ml", "mIU/L", "mIU/ml", "IU/L", "IU/ml", "U/L", "U/l", "U/ml", "mmol/L",
    "mEq/L", U + "mol/L", "nmol/L", "pmol/L", "%", "fL", "/cumm", "cells/cumm", "million/cumm", "lakhs/cumm",
    "Ratio", "mm/hr", "sec", "mg/24hr", "mL/min", "g/24hr",
} | set(TEST_UNITS.values()))

_MICRO = set("uµμpvy")  # characters OCR confuses with the micro sign


def _canon(ch):
    ch = ch.lower()
    if ch in "il1|!":
        return "l"
    if ch in "qa9":
        return "g"
    if ch in "µμ":
        return "u"
    return ch


def _sub(a, b):
    if _canon(a) == _canon(b):
        return 0.0
    if _canon(a) in _MICRO and _canon(b) in _MICRO:
        return 0.4  # 'pg/ml' stays 'pg/ml' (exact), but 'pa/dl' may become micro-g/dl
    return 1.0


def _dist(a, b):
    prev = [float(j) for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [float(i)]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + _sub(ca, cb)))
        prev = cur
    return prev[-1]


def _n(s):
    return "".join(str(s).lower().replace("µ", "u").replace("μ", "u").split())


_NAMES_BY_UPPER = {" ".join(n.upper().split()): n for n in TEST_UNITS}


def snap_unit(raw):
    """Snap an OCR'd unit to the generic unit list using a character-confusion-aware edit distance
    (l/i/I/1, g/q/a, micro/p/v). Returns raw when nothing is close enough."""
    s = "".join(str(raw).replace("‘", "").replace("’", "").split())
    if not s:
        return raw
    scored = sorted((_dist(s, "".join(u.split())), u) for u in UNITS)
    best = scored[0]
    second = next((x for x in scored[1:] if _n(x[1]) != _n(best[1])), (99, ""))
    if best[0] <= max(0.9, 0.34 * len(best[1])) and second[0] - best[0] >= 0.3:
        return best[1]
    return raw


def correct_name(raw, cutoff=0.75):
    """Return (name, expected_unit or None). Unknown text is returned unchanged."""
    key = " ".join(str(raw).upper().split())
    if not key:
        return raw, None
    hit = get_close_matches(key, list(_NAMES_BY_UPPER), n=1, cutoff=cutoff)
    if hit:
        name = _NAMES_BY_UPPER[hit[0]]
        return name, TEST_UNITS[name]
    return raw, None


def correct_unit(raw, expected=None):
    """Snap an OCR'd unit to the vocabulary; keep the raw text when nothing is close enough."""
    if not _n(raw):
        return raw
    if expected and SequenceMatcher(None, _n(raw), _n(expected)).ratio() >= 0.4:
        return expected  # the test name tells us the usual unit (full vocabulary mode only)
    return snap_unit(raw)
