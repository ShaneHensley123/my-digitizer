"""Quick checks for the pure functions in app.py (not part of the app).

Run:  python test_app_functions.py

The functions are pulled out of app.py with `ast` so the Streamlit page code
doesn't run.
"""

import ast
import csv
import io
import math
from pathlib import Path

import numpy as np

WANTED = {"make_calibration", "px_to_data", "data_to_px", "fmt", "build_csv_rows", "rows_to_csv"}
tree = ast.parse(Path(__file__).with_name("app.py").read_text(encoding="utf-8"))
keep = [n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in WANTED)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "CALIB" for t in n.targets))]
ns = {"np": np, "csv": csv, "io": io, "math": math}
exec(compile(ast.Module(body=keep, type_ignores=[]), "app.py", "exec"), ns)
make_calibration, px_to_data, data_to_px = ns["make_calibration"], ns["px_to_data"], ns["data_to_px"]
build_csv_rows, rows_to_csv = ns["build_csv_rows"], ns["rows_to_csv"]


def close(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=tol, atol=tol)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        raise SystemExit(1)


def roundtrip_ok(cal, data):
    return close(px_to_data(cal, data_to_px(cal, data)), data)


# Axis-aligned image: origin at pixel (100, 500), x-axis to the right, y-axis up.
O, X, Y = (100.0, 500.0), (600.0, 500.0), (100.0, 100.0)
calib = {"O": O, "X": X, "Y": Y}

# Linear: x 0..10 over 500 px, y 0..5 over 400 px
cal, msg = make_calibration(calib, 0, 10, 0, 5, False, False)
check("linear: calibration builds", cal is not None and msg is None)
check("linear: centre pixel -> (5, 2.5)", close(px_to_data(cal, [(350, 300)]), [[5, 2.5]]))
check("linear: reference points map to their values",
      close(px_to_data(cal, [O, X, Y]), [[0, 0], [10, 0], [0, 5]]))
check("linear: data -> px -> data round trip", roundtrip_ok(cal, [[1.5, -2], [7, 4.25]]))

# Semi-log (log y): x 0..10 linear, y 1..1000 log over 400 px
cal, _ = make_calibration(calib, 0, 10, 1, 1000, False, True)
check("semi-log: 1/3 of the way up the y-axis -> y = 10",
      close(px_to_data(cal, [(100, 500 - 400 / 3)]), [[0, 10]]))
check("semi-log: half way up -> y = sqrt(1000)",
      close(px_to_data(cal, [(350, 300)]), [[5, math.sqrt(1000)]]))
check("semi-log: round trip", roundtrip_ok(cal, [[2, 3.3], [9, 750]]))

# Log-log: x 0.1..100, y 1..1e4
cal, _ = make_calibration(calib, 0.1, 100, 1, 1e4, True, True)
check("log-log: middle pixel -> geometric means",
      close(px_to_data(cal, [(350, 300)]), [[math.sqrt(0.1 * 100), 100]]))
check("log-log: round trip", roundtrip_ok(cal, [[0.5, 3], [42, 9000]]))

# Rotated scan: the same linear axes rotated 30 degrees about pixel (400, 300)
th = math.radians(30)
R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
c0 = np.array([400.0, 300.0])
rot = lambda p: tuple(c0 + R @ (np.asarray(p, float) - c0))
cal, _ = make_calibration({"O": rot(O), "X": rot(X), "Y": rot(Y)}, 0, 10, 0, 5, False, False)
check("rotated: rotated centre pixel -> (5, 2.5)", close(px_to_data(cal, [rot((350, 300))]), [[5, 2.5]]))
check("rotated: rotated corner pixel -> (10, 5)", close(px_to_data(cal, [rot((600, 100))]), [[10, 5]]))
check("rotated: round trip", roundtrip_ok(cal, [[3, 1], [8.5, 4.9]]))

# Rejected calibrations
check("rejects missing points", make_calibration({"O": O, "X": None, "Y": Y}, 0, 1, 0, 1, False, False)[0] is None)
check("rejects log axis value <= 0", make_calibration(calib, 0, 10, 1, 10, True, False)[0] is None)
check("rejects equal values", make_calibration(calib, 5, 5, 0, 1, False, False)[0] is None)
check("rejects collinear points",
      make_calibration({"O": O, "X": X, "Y": (300.0, 500.0)}, 0, 1, 0, 1, False, False)[0] is None)

# CSV: unequal dataset lengths and a comma in a dataset name
cal, _ = make_calibration(calib, 0, 10, 0, 5, False, False)
datasets = [
    {"name": "Run A, cold", "points": [(100, 500), (350, 300), (600, 100)]},  # (0,0) (5,2.5) (10,5)
    {"name": "Run B", "points": [(200, 420)]},                               # (2,1)
    {"name": "Empty", "points": []},
]
rows = build_csv_rows(cal, datasets, "Time (s)", "", 6)
check("CSV row 1 = dataset names", rows[0] == ["Run A, cold", "", "Run B", "", "Empty", ""])
check("CSV row 2 = axis labels (blank y label -> 'y')", rows[1] == ["Time (s)", "y"] * 3)
check("CSV data rows padded for shorter datasets", rows[2:] == [
    ["0", "0", "2", "1", "", ""],
    ["5", "2.5", "", "", "", ""],
    ["10", "5", "", "", "", ""],
])
text = rows_to_csv(rows)
expected = ('"Run A, cold",,Run B,,Empty,\n'
            "Time (s),y,Time (s),y,Time (s),y\n"
            "0,0,2,1,,\n"
            "5,2.5,,,,\n"
            "10,5,,,,\n")
check("CSV text: comma-containing name is quoted, layout unchanged", text == expected)
check("CSV text parses back to the same rows", list(csv.reader(io.StringIO(text))) == rows)
check("CSV significant figures", build_csv_rows(cal, [{"name": "s", "points": [(100 + 500 / 3, 500)]}],
                                                "x", "y", 3)[2] == ["3.33", "0"])

print("All checks passed.")
