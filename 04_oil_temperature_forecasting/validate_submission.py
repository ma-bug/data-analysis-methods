"""Validate an Experiment 4 submission CSV against sample_submission.csv format rules."""
import csv, os, sys, math
import numpy as np

DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"
SAMPLE = os.path.join(DATA, "sample_submission.csv")

def validate(path):
    with open(SAMPLE, "r", encoding="utf-8-sig", newline="") as f:
        ref = list(csv.reader(f))
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sub = list(csv.reader(f))
    problems = []
    if sub[0] != ref[0]:
        problems.append("header mismatch")
    if len(sub) != len(ref):
        problems.append(f"row count {len(sub)} != {len(ref)}")
    ids = [r[0] for r in sub[1:]]
    if ids != [str(i) for i in range(3389)]:
        problems.append("sample_id sequence mismatch")
    vals = []
    for ri, r in enumerate(sub[1:], 1):
        if len(r) != 97:
            problems.append(f"row {ri} has {len(r)} cols"); continue
        for v in r[1:]:
            try:
                x = float(v)
            except ValueError:
                problems.append(f"row {ri} non-numeric {v!r}"); continue
            if not math.isfinite(x):
                problems.append(f"row {ri} non-finite {v!r}")
            vals.append(x)
    arr = np.array(vals).reshape(3389, 96)
    print(f"file: {path} ({os.path.getsize(path)} bytes)")
    print(f"rows: {len(sub)-1}, cols: {len(sub[0])}, values: {arr.size}, finite: {np.isfinite(arr).all()}")
    print(f"value range: [{arr.min():.3f}, {arr.max():.3f}], mean {arr.mean():.3f}, std {arr.std():.3f}")
    print(f"per-step mean range: [{arr.mean(0).min():.3f}, {arr.mean(0).max():.3f}]")
    print("problems:", problems if problems else "NONE — format OK")
    return len(problems) == 0

if __name__ == "__main__":
    ok = validate(sys.argv[1])
    sys.exit(0 if ok else 1)
