"""Generate submission CSV for Experiment 4 from one or more saved checkpoints.
Usage:
  python make_submission.py --ckpts outputs/ckpt_a.pt outputs/ckpt_b.pt --weights 0.5 0.5 --out submission.csv
Test-time rules: prediction for sample i uses only test_x[i]; no test-set statistics are used.
"""
import argparse, os, sys, csv
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nn_exp import load_tensors, make_model

DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"
SAMPLE_SUB = os.path.join(DATA, "sample_submission.csv")

class _A:  # simple namespace for saved args
    pass

def build_from_ckpt(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = _A()
    for k, v in ck["args"].items():
        setattr(args, k, v)
    model = make_model(ck["args"]["model"], ck["in_ch"], args)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, float(ck["ymu"]), float(ck["ysd"]), args

def predict(model, X, ymu, ysd, model_name, batch=512):
    preds = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(X[s:s + batch])
            out = model(xb.reshape(xb.shape[0], -1)) if model_name == "mlp" else model(xb)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds) * ysd + ymu

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    weights = args.weights if args.weights else [1.0] * len(args.ckpts)
    assert len(weights) == len(args.ckpts)
    # group feature versions if needed (assume all same)
    all_preds = []
    feats_cache = {}
    for cp, w in zip(args.ckpts, weights):
        model, ymu, ysd, margs = build_from_ckpt(cp)
        fv = getattr(margs, "feats", "v1")
        if fv not in feats_cache:
            feats_cache[fv] = load_tensors(fv)[2]
        Fte = feats_cache[fv]
        p = predict(model, Fte, ymu, ysd, margs.model)
        print(f"{os.path.basename(cp)}: weight={w} pred mean={p.mean():.3f} min={p.min():.3f} max={p.max():.3f}")
        all_preds.append(p * w)
    pred = sum(all_preds) / sum(weights)
    pred = pred.astype(np.float64)
    assert pred.shape == (3389, 96), pred.shape
    assert np.isfinite(pred).all(), "non-finite predictions!"
    # read template and fill
    with open(SAMPLE_SUB, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header[0] == "sample_id" and len(header) == 97, header[:3]
    assert len(rows) == 3390, len(rows)
    out_rows = [header]
    for i, r in enumerate(rows[1:]):
        assert int(r[0]) == i, (i, r[0])
        out_rows.append([str(i)] + [f"{v:.5f}" for v in pred[i]])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(out_rows)
    print("wrote", args.out)
    print("pred stats: mean %.3f std %.3f min %.3f max %.3f" % (pred.mean(), pred.std(), pred.min(), pred.max()))
    print("row stats: first row first5:", np.round(pred[0, :5], 3), "last5:", np.round(pred[0, -5:], 3))
    print("per-step mean first3/last3:", np.round(pred.mean(0)[:3], 3), np.round(pred.mean(0)[-3:], 3))

if __name__ == "__main__":
    main()
