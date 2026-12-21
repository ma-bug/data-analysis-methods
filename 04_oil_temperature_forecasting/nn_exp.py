"""Experiment 4 neural models: MLP / TCN / GRU / GRU encoder-decoder.
Usage:
  python nn_exp.py --model tcn --epochs 30 --out outputs/tcn.log
Saves best checkpoint and validation predictions.
"""
import argparse, os, sys, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)

def eff_mode_np(v5):
    out = np.empty_like(v5); cur = v5[..., 0].copy(); out[..., 0] = cur
    for t in range(1, v5.shape[-1]):
        cur = np.where(v5[..., t] != 0, v5[..., t], cur); out[..., t] = cur
    return out

def causal_ewma(a, alpha):
    """a: (n, T, C) -> causal EWMA along T: e_t = alpha*e_{t-1} + (1-alpha)*x_t, e_{-1}=0"""
    n, T, C = a.shape
    out = np.empty_like(a)
    e = np.zeros((n, C), dtype=np.float64)
    for t in range(T):
        e = alpha * e + (1.0 - alpha) * a[:, t, :]
        out[:, t, :] = e
    return out.astype(np.float32)

def load_tensors(feats="v1"):
    X = np.load(os.path.join(DATA, "train_x.npy")).astype(np.float32)
    Y = np.load(os.path.join(DATA, "train_y.npy")).astype(np.float32)
    Xt = np.load(os.path.join(DATA, "test_x.npy")).astype(np.float32)
    # channels: 6 raw + effective mode + time-since-switch (normalized) + mode*load + pos + is_future
    def featurize(Xa):
        M = eff_mode_np(Xa[:, :, 4])
        # dwell time since last switch (or start), normalized by 100
        sw = (Xa[:, :, 4] != 0).astype(np.float32)
        sw[:, 0] = 0.0  # first row is initial mode, not a switch event
        dwell = np.zeros_like(M)
        cur = np.zeros(Xa.shape[0], dtype=np.float32)
        for t in range(168):
            cur = np.where(sw[:, t] > 0.5, 0.0, cur + 1.0) if t > 0 else np.zeros_like(cur)
            dwell[:, t] = cur
        dwell = dwell / 100.0
        # position features: hour relative to now (row 71 = hour 0, row 72 = hour 1)
        pos = (np.arange(168, dtype=np.float32) - 71.0) / 96.0
        posf = np.broadcast_to(pos[None, :], (Xa.shape[0], 168))
        isfut = (np.arange(168) >= 72).astype(np.float32)
        isfut = np.broadcast_to(isfut[None, :], (Xa.shape[0], 168))
        parts = [Xa, M[..., None], dwell[..., None], (M * Xa[:, :, 0])[..., None],
                 posf[..., None], isfut[..., None]]
        if feats == "v2":
            base = np.concatenate([Xa, M[..., None]], axis=-1)  # (n,168,7)
            for alpha in (0.8, 0.95, 0.99):
                parts.append(causal_ewma(base, alpha))
            # mode-weighted ewma of load at slow decay
            ml = (M * Xa[:, :, 0])[..., None].astype(np.float32)
            parts.append(causal_ewma(ml, 0.98))
        out = np.concatenate(parts, axis=-1)
        return out.astype(np.float32)
    Ftr = featurize(X); Fte = featurize(Xt)
    return Ftr, Y, Fte

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim=96, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)

class CausalConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k, d, dropout=0.0):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv1 = nn.Conv1d(c_in, c_out, k, dilation=d)
        self.conv2 = nn.Conv1d(c_out, c_out, k, dilation=d)
        self.norm = nn.LayerNorm(c_out)  # applied over channel dim per position
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
    def forward(self, x):  # x: (B,C,T)
        y = F.pad(x, (self.pad, 0))
        y = self.conv1(y)
        y = F.gelu(y)
        y = self.drop(y)
        y = F.pad(y, (self.pad, 0))
        y = self.conv2(y)
        y = self.drop(y)
        y = y + self.skip(x)
        y = y.transpose(1, 2)  # (B,T,C)
        y = self.norm(y)
        return y.transpose(1, 2)

class TCN(nn.Module):
    def __init__(self, in_ch, out_dim=96, channels=64, dilations=(1,2,4,8,16,32), dropout=0.05, head_hidden=64):
        super().__init__()
        blocks = []
        c = in_ch
        for d in dilations:
            blocks.append(CausalConvBlock(c, channels, 3, d, dropout))
            c = channels
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels, head_hidden), nn.GELU(), nn.Linear(head_hidden, 1))
    def forward(self, x):   # (B, T, C) -> (B, 96)
        h = x.transpose(1, 2)  # (B,C,T)
        h = self.blocks(h)     # (B,C,T)
        h = h[:, :, 72:168].transpose(1, 2)  # (B,96,C)
        return self.head(h).squeeze(-1)

class GRUNet(nn.Module):
    """Single or stacked GRU over all 168 steps; causal; head on positions 72..167."""
    def __init__(self, in_ch, out_dim=96, hidden=128, layers=1, dropout=0.05):
        super().__init__()
        self.gru = nn.GRU(in_ch, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, x):
        h, _ = self.gru(x)          # (B,168,H)
        return self.head(h[:, 72:168, :]).squeeze(-1)

class GRUEncDec(nn.Module):
    """Encoder over past 72 rows -> h0; decoder over future 96 rows initialized with h0."""
    def __init__(self, in_ch, out_dim=96, hidden=128, dropout=0.05):
        super().__init__()
        self.enc = nn.GRU(in_ch, hidden, batch_first=True)
        self.dec = nn.GRU(in_ch + hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        xp, xf = x[:, :72, :], x[:, 72:168, :]
        _, h = self.enc(xp)                  # (1,B,H)
        h0 = h[0]                            # (B,H)
        rep = h0.unsqueeze(1).expand(-1, 96, -1)
        dec_in = torch.cat([xf, rep], dim=-1)
        out, _ = self.dec(dec_in)
        return self.head(self.drop(out)).squeeze(-1)

def make_model(name, in_ch, args):
    if name == "mlp":
        return MLP(168 * in_ch, 96, hidden=args.hidden)
    if name == "tcn":
        dil = tuple(int(x) for x in args.dilations.split(","))
        return TCN(in_ch, 96, channels=args.channels, dilations=dil, dropout=args.dropout, head_hidden=args.head_hidden)
    if name == "gru":
        return GRUNet(in_ch, 96, hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    if name == "grudec":
        return GRUEncDec(in_ch, 96, hidden=args.hidden, dropout=args.dropout)
    raise ValueError(name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tcn")
    ap.add_argument("--feats", default="v1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--dilations", default="1,2,4,8,16,32")
    ap.add_argument("--head-hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--loss", default="mae")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-size", type=int, default=2673)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--save-pred", default="")
    ap.add_argument("--full", action="store_true", help="train on all training data (no validation)")
    ap.add_argument("--init", default="", help="optional checkpoint to initialize model weights (fine-tune)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    Ftr, Ytr, Fte = load_tensors(args.feats)
    N = len(Ftr)
    rng = np.random.RandomState(42)  # fixed split regardless of model seed
    perm = rng.permutation(N)
    if args.full:
        tr_idx = perm
        va_idx = perm[N - args.val_size:]
    else:
        va_idx = perm[N - args.val_size:]
        tr_idx = perm[:N - args.val_size]
    # target scaling (train only)
    ymu = float(Ytr[tr_idx].mean()); ysd = float(Ytr[tr_idx].std())
    Xtr_t = torch.from_numpy(Ftr[tr_idx]); Ytr_t = torch.from_numpy((Ytr[tr_idx] - ymu) / ysd)
    Xva_t = torch.from_numpy(Ftr[va_idx]); Yva = Ytr[va_idx]
    in_ch = Ftr.shape[-1]
    model = make_model(args.model, in_ch, args)
    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["state_dict"])
        log(f"initialized weights from {args.init}")
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, (len(tr_idx) + args.batch - 1) // args.batch)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.02) if args.cosine else None
    lossfn = nn.L1Loss() if args.loss == "mae" else (nn.SmoothL1Loss(beta=0.1) if args.loss == "huber" else nn.MSELoss())

    logf = open(args.out, "w", encoding="utf-8") if args.out else None
    def log(msg):
        print(msg, flush=True)
        if logf: logf.write(msg + "\n"); logf.flush()

    log(f"model={args.model} params={nparams} in_ch={in_ch} train={len(tr_idx)} val={len(va_idx)} ymu={ymu:.4f} ysd={ysd:.4f} seed={args.seed} loss={args.loss} lr={args.lr} full={args.full}")
    best_mae = 1e9; best_state = None; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        idx = torch.randperm(len(tr_idx))
        tot = 0.0
        for s in range(0, len(tr_idx), args.batch):
            b = idx[s:s + args.batch]
            xb = Xtr_t[b]; yb = Ytr_t[b]
            opt.zero_grad(set_to_none=True)
            if args.model == "mlp":
                out = model(xb.reshape(xb.shape[0], -1))
            else:
                out = model(xb)
            loss = lossfn(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched is not None: sched.step()
            tot += loss.item() * len(b)
        train_loss = tot / len(tr_idx)
        if args.full:
            if ep % max(1, args.eval_every) == 0 or ep == args.epochs:
                log(f"ep {ep:3d}/{args.epochs} train_loss={train_loss:.4f} time={time.time()-t0:.1f}s (full-data)")
            continue
        if ep % args.eval_every == 0 or ep == args.epochs:
            model.eval()
            preds = []
            with torch.no_grad():
                for s in range(0, len(va_idx), 512):
                    xb = Xva_t[s:s + 512]
                    out = model(xb.reshape(xb.shape[0], -1)) if args.model == "mlp" else model(xb)
                    preds.append(out.cpu().numpy())
            pred = np.concatenate(preds) * ysd + ymu
            err = np.abs(pred - Yva)
            mae = float(err.mean())
            msg = f"ep {ep:3d}/{args.epochs} train_loss={train_loss:.4f} val_MAE={mae:.4f} j1={err[:,0].mean():.3f} j48={err[:,47].mean():.3f} j96={err[:,95].mean():.3f} time={time.time()-t0:.1f}s"
            if mae < best_mae:
                best_mae = mae; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                msg += " *"
            log(msg)
        else:
            log(f"ep {ep:3d}/{args.epochs} train_loss={train_loss:.4f} time={time.time()-t0:.1f}s")
    if args.full:
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    if not args.full:
        preds = []
        with torch.no_grad():
            for s in range(0, len(va_idx), 512):
                xb = Xva_t[s:s + 512]
                out = model(xb.reshape(xb.shape[0], -1)) if args.model == "mlp" else model(xb)
                preds.append(out.cpu().numpy())
        pred = np.concatenate(preds) * ysd + ymu
        err = np.abs(pred - Yva)
        log(f"BEST val_MAE={err.mean():.4f} per-j: {np.round(err.mean(0)[::12], 3)}")
    else:
        log("full-data training complete (no unbiased val estimate)")
    # save
    ckpt = os.path.join(OUT, f"ckpt_{args.model}{('_' + args.tag) if args.tag else ''}.pt")
    torch.save({"state_dict": model.state_dict(), "args": vars(args), "ymu": ymu, "ysd": ysd, "in_ch": in_ch}, ckpt)
    log(f"saved {ckpt}")
    if args.save_pred:
        np.save(args.save_pred, pred.astype(np.float32))
        np.save(args.save_pred.replace(".npy", "_idx.npy"), va_idx)
        log(f"saved preds {args.save_pred}")
    if logf: logf.close()

if __name__ == "__main__":
    main()
