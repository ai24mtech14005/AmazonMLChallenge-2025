#!/usr/bin/env python3
# Quantile Head (p20, p50, p80) on concatenated NPZ embeddings
# - Per-modality standardization (train-only stats) + learnable gating
# - Deep Residual MLP trunk (widened), DropPath (stochastic depth), LayerScale
# - Huberized Pinball loss (tilted-Huber) + non-crossing penalty
# - Tiny aux losses (RMSLE/SMAPE surrogates) on median
# - Linear warmup -> cosine decay schedule
# - EMA with decay ramp
# - Modality dropout schedule (strong early -> 0 late)
# - AMP, grad clipping, epoch-wise EMA validation; save best by SMAPE
# - Snapshots every 10 epochs

import os, math, json, copy, random
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

print(f"PyTorch: {torch._version_}")

# =========================
# ========= CONFIG ========
# =========================
CONFIG = {
    "TRAIN_CSV": "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/train_local.csv",

    "NPZ_TRAIN": {
        "marqo":    "/home/varun/vaibhav/vllm/amzncode/dataset_splits/marqo_embeddings_train_95pct.npz",
        "gte":      "/home/varun/vaibhav/vllm/amzncode/dataset_splits/gte_ft_embeddings_train_95pct.npz",
        "trendyol": "/home/varun/vaibhav/vllm/amzncode/dataset_splits/trendyol_ft2_embeddings_train_95pct.npz",
        "siglip_finetuned": "/home/varun/vaibhav/vllm/amzncode/dataset_splits/siglip_ft_embeddings_train_95pct.npz",
    },
    "NPZ_VAL": {
        "marqo":    "/home/varun/vaibhav/vllm/amzncode/dataset_splits/marqo_embeddings_val_5pct.npz",
        "gte":      "/home/varun/vaibhav/vllm/amzncode/dataset_splits/gte_ft_embeddings_val_5pct.npz",
        "trendyol": "/home/varun/vaibhav/vllm/amzncode/dataset_splits/trendyol_ft2_embeddings_val_5pct.npz",
        "siglip_finetuned": "/home/varun/vaibhav/vllm/amzncode/dataset_splits/siglip_ft_embeddings_val_5pct.npz",
    },

    "OUT_DIR": "/home/varun/vaibhav/vllm/amzncode/outputs/out_quantile_sched_patched_submit",

    # Training
    "SEED": 1337,
    "EPOCHS": 220,
    "BATCH_SIZE": 2048,
    "WORKERS": 4,
    "CLIP_GRAD": 0.5,

    # Optimizer / Schedules
    "LR_MAX": 1e-3,        # Reduce from 5e-3 (too aggressive)
    "LR_MIN": 5e-6,        # Lower floor
    "WARMUP_EPOCHS": 10,
    "WEIGHT_DECAY": 2e-4,
    "BETAS": [0.9, 0.98],

    # Model (deeper, wider)
    "HIDDEN": 2560,        # Increase from 1792
    "LAYERS": 16,          # Increase from 12
    "DROPOUT": 0.12,       # Slightly reduce from 0.15
    "USE_GATING": True,

    # Quantiles (more SMAPE-friendly)
    "QUANTILES": [0.1, 0.5, 0.9],  # Wider spread from [0.2, 0.5, 0.8]

    # Preprocess
    "STANDARDIZE": True,
    "CLIP_STD": 6.0,
    "LOG_CLIP_LOW_PCT": 0.5,
    "LOG_CLIP_HIGH_PCT": 99.5,

    # Loss tuning
    "NONCROSS_W": 0.005,      # Reduce from 0.02 (too strong)
    "AUX_RMSLE_W": 0.08,      # Increase from 0.05
    "AUX_SMAPE_W": 0.12,      # Increase from 0.03 (CRITICAL!)
    "HUBER_DELTA": 0.035,     # Increase from 0.02

    # EMA
    "EMA_DECAY_START": 0.98,   # Slower start
    "EMA_DECAY_END": 0.9998,   # Higher final

    # Modality dropout schedule
    "MODDROP_P0": 0.15,     # start
    "MODDROP_P1": 0.00,      # end
}

# =========================
# ========= UTILS =========
# =========================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def sanitize_array(a, name, replace_with=0.0):
    bad = ~np.isfinite(a)
    if bad.any():
        a = a.copy(); a[bad] = replace_with
        print(f"[SANITIZE] {name}: replaced {int(bad.sum())} non-finite")
    return a

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    ids = np.asarray(d["ids"], dtype=object).astype(str)
    emb = np.asarray(d["embeddings"], dtype=np.float32)
    return ids, sanitize_array(emb, path)

def align_by_ids(mods: List[Tuple[np.ndarray, np.ndarray]]):
    common = set(mods[0][0])
    for ids, _ in mods[1:]: common &= set(ids)
    if not common:
        raise ValueError("Empty id intersection across modalities.")
    common = sorted(common); blocks, dims = [], []
    for ids, emb in mods:
        idx = {sid: i for i, sid in enumerate(ids)}
        take = np.stack([emb[idx[sid]] for sid in common], 0).astype("float32")
        blocks.append(take); dims.append(take.shape[1])
    return np.array(common, str), blocks, dims

def y_from_csv(ids, csv, lo=0.5, hi=99.5):
    df = pd.read_csv(csv)
    df["sample_id"] = df["sample_id"].astype(str)
    mp = dict(zip(df["sample_id"].values, df["price"].values))
    y = np.array([mp.get(i, np.nan) for i in ids], float)
    mask = np.isfinite(y)
    y = np.clip(y, 1e-8, None)
    ylog = np.log(y).astype("float32")
    l, h = np.percentile(ylog[mask], lo), np.percentile(ylog[mask], hi)
    ylog = np.clip(ylog, l, h)
    return ylog, mask

def modality_standardize(blocks, mask, clip_std):
    means, stds, outs = [], [], []
    for b in blocks:
        m = b[mask].mean(0).astype("float32")
        s = b[mask].std(0, ddof=0).astype("float32")
        s = np.clip(s, 1e-6, None)
        z = (b - m) / s
        np.clip(z, -clip_std, clip_std, out=z)
        outs.append(z.astype("float32")); means.append(m); stds.append(s)
    return outs, means, stds

def apply_modality_standardize(blocks, means, stds, clip_std):
    outs = []
    for b, m, s in zip(blocks, means, stds):
        s = np.clip(s, 1e-6, None)
        z = (b - m) / s
        np.clip(z, -clip_std, clip_std, out=z)
        outs.append(z.astype("float32"))
    return outs

def rmsle(y_true, y_pred):
    y_true = np.maximum(y_true, 1e-9)
    y_pred = np.maximum(y_pred, 1e-9)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def smape_np(y_true, y_pred, eps=1e-6):
    num = 2.0 * np.abs(y_true - y_pred)
    den = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(num / den))

# =========================
# ========= DATA ==========
# =========================
class EmbDS(Dataset):
    def _init_(self, blocks, y_log):
        self.X = np.concatenate(blocks, 1).astype("float32")
        self.y = y_log.astype("float32")
    def _len_(self): return len(self.y)
    def _getitem_(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])

# =========================
# ======== MODEL ==========
# =========================
class DropPath(nn.Module):
    def _init_(self, p=0.0):
        super()._init_(); self.p = float(p)
    def forward(self, x):
        if self.training and self.p > 0:
            keep = 1.0 - self.p
            shape = (x.size(0),) + (1,) * (x.ndim - 1)
            mask = torch.empty(shape, device=x.device).bernoulli_(keep)
            return x * mask / keep
        return x

class ResidualBlock(nn.Module):
    def _init_(self, dim, drop, drop_path=0.0, layerscale=1e-4):
        super()._init_()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, dim * 4)  # widened MLP
        self.fc2  = nn.Linear(dim * 4, dim)
        self.drop = nn.Dropout(drop)
        self.dp   = DropPath(drop_path)
        self.gamma= nn.Parameter(torch.ones(dim) * layerscale)  # LayerScale
    def forward(self, x):
        y = self.norm(x)
        y = F.gelu(self.fc1(y))
        y = self.drop(y)
        y = self.fc2(y)
        return x + self.dp(self.gamma * y)

class ModalityDropout(nn.Module):
    def _init_(self, seg_dims, p=0.25):
        super()._init_()
        self.seg_dims = seg_dims; self.p = float(p)
        offs = np.cumsum([0] + seg_dims)
        self.register_buffer("starts", torch.tensor(offs[:-1], dtype=torch.long))
        self.register_buffer("ends",   torch.tensor(offs[1:],  dtype=torch.long))
    def forward(self, x):
        if not self.training or self.p <= 0: return x
        B = x.size(0); M = len(self.seg_dims)
        drop = (torch.rand(B, M, device=x.device) < self.p).float()
        all_drop = drop.sum(1) == M
        if all_drop.any():
            idx = torch.randint(low=0, high=M, size=(int(all_drop.sum()),), device=x.device)
            drop[all_drop] = 1.0
            drop[all_drop, idx] = 0.0
        keep = 1.0 - drop
        chunks = []
        for i in range(M):
            s = int(self.starts[i]); e = int(self.ends[i])
            chunks.append(x[:, s:e] * keep[:, i:i+1])
        return torch.cat(chunks, dim=1)

class QuantileHead(nn.Module):
    def _init_(self, in_dim, hidden, layers, drop, taus, seg_dims=None, use_gating=True, moddrop_p=0.25):
        super()._init_()
        self.taus = taus
        self.seg_dims = seg_dims or [in_dim]
        self.use_gating = use_gating and len(self.seg_dims) > 1

        if self.use_gating:
            self.gates = nn.Parameter(torch.ones(len(self.seg_dims)))
            off = np.cumsum([0] + self.seg_dims)
            self.register_buffer("seg_starts", torch.tensor(off[:-1], dtype=torch.long))
            self.register_buffer("seg_ends",   torch.tensor(off[1:],  dtype=torch.long))

        self.moddrop = ModalityDropout(self.seg_dims, p=moddrop_p)
        self.norm_in = nn.LayerNorm(in_dim)
        self.fc_in   = nn.Linear(in_dim, hidden)

        # progressive DropPath 0 -> 0.12
        dp_max = 0.12
        self.blocks  = nn.ModuleList([
            ResidualBlock(hidden, drop, drop_path=(dp_max * (i/(layers-1) if layers>1 else 0.0)), layerscale=1e-4)
            for i in range(layers)
        ])

        self.norm_out= nn.LayerNorm(hidden)
        self.drop    = nn.Dropout(drop)
        self.heads   = nn.ModuleList([nn.Linear(hidden, 1) for _ in taus])

        for h in self.heads:
            nn.init.zeros_(h.bias); nn.init.xavier_uniform_(h.weight, gain=0.5)

    def forward(self, x):
        if self.use_gating:
            chunks = []
            for i in range(len(self.seg_dims)):
                s, e = self.seg_starts[i].item(), self.seg_ends[i].item()
                chunks.append(self.gates[i] * x[:, s:e])
            x = torch.cat(chunks, 1)

        x = self.moddrop(x)
        x = F.gelu(self.fc_in(self.norm_in(x)))
        for blk in self.blocks:
            x = blk(x)
        x = self.drop(self.norm_out(x))
        return [h(x).squeeze(-1) for h in self.heads]

# =========================
# ======== LOSSES =========
# =========================
def pinball_huber(pred, target, tau, delta=0.02):
    e = target - pred
    abs_e = torch.abs(e)
    linear = torch.maximum(tau*e, (tau-1)e) - 0.5*delta*tau(1-tau)
    quad   = 0.5*(e**2)/delta
    use_quad = (abs_e <= delta).float()
    return torch.mean(use_quad*quad + (1-use_quad)*linear)

def non_crossing_penalty(qs):
    pen = 0.0
    for i in range(len(qs) - 1):
        pen = pen + torch.relu(qs[i] - qs[i+1]).mean()
    return pen

def rmsle_surrogate(ylog_pred, ylog_true):
    return F.mse_loss(torch.log1p(torch.exp(ylog_pred)), torch.log1p(torch.exp(ylog_true)))

def smape_surrogate(ylog_pred, ylog_true, eps=1e-6):
    yp = torch.exp(ylog_pred); yt = torch.exp(ylog_true)
    num = 2.0 * torch.abs(yp - yt)
    den = torch.abs(yp) + torch.abs(yt) + eps
    return (num / den).mean()

# =========================
# ========= EMA ===========
# =========================
class EMA:
    def _init_(self, model, decay):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.decay = float(decay)
    @torch.no_grad()
    def set_decay(self, d): self.decay = float(d)
    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ep, p in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_(d).add_(p.data, alpha=1.0 - d)

# =========================
# ======= SCHEDULE ========
# =========================
def lr_for_epoch(ep, total_epochs, lr_min, lr_max, warmup_epochs):
    if ep < warmup_epochs:
        return lr_max * (ep + 1) / max(1, warmup_epochs)
    t = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t))

def ema_decay_for_epoch(ep, total_epochs, d0, d1):
    t = ep / max(1, total_epochs - 1)
    return d0 + (d1 - d0) * t

def moddrop_p_for_epoch(ep, total_epochs, p0, p1):
    t = ep / max(1, total_epochs - 1)
    return p0 + (p1 - p0) * t

# =========================
# ========= TRAIN =========
# =========================
def main():
    cfg = CONFIG
    set_seed(cfg["SEED"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["OUT_DIR"]); out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load & align
    tr_ids, tr_blocks, seg_dims = align_by_ids([load_npz(p) for p in cfg["NPZ_TRAIN"].values()])
    va_ids, va_blocks, _        = align_by_ids([load_npz(p) for p in cfg["NPZ_VAL"].values()])

    # ---- targets
    y_tr, mY_tr = y_from_csv(tr_ids, cfg["TRAIN_CSV"], cfg["LOG_CLIP_LOW_PCT"], cfg["LOG_CLIP_HIGH_PCT"])
    y_va, mY_va = y_from_csv(va_ids, cfg["TRAIN_CSV"], cfg["LOG_CLIP_LOW_PCT"], cfg["LOG_CLIP_HIGH_PCT"])

    # ---- standardize (TRAIN stats only)
    if cfg["STANDARDIZE"]:
        tr_blocks, means, stds = modality_standardize(tr_blocks, mY_tr, cfg["CLIP_STD"])
        va_blocks = apply_modality_standardize(va_blocks, means, stds, cfg["CLIP_STD"])
    else:
        means = [np.zeros(b.shape[1], np.float32) for b in tr_blocks]
        stds  = [np.ones (b.shape[1], np.float32) for b in tr_blocks]

    # ---- datasets
    ds_tr = EmbDS([b[mY_tr] for b in tr_blocks], y_tr[mY_tr])
    ds_va = EmbDS([b[mY_va] for b in va_blocks], y_va[mY_va])
    dl_tr = DataLoader(ds_tr, batch_size=cfg["BATCH_SIZE"], shuffle=True, num_workers=cfg["WORKERS"], pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=cfg["BATCH_SIZE"], shuffle=False, num_workers=cfg["WORKERS"], pin_memory=True)

    # ---- model / opt / ema
    in_dim = sum(seg_dims)
    model = QuantileHead(
        in_dim, cfg["HIDDEN"], cfg["LAYERS"], cfg["DROPOUT"], cfg["QUANTILES"],
        seg_dims, cfg["USE_GATING"], moddrop_p=cfg["MODDROP_P0"]
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["LR_MAX"], weight_decay=cfg["WEIGHT_DECAY"],
        betas=(cfg["BETAS"][0], cfg["BETAS"][1])
    )

    ema = EMA(model, cfg["EMA_DECAY_START"])

    # modern AMP api
    scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu", enabled=torch.cuda.is_available())

    best_smape = float("inf")
    best_path = out_dir / "best_ema.pt"
    tau_idx_p50 = cfg["QUANTILES"].index(0.5)

    metrics_rows = []

    # ---- train loop
    for ep in range(0, cfg["EPOCHS"]):
        # schedules
        lr = lr_for_epoch(ep, cfg["EPOCHS"], cfg["LR_MIN"], cfg["LR_MAX"], cfg["WARMUP_EPOCHS"])
        for pg in opt.param_groups: pg["lr"] = lr
        ema.set_decay(ema_decay_for_epoch(ep, cfg["EPOCHS"], cfg["EMA_DECAY_START"], cfg["EMA_DECAY_END"]))
        model.moddrop.p = moddrop_p_for_epoch(ep, cfg["EPOCHS"], cfg["MODDROP_P0"], cfg["MODDROP_P1"])

        model.train(); tot_loss = 0.0; n = 0

        for Xb, yb in dl_tr:
            Xb = Xb.to(device); yb = yb.to(device)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                qs = model(Xb)  # list of [B]
                # primary: huberized pinball
                loss = 0.0
                for q, t in zip(qs, cfg["QUANTILES"]):
                    loss = loss + pinball_huber(q, yb, t, delta=cfg["HUBER_DELTA"])
                # non-crossing
                loss = loss + cfg["NONCROSS_W"] * non_crossing_penalty(qs)
                # small aux on median
                q50 = qs[tau_idx_p50]
                loss = loss + cfg["AUX_RMSLE_W"] * rmsle_surrogate(q50, yb)
                loss = loss + cfg["AUX_SMAPE_W"] * smape_surrogate(q50, yb)
                # gate L2 regularization
                if model.use_gating:
                    loss = loss + 1e-4 * (model.gates**2).mean()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg["CLIP_GRAD"] and cfg["CLIP_GRAD"] > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["CLIP_GRAD"])
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            tot_loss += loss.item() * Xb.size(0); n += Xb.size(0)

        tr_loss = tot_loss / max(1, n)

        # ---- validate (EMA)
        model.eval(); ema.ema.eval()
        trues, preds = [], []
        with torch.no_grad():
            for Xb, yb in dl_va:
                Xb = Xb.to(device)
                q50 = ema.ema(Xb)[tau_idx_p50]
                trues.append(torch.exp(yb).cpu().numpy())
                preds.append(torch.exp(q50).cpu().numpy())
        yt = np.concatenate(trues); yp = np.concatenate(preds)
        r = rmsle(yt, yp); s = smape_np(yt, yp)
        print(f"[Epoch {ep+1:03d}] lr={lr:.2e} moddrop_p={model.moddrop.p:.3f} "
              f"train_loss={tr_loss:.5f} | EMA RMSLE={r:.5f} SMAPE={s:.5f}")

        metrics_rows.append({"epoch": ep+1, "lr": lr, "moddrop_p": float(model.moddrop.p),
                             "train_loss": float(tr_loss), "val_rmsle": float(r), "val_smape": float(s)})

        if (ep + 1) % 10 == 0:
            torch.save(ema.ema.state_dict(), out_dir / f"ema_ep{ep+1:03d}.pt")
            print(f"  ↳ saved ema_ep{ep+1:03d}.pt")

        if s < best_smape - 1e-9:
            best_smape = s
            torch.save(ema.ema.state_dict(), best_path)
            print(f"  ↳ new best EMA saved: {best_path.name} (SMAPE={best_smape:.5f})")

    print(f"Training done. Best EMA → {best_path}")

    # ---- persist stats & meta
    np.savez(out_dir / "feature_stats.npz",
             means=np.array(means, dtype=object),
             stds=np.array(stds, dtype=object),
             seg_dims=np.array(seg_dims, dtype=np.int32))
    meta = {
        "in_dim": int(in_dim),
        "hidden": int(CONFIG["HIDDEN"]),
        "layers": int(CONFIG["LAYERS"]),
        "dropout": float(CONFIG["DROPOUT"]),
        "use_gating": bool(CONFIG["USE_GATING"]),
        "standardize": bool(CONFIG["STANDARDIZE"]),
        "clip_std": float(CONFIG["CLIP_STD"]),
        "quantiles": CONFIG["QUANTILES"],
        "paths": {"train_csv": CONFIG["TRAIN_CSV"], "npz_train": CONFIG["NPZ_TRAIN"], "npz_val": CONFIG["NPZ_VAL"]},
        "best_weights": best_path.name,
        "feature_stats_file": "feature_stats.npz",
        "best_val_smape": float(best_smape),
        "schedule": {
            "lr_max": CONFIG["LR_MAX"], "lr_min": CONFIG["LR_MIN"], "warmup_epochs": CONFIG["WARMUP_EPOCHS"]
        },
        "ema_decay": {"start": CONFIG["EMA_DECAY_START"], "end": CONFIG["EMA_DECAY_END"]},
        "moddrop": {"p0": CONFIG["MODDROP_P0"], "p1": CONFIG["MODDROP_P1"]},
        "loss": {"noncross_w": CONFIG["NONCROSS_W"], "aux_rmsle_w": CONFIG["AUX_RMSLE_W"],
                 "aux_smape_w": CONFIG["AUX_SMAPE_W"], "huber_delta": CONFIG["HUBER_DELTA"]}
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(meta, f, indent=2)

    # save metrics log
    pd.DataFrame(metrics_rows).to_csv(out_dir / "val_metrics.csv", index=False)

    # final check on best EMA
    state = torch.load(best_path, map_location="cpu")
    model.load_state_dict(state, strict=True); model.to(device).eval()
    trues, preds = [], []
    with torch.no_grad():
        for Xb, yb in dl_va:
            Xb = Xb.to(device)
            q50 = model(Xb)[tau_idx_p50]
            trues.append(torch.exp(yb).cpu().numpy())
            preds.append(torch.exp(q50).cpu().numpy())
    yt = np.concatenate(trues); yp = np.concatenate(preds)
    print(f"[FINAL/Best EMA] RMSLE={rmsle(yt,yp):.6f} | SMAPE={smape_np(yt,yp):.6f}")

if _name_ == "_main_":
    main()