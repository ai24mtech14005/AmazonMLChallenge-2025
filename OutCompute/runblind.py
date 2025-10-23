#!/usr/bin/env python3
# Quantile Head (no validation) — train on 100% data, save best EMA by train SMAPE
# - Per-modality standardization (train-only stats)
# - Residual MLP trunk (+DropPath, LayerScale)
# - Huberized Pinball loss + small non-crossing penalty
# - Aux RMSLE/SMAPE surrogates on median
# - Linear warmup -> cosine decay
# - EMA with decay ramp
# - Modality dropout schedule
# - AMP, grad clipping
# - Snapshots every 10 epochs, best_ema.pt selected by EMA SMAPE on *train set*

import os, math, json, copy, random
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

print(f"PyTorch: {torch.__version__}")

# =========================
# ========= CONFIG ========
# =========================
CONFIG = {
    "TRAIN_CSV": "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/train_local.csv",

    # Use your training NPZs here (100% or your 95% set — your call)
    "NPZ_TRAIN": {
        "marqo":    "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/marqo_ecom_text_embeddings.npz",
        "gte":      "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/gte_text_embeddings_train_lora.npz",
        "trendyol": "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/trendyol_emb_train_finetuned.npz",
        "siglip_finetuned": "/home/varun/vaibhav/vllm/amzncode/paperimpl/trained_models/siglip_emb_train_finetuned.npz",
        "T5" : "/home/varun/vaibhav/vllm/kaamkichije/train_embs/t5_text_embeddings_with_template_train.npz",
        "e5" : "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/e5_train_text.npz",
    },
    "NPZ_ALL": {
        
    },
    "OUT_DIR": "/home/varun/vaibhav/vllm/amzncode/outputs/submitffs",

    # Training
    "SEED": 1337,
    "EPOCHS": 150,          # <- run fixed 150 epochs
    "BATCH_SIZE": 2048,
    "WORKERS": 4,
    "CLIP_GRAD": 0.5,

    # Optimizer / Schedules
    "LR_MAX": 1e-3,
    "LR_MIN": 5e-6,
    "WARMUP_EPOCHS": 10,
    "WEIGHT_DECAY": 2e-4,
    "BETAS": [0.9, 0.98],

    # Model
    "HIDDEN": 2560,
    "LAYERS": 16,
    "DROPOUT": 0.12,
    "USE_GATING": True,

    # Quantiles
    "QUANTILES": [0.05, 0.5, 0.95],

    # Preprocess
    "STANDARDIZE": True,
    "CLIP_STD": 6.0,
    "LOG_CLIP_LOW_PCT": 0.5,
    "LOG_CLIP_HIGH_PCT": 99.5,

    # Loss tuning
    "NONCROSS_W": 0.005,
    "AUX_RMSLE_W": 0.08,
    "AUX_SMAPE_W": 0.20,
    "HUBER_DELTA": 0.05,

    # EMA
    "EMA_DECAY_START": 0.98,
    "EMA_DECAY_END": 0.9998,

    # Modality dropout schedule
    "MODDROP_P0": 0.15,
    "MODDROP_P1": 0.00,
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
    def __init__(self, blocks, y_log):
        self.X = np.concatenate(blocks, 1).astype("float32")
        self.y = y_log.astype("float32")
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])

# =========================
# ======== MODEL ==========
# =========================
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__(); self.p = float(p)
    def forward(self, x):
        if self.training and self.p > 0:
            keep = 1.0 - self.p
            shape = (x.size(0),) + (1,) * (x.ndim - 1)
            mask = torch.empty(shape, device=x.device).bernoulli_(keep)
            return x * mask / keep
        return x

class ResidualBlock(nn.Module):
    def __init__(self, dim, drop, drop_path=0.0, layerscale=1e-4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, dim * 4)
        self.fc2  = nn.Linear(dim * 4, dim)
        self.drop = nn.Dropout(drop)
        self.dp   = DropPath(drop_path)
        self.gamma= nn.Parameter(torch.ones(dim) * layerscale)
    def forward(self, x):
        y = self.norm(x)
        y = F.gelu(self.fc1(y))
        y = self.drop(y)
        y = self.fc2(y)
        return x + self.dp(self.gamma * y)

class ModalityDropout(nn.Module):
    def __init__(self, seg_dims, p=0.25):
        super().__init__()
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
    def __init__(self, in_dim, hidden, layers, drop, taus, seg_dims=None, use_gating=True, moddrop_p=0.25):
        super().__init__()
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
    linear = torch.maximum(tau*e, (tau-1)*e) - 0.5*delta*tau*(1-tau)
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
    def __init__(self, model, decay):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.decay = float(decay)
    @torch.no_grad()
    def set_decay(self, d): self.decay = float(d)
    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for ep, p in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_((d)).add_(p.data, alpha=1.0 - d)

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

    # ---- load & align (TRAIN ONLY)
    tr_ids, tr_blocks, seg_dims = align_by_ids([load_npz(p) for p in cfg["NPZ_TRAIN"].values()])

    # ---- targets
    y_tr, mY_tr = y_from_csv(tr_ids, cfg["TRAIN_CSV"], cfg["LOG_CLIP_LOW_PCT"], cfg["LOG_CLIP_HIGH_PCT"])

    # ---- standardize (TRAIN stats only)
    if cfg["STANDARDIZE"]:
        tr_blocks, means, stds = modality_standardize(tr_blocks, mY_tr, cfg["CLIP_STD"])
    else:
        means = [np.zeros(b.shape[1], np.float32) for b in tr_blocks]
        stds  = [np.ones (b.shape[1], np.float32) for b in tr_blocks]

    # ---- persist stats & base meta EARLY
    in_dim = sum(seg_dims)
    fs_path = out_dir / "feature_stats.npz"
    np.savez(fs_path,
             means=np.array(means, dtype=object),
             stds=np.array(stds, dtype=object),
             seg_dims=np.array(seg_dims, dtype=np.int32))
    print(f"[SAVE] wrote {fs_path}")

    meta = {
        "in_dim": int(in_dim),
        "hidden": int(cfg["HIDDEN"]),
        "layers": int(cfg["LAYERS"]),
        "dropout": float(cfg["DROPOUT"]),
        "use_gating": bool(cfg["USE_GATING"]),
        "standardize": bool(cfg["STANDARDIZE"]),
        "clip_std": float(cfg["CLIP_STD"]),
        "quantiles": cfg["QUANTILES"],
        "paths": {"train_csv": cfg["TRAIN_CSV"], "npz_train": cfg["NPZ_TRAIN"]},
        "best_weights": None,
        "feature_stats_file": "feature_stats.npz",
        "best_train_smape": None,
        "schedule": {"lr_max": cfg["LR_MAX"], "lr_min": cfg["LR_MIN"], "warmup_epochs": cfg["WARMUP_EPOCHS"]},
        "ema_decay": {"start": cfg["EMA_DECAY_START"], "end": cfg["EMA_DECAY_END"]},
        "moddrop": {"p0": cfg["MODDROP_P0"], "p1": cfg["MODDROP_P1"]},
        "loss": {"noncross_w": cfg["NONCROSS_W"], "aux_rmsle_w": cfg["AUX_RMSLE_W"],
                 "aux_smape_w": cfg["AUX_SMAPE_W"], "huber_delta": cfg["HUBER_DELTA"]},
    }
    cfg_path = out_dir / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] wrote {cfg_path}")

    # ---- dataset & loaders
    ds_tr = EmbDS([b[mY_tr] for b in tr_blocks], y_tr[mY_tr])
    dl_tr = DataLoader(ds_tr, batch_size=cfg["BATCH_SIZE"], shuffle=True,  num_workers=cfg["WORKERS"], pin_memory=True)
    dl_eval = DataLoader(ds_tr, batch_size=cfg["BATCH_SIZE"], shuffle=False, num_workers=cfg["WORKERS"], pin_memory=True)

    # ---- model / opt / ema
    model = QuantileHead(
        in_dim, cfg["HIDDEN"], cfg["LAYERS"], cfg["DROPOUT"], cfg["QUANTILES"],
        seg_dims, cfg["USE_GATING"], moddrop_p=cfg["MODDROP_P0"]
    ).to(device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["LR_MAX"], weight_decay=cfg["WEIGHT_DECAY"],
        betas=(cfg["BETAS"][0], cfg["BETAS"][1])
    )

    ema = EMA(model, cfg["EMA_DECAY_START"])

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
                qs = model(Xb)
                loss = 0.0
                for q, t in zip(qs, cfg["QUANTILES"]):
                    loss = loss + pinball_huber(q, yb, t, delta=cfg["HUBER_DELTA"])
                loss = loss + cfg["NONCROSS_W"] * non_crossing_penalty(qs)
                q50 = qs[tau_idx_p50]
                loss = loss + cfg["AUX_RMSLE_W"] * rmsle_surrogate(q50, yb)
                loss = loss + cfg["AUX_SMAPE_W"] * smape_surrogate(q50, yb)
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

        # ---- evaluate EMA on TRAIN set to pick best (stable selection)
        model.eval(); ema.ema.eval()
        trues, preds = [], []
        with torch.no_grad():
            for Xb, yb in dl_eval:
                Xb = Xb.to(device)
                q50 = ema.ema(Xb)[tau_idx_p50]
                trues.append(torch.exp(yb).cpu().numpy())
                preds.append(torch.exp(q50).cpu().numpy())
        yt = np.concatenate(trues); yp = np.concatenate(preds)
        r = rmsle(yt, yp); s = smape_np(yt, yp)

        print(f"[Epoch {ep+1:03d}] lr={lr:.2e} moddrop_p={model.moddrop.p:.3f} "
              f"train_loss={tr_loss:.5f} | EMA(train) RMSLE={r:.5f} SMAPE={s:.5f}")

        metrics_rows.append({"epoch": ep+1, "lr": lr, "moddrop_p": float(model.moddrop.p),
                             "train_loss": float(tr_loss), "train_rmsle": float(r), "train_smape": float(s)})

        if (ep + 1) % 10 == 0:
            torch.save(ema.ema.state_dict(), out_dir / f"ema_ep{ep+1:03d}.pt")
            print(f"  ↳ saved ema_ep{ep+1:03d}.pt")

        if s < best_smape - 1e-9:
            best_smape = s
            torch.save(ema.ema.state_dict(), best_path)
            print(f"  ↳ new best EMA saved: {best_path.name} (train SMAPE={best_smape:.5f})")
            # refresh config
            try:
                with open(cfg_path, "r") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}
            meta.update({
                "in_dim": int(in_dim),
                "hidden": int(CONFIG["HIDDEN"]),
                "layers": int(CONFIG["LAYERS"]),
                "dropout": float(CONFIG["DROPOUT"]),
                "use_gating": bool(CONFIG["USE_GATING"]),
                "standardize": bool(CONFIG["STANDARDIZE"]),
                "clip_std": float(CONFIG["CLIP_STD"]),
                "quantiles": CONFIG["QUANTILES"],
                "best_weights": best_path.name,
                "best_train_smape": float(best_smape),
                "feature_stats_file": "feature_stats.npz",
            })
            with open(cfg_path, "w") as f:
                json.dump(meta, f, indent=2)
            print(f"  ↳ updated {cfg_path} (best_weights={best_path.name}, best_train_smape={best_smape:.5f})")

    print(f"Training done. Best EMA → {best_path}")

    # ---- persist (final refresh)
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
        "paths": {"train_csv": CONFIG["TRAIN_CSV"], "npz_train": CONFIG["NPZ_TRAIN"]},
        "best_weights": best_path.name,
        "feature_stats_file": "feature_stats.npz",
        "best_train_smape": float(best_smape),
        "schedule": {"lr_max": CONFIG["LR_MAX"], "lr_min": CONFIG["LR_MIN"], "warmup_epochs": CONFIG["WARMUP_EPOCHS"]},
        "ema_decay": {"start": CONFIG["EMA_DECAY_START"], "end": CONFIG["EMA_DECAY_END"]},
        "moddrop": {"p0": CONFIG["MODDROP_P0"], "p1": CONFIG["MODDROP_P1"]},
        "loss": {"noncross_w": CONFIG["NONCROSS_W"], "aux_rmsle_w": CONFIG["AUX_RMSLE_W"],
                 "aux_smape_w": CONFIG["AUX_SMAPE_W"], "huber_delta": CONFIG["HUBER_DELTA"]}
    }
    with open(cfg_path, "w") as f:
        json.dump(meta, f, indent=2)

    pd.DataFrame(metrics_rows).to_csv(out_dir / "train_metrics.csv", index=False)

    # final print for best EMA on train (sanity)
    state = torch.load(best_path, map_location="cpu")
    model.load_state_dict(state, strict=True); model.to(device).eval()
    trues, preds = [], []
    with torch.no_grad():
        for Xb, yb in dl_eval:
            Xb = Xb.to(device)
            q50 = model(Xb)[tau_idx_p50]
            trues.append(torch.exp(yb).cpu().numpy())
            preds.append(torch.exp(q50).cpu().numpy())
    yt = np.concatenate(trues); yp = np.concatenate(preds)
    print(f"[FINAL/Best EMA on TRAIN] RMSLE={rmsle(yt,yp):.6f} | SMAPE={smape_np(yt,yp):.6f}")

if __name__ == "__main__":
    main()
