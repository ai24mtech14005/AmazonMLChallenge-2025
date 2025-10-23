#!/usr/bin/env python3
# Predict with QuantileHead (median = p50) from "no-validation" training run.

import os, json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

print(f"PyTorch: {torch.__version__}")

CONFIG = {
    "OUT_DIR": "/home/varun/vaibhav/vllm/amzncode/outputs/submitffswithmistral",
    "CKPT_NAME": "ema_ep070.pt",

    "TEST_CSV": "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/test_local.csv",
    "NPZ_TEST": {
        "marqo":   "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/marqo_ecom_text_embeddings_test.npz",
        "gte":     "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/gte_text_embeddings_test_lora.npz",
        "siglip_finetuned":  "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/siglip_emb_test_finetuned.npz",
        "trendyol":"/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/trendyol_emb_test_finetuned.npz",
        "T5" : "/home/varun/vaibhav/vllm/kaamkichije/test_embs/t5_text_embeddings_with_template_test.npz",
        "e5" : "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/e5_test_text.npz",
        "mistral": "/home/varun/vaibhav/vllm/kaamkichije/test_embs/mistral_text_embeddings_test.npz"
    },

    "OUT_CSV": "/home/varun/vaibhav/vllm/blindmistrl.csv",
    "BATCH_SIZE": 2048,
    "CLIP_STD_FALLBACK": 6.0,
}

# ---------- utils ----------
def load_npz_dict(path: str) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    if "ids" not in d.files or "embeddings" not in d.files:
        raise ValueError(f"{path} missing 'ids' or 'embeddings' arrays. Keys={list(d.files)}")
    ids = np.asarray(d["ids"], dtype=object).astype(str)
    embs = np.asarray(d["embeddings"], dtype=np.float32, order="C")
    bad = ~np.isfinite(embs)
    if bad.any():
        embs = embs.copy(); embs[bad] = 0.0
        print(f"[SANITIZE] {path}: replaced {int(bad.sum())} non-finite values")
    return {sid: embs[i] for i, sid in enumerate(ids)}

def build_matrix_in_order(order_ids: List[str], modality_dicts: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    kept_ids, rows = [], []
    for sid in order_ids:
        blocks = []
        for d in modality_dicts:
            v = d.get(sid)
            if v is None:
                blocks = None
                break
            blocks.append(v)
        if blocks is not None:
            kept_ids.append(sid)
            rows.append(np.concatenate(blocks, axis=0))
    if not rows:
        raise ValueError("No overlapping IDs between test CSV and provided test NPZs.")
    X = np.vstack(rows).astype("float32", copy=False)
    return np.array(kept_ids, dtype=str), X

# ---------- model (must mirror training) ----------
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
    """Same module as training; p will be 0.0 at inference, but we keep buffers so weights load cleanly."""
    def __init__(self, seg_dims, p=0.0):
        super().__init__()
        self.seg_dims = seg_dims; self.p = float(p)
        offs = np.cumsum([0] + seg_dims)
        self.register_buffer("starts", torch.tensor(offs[:-1], dtype=torch.long))
        self.register_buffer("ends",   torch.tensor(offs[1:],  dtype=torch.long))
    def forward(self, x):
        # No dropping at inference (model.eval() + p=0.0), but preserve exact structure.
        if not self.training or self.p <= 0: 
            return x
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
    def __init__(self, in_dim, hidden, layers, drop, taus, seg_dims=None, use_gating=True, moddrop_p=0.0):
        super().__init__()
        self.taus = taus
        self.seg_dims = seg_dims or [in_dim]
        self.use_gating = use_gating and len(self.seg_dims) > 1

        if self.use_gating:
            self.gates = nn.Parameter(torch.ones(len(self.seg_dims)))
            off = np.cumsum([0] + self.seg_dims)
            self.register_buffer("seg_starts", torch.tensor(off[:-1], dtype=torch.long))
            self.register_buffer("seg_ends",   torch.tensor(off[1:],  dtype=torch.long))

        # IMPORTANT: keep the same module as training so buffers match
        self.moddrop = ModalityDropout(self.seg_dims, p=0.0)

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

        x = self.moddrop(x)  # p=0.0 & eval => no actual dropping
        x = F.gelu(self.fc_in(self.norm_in(x)))
        for blk in self.blocks:
            x = blk(x)
        x = self.drop(self.norm_out(x))
        return [h(x).squeeze(-1) for h in self.heads]

# ---------- main ----------
def main():
    cfg = CONFIG
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["OUT_DIR"])

    # load training metadata + feature stats
    with open(out_dir / "config.json", "r") as f:
        meta = json.load(f)

    hidden     = int(meta["hidden"])
    layers     = int(meta["layers"])
    dropout    = float(meta["dropout"])
    taus       = [float(t) for t in meta["quantiles"]]
    use_gating = bool(meta.get("use_gating", True))
    standardize= bool(meta.get("standardize", True))
    clip_std   = float(meta.get("clip_std", cfg.get("CLIP_STD_FALLBACK", 6.0)))

    fs = np.load(out_dir / meta.get("feature_stats_file", "feature_stats.npz"), allow_pickle=True)
    seg_dims = [int(x) for x in fs["seg_dims"]]
    means    = [m.astype("float32") for m in fs["means"]]
    stds     = [s.astype("float32") for s in fs["stds"]]

    # verify modality keys match training
    train_mod_names = list(meta.get("paths", {}).get("npz_train", {}).keys())
    test_mod_names  = list(cfg["NPZ_TEST"].keys())
    if set(train_mod_names) != set(test_mod_names):
        missing = set(train_mod_names) - set(test_mod_names)
        extra   = set(test_mod_names) - set(train_mod_names)
        if missing:
            raise ValueError(f"NPZ_TEST missing modalities used in training: {sorted(missing)}")
        if extra:
            print(f"[WARN] Extra modalities in NPZ_TEST not in training: {sorted(extra)} (ignored)")

    # read test CSV order
    test_df = pd.read_csv(cfg["TEST_CSV"])
    if "sample_id" not in test_df.columns:
        raise ValueError(f"{cfg['TEST_CSV']} must contain a 'sample_id' column")
    order_ids = test_df["sample_id"].astype(str).tolist()
    print(f"[INFO] test rows: {len(order_ids)}")

    # load test embeddings using the training modality order
    modality_dicts, used_mods = [], []
    for name in train_mod_names:
        p = cfg["NPZ_TEST"].get(name)
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f"Test NPZ for modality '{name}' not found at: {p}")
        d = load_npz_dict(p)
        modality_dicts.append(d)
        used_mods.append(name)
        print(f"Loaded {name} (test): {len(d)} ids")

    kept_ids, X = build_matrix_in_order(order_ids, modality_dicts)
    dropped = len(order_ids) - len(kept_ids)
    if dropped:
        print(f"[WARN] Dropped {dropped} test rows (missing in at least one modality). Kept={len(kept_ids)}")
    print(f"[INFO] X shape={X.shape} | modalities used (order)={used_mods} | seg_dims={seg_dims}")

    # standardize per modality
    if standardize:
        offset = 0
        for m, s in zip(means, stds):
            d = len(m)
            X[:, offset:offset+d] = (X[:, offset:offset+d] - m) / np.clip(s, 1e-6, None)
            np.clip(X[:, offset:offset+d], -clip_std, clip_std, out=X[:, offset:offset+d])
            offset += d

    # sanity
    in_dim = X.shape[1]
    if in_dim != int(meta["in_dim"]) or in_dim != int(sum(seg_dims)):
        raise ValueError(
            f"in_dim mismatch: test features {in_dim} vs train meta {meta['in_dim']} "
            f"(sum(seg_dims)={sum(seg_dims)}). Check modality dims/ordering."
        )

    # build model & load EMA weights
    model = QuantileHead(in_dim, hidden, layers, dropout, taus, seg_dims, use_gating, moddrop_p=0.0).to(device)
    ckpt = out_dir / cfg["CKPT_NAME"]
    if not ckpt.exists():
        alt = out_dir / meta.get("best_weights", "best_ema.pt")
        if alt.exists(): ckpt = alt
    print(f"[LOAD] EMA weights from {ckpt}")
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    # median index
    taus_np = np.array(taus, dtype=np.float32)
    tau_idx_p50 = int(np.argmin(np.abs(taus_np - 0.5)))

    # inference
    B = int(cfg["BATCH_SIZE"])
    preds = np.empty((len(kept_ids),), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(kept_ids), B):
            e = min(s + B, len(kept_ids))
            xb = torch.from_numpy(X[s:e]).to(device, dtype=torch.float32)
            qs = model(xb)
            mu = qs[tau_idx_p50]                 # log-price median
            preds[s:e] = torch.exp(mu).double().cpu().numpy()

    out_df = pd.DataFrame({"sample_id": kept_ids, "price": preds})
    out_df.to_csv(cfg["OUT_CSV"], index=False)
    print(f"[DONE] wrote {cfg['OUT_CSV']} rows={len(out_df)}")

if __name__ == "__main__":
    main()
