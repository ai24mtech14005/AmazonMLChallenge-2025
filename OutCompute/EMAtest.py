#!/usr/bin/env python3
# Predict prices with QuantileHead (p10, p50, p90) model — final price = exp(p50)
# Uses EMA weights from /out_quantile_longtrain

import os, json
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

print(f"PyTorch: {torch.__version__}")

CONFIG = {
    # Trained model directory
    "OUT_DIR": "/home/varun/vaibhav/vllm/amzncode/best_model_40",

    # Test CSV & NPZ paths
    "TEST_CSV": "/home/varun/vaibhav/vllm/amzncode/dataset/test_local.csv",
    "NPZ_TEST": {
        "marqo":   "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/marqo_ecom_text_embeddings_test.npz",
        "gte":     "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/gte_text_embeddings_test_lora.npz",
        "siglip":  "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/siglip_emb_test_finetuned.npz",
        "trendyol":"/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/trendyol_emb_test_finetuned.npz",
    },

    # Output CSV
    "OUT_CSV": "/home/varun/vaibhav/vllm/amzncode/hope.csv",

    # Batch size & std clipping (should match training)
    "BATCH_SIZE": 2048,
    "CLIP_STD": 6.0,
}

# ---------- utils ----------
def load_npz_dict(path: str) -> Dict[str, np.ndarray]:
    """Load NPZ (ids, embeddings) and return dict id->embedding."""
    data = np.load(path, allow_pickle=True)
    ids = np.asarray(data["ids"], dtype=object).astype(str)
    embs = np.asarray(data["embeddings"], dtype=np.float32, order="C")
    bad = ~np.isfinite(embs)
    if bad.any():
        embs = embs.copy(); embs[bad] = 0.0
    return {sid: embs[i] for i, sid in enumerate(ids)}

def build_matrix_in_order(order_ids: List[str], modality_dicts: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    kept, rows = [], []
    for sid in order_ids:
        blocks = []
        for d in modality_dicts:
            v = d.get(sid)
            if v is None:
                blocks = None
                break
            blocks.append(v)
        if blocks is not None:
            kept.append(sid)
            rows.append(np.concatenate(blocks, axis=0))
    if not rows:
        raise ValueError("No overlapping IDs between CSV and NPZs")
    X = np.vstack(rows).astype("float32", copy=False)
    return np.array(kept, dtype=str), X

# ---------- model ----------
class ResidualBlock(nn.Module):
    def __init__(self, dim, drop):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        y = self.norm(x)
        y = F.gelu(self.fc1(y))
        y = self.drop(y)
        y = self.fc2(y)
        return x + y

class QuantileHead(nn.Module):
    def __init__(self, in_dim, hidden, layers, drop, taus, seg_dims=None, use_gating=True):
        super().__init__()
        self.taus = taus
        self.seg_dims = seg_dims or [in_dim]
        self.use_gating = use_gating and len(self.seg_dims) > 1
        if self.use_gating:
            self.gates = nn.Parameter(torch.ones(len(self.seg_dims)))
            off = np.cumsum([0] + self.seg_dims)
            self.register_buffer("seg_starts", torch.tensor(off[:-1], dtype=torch.long))
            self.register_buffer("seg_ends",   torch.tensor(off[1:], dtype=torch.long))
        self.norm_in = nn.LayerNorm(in_dim)
        self.fc_in = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden, drop) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in taus])
    def forward(self, x):
        if self.use_gating:
            chunks = []
            for i in range(len(self.seg_dims)):
                s, e = self.seg_starts[i].item(), self.seg_ends[i].item()
                chunks.append(self.gates[i] * x[:, s:e])
            x = torch.cat(chunks, 1)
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

    # load training metadata
    with open(out_dir / "config.json", "r") as f:
        tcfg = json.load(f)
    hidden = int(tcfg["hidden"])
    layers = int(tcfg["layers"])
    dropout = float(tcfg["dropout"])
    taus = tcfg["quantiles"]
    seg_dims = [int(x) for x in np.load(out_dir / "feature_stats.npz", allow_pickle=True)["seg_dims"]]
    use_gating = bool(tcfg.get("use_gating", True))
    standardize = bool(tcfg.get("standardize", True))
    clip_std = float(tcfg.get("clip_std", cfg["CLIP_STD"]))

    fs = np.load(out_dir / "feature_stats.npz", allow_pickle=True)
    means = [m.astype("float32") for m in fs["means"]]
    stds  = [s.astype("float32") for s in fs["stds"]]

    # read test CSV order
    test_df = pd.read_csv(cfg["TEST_CSV"])
    order_ids = test_df["sample_id"].astype(str).tolist()
    print(f"[INFO] test rows: {len(order_ids)}")

    # load embeddings
    modality_dicts, used_mods = [], []
    for name, p in cfg["NPZ_TEST"].items():
        if not p or not os.path.exists(p):
            print(f"[WARN] missing modality: {name}")
            continue
        d = load_npz_dict(p)
        modality_dicts.append(d)
        used_mods.append(name)
        print(f"Loaded {name}: {len(d)} ids")

    kept_ids, X = build_matrix_in_order(order_ids, modality_dicts)
    print(f"[INFO] X={X.shape}, used={used_mods}, kept={len(kept_ids)}")

    # modality-wise normalization
    if standardize:
        offset = 0
        for i, (m, s) in enumerate(zip(means, stds)):
            dim = len(m)
            X[:, offset:offset+dim] = (X[:, offset:offset+dim] - m) / np.clip(s, 1e-6, None)
            np.clip(X[:, offset:offset+dim], -clip_std, clip_std, out=X[:, offset:offset+dim])
            offset += dim

    # build model & load EMA weights
    in_dim = X.shape[1]
    model = QuantileHead(in_dim, hidden, layers, dropout, taus, seg_dims, use_gating).to(device)
    ckpt = out_dir / "best_ema.pt"
    print(f"[LOAD] EMA weights from {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    model.eval()

    # predict p10,p50,p90 → price=exp(p50)
    tau_idx_p50 = int(np.where(np.isclose(taus, 0.5))[0][0]) if 0.5 in taus else 1
    preds_p50 = np.empty(len(kept_ids), np.float64)
    B = cfg["BATCH_SIZE"]

    with torch.no_grad():
        for s in range(0, len(kept_ids), B):
            e = min(s+B, len(kept_ids))
            xb = torch.from_numpy(X[s:e]).to(device)
            qs = model(xb)
            mu = qs[tau_idx_p50]
            preds_p50[s:e] = torch.exp(mu).double().cpu().numpy()

    out_df = pd.DataFrame({"sample_id": kept_ids, "price": preds_p50})
    out_df.to_csv(cfg["OUT_CSV"], index=False)
    print(f"[DONE] wrote {cfg['OUT_CSV']} ({len(out_df)} rows)")

if __name__ == "__main__":
    main()
