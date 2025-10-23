#!/usr/bin/env python3
# K-fold tuning for a SINGLE embedding block (Trendyol e-commerce image encoder)
# - Ridge on log1p(price)
# - Alpha sweep with CV; reports per-alpha RMSE(log) mean/std
# - Saves OOF predictions and CV summary
# - Optional: predict test if TEST paths are set

import time
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

# ===================== CONFIG (EDIT THESE) =====================
TRAIN_CSV   = "/home/varun/vaibhav/vllm/amzncode/dataset/train.csv"   # cols: sample_id, price
TRENDYOL_TRAIN_NPZ = "/home/varun/vaibhav/vllm/amzncode/dataset/trendyol_image_embeddings_train.npz"

# Optional test (set to None to skip)
TEST_CSV    = None  # e.g., "/home/.../test.csv" (must have sample_id)
TRENDYOL_TEST_NPZ = None  # e.g., "/home/.../trendyol_image_embeddings_test.npz"

ID_COL      = "sample_id"
PRICE_COL   = "price"

N_FOLDS     = 5
SEED        = 42

# Alpha grid to try (you can edit this)
ALPHAS = [0.03, 0.05, 0.1, 0.2, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]

OUT_DIR     = "./out_trendyol_tuning"
# ===============================================================

def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def rmsle(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def load_npz_block(npz_path: str, base_ids: np.ndarray, label: str) -> np.ndarray:
    z = np.load(npz_path, allow_pickle=True)
    ids = z["ids"].astype(str)
    emb = z["embeddings"]
    z.close()
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    emb = emb.astype(np.float32, copy=False)
    pos = {k: i for i, k in enumerate(ids)}
    try:
        idx = np.array([pos[k] for k in base_ids], dtype=np.int64)
    except KeyError:
        missing = [k for k in base_ids if k not in pos]
        raise ValueError(f"[{label}] missing {len(missing)} ids; e.g. {missing[:10]}")
    return emb[idx]

def main():
    t0 = time.perf_counter()
    out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load train ---
    t = time.perf_counter()
    df = pd.read_csv(TRAIN_CSV)
    assert ID_COL in df.columns and PRICE_COL in df.columns
    ids = df[ID_COL].astype(str).values
    price = df[PRICE_COL].astype(np.float64).values
    y_log = np.log1p(price)
    n = len(df)
    print(f"Loaded TRAIN: {n} rows | {time.perf_counter()-t:.2f}s")

    # --- Load Trendyol embeddings (train) ---
    t = time.perf_counter()
    X = load_npz_block(TRENDYOL_TRAIN_NPZ, ids, "Trendyol-train")
    print(f"Trendyol train embeddings: {X.shape} | {time.perf_counter()-t:.2f}s")

    # --- K-fold CV over alphas ---
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof_log = np.zeros(n, dtype=np.float32)

    # record per-alpha metrics across folds
    alpha_fold_rmses = {a: [] for a in ALPHAS}

    print("\nRunning K-fold CV on Trendyol embeddings...")
    t_cv = time.perf_counter()

    for fold, (tr, va) in enumerate(tqdm(kf.split(np.arange(n)), total=N_FOLDS, desc="Folds"), 1):
        print(f"\n===== FOLD {fold}/{N_FOLDS} =====")
        best_alpha, best_rmse, best_model = None, 1e18, None

        # sweep alphas this fold
        for a in tqdm(ALPHAS, desc="alpha sweep", leave=False):
            pipe = Pipeline([
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("ridge",  Ridge(alpha=a, solver="svd", fit_intercept=True)),
            ])
            pipe.fit(X[tr], y_log[tr])
            pred_va = pipe.predict(X[va])
            r = rmse(y_log[va], pred_va)
            alpha_fold_rmses[a].append(r)

            if r < best_rmse:
                best_rmse, best_alpha, best_model = r, a, pipe

        print(f"Best this fold → alpha={best_alpha}  RMSE(log)={best_rmse:.4f}")
        # write oof for this fold from the best model
        oof_log[va] = best_model.predict(X[va])

    print(f"CV time: {time.perf_counter()-t_cv:.2f}s")

    # --- summarize alphas ---
    rows = []
    for a in ALPHAS:
        arr = np.array(alpha_fold_rmses[a], dtype=np.float64)
        rows.append((a, float(arr.mean()), float(arr.std())))
    summary = pd.DataFrame(rows, columns=["alpha", "rmse_log_mean", "rmse_log_std"]).sort_values("rmse_log_mean")
    best_alpha_global = float(summary.iloc[0]["alpha"])
    print("\n===== ALPHA SUMMARY (lower is better) =====")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nSelected best alpha (mean across folds): {best_alpha_global}")

    # --- OOF diagnostics & save ---
    rm_log = rmse(y_log, oof_log)
    price_oof = np.expm1(oof_log)
    print("OOF RMSE(log): %.5f  | OOF RMSLE(price): %.5f" % (rm_log, rmsle(price, price_oof)))

    out_oof = pd.DataFrame({ID_COL: ids, "oof_log": oof_log.astype(np.float32), "oof_price": price_oof.astype(np.float32)})
    out_oof_path = out_dir / "oof_trendyol.csv"
    out_oof.to_csv(out_oof_path, index=False)
    summary.to_csv(out_dir / "alpha_cv_summary.csv", index=False)
    print(f"Saved OOF → {out_oof_path}")
    print(f"Saved alpha summary → {out_dir/'alpha_cv_summary.csv'}")

    # --- Optional: train on ALL + predict test ---
    if TEST_CSV and TRENDYOL_TEST_NPZ:
        print("\nTraining final Trendyol Ridge on ALL train and predicting TEST...")
        # fit final on all with best_alpha_global
        final = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("ridge",  Ridge(alpha=best_alpha_global, solver="svd", fit_intercept=True)),
        ])
        final.fit(X, y_log)

        df_te = pd.read_csv(TEST_CSV)
        assert ID_COL in df_te.columns
        ids_te = df_te[ID_COL].astype(str).values
        X_te = load_npz_block(TRENDYOL_TEST_NPZ, ids_te, "Trendyol-test")

        y_log_te = final.predict(X_te)
        price_te = np.expm1(y_log_te)
        out_te = pd.DataFrame({ID_COL: ids_te, "price_pred_trendyol": price_te.astype(np.float32)})
        out_te_path = out_dir / "test_trendyol_pred.csv"
        out_te.to_csv(out_te_path, index=False)
        print(f"Saved test preds → {out_te_path}")

    print("\nTotal time: %.2fs" % (time.perf_counter()-t0))

if __name__ == "__main__":
    main()
