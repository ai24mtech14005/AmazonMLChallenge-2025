#!/usr/bin/env python3
# OpenCLIP path for Marqo Ecommerce-L text embeddings -> NPZ (no trust_remote_code, no meta-tensor)

import numpy as np
import pandas as pd
import torch
import open_clip
from tqdm import tqdm

# ===== CONFIG =====
CSV_PATH   = "/home/varun/vaibhav/vllm/amzncode/dataset/test.csv"
ID_COL     = None                                   # None => first column
TEXT_COL   = "catalog_content"
OUT_NPZ    = "/home/varun/vaibhav/vllm/amzncode/dataset/marqo_ecom_text_embeddings_test.npz"
BATCH_SIZE = 512
MODEL_REPO = "hf-hub:Marqo/marqo-ecommerce-embeddings-L"  # load directly from HF with OpenCLIP
SAVE_FP16  = False

# ===== Load data =====
df = pd.read_csv(CSV_PATH)
if ID_COL is None:
    ID_COL = df.columns[0]
assert TEXT_COL in df.columns, f"Missing TEXT_COL '{TEXT_COL}'. Found: {list(df.columns)}"
assert ID_COL in df.columns, f"Missing ID_COL '{ID_COL}'. Found: {list(df.columns)}"

ids   = df[ID_COL].astype(str).tolist()
texts = df[TEXT_COL].astype(str).fillna("").tolist()
N = len(texts)
print(f"Rows: {N} | id_col='{ID_COL}' | text_col='{TEXT_COL}'")

# ===== Model & tokenizer via OpenCLIP =====
device = "cuda" if torch.cuda.is_available() else "cpu"

# create_model_from_pretrained loads both config + weights from the HF repo
model, preprocess = open_clip.create_model_from_pretrained(MODEL_REPO)
tokenizer = open_clip.get_tokenizer(MODEL_REPO)

model = model.to(device).eval()
print("Loaded OpenCLIP model from", MODEL_REPO)

# ===== Encode in batches (dynamic dim) =====
embeddings = None
out_dtype = np.float16 if SAVE_FP16 else np.float32

torch.set_grad_enabled(False)
autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

with (autocast if device == "cuda" else torch.no_grad()):
    for start in tqdm(range(0, N, BATCH_SIZE), desc="Embedding"):
        batch_txt = texts[start:start + BATCH_SIZE]
        # OpenCLIP tokenizer returns token IDs tensor
        text_tokens = tokenizer(batch_txt).to(device)

        # encode_text -> (B, D)
        feats = model.encode_text(text_tokens)
        # L2 normalize
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        batch_emb = feats.float().cpu().numpy()

        if embeddings is None:
            D = batch_emb.shape[1]
            embeddings = np.empty((N, D), dtype=out_dtype)
            print(f"Detected embedding dim: {D}")

        if SAVE_FP16:
            batch_emb = batch_emb.astype(np.float16, copy=False)

        end = start + len(batch_txt)
        embeddings[start:end] = batch_emb

# ===== Save =====
np.savez_compressed(OUT_NPZ, ids=np.array(ids, dtype=object), embeddings=embeddings)
print(f"Saved: {OUT_NPZ} | ids: {len(ids)} | embeddings: {embeddings.shape} | dtype: {embeddings.dtype}")
