#!/usr/bin/env python3
# Hardcoded GTE-large embeddings for `catalog_content` -> NPZ with aligned IDs

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# ==== CONFIG (edit these) ====
CSV_PATH   = "/home/varun/vaibhav/vllm/amzncode/dataset/test.csv"        # input CSV
ID_COL     = None                            # None = use first column; or e.g. "s"
TEXT_COL   = "catalog_content"               # text column name
OUT_NPZ    = "/home/varun/vaibhav/vllm/amzncode/dataset/gte_text_embeddings_test.npz"
BATCH_SIZE = 512
MAX_LEN    = 64                              # 64–96 is plenty for titles
MODEL_ID   = "thenlper/gte-large"
SAVE_FP16  = False                           # True -> store embeddings as float16

# ==== helpers ====
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B,T,1)
    summed = (last_hidden_state * mask).sum(dim=1)                  # (B,H)
    counts = mask.sum(dim=1).clamp(min=1e-9)                        # (B,1)
    return summed / counts

# ==== load data ====
df = pd.read_csv(CSV_PATH)
if ID_COL is None:
    ID_COL = df.columns[0]
assert TEXT_COL in df.columns, f"Missing TEXT_COL '{TEXT_COL}'. Found: {list(df.columns)}"
assert ID_COL in df.columns, f"Missing ID_COL '{ID_COL}'. Found: {list(df.columns)}"

ids   = df[ID_COL].astype(str).tolist()
texts = df[TEXT_COL].astype(str).fillna("").tolist()
N = len(texts)
print(f"Rows: {N} | id_col='{ID_COL}' | text_col='{TEXT_COL}'")

# ==== model ====
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = torch.float16 if device == "cuda" else torch.float32
tok   = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
dim = model.config.hidden_size
print(f"Model: {MODEL_ID} | hidden_size={dim} | device={device} | dtype={dtype}")

# ==== allocate ====
out_dtype  = np.float16 if SAVE_FP16 else np.float32
embeddings = np.empty((N, dim), dtype=out_dtype)

# ==== embed ====
torch.set_grad_enabled(False)
for start in tqdm(range(0, N, BATCH_SIZE), desc="Embedding"):
    batch_txt = texts[start:start + BATCH_SIZE]
    enc = tok(
        batch_txt,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)

    out = model(**enc)
    pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)  # L2 norm
    batch_emb = pooled.detach().to(torch.float32).cpu().numpy()

    if SAVE_FP16:
        batch_emb = batch_emb.astype(np.float16, copy=False)
    embeddings[start:start + len(batch_txt)] = batch_emb

# ==== save ====
np.savez_compressed(OUT_NPZ, ids=np.array(ids, dtype=object), embeddings=embeddings)
print(f"Saved: {OUT_NPZ} | ids: {len(ids)} | embeddings: {embeddings.shape} | dtype: {embeddings.dtype}")
