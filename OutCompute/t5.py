#!/usr/bin/env python3
# T5 encoder-only embeddings with instruction template -> NPZ (ids, embeddings)
# Faster version: double-buffered tokenization + TF32/bf16 + pinned -> non_blocking GPU copies
import os, math
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, T5EncoderModel
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ==== CONFIG ====
CSV_PATH   = "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/train.csv"   # input CSV
ID_COL     = None                              # None -> use first column
TEXT_COL   = "catalog_content"                 # text column name
OUT_NPZ    = "/home/varun/vaibhav/vllm/amzncode/dataset_and_embs/t5_text_embeddings_with_template_train.npz"

MODEL_ID   = "google-t5/t5-3b"    # encoder-only
BATCH_SIZE = 320                  # lower if OOM (3B is large)
MAX_LEN    = 512                 # long template—reduce if OOM
SAVE_FP16  = False
NUM_TOKENIZER_THREADS = max(2, os.cpu_count() // 2)  # for overlap; tune as needed
USE_TORCH_COMPILE = False         # try True with PyTorch 2.x for extra speed

# Enable parallel tokenizers
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

# ==== Instruction template ====
USER_TEMPLATE_SUM = """You are an expert in understanding product details and product prices. Predict the price of the product in float32 number, for the given set of products.

EXAMPLES:

Item Name: La Victoria Green Taco Sauce Mild, 12 Ounce (Pack of 6)
Unit: Fl Oz
Price: 72.0

Item Name: Salerno Cookies, The Original Butter Cookies, 8 Ounce (Pack of 4)
Bullet Point 1: Original Butter Cookies: Classic butter cookies made with real butter
Bullet Point 2: Variety Pack: Includes 4 boxes with 32 cookies total
Bullet Point 3: Occasion Perfect: Delicious cookies for birthdays, weddings, anniversaries
Bullet Point 4: Shareable Treats: Fun to give and enjoy with friends and family
Bullet Point 5: Salerno Brand: Trusted brand of delicious butter cookies since 1925
Unit: Ounce
Price: 32.0

Item Name: Vlasic Snack'mm's Kosher Dill 16 Oz (Pack of 2)
Unit: Count
Price: 2.0

Item Name: Riga Gold Smoked Sardines in Oil, 100g Jar (3 Pack)
Bullet Points: Naturally wood-smoked sardines from Latvia, hand-packed in oil, rich in omega-3, kosher certified.
Unit: g
Price: 300

END OF EXAMPLES

Item Name: {TEXT_BLOCK}
Price:
"""

def build_prompt(text: str) -> str:
    return USER_TEMPLATE_SUM.replace("{TEXT_BLOCK}", (text or "").strip())

# ==== helpers ====
def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B,T,1)
    summed = (last_hidden_state * mask).sum(dim=1)                  # (B,H)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

def tokenize_batch(tokenizer, texts, max_len, device, pin_mem):
    enc = tokenizer(
        texts,
        padding=True,            # pads to the longest in *this* batch
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    if pin_mem and torch.cuda.is_available():
        for k in enc:
            enc[k] = enc[k].pin_memory()
        # non_blocking copies to overlap H2D with compute
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
    else:
        enc = enc.to(device)
    return enc

# ==== load data (order preserved) ====
df = pd.read_csv(CSV_PATH)
if ID_COL is None:
    ID_COL = df.columns[0]
assert TEXT_COL in df.columns, f"Missing TEXT_COL '{TEXT_COL}'. Found: {list(df.columns)}"
assert ID_COL in df.columns, f"Missing ID_COL '{ID_COL}'. Found: {list(df.columns)}"

ids = df[ID_COL].astype(str).tolist()
raw_texts = df[TEXT_COL].astype(str).fillna("").tolist()
texts = [build_prompt(t) for t in raw_texts]
N = len(texts)
print(f"Rows: {N} | id_col='{ID_COL}' | text_col='{TEXT_COL}' | order preserved")

# ==== model ====
device = "cuda" if torch.cuda.is_available() else "cpu"
# Prefer bf16 if supported, else fp16 on CUDA, else fp32 on CPU
if device == "cuda" and torch.cuda.is_bf16_supported():
    dtype = torch.bfloat16
elif device == "cuda":
    dtype = torch.float16
else:
    dtype = torch.float32

# Enable TF32 on Ampere+ for extra speed (no order/shape impact)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
model = T5EncoderModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
if USE_TORCH_COMPILE and hasattr(torch, "compile"):
    model = torch.compile(model, mode="default", fullgraph=False)

dim = model.config.d_model
print(f"Model: {MODEL_ID} | hidden_size={dim} | device={device} | dtype={dtype}")

# ==== allocate (order-stable write-in-place) ====
out_dtype  = np.float16 if SAVE_FP16 else np.float32
embeddings = np.empty((N, dim), dtype=out_dtype)

# ==== double-buffered loop ====
torch.set_grad_enabled(False)
pin_mem = True
executor = ThreadPoolExecutor(max_workers=1)  # single background thread is enough to hide tokenization
def submit_tokenize(start):
    batch_txt = texts[start:start + BATCH_SIZE]
    return executor.submit(tokenize_batch, tok, batch_txt, MAX_LEN, device, pin_mem)

# Prime first batch
future = submit_tokenize(0)

with torch.inference_mode():
    # Use autocast to keep compute in bf16/fp16 where possible
    amp_dtype = torch.bfloat16 if dtype == torch.bfloat16 else (torch.float16 if dtype == torch.float16 else None)
    for start in tqdm(range(0, N, BATCH_SIZE), desc="Embedding (overlapped)"):
        enc = future.result()  # tokenized tensors for [start, start+BATCH_SIZE)
        # Launch tokenization for the next batch while we compute this one
        next_start = start + BATCH_SIZE
        if next_start < N:
            future = submit_tokenize(next_start)

        if amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        else:
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])

        pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

        batch_emb = pooled.detach().to(torch.float32).cpu().numpy()
        if SAVE_FP16:
            batch_emb = batch_emb.astype(np.float16, copy=False)

        # Write back in-place → preserves exact CSV order
        end = start + batch_emb.shape[0]
        embeddings[start:end] = batch_emb

executor.shutdown(wait=True)

# ==== save ====
np.savez_compressed(OUT_NPZ, ids=np.array(ids, dtype=object), embeddings=embeddings)
print(f"Saved: {OUT_NPZ} | ids: {len(ids)} | embeddings: {embeddings.shape} | dtype: {embeddings.dtype}")
