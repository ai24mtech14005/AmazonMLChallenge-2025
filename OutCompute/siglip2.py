#!/usr/bin/env python3
# Multi-GPU SigLIP image embeddings with ONE global tqdm (fixed for spawn pickling)

import io, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError

import torch
import torch.multiprocessing as mp
from transformers import AutoProcessor, AutoModel
from tqdm import tqdm

# ========= CONFIG =========
CSV_PATH     = "/home/varun/vaibhav/vllm/amzncode/dataset/test.csv"          # first column = ID
ID_COL       = None                               # None -> use first column
IMG_URL_COL  = "image_link"
OUT_NPZ      = "/home/varun/vaibhav/vllm/amzncode/dataset/siglip_image_embeddings_test.npz"
TMP_DIR      = "/tmp/siglip_parts"
CACHE_DIR    = "/tmp/img_cache"
MODEL_ID     = "google/siglip-so400m-patch14-384" # or "google/siglip-base-patch16-224"
BATCH_SIZE   = 128
TIMEOUT      = 15
RETRIES      = 2
USE_FAST_PROC= True
SAVE_FP16    = False
# ==========================

def cache_path(url: str) -> Path:
    return Path(CACHE_DIR) / (hashlib.md5(url.encode("utf-8")).hexdigest() + ".jpg")

def fetch_image(sess: requests.Session, url: str) -> Image.Image | None:
    if not url or url == "nan":
        return None
    p = cache_path(url)
    if p.exists() and p.stat().st_size > 0:
        try:
            return Image.open(p).convert("RGB")
        except UnidentifiedImageError:
            p.unlink(missing_ok=True)
    for _ in range(RETRIES + 1):
        try:
            r = sess.get(url, timeout=TIMEOUT)
            if r.status_code == 200:
                with open(p, "wb") as f: f.write(r.content)
                return Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            time.sleep(0.3)
    return None

@torch.inference_mode()
def worker(rank: int, idxs: np.ndarray, ids: list[str], urls: list[str], conf: dict, q: mp.Queue):
    """
    rank: GPU index
    idxs: global row indices assigned to this worker
    conf: dict with config values (MODEL_ID, BATCH_SIZE, etc.)
    q:    Queue for progress and status messages
    """
    try:
        torch.set_num_threads(1)
        device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

        proc  = AutoProcessor.from_pretrained(conf["MODEL_ID"], use_fast=conf["USE_FAST_PROC"])
        model = AutoModel.from_pretrained(conf["MODEL_ID"], torch_dtype=dtype).to(device).eval()

        def l2(x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.normalize(x, p=2, dim=-1)

        sess = requests.Session()
        sess.headers.update({"User-Agent": f"siglip-embedder/worker-{rank}"})

        # feature dim from dummy
        dummy = Image.new("RGB", (224,224), (255,255,255))
        feat = model.get_image_features(**proc(images=[dummy], return_tensors="pt").to(device))
        D = feat.shape[-1]

        out_dtype = np.float16 if conf["SAVE_FP16"] else np.float32
        shard_emb = np.empty((len(idxs), D), dtype=out_dtype)

        processed = 0
        for s in range(0, len(idxs), conf["BATCH_SIZE"]):
            take = idxs[s:s+conf["BATCH_SIZE"]]
            imgs = []
            for i in take:
                im = fetch_image(sess, urls[i])
                if im is None:
                    im = Image.new("RGB", (224,224), (255,255,255))
                imgs.append(im)

            enc = proc(images=imgs, return_tensors="pt").to(device)
            feat = model.get_image_features(**enc)
            feat = l2(feat).to(torch.float32).cpu().numpy()
            if conf["SAVE_FP16"]: feat = feat.astype(np.float16, copy=False)
            shard_emb[s:s+len(imgs)] = feat

            processed += len(imgs)
            q.put(("PROG", rank, processed))

        # save shard
        part_path = Path(conf["TMP_DIR"]) / f"part_{rank:02d}.npz"
        np.savez_compressed(part_path,
                            idx=idxs,
                            ids=np.array([ids[i] for i in idxs], dtype=object),
                            emb=shard_emb)
        q.put(("DONE", rank))
    except Exception as e:
        q.put(("ERR", rank, str(e)))
        raise

def main():
    Path(TMP_DIR).mkdir(parents=True, exist_ok=True)
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    id_col = df.columns[0] if ID_COL is None else ID_COL
    assert IMG_URL_COL in df.columns, f"Missing '{IMG_URL_COL}'"
    assert id_col in df.columns, f"Missing '{id_col}'"

    ids  = df[id_col].astype(str).tolist()
    urls = df[IMG_URL_COL].astype(str).fillna("").tolist()
    N = len(ids)
    print(f"Total rows: {N} | id_col='{id_col}' | img_col='{IMG_URL_COL}'")

    ngpus = torch.cuda.device_count()
    assert ngpus >= 1, "No CUDA GPUs detected."
    print(f"Using {ngpus} GPUs")

    splits = np.array_split(np.arange(N), ngpus)

    conf = dict(
        MODEL_ID=MODEL_ID,
        BATCH_SIZE=BATCH_SIZE,
        TMP_DIR=TMP_DIR,
        USE_FAST_PROC=USE_FAST_PROC,
        SAVE_FP16=SAVE_FP16
    )

    mp.set_start_method("spawn", force=True)
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue(maxsize=ngpus * 16)

    procs = []
    for rank in range(ngpus):
        p = ctx.Process(target=worker, args=(rank, splits[rank], ids, urls, conf, q))
        p.start(); procs.append(p)

    # global tqdm
    last = {r: 0 for r in range(ngpus)}
    done = set()
    err  = None
    with tqdm(total=N, desc="Total", unit="img") as pbar:
        while len(done) < ngpus and err is None:
            tag, *payload = q.get()  # blocking
            if tag == "PROG":
                r, c = payload
                delta = c - last[r]
                if delta > 0:
                    pbar.update(delta)
                    last[r] = c
            elif tag == "DONE":
                done.add(payload[0])
            elif tag == "ERR":
                err = f"[GPU {payload[0]}] {payload[1]}"

    for p in procs:
        p.join()

    if err:
        raise SystemExit(err)

    # merge shards
    parts = sorted(Path(TMP_DIR).glob("part_*.npz"))
    assert parts, "No shard files found."
    sample = np.load(parts[0], allow_pickle=True)
    D = sample["emb"].shape[1]; out_dtype = sample["emb"].dtype
    sample.close()

    final_ids = np.empty((N,), dtype=object)
    final_emb = np.empty((N, D), dtype=out_dtype)

    for pp in parts:
        z = np.load(pp, allow_pickle=True)
        idx = z["idx"]
        final_ids[idx] = z["ids"]
        final_emb[idx] = z["emb"]
        z.close()

    np.savez_compressed(OUT_NPZ, ids=final_ids, embeddings=final_emb)
    print(f"Wrote {OUT_NPZ} | ids={final_ids.shape} | embeddings={final_emb.shape} {final_emb.dtype}")

if __name__ == "__main__":
    main()
