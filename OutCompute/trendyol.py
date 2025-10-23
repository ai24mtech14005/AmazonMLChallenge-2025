#!/usr/bin/env python3
# Multi-GPU Trendyol e-commerce product image embeddings -> single NPZ with one global tqdm

import io, time, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp
import torchvision.transforms as T
import timm
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# ========= CONFIG =========
CSV_PATH     = "/home/varun/vaibhav/vllm/amzncode/dataset/test.csv"  # first column = ID
ID_COL       = None                                                  # None -> use first column
IMG_URL_COL  = "image_link"
OUT_NPZ      = "/home/varun/vaibhav/vllm/amzncode/dataset/trendyol_image_embeddings_test.npz"
TMP_DIR      = "/tmp/trendyol_parts"
CACHE_DIR    = "/tmp/img_cache"
REPO_ID      = "Trendyol/e-commerce-product-image-encoder"
BATCH_SIZE   = 128
TIMEOUT      = 15
RETRIES      = 2
SAVE_FP16    = False
# ==========================

# ---- Model wrapper from Trendyol README (ConvNeXt-Base + BN + Linear head) ----
class TYArcFaceModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.backbone = timm.create_model(
            config["backbone_name"], pretrained=False, num_classes=0
        )
        self.bn1 = nn.BatchNorm2d(config["backbone_features"])
        self.fc11 = nn.Linear(
            config["backbone_features"] * config["hidden_size"], config["embedding_dim"]
        )
        self.bn11 = nn.BatchNorm1d(config["embedding_dim"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)  # (B, C, H', W') for convnext
        feats = self.bn1(feats)
        feats = feats.flatten(start_dim=1)
        feats = self.fc11(feats)
        feats = self.bn11(feats)
        feats = F.normalize(feats, p=2, dim=1)     # L2-normalized embeddings
        return feats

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

def build_transform(cfg: dict) -> T.Compose:
    size = cfg.get("input_size", 224)
    mean = cfg.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
    std  = cfg.get("normalization", {}).get("std",  [0.229, 0.224, 0.225])
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
    ])

@torch.inference_mode()
def worker(rank: int, idxs: np.ndarray, ids: list[str], urls: list[str], conf: dict, q: mp.Queue):
    """
    rank: GPU index
    idxs: global row indices assigned to this worker
    conf: dict with resolved local paths + config + runtime opts
    q:    progress/status queue
    """
    try:
        torch.set_num_threads(1)
        device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if torch.cuda.is_available() else torch.float32
        torch.backends.cudnn.benchmark = True

        # Load config + weights (already downloaded by parent)
        with open(conf["config_path"], "r") as f:
            model_cfg = json.load(f)

        model = TYArcFaceModel(model_cfg)
        state = load_file(conf["weights_path"])
        model_keys = set(model.state_dict().keys())
        filtered = {k: v for k, v in state.items() if k in model_keys}
        model.load_state_dict(filtered, strict=False)
        model.to(device).eval()

        transform = build_transform(model_cfg)
        sess = requests.Session()
        sess.headers.update({"User-Agent": f"trendyol-embedder/worker-{rank}"})

        D = model_cfg.get("embedding_dim", 512)
        out_dtype = np.float16 if conf["save_fp16"] else np.float32
        shard_emb = np.empty((len(idxs), D), dtype=out_dtype)

        processed = 0
        # Process in contiguous batches
        for s in range(0, len(idxs), conf["batch_size"]):
            take = idxs[s:s+conf["batch_size"]]
            batch = []
            for i in take:
                im = fetch_image(sess, urls[i])
                if im is None:
                    im = Image.new("RGB", (224,224), (255,255,255))
                batch.append(transform(im))

            x = torch.stack(batch, dim=0).to(device, dtype=torch.float32)
            # (Note: model internally normalizes outputs; we keep FP32 for stability)
            feat = model(x).to(torch.float32).cpu().numpy()
            if conf["save_fp16"]:
                feat = feat.astype(np.float16, copy=False)
            shard_emb[s:s+len(batch)] = feat

            processed += len(batch)
            q.put(("PROG", rank, processed))

        # Save shard
        part_path = Path(conf["tmp_dir"]) / f"part_{rank:02d}.npz"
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

    # Download config + weights from HF once (parent only)
    config_path  = hf_hub_download(REPO_ID, filename="config.json")
    weights_path = hf_hub_download(REPO_ID, filename="model.safetensors")

    # Data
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
        config_path=config_path,
        weights_path=weights_path,
        tmp_dir=TMP_DIR,
        batch_size=BATCH_SIZE,
        save_fp16=SAVE_FP16,
    )

    mp.set_start_method("spawn", force=True)
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue(maxsize=ngpus * 16)

    procs = []
    for rank in range(ngpus):
        p = ctx.Process(target=worker, args=(rank, splits[rank], ids, urls, conf, q))
        p.start(); procs.append(p)

    # Global tqdm
    last = {r: 0 for r in range(ngpus)}
    done = set()
    err  = None
    with tqdm(total=N, desc="Total", unit="img") as pbar:
        while len(done) < ngpus and err is None:
            tag, *payload = q.get()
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

    # Merge shards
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
