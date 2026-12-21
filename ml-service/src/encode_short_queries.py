"""encode short_queries.csv with clip text + the trained text head.
saves raw (short_txt_emb.npy) and projected (short_txt_proj.npy) vectors,
row-aligned with short_queries.csv. run from ml-service/ with the venv active."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
from train import ProjectionHead, EMB_DIM, HIDDEN_DIM, PROJ_DIM

ML_DIR = Path(__file__).resolve().parent.parent
CACHE = ML_DIR / "data" / "cached"
MODELS = ML_DIR / "models"
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 256


def main():
    df = pd.read_csv(CACHE / "short_queries.csv")
    texts = df["text"].tolist()
    print(f"device: {DEVICE}, queries: {len(texts)}")

    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    ckpt = torch.load(MODELS / "best_heads.pt", map_location=DEVICE, weights_only=True)
    txt_head = ProjectionHead(EMB_DIM, HIDDEN_DIM, PROJ_DIM).to(DEVICE)
    txt_head.load_state_dict(ckpt["txt_head"])
    txt_head.eval()

    raw, proj = [], []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), BATCH), desc="encoding"):
            inputs = processor(text=texts[i:i + BATCH], return_tensors="pt", padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            out = model.text_model(**inputs)
            feat = model.text_projection(out.pooler_output)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            raw.append(feat.cpu().numpy())
            proj.append(txt_head(feat).cpu().numpy())

    raw = np.concatenate(raw).astype(np.float32)
    proj = np.concatenate(proj).astype(np.float32)
    np.save(CACHE / "short_txt_emb.npy", raw)
    np.save(CACHE / "short_txt_proj.npy", proj)
    print(f"saved {raw.shape} raw and {proj.shape} projected")


if __name__ == "__main__":
    main()
