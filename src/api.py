import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd

app = FastAPI(title="NextAfield Movie Recommendation Engine", version="1.0.0")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "outputs" / "eda_reports"
ITEM_FILE = ROOT / "data" / "raw" / "ml-100k" / "u.item"

user_emb = np.load(MODELS_DIR / "two_tower_user_emb.npy").astype(np.float32)
hybrid_items = np.load(MODELS_DIR / "hybrid_item_vecs.npy").astype(np.float32)

user_norms = np.linalg.norm(user_emb, axis=1, keepdims=True) + 1e-8
user_normed = user_emb / user_norms
item_dim = hybrid_items.shape[1]
user_dim = user_normed.shape[1]

movie_titles: dict[int, str] = {}
if ITEM_FILE.exists():
    df = pd.read_csv(ITEM_FILE, sep="|", encoding="latin-1", header=None)
    for idx, title in enumerate(df.iloc[:, 1].tolist()):
        movie_titles[idx] = str(title)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "users": int(user_emb.shape[0]),
        "items": int(hybrid_items.shape[0]),
    }


@app.get("/metrics")
def metrics():
    payload = {}
    for name in ("eda_summary_100k.json", "step2_cf_metrics.json", "step3_ncf_metrics.json", "step4_hybrid_summary.json"):
        path = REPORTS_DIR / name
        if path.exists():
            payload[name] = json.loads(path.read_text(encoding="utf-8"))
    return payload


@app.get("/recommend/{user_id}")
def recommend(user_id: int, top_k: int = 10):
    if user_id < 0 or user_id >= user_normed.shape[0]:
        raise HTTPException(status_code=404, detail="user_id out of range")

    u_vec = np.zeros((item_dim,), dtype=np.float32)
    u_vec[:user_dim] = user_normed[user_id]

    scores = hybrid_items @ u_vec
    top_idx = np.argsort(-scores)[:top_k]

    recs = [
        {
            "item_id": int(idx),
            "title": movie_titles.get(int(idx), f"Movie_{int(idx)}"),
            "score": round(float(scores[idx]), 4),
        }
        for idx in top_idx
    ]
    return {"user_id": user_id, "top_k": top_k, "recommendations": recs}
