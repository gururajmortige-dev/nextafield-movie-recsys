import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


def load_genres_100k(u_item_path: Path, n_items: int) -> np.ndarray:
    if not u_item_path.exists():
        return np.zeros((n_items, 1), dtype=np.float32)

    df = pd.read_csv(u_item_path, sep="|", encoding="latin-1", header=None)
    genre_cols = df.iloc[:, -19:].to_numpy(dtype=np.float32)
    mat = np.zeros((n_items, genre_cols.shape[1]), dtype=np.float32)
    count = min(n_items, genre_cols.shape[0])
    mat[:count] = genre_cols[:count]
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    return mat / norms


def main():
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    out_dir = root / "outputs" / "eda_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    user_emb = np.load(models_dir / "two_tower_user_emb.npy").astype(np.float32)
    item_emb = np.load(models_dir / "two_tower_item_emb.npy").astype(np.float32)

    genre_vecs = load_genres_100k(
        root / "data" / "raw" / "ml-100k" / "u.item",
        item_emb.shape[0],
    )

    # Blend normalized Two-Tower embeddings (0.8) + genre features (0.2)
    item_norms = np.linalg.norm(item_emb, axis=1, keepdims=True) + 1e-8
    item_normed = item_emb / item_norms
    hybrid_items = np.hstack([0.8 * item_normed, 0.2 * genre_vecs]).astype(np.float32)
    hybrid_items /= (np.linalg.norm(hybrid_items, axis=1, keepdims=True) + 1e-8)

    user_pad = np.hstack([
        user_emb / (np.linalg.norm(user_emb, axis=1, keepdims=True) + 1e-8),
        np.zeros((user_emb.shape[0], genre_vecs.shape[1]), dtype=np.float32),
    ]).astype(np.float32)

    if HAS_FAISS:
        index = faiss.IndexFlatIP(hybrid_items.shape[1])
        index.add(hybrid_items)
        scores, indices = index.search(user_pad[:5], 10)
        faiss.write_index(index, str(models_dir / "hybrid_items.faiss"))
        backend = "faiss_IndexFlatIP"
    else:
        sims = user_pad[:5] @ hybrid_items.T
        indices = np.argsort(-sims, axis=1)[:, :10]
        scores = np.take_along_axis(sims, indices, axis=1)
        backend = "numpy_cosine_fallback"

    np.save(models_dir / "hybrid_item_vecs.npy", hybrid_items)

    sample_recs = {
        f"user_{u}": [int(i) for i in indices[u]]
        for u in range(indices.shape[0])
    }
    summary = {
        "backend": backend,
        "hybrid_dim": int(hybrid_items.shape[1]),
        "indexed_items": int(hybrid_items.shape[0]),
        "sample_top10_item_ids": sample_recs,
    }
    (out_dir / "step4_hybrid_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
