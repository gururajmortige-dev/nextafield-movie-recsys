import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class BPRDataset(Dataset):
    def __init__(self, mat_csr, pos_threshold=4.0, seed=42):
        rng = np.random.default_rng(seed)
        self.n_users, self.n_items = mat_csr.shape
        rows, cols = mat_csr.nonzero()
        vals = mat_csr.data

        pos_mask = vals >= pos_threshold
        self.pos_users = rows[pos_mask]
        self.pos_items = cols[pos_mask]

        self.user_seen = [set() for _ in range(self.n_users)]
        for u, i in zip(rows, cols):
            self.user_seen[u].add(int(i))

        self.rng = rng

    def __len__(self):
        return len(self.pos_users)

    def __getitem__(self, idx):
        u = int(self.pos_users[idx])
        pos_i = int(self.pos_items[idx])
        seen = self.user_seen[u]
        neg_i = int(self.rng.integers(0, self.n_items))
        while neg_i in seen:
            neg_i = int(self.rng.integers(0, self.n_items))
        return u, pos_i, neg_i


class TwoTowerBPR(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def encode_user(self, u):
        x = self.user_mlp(self.user_emb(u))
        return nn.functional.normalize(x, dim=-1)

    def encode_item(self, i):
        x = self.item_mlp(self.item_emb(i))
        return nn.functional.normalize(x, dim=-1)

    def forward(self, u, pos_i, neg_i):
        u_vec = self.encode_user(u)
        pos_vec = self.encode_item(pos_i)
        neg_vec = self.encode_item(neg_i)
        pos_score = (u_vec * pos_vec).sum(dim=-1)
        neg_score = (u_vec * neg_vec).sum(dim=-1)
        return pos_score, neg_score


def main():
    root = Path(__file__).resolve().parents[1]
    mat = load_npz(root / "data" / "processed" / "interactions_100k.npz").tocsr()
    out_dir = root / "outputs" / "eda_reports"
    models_dir = root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = BPRDataset(mat, pos_threshold=4.0, seed=42)
    loader = DataLoader(dataset, batch_size=1024, shuffle=True)

    model = TwoTowerBPR(mat.shape[0], mat.shape[1], dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 6
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for u, pos_i, neg_i in loader:
            u = u.to(device)
            pos_i = pos_i.to(device)
            neg_i = neg_i.to(device)

            optimizer.zero_grad()
            pos_s, neg_s = model(u, pos_i, neg_i)
            loss = -nn.functional.logsigmoid(pos_s - neg_s).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(u)

        avg_loss = total_loss / len(dataset)
        losses.append(round(avg_loss, 4))
        print(f"Epoch {epoch}/{epochs} - BPR Loss: {avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        all_items = torch.arange(mat.shape[1], device=device)
        item_vecs = model.encode_item(all_items).cpu().numpy().astype(np.float32)

        all_users = torch.arange(mat.shape[0], device=device)
        user_vecs = model.encode_user(all_users).cpu().numpy().astype(np.float32)

        scores = user_vecs @ item_vecs.T
        hits_at_10, ndcg_at_10 = [], []
        mat_csr = mat.tocsr()
        for u in range(min(mat.shape[0], 300)):
            seen = set(mat_csr[u].indices)
            liked = set(mat_csr[u].indices[mat_csr[u].data >= 4.0])
            if not liked:
                continue
            row_scores = scores[u].copy()
            row_scores[list(seen)] = -1e9
            top_k = np.argsort(-row_scores)[:10]
            hits = [1.0 if int(i) in liked else 0.0 for i in top_k]
            hits_at_10.append(sum(hits) / 10.0)
            dcg = sum(h / np.log2(idx + 2) for idx, h in enumerate(hits))
            ideal = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(liked), 10)))
            ndcg_at_10.append(dcg / ideal if ideal > 0 else 0.0)

    np.save(models_dir / "two_tower_user_emb.npy", user_vecs)
    np.save(models_dir / "two_tower_item_emb.npy", item_vecs)

    metrics = {
        "embedding_dim": 64,
        "epochs": epochs,
        "bpr_losses": losses,
        "precision_at_10_sample": round(float(np.mean(hits_at_10)), 4),
        "ndcg_at_10_sample": round(float(np.mean(ndcg_at_10)), 4),
    }
    (out_dir / "step3_ncf_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
