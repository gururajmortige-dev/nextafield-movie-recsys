import json
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import torch
import torch.nn as nn

class FunkSVD(nn.Module):
    def __init__(self, n_users, n_items, n_factors=32):
        super().__init__()
        self.u_bias = nn.Embedding(n_users, 1)
        self.i_bias = nn.Embedding(n_items, 1)
        self.u_vec = nn.Embedding(n_users, n_factors)
        self.i_vec = nn.Embedding(n_items, n_factors)
        nn.init.normal_(self.u_vec.weight, std=0.05)
        nn.init.normal_(self.i_vec.weight, std=0.05)
        nn.init.zeros_(self.u_bias.weight)
        nn.init.zeros_(self.i_bias.weight)

    def forward(self, u, i):
        dot = (self.u_vec(u) * self.i_vec(i)).sum(dim=1, keepdim=True)
        return (self.u_bias(u) + self.i_bias(i) + dot).squeeze(1)

def precision_at_k(y_true_items, pred_items, k=10):
    if not y_true_items:
        return 0.0
    return len(set(pred_items[:k]) & set(y_true_items)) / float(k)

def main():
    root = Path(__file__).resolve().parents[1]
    mat = load_npz(root / "data" / "processed" / "interactions_100k.npz").tocsr()
    out_dir = root / "outputs" / "eda_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, cols = mat.nonzero()
    vals = mat.data.astype(np.float32)
    n_users, n_items = mat.shape

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    svd_rmses, funk_rmses, p10_scores = [], [], []

    device = "cuda" if torch.cuda.is_available() else "cpu"

    for fold, (tr_idx, te_idx) in enumerate(kf.split(vals), start=1):
        tr_mat = np.zeros((n_users, n_items), dtype=np.float32)
        tr_mat[rows[tr_idx], cols[tr_idx]] = vals[tr_idx]

        # TruncatedSVD baseline
        svd = TruncatedSVD(n_components=20, random_state=42)
        u_fac = svd.fit_transform(tr_mat)
        recon = np.clip(u_fac @ svd.components_, 1.0, 5.0)
        preds_svd = recon[rows[te_idx], cols[te_idx]]
        svd_rmses.append(float(np.sqrt(mean_squared_error(vals[te_idx], preds_svd))))

        # PyTorch Funk-SVD
        model = FunkSVD(n_users, n_items, n_factors=32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        u_tr = torch.tensor(rows[tr_idx], dtype=torch.long, device=device)
        i_tr = torch.tensor(cols[tr_idx], dtype=torch.long, device=device)
        r_tr = torch.tensor(vals[tr_idx], dtype=torch.float32, device=device)

        model.train()
        for _ in range(8):
            opt.zero_grad()
            out = model(u_tr, i_tr)
            loss = loss_fn(out, r_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            u_te = torch.tensor(rows[te_idx], dtype=torch.long, device=device)
            i_te = torch.tensor(cols[te_idx], dtype=torch.long, device=device)
            preds_funk = np.clip(model(u_te, i_te).cpu().numpy(), 1.0, 5.0)
            funk_rmses.append(float(np.sqrt(mean_squared_error(vals[te_idx], preds_funk))))

        # Item-based cosine similarity sample Precision@10 on first fold
        if fold == 1:
            sim = cosine_similarity(tr_mat.T)
            test_users = np.unique(rows[te_idx])[:100]
            fold_p10 = []
            for u in test_users:
                liked_tr = set(cols[tr_idx][(rows[tr_idx] == u) & (vals[tr_idx] >= 4.0)])
                liked_te = set(cols[te_idx][(rows[te_idx] == u) & (vals[te_idx] >= 4.0)])
                if not liked_tr or not liked_te:
                    continue
                scores = sim[list(liked_tr)].mean(axis=0)
                scores[list(liked_tr)] = -1.0
                top_k = np.argsort(-scores)[:10]
                fold_p10.append(precision_at_k(liked_te, top_k, k=10))
            p10_scores.append(float(np.mean(fold_p10)) if fold_p10 else 0.0)

    metrics = {
        "cv_folds": 5,
        "truncated_svd_rmse_mean": round(float(np.mean(svd_rmses)), 4),
        "funk_svd_rmse_mean": round(float(np.mean(funk_rmses)), 4),
        "item_knn_precision_at_10_fold1": round(float(p10_scores[0]), 4),
    }
    (out_dir / "step2_cf_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
