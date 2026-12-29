import argparse, json, zipfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix, save_npz

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def main():
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    proc = root / "data" / "processed"
    out = root / "outputs" / "eda_reports"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    zip_path = raw / "ml-100k.zip"
    ds_dir = raw / "ml-100k"
    if not (ds_dir / "u.data").exists():
        print("Downloading MovieLens-100K...")
        zip_path.write_bytes(requests.get(URL, timeout=60).content)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw)

    ratings = pd.read_csv(ds_dir / "u.data", sep="\t", names=["u", "i", "r", "t"])
    u_ids = np.sort(ratings["u"].unique())
    i_ids = np.sort(ratings["i"].unique())
    u_map = {k: v for v, k in enumerate(u_ids)}
    i_map = {k: v for v, k in enumerate(i_ids)}

    mat = csr_matrix((ratings["r"].to_numpy(np.float32),
                      (ratings["u"].map(u_map), ratings["i"].map(i_map))),
                     shape=(len(u_ids), len(i_ids)))
    save_npz(proc / "interactions_100k.npz", mat)

    u_counts = ratings.groupby("u")["r"].count()
    cold_pct = round(100.0 * (u_counts < 5).sum() / len(u_ids), 2)
    summary = {
        "ratings": int(len(ratings)),
        "users": int(len(u_ids)),
        "items": int(len(i_ids)),
        "cold_start_pct": cold_pct,
    }
    (out / "eda_summary_100k.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="100k")
    p.parse_args()
    main()
