# NextAfield Movie Recommendation Engine

Hybrid movie recommendation pipeline built for the Next Afield Technologies AI/ML Internship (ID: NAI122601026) using MovieLens-100K.

## Architecture & Pipeline
- Step 1 (src/step1_eda.py): Ingestion of MovieLens-100K (100,000 ratings, 943 users, 1,682 items), CSR sparse matrix (data/processed/interactions_100k.npz), and EDA summary.
- Step 2 (src/step2_cf.py): 5-fold CV evaluation of TruncatedSVD (RMSE: 2.3728), PyTorch Funk-SVD (RMSE: 2.769, 8 epochs baseline), and Item-KNN (Precision@10: 0.1888).
- Step 3 (src/step3_ncf.py): Two-Tower neural network with BPR loss and 64-dim normalized user/item embeddings.
- Step 4 (src/step4_hybrid_faiss.py): Content-based genre blending (0.8 Two-Tower + 0.2 MovieLens genres) and FAISS/NumPy top-K retrieval index.
- Step 5 (src/api.py, Dockerfile): FastAPI inference service (/health, /metrics, /recommend/{user_id}) and container definition.

## Local Run
1. python -m venv .venv
2. .\.venv\Scripts\Activate.ps1
3. pip install -r requirements.txt
4. python src\step1_eda.py --dataset 100k
5. python src\step2_cf.py
6. python src\step3_ncf.py
7. python src\step4_hybrid_faiss.py
8. uvicorn src.api:app --reload --port 8000
